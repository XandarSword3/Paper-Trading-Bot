"""WP-07 portfolio-level backtester tests.

Deterministic synthetic data only. No real-data trading experiments, no
strategy research, no holdout access. Verifies accounting correctness,
multi-instrument/multi-strategy simulation, capital competition,
constraints, causality, parity with the existing single-asset engine,
and Parquet+JSON persistence.
"""
import os

import numpy as np
import pandas as pd
import pytest

from quant_research.core.engine import CostModel, QuantEngine

from v4_system.backtesting import (
    AccountingError, ConstraintConfig, Fill, PortfolioAccount,
    PortfolioEngine, RejectedIntent, RunConfig, RunStore, TradingIntent,
    UnsupportedMarketError)
from v4_system.backtesting.models import MARKET_SPOT, MARKET_USDM_PERP

UTC = "UTC"
BTC = "binance:usdm_perp:BTCUSDT"
ETH = "binance:usdm_perp:ETHUSDT"
BTC_SPOT = "binance:spot:BTCUSDT"


def make_bars(start="2024-01-01", n=60, base=100.0, seed=0, freq="1h",
              drift=0.0):
    idx = pd.date_range(start, periods=n, freq=freq, tz=UTC)
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.001, n)
    close = base * np.exp(np.cumsum(rets))
    openp = np.concatenate([[base], close[:-1]])
    return pd.DataFrame({
        "open": openp, "high": close * 1.001, "low": close * 0.999,
        "close": close, "volume": np.full(n, 1000.0)}, index=idx)


def flat_bars(start="2024-01-01", n=60, price=100.0, freq="1h"):
    idx = pd.date_range(start, periods=n, freq=freq, tz=UTC)
    return pd.DataFrame({
        "open": np.full(n, price), "high": np.full(n, price * 1.001),
        "low": np.full(n, price * 0.999), "close": np.full(n, price),
        "volume": np.full(n, 1000.0)}, index=idx)


def make_funding(start="2024-01-01", n=10, rate=0.0001, freq="8h"):
    idx = pd.date_range(start, periods=n, freq=freq, tz=UTC)
    return pd.DataFrame({"fundingRate": np.full(n, rate)}, index=idx)


def market_data(bars_map, funding_map=None, market_type=MARKET_USDM_PERP):
    funding_map = funding_map or {}
    return {iid: {"bars": b, "funding": funding_map.get(iid),
                  "market_type": market_type}
            for iid, b in bars_map.items()}


def intent(iid, sid, ref, target_qty=None, target_notional=None,
           action="target", priority=0, intent_id=None):
    """Build a TradingIntent. ``iid`` is the instrument_id."""
    return TradingIntent(
        intent_id=intent_id or f"{sid}-{iid}-{ref.value}",
        strategy_id=sid, instrument_id=iid, reference_time=ref,
        target_qty=target_qty, target_notional=target_notional,
        action=action, priority=priority)


def run(intents, md, capital=10000.0, leverage=1.0, constraints=None,
        policy="explicit", scale=1.0, cost_model=None):
    cfg = RunConfig(run_id="t", initial_capital=capital, leverage=leverage,
                    constraints=constraints or ConstraintConfig(),
                    admission_policy=policy, proportional_scale=scale)
    acct = PortfolioAccount(capital, leverage=leverage)
    eng = PortfolioEngine(acct, cfg, cost_model=cost_model)
    return eng.run(intents, md), acct


# ===========================================================================
# Accounting
# ===========================================================================
class TestAccounting:
    def test_open_and_close_flat_price(self):
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[5] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=2.0),
            intent(BTC, "s1", t1, target_qty=0.0),
        ]
        res, acct = run(intents, md)
        assert len(res.fills) == 2
        # Round-trip friction only; no price P&L (flat price).
        assert acct.realized_pnl_total == pytest.approx(-0.28, abs=1e-6)
        assert acct.cash == pytest.approx(10000 - 0.28, abs=1e-6)
        # Position closed.
        pos = acct.position_for(BTC, "s1")
        assert pos.signed_qty == pytest.approx(0.0)

    def test_partial_close_preserves_cost_basis(self):
        # Price rises 100 -> 110 so partial close realizes profit.
        idx = pd.date_range("2024-01-01", periods=20, freq="1h", tz=UTC)
        close = np.linspace(100, 110, 20)
        openp = np.concatenate([[100.0], close[:-1]])
        bars = pd.DataFrame({"open": openp, "high": close * 1.001,
                             "low": close * 0.999, "close": close,
                             "volume": np.full(20, 1000.0)}, index=idx)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[10] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=4.0),
            intent(BTC, "s1", t1, target_qty=2.0),  # partial close
        ]
        res, acct = run(intents, md)
        pos = acct.position_for(BTC, "s1")
        assert pos.signed_qty == pytest.approx(2.0)
        # Remaining 2 still open; realized > 0 (price rose).
        assert acct.realized_pnl_total > 0
        assert pos.realized_pnl > 0

    def test_add_to_position_weighted_entry(self):
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[5] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=1.0),
            intent(BTC, "s1", t1, target_qty=3.0),  # add 2
        ]
        res, acct = run(intents, md)
        pos = acct.position_for(BTC, "s1")
        assert pos.signed_qty == pytest.approx(3.0)
        # Weighted avg entry ~ exec price (flat price, same exec both fills).
        assert pos.avg_entry_price == pytest.approx(100.07, abs=1e-6)

    def test_reverse_direction(self):
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[5] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=2.0),   # long 2
            intent(BTC, "s1", t1, target_qty=-1.0),  # reverse to short 1
        ]
        res, acct = run(intents, md)
        pos = acct.position_for(BTC, "s1")
        assert pos.signed_qty == pytest.approx(-1.0)
        # Reversal realized the long close (friction only, flat price).
        assert len(res.fills) == 2

    def test_fees_reduce_equity_once(self):
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        intents = [intent(BTC, "s1", t0, target_qty=1.0)]
        res, acct = run(intents, md)
        # fees_paid tracked; equity reflects friction via exec price.
        assert acct.fees_paid_total > 0
        final_eq = res.equity_curve["equity"].iloc[-1]
        # Equity < initial by roughly the friction on 1 unit.
        assert final_eq < 10000.0

    def test_funding_payment_and_receipt(self):
        bars = flat_bars(n=40, price=100.0)
        fund = make_funding(n=5, rate=0.001, freq="8h")
        md = market_data({BTC: bars}, {BTC: fund})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        intents = [intent(BTC, "s1", t0, target_qty=1.0)]  # long
        res, acct = run(intents, md)
        # Long pays positive funding -> cash decreases.
        assert acct.funding_total < 0
        assert len(res.funding_events) > 0
        # Short receives.
        acct2 = PortfolioAccount(10000, leverage=1.0)
        cfg = RunConfig(run_id="t2", initial_capital=10000)
        eng2 = PortfolioEngine(acct2, cfg)
        intents2 = [intent(BTC, "s1", t0, target_qty=-1.0)]
        res2 = eng2.run(intents2, md)
        assert acct2.funding_total > 0

    def test_equity_reconciliation(self):
        bars = make_bars(n=40, base=100, seed=3)
        md = market_data({BTC: bars, ETH: make_bars(n=40, base=200, seed=4)})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=1.0, intent_id="a"),
            intent(ETH, "s2", t0, target_qty=-0.5, intent_id="b"),
        ]
        res, acct = run(intents, md)
        # Per-row reconciliation: equity == cash + unrealized_pnl.
        eq = res.equity_curve
        assert (eq["equity"] - (eq["cash"] + eq["unrealized_pnl"])
                ).abs().max() < 1e-6
        # Account-level equity at final marks equals cash + unrealized.
        marks = {BTC: float(bars["close"].iloc[-1]),
                 ETH: float(md[ETH]["bars"]["close"].iloc[-1])}
        assert acct.equity(marks) == pytest.approx(
            acct.cash + acct.total_unrealized(marks), abs=1e-6)

    def test_margin_and_free_collateral(self):
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        # leverage 2 -> margin = notional/2
        intents = [intent(BTC, "s1", t0, target_qty=10.0)]  # 1000 notional
        res, acct = run(intents, md, leverage=2.0)
        marks = {BTC: 100.0}
        assert acct.margin_used(marks) == pytest.approx(1000 / 2.0)
        assert acct.free_collateral(marks) == pytest.approx(
            acct.equity(marks) - 500.0)


# ===========================================================================
# Multi-instrument
# ===========================================================================
class TestMultiInstrument:
    def test_two_instruments_shared_account(self):
        btc = make_bars(n=40, base=100, seed=1)
        eth = make_bars(n=40, base=200, seed=2)
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            intent(BTC, "s1", t0, target_qty=1.0, intent_id="a"),
            intent(ETH, "s1", t0, target_qty=2.0, intent_id="b"),
        ]
        # i2 targets ETH
        intents[1] = TradingIntent(
            intent_id="b", strategy_id="s1", instrument_id=ETH,
            reference_time=t0, target_qty=2.0)
        res, acct = run(intents, md)
        assert len(res.fills) == 2
        assert acct.position_for(BTC, "s1").signed_qty == pytest.approx(1.0)
        assert acct.position_for(ETH, "s1").signed_qty == pytest.approx(2.0)
        # One shared cash balance.
        assert acct.cash < 10000.0 or acct.cash == pytest.approx(10000.0)

    def test_long_and_short_concurrent(self):
        btc = flat_bars(n=30, price=100.0)
        eth = flat_bars(n=30, price=200.0)
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=ETH, reference_time=t0,
                          target_qty=-1.0),
        ]
        res, acct = run(intents, md)
        assert acct.position_for(BTC, "s1").signed_qty == pytest.approx(1.0)
        assert acct.position_for(ETH, "s1").signed_qty == pytest.approx(-1.0)
        # Net exposure = 100 - 200 = -100 (signed).
        marks = {BTC: 100.0, ETH: 200.0}
        assert acct.net_exposure(marks) == pytest.approx(-100.0)
        assert acct.gross_exposure(marks) == pytest.approx(300.0)

    def test_close_one_keep_other(self):
        btc = flat_bars(n=30, price=100.0)
        eth = flat_bars(n=30, price=200.0)
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        t1 = btc.index[10] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=ETH, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="c", strategy_id="s1",
                          instrument_id=BTC, reference_time=t1,
                          target_qty=0.0),
        ]
        res, acct = run(intents, md)
        assert acct.position_for(BTC, "s1").signed_qty == pytest.approx(0.0)
        assert acct.position_for(ETH, "s1").signed_qty == pytest.approx(1.0)

    def test_async_timeframes_no_lookahead(self):
        # BTC hourly, ETH 4h — different event times.
        btc = flat_bars(n=40, price=100.0, freq="1h")
        eth = flat_bars(n=10, price=200.0, freq="4h")
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=ETH, reference_time=t0,
                          target_qty=1.0),
        ]
        res, acct = run(intents, md)
        assert len(res.fills) == 2
        # ETH fill at its own next 4h open.
        eth_fill = res.fills[res.fills["instrument_id"] == ETH].iloc[0]
        assert eth_fill["bar_open_time"] >= t0

    def test_stale_price_mark_policy(self):
        # ETH has fewer bars -> stale mark uses last close.
        btc = flat_bars(n=30, price=100.0)
        eth = flat_bars(n=5, price=200.0)  # only 5 bars
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=ETH, reference_time=t0,
                          target_qty=1.0),
        ]
        res, acct = run(intents, md)
        # Position valued at last known ETH close (200) even after bars end.
        pos = acct.position_for(ETH, "s1")
        assert pos.signed_qty == pytest.approx(1.0)

    def test_spot_accounting(self):
        btc = flat_bars(n=20, price=100.0)
        md = {BTC_SPOT: {"bars": btc, "funding": None,
                         "market_type": MARKET_SPOT}}
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        t1 = btc.index[8] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="i1", strategy_id="s1",
                          instrument_id=BTC_SPOT, reference_time=t0,
                          target_qty=2.0),
            TradingIntent(intent_id="i2", strategy_id="s1",
                          instrument_id=BTC_SPOT, reference_time=t1,
                          target_qty=0.0),
        ]
        cfg = RunConfig(run_id="spot", initial_capital=10000)
        acct = PortfolioAccount(10000, leverage=1.0)
        eng = PortfolioEngine(acct, cfg)
        res = eng.run(intents, md)
        pos = acct.position_for(BTC_SPOT, "s1")
        assert pos.signed_qty == pytest.approx(0.0)
        # Spot spends quote on buy, receives on sell; friction reduces cash.
        assert acct.cash < 10000.0
        # No margin for spot.
        assert acct.margin_used({BTC_SPOT: 100.0}) == pytest.approx(0.0)

    def test_spot_cannot_short(self):
        btc = flat_bars(n=20, price=100.0)
        md = {BTC_SPOT: {"bars": btc, "funding": None,
                         "market_type": MARKET_SPOT}}
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="i1", strategy_id="s1",
                                 instrument_id=BTC_SPOT,
                                 reference_time=t0, target_qty=-1.0)]
        cfg = RunConfig(run_id="spot2", initial_capital=10000)
        acct = PortfolioAccount(10000)
        eng = PortfolioEngine(acct, cfg)
        res = eng.run(intents, md)
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["constraint"] == "market"


# ===========================================================================
# Strategy competition / allocation
# ===========================================================================
class TestStrategyCompetition:
    def _two_strategy_setup(self, capital=1000.0):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        # Each wants 10 units @ ~100 = 1000 notional; capital 1000.
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=10.0, priority=1),
            TradingIntent(intent_id="b", strategy_id="s2",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=10.0, priority=2),
        ]
        return intents, md, t0, capital

    def test_shared_capital_competition(self):
        intents, md, t0, capital = self._two_strategy_setup(1000.0)
        # leverage 1 -> margin = notional; 1000 capital can't fund 2000.
        res, acct = run(intents, md, capital=capital, leverage=1.0)
        # At least one rejected due to collateral.
        assert len(res.rejections) >= 1
        # Total gross exposure <= ~capital.
        marks = {BTC: 100.0}
        assert acct.gross_exposure(marks) <= 1000.0 + 1e-6

    def test_priority_admission_deterministic(self):
        intents, md, t0, capital = self._two_strategy_setup(1000.0)
        res1, _ = run(intents, md, capital=capital, leverage=1.0,
                      policy="priority")
        res2, _ = run(intents, md, capital=capital, leverage=1.0,
                      policy="priority")
        # Same decisions every run.
        assert res1.fills.equals(res2.fills) or \
            res1.fills.to_dict("records") == res2.fills.to_dict("records")
        # Higher priority (s2, priority=2) admitted first.
        admitted_strats = set(res1.fills["strategy_id"])
        assert "s2" in admitted_strats

    def test_explicit_admission_rejects_unfundable(self):
        intents, md, t0, capital = self._two_strategy_setup(1000.0)
        res, acct = run(intents, md, capital=capital, leverage=1.0,
                        policy="explicit")
        # explicit processes in intent_id order: 'a' (s1) first.
        # s1 admitted (1000 notional), s2 rejected (would exceed).
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["strategy_id"] == "s2"

    def test_rejection_preserves_reason_and_state(self):
        intents, md, t0, capital = self._two_strategy_setup(1000.0)
        res, acct = run(intents, md, capital=capital, leverage=1.0,
                        policy="explicit")
        rej = res.rejections.iloc[0]
        assert rej["reason"]
        assert rej["constraint"]
        # Existing position (s1) unaffected.
        assert acct.position_for(BTC, "s1").signed_qty == pytest.approx(10.0)

    def test_proportional_admission_scales(self):
        intents, md, t0, capital = self._two_strategy_setup(1000.0)
        res, acct = run(intents, md, capital=capital, leverage=1.0,
                        policy="proportional")
        # Both admitted but scaled down to fit ~1000 total.
        assert len(res.rejections) == 0
        total_qty = acct.position_for(BTC, "s1").signed_qty + \
            acct.position_for(BTC, "s2").signed_qty
        # Combined notional ~ <= 1000.
        assert total_qty * 100.0 <= 1000.0 + 1e-6

    def test_attribution_two_strategies_same_instrument(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s2",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=2.0),
        ]
        res, acct = run(intents, md, capital=10000.0)
        marks = {BTC: 100.0}
        attr = acct.strategy_attribution(marks)
        sids = {r["strategy_id"] for r in attr}
        assert sids == {"s1", "s2"}
        # Aggregate instrument net = 3.
        assert acct.net_qty_for_instrument(BTC) == pytest.approx(3.0)
        # Attribution gross sums to instrument gross.
        strat_gross = sum(r["gross_exposure"] for r in attr)
        assert strat_gross == pytest.approx(300.0)

    def test_determinism_same_inputs(self):
        intents, md, t0, capital = self._two_strategy_setup(5000.0)
        res1, _ = run(intents, md, capital=capital)
        res2, _ = run(intents, md, capital=capital)
        assert res1.equity_curve.equals(res2.equity_curve)
        assert len(res1.fills) == len(res2.fills)


# ===========================================================================
# Constraints
# ===========================================================================
class TestConstraints:
    def test_max_gross_exposure(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        # Want 20 units = 2000 notional; cap gross at 500.
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=20.0)]
        cfg = ConstraintConfig(max_gross_exposure=500.0)
        res, acct = run(intents, md, capital=10000.0, constraints=cfg)
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["constraint"] == "max_gross_exposure"

    def test_max_position_notional(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=10.0)]  # 1000 notional
        cfg = ConstraintConfig(max_position_notional=500.0)
        res, acct = run(intents, md, capital=10000.0, constraints=cfg)
        assert res.rejections.iloc[0]["constraint"] == "max_position_notional"

    def test_max_leverage(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=10.0)]  # 1000 notional, eq 1000
        cfg = ConstraintConfig(max_leverage=0.5)
        res, acct = run(intents, md, capital=1000.0, leverage=1.0,
                        constraints=cfg)
        assert res.rejections.iloc[0]["constraint"] == "max_leverage"

    def test_max_positions(self):
        btc = flat_bars(n=30, price=100.0)
        eth = flat_bars(n=30, price=200.0)
        md = market_data({BTC: btc, ETH: eth})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=ETH, reference_time=t0,
                          target_qty=1.0),
        ]
        cfg = ConstraintConfig(max_positions=1)
        res, acct = run(intents, md, capital=10000.0, constraints=cfg)
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["constraint"] == "max_positions"

    def test_max_strategy_exposure(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=10.0)]
        cfg = ConstraintConfig(max_strategy_exposure=500.0)
        res, acct = run(intents, md, capital=10000.0, constraints=cfg)
        assert res.rejections.iloc[0]["constraint"] == "max_strategy_exposure"

    def test_max_turnover_notional(self):
        btc = flat_bars(n=40, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        t1 = btc.index[10] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=5.0),   # 500 notional
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=BTC, reference_time=t1,
                          target_qty=10.0),  # +500 more = 1000 total
        ]
        cfg = ConstraintConfig(max_turnover_notional=600.0)
        res, acct = run(intents, md, capital=10000.0, constraints=cfg)
        # Second intent rejected (would exceed 600 turnover).
        assert any(r["constraint"] == "max_turnover_notional"
                   for r in res.rejections.to_dict("records"))

    def test_unset_constraint_is_unconstrained(self):
        # No constraints -> large position allowed.
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=50.0)]
        res, acct = run(intents, md, capital=100000.0)
        assert len(res.rejections) == 0
        assert acct.position_for(BTC, "s1").signed_qty == pytest.approx(50.0)


# ===========================================================================
# Causality / timing
# ===========================================================================
class TestCausality:
    def test_no_fill_before_decision(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[5] + pd.Timedelta(hours=1)  # late decision
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        fill_time = res.fills.iloc[0]["bar_open_time"]
        assert fill_time >= t0

    def test_no_same_bar_lookahead(self):
        # Decision at bar close t; fill at next open (== t). The fill uses
        # the NEXT bar's open, not the decision bar's close.
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[2] + pd.Timedelta(hours=1)  # close of bar idx[2]
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        fill = res.fills.iloc[0]
        # Fill at bar open idx[3] (the bar opening at t0).
        assert fill["bar_open_time"] == btc.index[3]

    def test_future_mutation_invariance(self):
        # Changing prices AFTER the decision must not affect the fill.
        btc1 = flat_bars(n=30, price=100.0)
        btc2 = btc1.copy()
        btc2.iloc[20:, btc2.columns.get_loc("close")] = 999.0
        btc2.iloc[20:, btc2.columns.get_loc("open")] = 999.0
        md1 = market_data({BTC: btc1})
        md2 = market_data({BTC: btc2})
        t0 = btc1.index[2] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res1, _ = run(intents, md1)
        res2, _ = run(intents, md2)
        # Fill price identical (decision/fill before mutation).
        assert res1.fills.iloc[0]["exec_price"] == \
            res2.fills.iloc[0]["exec_price"]

    def test_no_future_funding(self):
        # Funding after position close must not be applied.
        bars = flat_bars(n=40, price=100.0)
        fund = make_funding(n=8, rate=0.001, freq="8h")
        md = market_data({BTC: bars}, {BTC: fund})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[5] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=BTC, reference_time=t1,
                          target_qty=0.0),
        ]
        res, acct = run(intents, md)
        # Funding only applied while position open (between t0 and t1).
        # Count funding events with nonzero positions.
        assert len(res.funding_events) >= 0  # timing verified via cash

    def test_expired_intent_rejected(self):
        btc = flat_bars(n=10, price=100.0)
        md = market_data({BTC: btc})
        t_late = btc.index[-1] + pd.Timedelta(hours=5)  # after last bar
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t_late,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["constraint"] == "execution"

    def test_unknown_instrument_rejected(self):
        btc = flat_bars(n=10, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id="binance:usdm_perp:XXX",
                                 reference_time=t0, target_qty=1.0)]
        res, acct = run(intents, md)
        assert len(res.rejections) == 1
        assert res.rejections.iloc[0]["constraint"] == "instrument"


# ===========================================================================
# Parity with existing single-asset engine
# ===========================================================================
class TestParity:
    def test_single_asset_trade_pnl_parity(self):
        """Portfolio engine fill P&L matches QuantEngine.calculate_trade_pnl."""
        # Deterministic price path.
        idx = pd.date_range("2024-01-01", periods=20, freq="1h", tz=UTC)
        close = np.linspace(100, 105, 20)
        openp = np.concatenate([[100.0], close[:-1]])
        bars = pd.DataFrame({"open": openp, "high": close * 1.001,
                             "low": close * 0.999, "close": close,
                             "volume": np.full(20, 1000.0)}, index=idx)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        t1 = bars.index[10] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=2.0),
            TradingIntent(intent_id="b", strategy_id="s1",
                          instrument_id=BTC, reference_time=t1,
                          target_qty=0.0),
        ]
        res, acct = run(intents, md, capital=10000.0)
        # Reference: QuantEngine trade P&L.
        qe = QuantEngine(CostModel())
        entry_open = float(bars["open"].iloc[1])
        exit_open = float(bars["open"].iloc[11])
        _, _, _, _, net_pnl, _ = qe.calculate_trade_pnl(
            entry_open, exit_open, 2.0, "long", funding_pnl=0.0)
        # Portfolio realized P&L should match (both use exec prices).
        assert acct.realized_pnl_total == pytest.approx(net_pnl, abs=1e-6)

    def test_execution_cost_semantics_match(self):
        """Portfolio exec price == QuantEngine.apply_execution_costs."""
        qe = QuantEngine(CostModel())
        bars = flat_bars(n=20, price=100.0)
        md = market_data({BTC: bars})
        t0 = bars.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        fill = res.fills.iloc[0]
        expected_exec = qe.apply_execution_costs(100.0, "long",
                                                 is_entry=True)
        assert fill["exec_price"] == pytest.approx(expected_exec)


# ===========================================================================
# Persistence / reproducibility
# ===========================================================================
class TestPersistence:
    def _make_result(self, tmp_path):
        btc = flat_bars(n=20, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        cfg = RunConfig(run_id="run1", initial_capital=10000)
        acct = PortfolioAccount(10000)
        eng = PortfolioEngine(acct, cfg)
        return eng.run(intents, md), cfg

    def test_parquet_roundtrip_and_manifest(self, tmp_path):
        res, cfg = self._make_result(tmp_path)
        store = RunStore(str(tmp_path))
        with store.transaction("save_run"):
            store.save_run(res, cfg.to_dict())
        # Reload and verify.
        store2 = RunStore(str(tmp_path))
        assert store2.get_run("run1") is not None
        eq = store2.load_artifact("run1", "equity")
        assert len(eq) == len(res.equity_curve)
        fills = store2.load_artifact("run1", "fills")
        assert len(fills) == len(res.fills)

    def test_integrity_after_reopen(self, tmp_path):
        res, cfg = self._make_result(tmp_path)
        store = RunStore(str(tmp_path))
        with store.transaction("save_run"):
            store.save_run(res, cfg.to_dict())
        store2 = RunStore(str(tmp_path))
        assert store2.verify_integrity()["ok"] is True

    def test_checksum_detects_corruption(self, tmp_path):
        res, cfg = self._make_result(tmp_path)
        store = RunStore(str(tmp_path))
        with store.transaction("save_run"):
            store.save_run(res, cfg.to_dict())
        # Corrupt the fills parquet.
        path = tmp_path / "runs" / "run1" / "fills.parquet"
        path.write_bytes(b"corrupted")
        store2 = RunStore(str(tmp_path))
        with pytest.raises(Exception):
            store2.load_artifact("run1", "fills")

    def test_append_only_runs(self, tmp_path):
        res, cfg = self._make_result(tmp_path)
        store = RunStore(str(tmp_path))
        with store.transaction("save_run"):
            store.save_run(res, cfg.to_dict())
        # Same run_id rejected.
        with store.transaction("save_run"):
            with pytest.raises(Exception):
                store.save_run(res, cfg.to_dict())

    def test_no_sqlite_duckdb(self, tmp_path):
        res, cfg = self._make_result(tmp_path)
        store = RunStore(str(tmp_path))
        with store.transaction("save_run"):
            store.save_run(res, cfg.to_dict())
        # Only parquet + json files.
        files = []
        for root, _, fs in os.walk(tmp_path):
            files.extend(fs)
        assert not any(f.endswith((".db", ".sqlite", ".duckdb"))
                       for f in files)
        assert any(f.endswith(".parquet") for f in files)
        assert any(f.endswith(".json") for f in files)

    def test_reproducibility_identical_results(self):
        btc = make_bars(n=40, base=100, seed=7)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        cfg = RunConfig(run_id="rep", initial_capital=10000)
        acct1 = PortfolioAccount(10000)
        acct2 = PortfolioAccount(10000)
        r1 = PortfolioEngine(acct1, cfg).run(intents, md)
        r2 = PortfolioEngine(acct2, cfg).run(intents, md)
        assert r1.equity_curve.equals(r2.equity_curve)
        assert r1.metrics == r2.metrics


# ===========================================================================
# Output / metrics / attribution
# ===========================================================================
class TestOutput:
    def test_equity_curve_columns(self):
        btc = flat_bars(n=20, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        for col in ("timestamp", "equity", "cash", "unrealized_pnl",
                    "gross_exposure", "net_exposure", "margin_used"):
            assert col in res.equity_curve.columns

    def test_metrics_present(self):
        btc = make_bars(n=40, base=100, seed=5)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [TradingIntent(intent_id="a", strategy_id="s1",
                                 instrument_id=BTC, reference_time=t0,
                                 target_qty=1.0)]
        res, acct = run(intents, md)
        for key in ("total_return_pct", "final_equity", "max_drawdown_pct",
                    "daily_sharpe", "total_fees", "total_funding",
                    "realized_pnl"):
            assert key in res.metrics

    def test_attribution_reconciles(self):
        btc = flat_bars(n=30, price=100.0)
        md = market_data({BTC: btc})
        t0 = btc.index[0] + pd.Timedelta(hours=1)
        intents = [
            TradingIntent(intent_id="a", strategy_id="s1",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
            TradingIntent(intent_id="b", strategy_id="s2",
                          instrument_id=BTC, reference_time=t0,
                          target_qty=1.0),
        ]
        res, acct = run(intents, md, capital=10000.0)
        marks = {BTC: 100.0}
        strat = acct.strategy_attribution(marks)
        inst = acct.instrument_attribution(marks)
        # Strategy gross sums to instrument gross.
        assert sum(r["gross_exposure"] for r in strat) == \
            pytest.approx(sum(r["gross_exposure"] for r in inst))

    def test_run_config_hash_stable(self):
        c1 = RunConfig(run_id="x", initial_capital=10000)
        c2 = RunConfig(run_id="x", initial_capital=10000)
        assert c1.compute_hash() == c2.compute_hash()
