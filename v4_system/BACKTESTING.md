# WP-07 — Portfolio-Level Backtester

Event-driven simulation of a **shared USDT account** across multiple
instruments, market types and strategy identifiers. This is the financial
simulation foundation for V4's future decision and allocation architecture:
independent opportunity families submit trading intents, and the engine
evaluates their **combined** effect on finite capital, margin, liquidity
and risk constraints.

It does **not** discover instruments (WP-02), compute features (WP-04),
generate opportunities, rank them (WP-11), allocate with learning (WP-15),
or route live orders. It simulates the portfolio consequences of decisions.

## Package layout

```
v4_system/backtesting/
  models.py        TradingIntent, Order, Fill, RejectedIntent, FundingEvent,
                   Position, ConstraintConfig, RunConfig, BacktestResult
  account.py       PortfolioAccount — cash, positions, margin, equity,
                   exposure, attribution
  constraints.py   ConstraintConfig evaluation (pure, no mutation)
  allocator.py     explicit / priority / proportional admission policies
  engine.py        PortfolioEngine — event-driven simulation loop
  persistence.py   RunStore — Parquet artifacts + JSON manifest
  runner.py        run_portfolio_backtest, load_market_data
```

## Account and position model

`PortfolioAccount` holds a single USDT collateral balance (`cash`) and a
set of `Position` records keyed by `(instrument_id, strategy_id)`.

- **Perpetual (`usdm_perp`)** — linear USDT-margined. `signed_qty` is
  signed base units (+ long / − short). Opening/increasing does **not**
  move cash (margin is locked collateral, still owned). Closing realizes
  P&L into cash. Margin = aggregate net perp notional / leverage.
- **Spot (`spot`)** — base/quote accounting. Buying spends quote cash,
  selling receives quote cash. No leverage, no shorting, no funding,
  no margin.

Two strategies on the same instrument share one account and **net**
exposure; they never produce two independent balances. Attribution is
per-strategy and per-instrument and reconciles to portfolio totals.

### Accounting identities (tested)

- `equity = cash + Σ unrealized_pnl(marks)` at every snapshot.
- Opening at mark creates no unexplained profit (only friction).
- Closing transfers unrealized → realized consistently.
- Fees reduce equity exactly once (embedded in execution price).
- Funding affects equity exactly once per settlement.
- Reversal closes the old side and opens the new at exec price.
- Partial exits preserve remaining quantity and cost basis.

## Trading-intent interface

`TradingIntent` expresses a **target position** for one
`(strategy_id, instrument_id)`, not a blind buy/sell:

- `target_qty` — signed base-unit target.
- `target_notional` — signed USDT notional target (sign = side).
- `action="close"` / `"flatten"` — reduce to zero.

The engine computes the delta against the **live** account position at
decision time, so later intents see earlier fills. `reference_time` is
the decision instant; `priority` is an upstream ordering hint;
`provenance` carries source references.

## Event model (deterministic, causal)

A global clock advances through the union of instrument bar **open**
times, funding settlement times and intent **decision** times.

1. **Decision** — marks = close of last bar *closed* at-or-before the
   instant (never a future price). Pending intents are admitted/rejected.
2. **Fill** — admitted orders fill at the first bar **open** at-or-after
   the decision instant (next-open, matching the existing single-asset
   engine). A signal never fills at an earlier price.
3. **Funding** — settlements apply at their own timestamps using the
   then-current mark.
4. **Snapshot** — equity/exposure/margin recorded after every event.

Stale-price policy: valuation uses the last close at-or-before the
snapshot; a position with no mark is valued at its average entry
(zero unrealized). No forward-fill of future observations.

## Execution and costs

Reuses `quant_research.core.engine.QuantEngine`:

- `CostModel` (taker fee + slippage, `fill_on_next_open`).
- `apply_execution_costs` — buy pays ask, sell receives bid.
- `funding_payment` — long pays / short receives (PREREG §3).
- `calculate_trade_pnl` — per-trade P&L (parity-tested).

Market orders only in v1. No limit orders, partial fills or book-aware
execution (WP-12 extension point). All-or-nothing next-open fills.

## Allocation / admission

`allocator.py` provides explicit, deterministic policies — **not**
opportunity ranking (WP-11) or learned allocation (WP-15):

- **explicit** — intents carry approved sizes; each validated in
  `intent_id` order.
- **priority** — greedy admission in `(priority desc, intent_id asc)`.
- **proportional** — all intents in a batch scaled by one factor to fit
  constraints (explicitly selected, never a hidden default).

Every rejection is recorded with the exact constraint and the available
capital/exposure at the time. Rejected intents are never silently dropped
and never alter existing positions.

## Constraints

`ConstraintConfig` (all optional; `None` = unconstrained, never an
aggressive default):

`max_gross_exposure`, `max_net_exposure`, `max_position_notional`,
`max_instrument_concentration`, `max_strategy_exposure`, `max_leverage`,
`max_positions`, `max_turnover_notional`, `min_free_collateral`.

Enforced at admission (pre-trade) and monitored post-event
(`constraint_breaches`). These are simulation parameters, not
owner-approved live risk policies.

## Performance outputs

`BacktestResult` provides:

- `equity_curve` — timestamp, equity, cash, unrealized, realized,
  gross/net exposure, margin, free collateral, fees, funding.
- `fills`, `orders`, `intents`, `rejections`, `funding_events`,
  `positions_final`, `constraint_breaches` — full audit ledgers.
- `metrics` — total return, final equity, max drawdown, daily Sharpe
  (reuses `quant_research.core.metrics.calculate_daily_sharpe`), fees,
  funding, realized P&L.
- `strategy_attribution`, `instrument_attribution` — reconcile to totals.

## Persistence and reproducibility

`RunStore` (Parquet + JSON manifest, same conventions as WP-02/WP-04):

- `runs/<run_id>/{equity,fills,orders,intents,rejections,funding,
  positions,breaches}.parquet`
- `MANIFEST.json` — run config, config hash, data mode, metrics,
  integrity, artifact checksums/row counts.
- OS byte-range lock, atomic manifest publication, SHA-256 + row-count
  integrity, orphan detection/cleanup. No SQLite/DuckDB.

`RunConfig.compute_hash()` makes runs reproducible; order/fill/funding
IDs are deterministic sequential counters (same inputs → same outputs).

## Data modes and provenance

`RunConfig.data_mode`:

- `event_time_only` — historical availability unknown (default).
- `availability_aware` — reserved; WP-07 does not fabricate availability.

WP-07 does not implement WP-G research admission. Market data is supplied
by the caller (data engine or injected loader); feature-set/materialization
lineage is recorded via `RunConfig.feature_set_refs` when supplied by an
upstream strategy.

## Supported / unsupported market-account types

**Supported (v1):**
- Linear USDT-margined perpetuals (`usdm_perp`) — full margin, funding,
  long/short.
- Spot (`spot`) — base/quote, no leverage/short/funding/margin.

**Unsupported (raise `UnsupportedMarketError` / documented):**
- Inverse perpetuals, coin-margined contracts, options.
- Mixed-settlement portfolios (all instruments must settle in USDT).
- Cross-margin vs isolated-margin distinction (single unified margin).
- Limit orders, partial fills, book-aware execution (WP-12).

## Public API

```python
from v4_system.backtesting import (
    PortfolioEngine, PortfolioAccount, RunConfig, ConstraintConfig,
    TradingIntent, RunStore, run_portfolio_backtest, load_market_data)

account = PortfolioAccount(initial_capital=10000, leverage=1.0)
config = RunConfig(run_id="exp1", initial_capital=10000,
                   constraints=ConstraintConfig(max_gross_exposure=5000))
engine = PortfolioEngine(account, config)
result = engine.run(intents, market_data)
# or: result = run_portfolio_backtest(intents, config, instrument_ids=[...],
#                                     timeframe="1h", persist=True, run_store=store)
```

## Integration with future packages

- **WP-11 (opportunity ranker)** — supplies prioritized intents; WP-07's
  `priority` admission consumes them without ranking itself.
- **WP-12 (book-aware execution)** — replaces the next-open fill model
  behind the same order/fill interface.
- **WP-13 (paper trading)** — reuses `PortfolioEngine` with live data.
- **WP-02 / WP-04** — universe eligibility and feature lineage are
  inputs to intent generation, not recomputed inside WP-07.

## Limitations

- Event-time-only by default; no strict-PIT availability claim.
- Next-open all-or-nothing fills; no intrabar path, partial fills or
  liquidity impact (WP-12).
- Single USDT collateral; no cross/isolated margin split.
- Perp margin on aggregate net notional (netting across strategies on the
  same instrument); no per-strategy margin silo.
- Turnover limit is notional-based and reserved at admission.
