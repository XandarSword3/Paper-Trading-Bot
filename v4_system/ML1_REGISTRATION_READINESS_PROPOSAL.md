# ML-1 Registration Readiness Proposal

> **DRAFT — NOT APPROVED — NOT REGISTERED — NOT AUTHORIZED FOR EXECUTION**
>
> This document is a non-authoritative decision package prepared for owner
> review. It does not amend `PREREG.md`, does not register any trial, does
> not consume trial budget, and does not authorize any training run.
> Every recommendation is labelled; nothing here is binding until the
> owner approves it and a dated PREREG amendment is committed.

**Prepared**: 2026-11-29 · **Branch**: `autonomous-system-plan` @ `ea47166`
**Basis**: `v4_system/ML_RESEARCH_SPEC_DRAFT.md` (draft, unapproved),
`v4_system/ml_engine/` (Milestone A, commit `ea47166`),
`v4_system/PREREG.md` (authoritative through Part IV),
`v4_system/trials_registry.py`, `v4_system/trials_log.csv`,
`quant_research/core/metrics.py`, `quant_research/core/engine.py`,
`v4_system/random_baseline_family1.py`.

---

## Part A — Proposed ML-1 research specification

### A.1 Research hypothesis

Unchanged from draft §1 (**H-ML1**): a supervised model using only
information available at 1h bar close can predict the BTCUSDT/ETHUSDT/
SOLUSDT perpetual 4h forward return well enough that, after 14 bps RT
costs (18 bps stress), a thresholded long/short/no-trade policy produces
positive net expectancy OOS — an edge not explained by random entries,
majority prediction, or prior NO-EDGE families.

### A.2 Target definition — VERIFIED against code

Implementation (`v4_system/ml_engine/labels.py`, `ml1-label-v1`):

```
y(D) = log( exit_close / entry_open )
```

- Decision time `D` = close of bar `t` (bar open `D-1h`).
- **Entry** = `open` of bar `t+1`, which opens exactly at `D`.
- **Exit** = `close` of bar `t+4`, which closes at `D+4h`.
- **Label maturity** = `D+4h` — earliest instant `y` is fully observable.
- All four bars `t+1…t+4` must be contiguous; otherwise `y = NaN`.

**T+4/T+5 ambiguity — RESOLVED**: holding period entry-open(`D`) →
exit-close(`D+4h`) is exactly 4 hours = 4 hourly bars. The spec's
"close of bar t+4" and "4 hourly bars after entry bar" are consistent
with this implementation. Worked example (synthetic):

| Event | Bar open | Bar close | Time |
|---|---|---|---|
| Decision bar `t` | 10:00 | 11:00 | `D` = 11:00 |
| Entry bar `t+1` | 11:00 | 12:00 | entry at open 11:00 |
| Exit bar `t+4` | 14:00 | 15:00 | exit at close 15:00 = `D+4h` |

`y(11:00) = log(close[14:00-bar] / open[11:00-bar])`. Maturity 15:00.
Purge/embargo in `splits.py` uses the same `[entry_time, label_maturity]`
interval — conventions are consistent.

### A.3 Prediction problem type — OPEN OWNER DECISION (see §3 analysis)

The draft is internally inconsistent (§5.1 recommends continuous
log-return as primary; §2.1 describes Logistic Regression emitting
`p_up`). Three coherent designs exist; recommendation in §3 below.

### A.4 Universe, market, timeframe

BTCUSDT, ETHUSDT, SOLUSDT USDT-margined perpetuals; 1h closed candles;
decision at each bar close; 4h horizon. Unchanged.

### A.5 OI scope — RECOMMENDATION: No-OI first

Milestone A implements §3.1–§3.3 only. §3.4 OI features require the
WP-03 archive ingestion (~5,900 daily zips, unresolved 2026-06-25
label-convention ambiguity, separate-dataset policy). Recommendation:
**run ML-1 No-OI**; treat OI as a separate future family or a later
amendment. Rationale: dependency reduction, no extra multiplicity now,
OI history coverage unproven, and the core hypothesis (do price/
volume/funding/cross-asset features carry 4h predictive signal?) is
answerable without OI. See §7.

### A.6 Feature inventory — VERIFIED, exact per-asset counts

All features computed on closed bars only; row `D` sees bars with
open `< D`, funding settlements strictly `< D`, panel bars closed `< D`.
Version `ml1-features-v1`. Missing → `NaN` → sample rejected (no
imputation, no forward-fill, no zero-substitution).

| Asset | Price/volume | Funding | Cross-asset | Total | Schema |
|---|---:|---:|---:|---:|---|
| BTCUSDT | 20 | 6 | 4 | **30** | unique |
| ETHUSDT | 20 | 6 | 6 | **32** | unique |
| SOLUSDT | 20 | 6 | 6 | **32** | unique |

**Price/volume (20, all assets)** — `ret_1h, ret_4h, ret_24h, ret_72h,
ret_168h` (log returns, close-to-close over w bars); `close_vs_ema20,
close_vs_ema50, close_vs_ema200` (close/EMA−1); `ema_spread_20_50,
ema_spread_50_200` ((EMA diff)/ATR14); `rsi_14` (Wilder); `macd_line,
macd_signal, macd_hist` (12,26,9); `atr_14` (Wilder); `rv_24h, rv_168h`
(std of 1h log returns); `donchian_pos_20`; `bollinger_pctb_20` (20,2σ);
`rel_volume_168` (vol/SMA168).

**Funding (6, all assets)** — `funding_latest` (last settlement strictly
before `D`, carried forward by asof); `funding_delta_1, _3, _7`
(current minus lag-1/3/7 settlement); `funding_mean_7d` (trailing 7-day
mean, time-based window); `hours_since_funding` (staleness, explicit).

**Cross-asset** —
- BTC: `eth_ret_24h, eth_ret_72h, sol_ret_24h, sol_ret_72h` (other
  assets' absolute returns as risk-sentiment, per spec §3.3 permission).
- ETH/SOL: `ret_diff_4h, ret_diff_24h, ret_diff_72h` (asset log-return
  minus BTC log-return = relative strength / "returns vs BTC" — the two
  spec bullets are mathematically identical for log returns and are
  implemented once); `btc_ret_24h, btc_ret_72h` (BTC absolute returns);
  `corr_72h` (rolling 72-bar correlation of 1h returns with BTC).

**Schema discrepancy — RESOLVED as intentional but consequential**:
BTC has 30 columns, ETH/SOL have 32. The draft evaluates **per-asset**
("evaluated per-asset, pooled verdict"), so per-asset models with
per-asset schemas are consistent with the draft. A single pooled model
across assets would require schema harmonization (union + missingness
indicators) — **not implemented, not recommended for ML-1**; flagging as
an owner-visible limitation, not a defect.

**Spec-vs-implementation notes** (documented, no silent deviations):
- "Returns vs BTC (beta proxy)" implemented as log-return *difference*
  (relative strength); a true beta (cov/var regression) was NOT
  implemented — the spec's own "relative strength" bullet is identical,
  so one feature covers both bullets. If the owner wants a literal beta
  coefficient, that is a spec amendment.
- `ret_1h_bar` is computed internally for correlation alignment but is
  excluded from `feature_columns` — not a model input.
- Funding "direction: sign and magnitude of trailing 7-day mean" →
  implemented as `funding_mean_7d` (sign recoverable); no separate sign
  column (redundant).

### A.7 Funding semantics — VERIFIED convention for the experiment

`merge_asof(direction="backward", allow_exact_matches=False)`:

| Situation | Behavior |
|---|---|
| No settlement before `D` | `funding_latest = NaN` → sample rejected |
| Settlement exactly at `D` | **excluded** (strictly-before rule) |
| Latest settlement old | carried forward; `hours_since_funding` exposes age — staleness is a feature, not hidden |
| Future settlements in data | never visible (backward asof) |
| Missing/gappy funding history | `NaN` propagates → sample rejected; **never zero** |

### A.8 Data sources and eligibility

`store.load("{asset}_perp_1h")` and `"{asset}_funding"` via
`dataset.load_market_data`/`load_panel`; full history, no `as_of`
cutoff; `event_time_only` mode; `PIT_LABEL` attached to every dataset.
Eligibility: inner join features∩labels on `decision_time`; require all
feature columns non-NaN AND `y` non-NaN; optional `require_mature_labels`
with `maturity_cutoff` for training-set construction. Contract checks:
canonical column order, no OHLCV/target columns in features, unique
UTC decision index, finite labels.

### A.9 Model definitions — PENDING §3 decision

Draft proposes two architectures only (logistic regression baseline,
LightGBM). Exact hyperparameters are NOT yet fixed in the draft —
**must be fixed in the PREREG amendment before registration** (see
recommended values in §5).

### A.10 Baselines — see §6

### A.11 Folds, purge, embargo — VERIFIED

`splits.make_folds`, `ml1`-agnostic, spec §7.1 five folds (F1–F5,
expanding train window, 6-month validation windows, development data
≤ 2026-10-31, November 2026 excluded). Date-only bounds = whole days.
- **Purge**: train sample removed if `[entry_time, label_maturity)`
  overlaps `[val_start, val_end)`.
- **Embargo**: train sample removed if `label_maturity ∈
  (val_start − 4h, val_start]` — one full horizon.
- No shuffling; masks returned as `FoldResult` with counts and boundary
  timestamps; `fold_summary` for audit.

### A.12 Cost model — VERIFIED existing

`quant_research/core/engine.py::CostModel`: taker 0.05% + slippage
0.02% per side → **14 bps RT base**; stress **18 bps RT** (draft §7.5).
`apply_funding=True`, `fill_on_next_open=True`. Funding on held
positions per engine conventions. **Caveat**: the ML label is a raw
4h log return; converting predictions to trades requires an execution
mapping (entry at next open = `entry_open` already in the label; exit
at `D+4h` close) — the per-trade net return series for DSR must be
constructed as `y − cost_bps` per trade (plus funding if the position
spans settlements — for a fixed 4h hold, at most one 8h settlement can
be crossed; the engine's funding convention must be applied, not
assumed zero).

### A.13 Evaluation metrics — see §6

### A.14 Multiple-testing correction — see Part B

### A.15 Failure/kill criteria — carried from draft §7.6 + PREREG

Per config-asset: pooled OOS net expectancy > 0 after 14 bps; stress
(18 bps) non-negative; `dsr_p_value ≤ 0.05` at corrected N; random-entry
baseline `p_beats ≤ 0.05`; majority/mean baseline beaten; ≥ 30 OOS trades;
worst-fold marked MDD ≤ 20%. Family verdict requires the pooled verdict
across assets to be positive, not a single lucky asset.

### A.16 Limitations / non-generalization claims

- `event_time_only`: historical availability unknown → results are
  **exploratory OOS**, not strict-PIT proofs.
- November 2026 window contaminated (PREREG IV.1–IV.2) — excluded from
  all folds; never used for selection.
- Overlapping 4h labels → residual dependence beyond purge/embargo;
  block-bootstrap CIs partially account.
- Cost model is a convention, not measured spreads/impact.
- 1,480+ prior trials → DSR bar is high; a marginal result is more
  likely false positive than edge.
- Per-asset schemas differ (30 vs 32 cols) → no pooled model claimed.
- No OI features in this variant.

---

## Part B — Trial accounting proposal

### B.1 Verified registry state

`trials_log.csv`: 1 row `result=REGISTERED`
(`family1_turtle_dt-001-f4f572efaa88b092`, `n_configs=8`), plus 2 result
rows (`FAILED_TECHNICAL`, `NO_EDGE`) for the same trial_id. Result rows
do not consume budget. `budget_status()` counts only `REGISTERED` rows.

| Limit | Rule (registry-enforced) | Consumed | Remaining |
|---|---|---|---|
| Global trials | 40 registered trial rows | 1 | **39** |
| Per family | 12 registered rows per family | family1: 1; ml1: 0 | ml1: **12** |
| Configs/trial | `n_configs ≤ 200` per registration | — | — |
| Repeats | same family + identical `config_hash` ≤ 3 | — | — |

**Draft arithmetic correction**: draft §12.4 says "1/40 used → 37
remaining". Actual: **1/40 used → 39 remaining**. (37 would imply 3 used;
only 1 registration exists.)

**Budget semantics clarified**: limits count *registered trial rows*,
not configurations and not statistical comparisons. One registration
may carry up to 200 configs. Repeats are separate registrations of an
identical config hash (max 3). Failed/aborted/inconclusive experiments
consume budget once registered (results are appended, never deleted).
Amendments can change rules only prospectively via dated PREREG text.

### B.2 What the "36" actually is — and the No-OI correction

Draft §9 matrix: architecture(2) × feature-set(2: Full, No-OI) ×
threshold(3) = 12 per asset × 3 assets = **36 config-assets**.

Milestone A implements **No-OI only**. If OI is excluded (§7
recommendation), the "Full" feature-set arm cannot run → the honest
No-OI matrix is:

**2 architectures × 1 feature-set × 3 thresholds × 3 assets = 18
config-assets.**

If the owner later approves OI, the Full arm becomes a *separate*
registered trial (new amendment, +18 config-assets, +1 trial ID) — it
must not be silently merged into the No-OI registration.

### B.3 Configuration matrix (No-OI proposal) — unique IDs

`ML1-<arch>-<asset>-<thr>` where arch ∈ {LR, LGBM}, asset ∈
{BTC, ETH, SOL}, thr ∈ {0, 5, 10} bps net-edge:

| ID pattern | Count |
|---|---|
| `ML1-LR-{BTC,ETH,SOL}-{0,5,10}` | 9 |
| `ML1-LGBM-{BTC,ETH,SOL}-{0,5,10}` | 9 |
| **Total config-assets** | **18** |

Walk-forward folds (5) and cost scenarios (base/stress) are robustness
checks of the same hypotheses — NOT counted (PREREG IV.4). Repeats: not
planned; both trainers are seed-deterministic given fixed hyperparameters
(LightGBM `seed`/`feature_fraction_seed` etc. fixed; logistic is
deterministic). If stochasticity is discovered, ≤3 repeats per config
are permitted by registry rule — declare at registration.

### B.4 Registry count vs statistical trial count — CRITICAL

- **Registered trials**: propose **1** registration
  (`family="ml1_noi"`, `n_configs=18`) → consumes 1/40 global, 1/12 family.
- **DSR hypotheses (N increment)**: each config-asset is a distinct
  selection opportunity (PREREG III.11.3 precedent: Family 1 counted
  24 = 8 configs × 3 assets). **N_DSR += 18** → N = 1,480 + 18 =
  **1,498** (vs draft's 1,516 which assumed 36).
- **Statistical comparisons actually performed**: 18 config-assets ×
  (pooled expectancy, per-trade Sharpe→DSR, stress-cost expectancy,
  random-baseline p, majority-baseline comparison, ≥30-trade check,
  worst-fold MDD) — the *selection* multiplicity is the 18 hypotheses;
  the per-config hurdle battery is the evaluation, not additional
  selection. Threshold selection IS inside the 18 (3 thresholds ×
  configs) — no post-hoc threshold search permitted.
- **Asset-level selection**: the family verdict must be pooled across
  assets; reporting a single best asset as "the result" would be
  undisclosed selection — prohibited by the pooled-verdict rule.

**Recommendation**: declare all 18 hypotheses in the registration
`params.configs` (explicit ID list), set `n_configs=18`, and record
`n_dsr_hypotheses=18` in params so the DSR N is auditable.

### B.5 Outstanding policy decisions for owner

1. Whether repeats are needed at all (recommend: no, deterministic).
2. Whether the family verdict requires all 3 assets positive or a
   pooled-statistic rule (recommend: pooled OOS expectancy + DSR on the
   pooled per-trade series per config, then family-level majority of
   config-assets passing — specify exact pooling in amendment).
3. Whether a sensitivity DSR with reduced effective N (correlated
   configs) is reported alongside (PREREG IV.4 precedent — recommend yes).

---

## Part C — Proposed PREREG amendment text (DRAFT — do not insert)

```text
## V. Family ML-1 — Supervised 4h Return Prediction (No-OI variant)

*Proposed dated amendment. NOT YET APPROVED. Registration and freeze
occur only after owner sign-off of this text.*

### V.1 Hypothesis
H-ML1 (unchanged): supervised models on closed-bar features predict the
BTC/ETH/SOL perp 4h forward log return well enough that a thresholded
long/short/no-trade policy earns positive net expectancy OOS after
14 bps RT (18 bps stress), beyond random-entry and majority baselines.

### V.2 Target
Continuous forward log return y(D) = log(close_{t+4}/open_{t+1}),
entry at open of bar t+1 (= D), exit at close of bar t+4 (= D+4h),
label maturity D+4h. [Pending owner decision D1: regression vs
classification — see proposal §3. If classification is chosen, this
section is amended before registration.]

### V.3 Features (ml1-features-v1, No-OI)
20 price/volume + 6 funding + 4–6 cross-asset features per
ML_RESEARCH_SPEC_DRAFT §3.1–3.3 as implemented in
v4_system/ml_engine/features.py. OI features (§3.4) EXCLUDED.

### V.4 Data mode
EVENT-TIME PIT — HISTORICAL AVAILABILITY UNKNOWN. All history ≤
2026-10-31 is development data; 2026-11 window excluded (PREREG IV.2).

### V.5 Models & configurations
Two architectures only: [linear baseline — Ridge/LinearRegression OR
LogisticRegression per decision D1] and LightGBM [pending dependency
approval D6]. Fixed hyperparameters listed in registration params.
Configuration matrix: 2 arch × 3 net-edge thresholds {0,5,10} bps ×
3 assets = 18 config-assets, registered as ONE trial
`ml1_noi` with n_configs=18.

### V.6 Validation
Five chronological walk-forward folds (spec §7.1 dates), expanding
train window, purge of label-window/validation overlap, 4h embargo,
no shuffling, mature-label enforcement.

### V.7 Evaluation & hurdles
Per config-asset: pooled OOS net expectancy > 0 @14bps; ≥ 0 @18bps;
dsr_p_value ≤ 0.05 at N = 1,480 + 18 = 1,498; random-entry baseline
p_beats ≤ 0.05; majority/mean baseline beaten; ≥ 30 OOS trades;
worst-fold marked MDD ≤ 20%. Family verdict pooled across assets.

### V.8 Budget
Consumes 1 of 40 global trials, 1 of 12 ML-family trials. DSR N += 18.
No repeats planned (deterministic trainers); ≤3 allowed if needed.

### V.9 Holdout
Forward-only per PREREG IV.3: freeze commit + UTC timestamp recorded
in trials_log.csv BEFORE any post-freeze observation is read; single-
touch evaluation; ≥ 3 months intraday sufficiency target.

### V.10 Stop conditions
Family stops after the registered trial completes or if engineering
failure prevents execution; failed trials recorded, never deleted.
Any expansion (OI features, extra architectures, threshold/horizon
search) requires a NEW amendment and budget.
```

---

## Part D — Owner decision sheet

| # | Decision | Recommended default | Alternatives | Consequences | Owner approval |
|---|---|---|---|---|---|
| D1 | Prediction target type | **C — continuous regression** (matches draft §5.1 primary target and §2.3 expected-edge rule; replace LogisticRegression with Ridge/LinearRegression as the linear baseline) | A — binary direction classification (keeps LogisticRegression valid; loses magnitude; needs p→E[r] calibration map); B — 3-class (arbitrary neutral band, more complexity) | Determines model contract, metrics, and whether sklearn's classifier is usable | **Yes — experiment-defining** |
| D2 | OI scope | **No-OI first** (18 config-assets, 1 trial); OI as later amendment | OI-inclusive gated on WP-03 (~5,900 files, timestamp ambiguity) → 36 config-assets or 2 trials | Affects dependency on unproven archive, multiplicity, schedule | Yes |
| D3 | Trial accounting | 1 registration `ml1_noi`, n_configs=18, N_DSR += 18 → 1,498 | Split per-asset registrations (3 trials, same N_DSR); include OI arm now (2 trials, N_DSR += 36) | Registry rows vs statistical hypotheses must not be conflated | Yes |
| D4 | Model families | Both draft architectures (linear baseline + LightGBM) | Linear-only first (sklearn already installed; defer LightGBM) | LightGBM is the only new dependency | Yes |
| D5 | LightGBM dependency | Approve `lightgbm` pin (e.g., `lightgbm>=4.5,<5`) + add `scikit-learn` pin to requirements.txt | Drop LightGBM → single-architecture family (weakens nonlinear hypothesis) | requirements.txt change; install required before training | Yes |
| D6 | Baselines | Majority/mean predictor + random-direction entries matched to ML decision times & trade counts (adapted random_baseline) + always-long reference | Reuse Turtle random-entry verbatim (wrong — it tests entry timing, not prediction) | Baseline must match the ML decision contract or comparison is misleading | Yes |
| D7 | Cost model | Existing `CostModel` 14/18 bps RT + funding on held positions; per-trade net series = y − costs for DSR | Flat 14 bps subtraction ignoring funding (simpler, slightly optimistic for positions spanning settlements) | Affects net expectancy and DSR inputs | Yes |
| D8 | Threshold grid | {0, 5, 10} bps net edge, fixed pre-training, inside the 18 configs | Single threshold (fewer configs, weaker hurdle test) or wider grid (more multiplicity) | Thresholds are selection opportunities — count them | Yes |
| D9 | sklearn dependency | Add `scikit-learn` to requirements.txt (installed 1.8.0, undeclared) | Vendor/avoid sklearn (implement ridge manually — unnecessary) | Dependency hygiene; needed regardless of D1/D4 | Yes |
| D10 | Family verdict rule | Pooled across 3 assets; per-config-asset hurdles; family positive only if pooled verdict passes | Best-asset-wins (prohibited — undisclosed selection) | Prevents cherry-picking | Yes |

---

## Part E — Remaining blockers

**Before spec approval**: D1–D10 resolved; draft §2.1/§5.1 target
inconsistency reconciled in the amendment text.

**Before registration**: dated PREREG amendment committed; exact
hyperparameters fixed; baseline adaptation designed (not necessarily
implemented — engineering may proceed pre-registration as it consumes
no budget); dependency pins approved.

**Before freeze**: registration row appended to `trials_log.csv`
(1 trial, n_configs=18, full config ID list, commit hash, PIT label);
freeze commit + UTC timestamp recorded; forward-holdout clock starts.

**Before first training run**: all of the above + verification that
holdout data remains untouched + model serialization/inference contract
documented.

**Before strict-PIT claims (future)**: prospective capture of 1h klines
AND funding with receipt timestamps (`available_at`) connected to
WP-A provenance — WP-E currently records bookticker/liquidations only;
kline/funding prospective recording does NOT exist yet and is out of
scope for ML-1's historical experiment.

---

## §11 — Required statistical/methodological questions — answered

1. **Continuous target + Logistic Regression?** NO — incompatible as
   specified. sklearn `LogisticRegression` requires class labels.
   Resolution: D1 (recommend regression + linear baseline).
2. **Classification or regression?** Recommend regression (draft §5.1's
   own primary target; direct E[r] estimate feeds §2.3 decision rule).
3. **Are 36 config-assets 36 comparisons?** They were 36 under the
   draft's 2-feature-set matrix; No-OI makes it **18**. Each is a
   distinct hypothesis → counts toward DSR N, not toward the 200-config
   trial cap (18 ≤ 200 ✓).
4. **Registry counting**: 1 trial row (of 40), 1 family row (of 12),
   n_configs=18 (of 200), 0 repeats. DSR N += 18.
5. **DSR comparisons**: 18 hypotheses → N = 1,498. Folds/costs/
   baseline runs NOT counted (IV.4).
6. **Asset-specific schemas → pooled model?** Not supported; per-asset
   models only. Pooled model would need schema harmonization — out of
   scope, flagged.
7. **Threshold grid applied to?** Expected NET edge per trade in bps
   (predicted return − 14 bps cost for regression; calibrated
   E[r|signal] − cost for classification). NOT applied to realized
   returns and NOT tuned on OOS.
8. **Random-entry baseline match?** Family-1 baseline is Turtle-specific
   (random entry signals through the turtle sim) — it tests entry
   timing, not prediction. ML-1 needs a new baseline: random
   direction/score at the same decision times with matched trade
   frequency. Adaptation required before registration.
9. **Majority-class baseline vs market drift?** For regression the
   analog is the unconditional-mean predictor (≈ drift capture); an
   always-long reference exposes directional drift. Both recommended.
10. **Comparable I/O contract?** Yes if D1=regression: both models emit
    E[y|features]; if classification: both emit P(up). Must be identical
    across architectures — enforce in amendment.
11. **Cost model complete?** Covers fees+slippage+funding conventions;
    does NOT model spread/impact beyond the 2 bps slippage convention —
    disclosed limitation; stress scenario partially covers.
12. **5 folds / ≥30 trades adequate?** Folds give ~6-month OOS windows;
    at 1h decisions with thresholded trading, ≥30 trades/config-asset is
    the draft's own minimum — achievable but not guaranteed for high
    thresholds; configs failing the trade-count hurdle are reported as
    such, not padded.
13. **event_time_only disclosed?** Yes — in every dataset meta, README,
    and this proposal; claims limited to exploratory OOS.
14. **Prospective data for strict PIT?** 1h klines + funding with
    receipt timestamps via WP-A provenance; WP-E recorder must be
    extended (separate engineering task, owner approval).
15. **Smallest defensible experiment?** No-OI, 2 architectures, 3
    thresholds, 3 assets, 5 folds, 2 baselines, 1 registration = 18
    config-assets. Anything smaller (e.g., single asset or single
    threshold) weakens the hypothesis test; anything larger adds
    multiplicity without answering a different question.

---

*End of proposal. Awaiting owner decisions D1–D10 before any
registration, amendment, freeze, or training.*
