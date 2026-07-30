# Hype.bot — Crypto Quant & Live Trading Suite

A 47-script quantitative research suite for **Hyperliquid perpetuals**, spanning distribution/risk analysis, volatility and forecasting models, ML and Bayesian signal generation, walk-forward backtesting, and a live order-execution layer (`hyperliquid-python-sdk`) that can turn Script 17's trade plans into real orders.

All market data comes from **Hyperliquid perpetual markets via `ccxt`** — this is a crypto-native project; it does not use Yahoo Finance or trade equities.

---

## Asset Universe

`data_loader.py`'s `SYMBOLS` dict is **dynamic by default**: at import time it fetches every native Hyperliquid perp, ranks by 24h % change and 24h notional volume, and takes the top gainers + top-volume names (deduped, backfilled from the volume ranking). This means the active universe changes from run to run — majors like BTC/ETH show up naturally via the volume ranking even when they aren't today's biggest movers.

If the live fetch fails (or you pass `run.py --tickers ...` / `30_live_executor.py --tickers ...`), it falls back to `COMMON_SYMBOLS`, a fixed list of live-verified Hyperliquid perp markets:

| Key | Hyperliquid Symbol |
|---|---|
| BTC | BTC/USDC:USDC |
| ETH | ETH/USDC:USDC |
| HYPE | HYPE/USDC:USDC |
| PAXG | PAXG/USDC:USDC |
| ZEC | ZEC/USDC:USDC |
| PENGU | PENGU/USDC:USDC |
| XRP | XRP/USDC:USDC |
| LIT | LIT/USDC:USDC |
| SOL | SOL/USDC:USDC |
| CRV | CRV/USDC:USDC |
| SUI | SUI/USDC:USDC |

Any valid Hyperliquid perp works — just add it to `COMMON_SYMBOLS` in `data_loader.py`.

---

## Installation

```bash
pip install ccxt pandas numpy scipy matplotlib seaborn \
            statsmodels scikit-learn arch cvxpy \
            hyperliquid-python-sdk eth-account python-dotenv \
            streamlit plotly
```

- `ccxt` — Hyperliquid market data (OHLCV, tickers, funding)
- `arch` — GARCH family volatility models (Script 9 and others)
- `cvxpy` — portfolio optimisation (Scripts 1, 13) — optional but recommended
- `hyperliquid-python-sdk` + `eth-account` + `python-dotenv` — **only needed for live order execution** (Script 30 / `hyperliquid_broker.py`); every analysis/signal/backtest script works without them
- `streamlit` + `plotly` — **only needed for the live dashboard** (`dashboard/`)
- `pytest` — **only needed to run the test suite** (`tests/`); the suite itself runs without it

---

## File Structure

```
Stocks.Quant.Main.2/
├── data_loader.py                        ← shared Hyperliquid/ccxt data fetcher
├── run.py                                ← master runner / CLI, combined PDF report
├── hyperliquid_broker.py                 ← live order execution wrapper (Hyperliquid SDK)
├── new_listing_sniper.py                 ← "Scout" — standalone bot, bounded speculative bucket on new Hyperliquid listings
├── run_all_bots.py                       ← launches all/any risk-tiered profiles (+ Scout, + scalp) at once
├── config.json.example                   ← copy to config.json ("main" profile credentials)
├── config.aggressive.json.example        ← copy to config.aggressive.json (separate wallet)
├── config.conservative.json.example      ← copy to config.conservative.json (separate wallet)
├── config.scout.json.example             ← copy to config.scout.json (Scout's own separate wallet)
├── config.scalp.json.example             ← copy to config.scalp.json (scalp bot's own separate wallet)
├── config.testnet.json.example           ← copy to config.testnet.json (Hyperliquid sandbox)
├── dashboard/                            ← read-only Streamlit live dashboard (see below)
│
├── 1_density_distribution_analysis.py    ┐
├── 2_extreme_value_analysis.py           │  Analysis
├── 3_montecarlo_options_pricing.py       ┘
├── 9_volatility_models.py                   Models
├── 12_advanced_options.py                ┐
├── 13_portfolio_optimizer.py             │
├── 14_quantile_trading.py                │
├── 15_regime_detection.py                │
├── 16_backtesting.py                     │
├── 17_trade_planner.py                   │  Signals & Trading
├── 18_copula_risk.py                     │
├── 20_adaptive_forecast.py               │
├── 21_optimal_control.py                 │
├── 23_ml_alpha_model.py                  │
├── 24_classification_signals.py          │
├── 25_ml_forecast_signal.py              │
├── 26_walkforward_validation.py          │
├── 27_momentum_screener.py               │
├── 28_pairs_trading.py                   │
├── 29_live_accuracy_check.py             │  Paper-trade + prediction tracking
├── 30_live_executor.py                   ┘  Live order execution (real money)
│
├── 31_bayesian_fundamentals.py           ┐
├── 32_bayesian_regression_classification │
├── 33_variational_and_ep.py              │
├── 34_mcmc_bayesian_garch.py             │
├── 35_importance_rejection_sampling.py   │
├── 36_mixture_models_regime.py           │  Bayesian / Statistical Methods
├── 37_gaussian_processes.py              │  (Estimation Theory, Detection Theory,
├── 38_bayesian_optimization_tuning.py    │   Approximate Inference, Sampling Methods)
├── 39_estimator_performance_crlb.py      │
├── 40_mle_linear_models.py               │
├── 41_noninformative_priors_asymptotics  │
├── 42_kalman_smoother.py                 │
├── 43_bayesian_detection_chernoff.py     │
├── 44_multiple_hypothesis_testing.py     │
├── 45_neyman_pearson_detection.py        │
├── 46_critical_transition_indicators.py  │
└── 47_lppl_bubble_model.py               ┘
```

Scripts 4, 8, 11, 19, 22 were retired — superseded by later scripts (see the comment above `SCRIPTS` in `run.py`) and moved to `_deprecated/`, not deleted.

---

## Usage

### Run everything (combined PDF report)
```bash
python run.py
```
Trade Planner (17) and Live Accuracy Check (29) always run **last** in the default full run, since 17 synthesizes every other script's output and 29 consumes 17's plan.

### Run specific scripts
```bash
python run.py --scripts 1 3 9
```

### Override tickers / lookback
```bash
python run.py --tickers BTC ETH SOL
python run.py --days 500
```

### List scripts
```bash
python run.py --list
```

### Run a single script directly
```bash
python 9_volatility_models.py
```

---

## Live Trading (Script 30)

`30_live_executor.py` turns Script 17's trade plans into real Hyperliquid orders via `hyperliquid_broker.py`. It is **not** included in `run.py`'s script list — it never runs as a side effect of the routine report. It supports **three independent risk-tiered wallets** via `--profile` (Rusty/Ziggy/Pebble — see below). Scout (`new_listing_sniper.py`) is a fourth, fully standalone bot with its own wallet and its own process — see its own section below, it is not driven by this script.

**Setup:**
1. Generate a Hyperliquid API/agent wallet at `app.hyperliquid.xyz/API` (a separate, revocable signing key — not your main wallet's key) for each profile you intend to run.
2. `copy config.json.example config.json` (profile `main`) and fill in `secret_key`/`account_address`. Same format as hyperliquid-python-sdk's own official examples. For the other two tiers: `copy config.aggressive.json.example config.aggressive.json` and `copy config.conservative.json.example config.conservative.json`, each with its **own separate wallet** — never reuse one profile's key in another's file. All these config files (`config.json`, `config.aggressive.json`, `config.conservative.json`, `config.scout.json`, `config.testnet.json`) are gitignored — never commit any of them.

**Risk tiers** (`--profile`, default `main`) — one engine, three presets, so a bug fix never has to be applied three times:

| | `main` | `aggressive` | `conservative` |
|---|---|---|---|
| max risk per trade | 8% | 15% | 3% |
| max leverage ceiling | 15x | 25x | 5x |
| max position size | 50% | 65% | 30% |
| portfolio margin utilization ceiling | 60% | 75% | 35% |
| bounded 2-tranche averaging | on | on | off |

The signal/controller stack (`17_trade_planner.py`'s `generate_plan()`, which already runs every trade through the LQR/RSLQR/H-infinity controllers) is **identical** across all three — a preset changes how much leverage/risk headroom that stack is allowed to use, never how it decides anything.

**Modes:**
```bash
python 30_live_executor.py                              # dry run, main profile, full universe — no orders sent
python 30_live_executor.py --tickers BTC                 # dry run, one ticker
python 30_live_executor.py --live                        # PLACES REAL ORDERS, once, main profile
python 30_live_executor.py --live --loop                 # PLACES REAL ORDERS, forever (default: every 15 min)
python 30_live_executor.py --live --loop --interval 5
python 30_live_executor.py --profile aggressive --live --loop     # separate wallet, higher ceiling
python 30_live_executor.py --profile conservative --live --loop   # separate wallet, lower ceiling, no tranches
python run_all_bots.py --live --loop                     # main/aggressive/conservative at once, one subprocess each (see below)
```

Defaults to dry-run (prints/logs intent, sends nothing) — `--live` is required to actually trade. Per run: a limit entry within 1.5% of Script 17's planned price (fills within that band, otherwise cancels — never chases an unbounded price or forces a fill), anchored to a fresh live mid (`broker.get_live_mids()`, one bulk call/cycle) rather than the daily-bar close alone whenever one's available, and tightened toward the real book (`broker.get_best_bid_ask()`) when it's better than the flat-percentage band — never worse. A plan whose daily-bar anchor has drifted more than `MAX_ANCHOR_DIVERGENCE_PCT` (5%) from the live price is skipped outright rather than traded against a stale SL/TP model. Also: a reduce-only stop-market at SL1, and two reduce-only take-profits (half size each) at TP1/TP2, with a slippage buffer on trigger orders and a retry-then-`UNPROTECTED`-warning path if SL placement fails after entry. New entries are skipped below `MIN_TRADE_NOTIONAL_FLOOR` ($25) or `MIN_TRADE_MARGIN_FLOOR` ($10 actual margin, separate from notional — matters at high leverage) and, when capital-constrained, concentrated into the single best-conviction signal (`MAX_CONCURRENT_NEW_ENTRIES`) rather than diluted across every actionable one. A book-wide `MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT` (per-profile, see table above) blocks all new entries once already-committed margin crosses it, regardless of any individual signal's sizing. Every run reconciles prior live orders against actual Hyperliquid fills into `live_orders_log.csv` (`aggressive_orders_log.csv` / `conservative_orders_log.csv` for the other two profiles) — realized P&L, not just entry intent.

### Running the systematic bots at once (`run_all_bots.py`)

```bash
python run_all_bots.py                              # dry run, main/aggressive/conservative, once
python run_all_bots.py --live --loop                 # PLACES REAL ORDERS on all 3, simultaneously, forever
python run_all_bots.py --profiles main aggressive    # only these two
python run_all_bots.py --profiles main aggressive conservative scout --live --loop   # + Scout
```

Launches one subprocess per profile (`30_live_executor.py` for main/aggressive/conservative/testnet, `new_listing_sniper.py` for scout) with the same flags applied to each — there is no per-profile live/dry-run split in one invocation (run separate commands yourself for that). Scout is excluded from the default profile set (opt in explicitly via `--profiles ... scout`) since it's a different kind of bot with its own designed cadence — omit `--interval` and each launched script keeps its own default (15 min systematic, 5 min Scout); pass it explicitly to force every launched profile to the same cadence. Each profile's output goes to its own file (`bot_logs/<profile>.log`), not interleaved on one console. Ctrl+C stops all launched subprocesses together (graceful terminate, then a hard kill if one doesn't exit in time) — never leaves an orphaned bot running after you stop the others.

**Auto-restart:** in `--loop` mode, a launched profile's subprocess dying is treated as a crash, not a normal exit — `run_all_bots.py` restarts it after a 30s backoff, capped at 5 restarts per rolling hour per profile (past that it stops retrying and alerts instead of crash-looping forever). Every restart/give-up is logged to `bot_logs/supervisor.log` and, if `alerts_config.json` is configured (same Telegram setup as Script 30's own alerts — see its docstring), sent as an alert. This only covers the subprocess dying — if the `run_all_bots.py` process itself dies (machine reboot/sleep, terminal closed), nothing in-repo restarts it.

**Surviving a reboot:** `start_bots.ps1` wraps `run_all_bots.py` for exactly that outer layer. It's meant to be registered as a Windows Task Scheduler task (trigger: "At log on"; settings: restart on failure) — the script's own header comment has the exact `Register-ScheduledTask` command. Registration is a system-level change done deliberately, once, by hand — the script doesn't register itself. Review/edit the `$Profiles`/`$ExtraArgs` at the top of `start_bots.ps1` before registering (defaults to live mode on main/aggressive/conservative).

### Scout — new-listing sniper (bounded speculative bucket)

`new_listing_sniper.py` is **Scout**, a fully standalone bot: its own wallet (`config.scout.json`), its own process, its own log — not invoked from inside the systematic bots' (Rusty/Ziggy/Pebble) cycles, since that would mean multiple processes racing on one shared wallet/bucket. Bets a small, capital-capped amount ($25/listing, $50 total across all concurrent bets) on brand-new Hyperliquid listings, entirely separate risk category from the systematic book (own bucket cap, not counted against `MAX_PORTFOLIO_MARGIN_UTILIZATION_PCT`). Detects a new listing by diffing Hyperliquid's market list against a persisted known-symbols cache (shared across all profiles — a listing being new is a market-wide fact, not per-wallet), waits for genuine intraday history to accumulate, then requires real momentum (+10% over the last hour, plus a minimum volume floor to filter out dead listings) before entering long with a trailing stop and no fixed take-profit. The entry check is an explicit **heuristic**, not a trained model — there's no historical price data for a brand-new asset to pattern-match against.

**Setup:** generate a separate Hyperliquid wallet for Scout, `copy config.scout.json.example config.scout.json`, fill in `secret_key`/`account_address`.

```bash
python new_listing_sniper.py                        # dry run, once (scout wallet)
python new_listing_sniper.py --live --loop           # PLACES REAL ORDERS, forever (default: every 5 min)
python new_listing_sniper.py --profile testnet --live --loop   # against the sandbox instead
```

### Scalp Trader — fast mean-reversion on the existing universe

`54_scalp_trader.py` is a fully standalone bot (own wallet `config.scalp.json`, own log `scalp_orders_log.csv`, own process) distinct from both Scout (new listings only) and the momentum bot (breakout, not mean-reversion, no bounded hold time). Trades `17_trade_planner.py`'s quantile-extreme mean-reversion rule (`quantile_extreme_signal()` — a bar's *realized* return at/beyond the 10th/90th percentile of its recent return distribution, vetoed by trend) on fast bars (default 5m, `--bar-interval`), sized as a flat per-trade bucket ($20/scalp, $100 total cap) rather than %-of-equity — appropriate for many small, fast, potentially-overlapping trades. Deliberately skips the Crisis-regime HMM gate (unaudited at 5m resolution — see the script's own docstring) rather than trust it blindly outside the daily bars it was tuned on.

**Bounded max-hold** (`--max-hold-minutes`, default 20): unlike every other bot here, a *filled* scalp that hasn't resolved via SL/TP within this window gets force-closed (`broker.market_close`) — a setup that hasn't reverted quickly has stopped being a scalp. SL/TP are sized off the fast bar's own trailing volatility, not daily.

**Setup:** generate a separate Hyperliquid wallet, `copy config.scalp.json.example config.scalp.json`, fill in `secret_key`/`account_address`.

```bash
python 54_scalp_trader.py                              # dry run, once (scalp wallet)
python 54_scalp_trader.py --live --loop                 # PLACES REAL ORDERS, forever (default: every 2 min)
python 54_scalp_trader.py --bar-interval 1m --live --loop   # faster signal bars
python 54_scalp_trader.py --profile testnet --live --loop   # against the sandbox instead
```

### Hyperliquid Testnet (paper trading with real fills)

`--profile testnet` runs the exact same live-execution logic (main's risk preset) against Hyperliquid's sandbox instead of a real account — real order matching/fills, fake funds, fully separate from Script 29's CSV-simulated paper trades.

1. Get a testnet wallet + faucet USDC at `app.hyperliquid-testnet.xyz` (a separate account from any mainnet one).
2. `copy config.testnet.json.example config.testnet.json` and fill in `secret_key`/`account_address`, same format as `config.json`. Never reuse a mainnet key here. `config.testnet.json` is gitignored — never commit it.
3. Testnet fills log to their own `testnet_orders_log.csv` — no mainnet profile's log is ever touched by a testnet run, and vice versa.

---

## Live Dashboard

```bash
streamlit run dashboard/app.py
```

A local, **read-only** web dashboard over data the suite already produces — no new
data pipeline, and it never places, cancels, or modifies an order (it only calls
`hyperliquid_broker.py`'s read-only methods: equity, open positions, open orders,
fills). Safe to run alongside any `30_live_executor.py --live --loop` profile(s).

| Page | Shows |
|---|---|
| Overview (`app.py`) | Live equity (Perps/Spot/Vault), open positions cross-referenced with SL/TP/leverage, equity curve + drawdown, UNPROTECTED/ERROR alerts, new-entry gate status |
| Signals | Per-ticker ML/Bayes hit rate, paper-trade win rate, pairs-trading win rate — all from Script 29's own grading |
| Blotter | Full live-orders log for the selected profile, filterable by mode/ticker/status |
| Today | On-demand regeneration of Script 17's trade plan for the selected profile's risk tier, across the cached universe |
| Pipeline | Live, auto-refreshing breakdown of every stage `generate_plan()` runs through per ticker (regime, volatility, forecast, quantiles, trend, Monte Carlo, ML/Bayesian confirmation, leverage, portfolio-risk cut), using the selected profile's own risk tier — shows what the model would trade even when there isn't enough margin to fill it, with an honest "would/wouldn't fill" badge |
| Scout | Scout's own wallet equity, bucket utilization ($ used / $50 cap), and every tracked listing (detected/watching/rejected/open/closed) with entry, peak, trailing-stop, and realized P&L — separate from the Profile picker above since Scout is its own standalone bot, not one of the three risk tiers |

Works without any config file too (Overview just shows a "no live account" notice) — the
Signals/Blotter/Today pages only need the CSV logs and cached OHLCV that already exist.

Every page except Signals (Script 29's simulated paper trades, not tied to any broker
profile) and Scout (its own dedicated wallet, not one of the risk tiers) has a
**Main / Aggressive / Conservative / Testnet picker** in the sidebar — same four-way
split as `30_live_executor.py --profile`, with a badge showing which one is currently
on screen so real and paper (and different risk-tier) funds are never ambiguous.

---

## Tests

```bash
pip install pytest
pytest
```

Covers the highest-risk pure math, not the full suite: `hyperliquid_broker.py`'s
tick-size rounding (`round_size`/`round_price`/`_trigger_limit_px`,
`tests/test_broker_math.py`) and `17_trade_planner.py`'s position-sizing/
leverage/gross-exposure math (`tests/test_trade_planner.py`). Both import the
real modules (no mocking of the logic under test) via the same
`importlib.import_module("17_trade_planner")` pattern `dashboard/_shared.py`
already uses for digit-prefixed filenames. Not covered: the 53 analysis/signal
scripts, `generate_plan()` end-to-end, and `30_live_executor.py`'s order-gating
logic (notional/margin floors, best-N entry selection) — that logic is inlined
in `run_once()`/`_process_ticker()` against a live `broker` argument, not yet
extracted into standalone testable functions.

---

## Log Rotation

Order-log CSVs (`live_orders_log.csv`, `aggressive_orders_log.csv`,
`momentum_orders_log.csv`, etc.) grow forever — nothing trims them
automatically. `log_rotator.py` archives old **closed** rows (the same
`closed` flag `30_live_executor.py`'s own reconciliation functions already
use to ignore old rows) out to `logs_archive/`, leaving open/pending rows and
recently-closed rows in place at their original path:

```bash
python log_rotator.py                    # dry run -- prints what WOULD move
python log_rotator.py --apply            # actually rotates (default: 180-day cutoff)
python log_rotator.py --apply --days 90
```

Archive-only (never deletes), and a no-op for any file that doesn't exist yet.
Deliberately **not** applied to `predictions_log.csv`/`trade_outcomes_log.csv`/
`pairs_outcomes_log.csv` — the dashboard's Signals page aggregates hit-rate
stats over their full history, so rotating those needs to be a deliberate
choice, not a default. Standalone utility, same category as
`dead_mans_switch.py`/`transfer_funds.py` — not run automatically by any bot
loop; run it manually or on your own schedule, ideally when the corresponding
bot isn't mid-cycle (no file locking exists anywhere in this suite).

---

## Script Summary

| # | Script | Key Output |
|---|---|---|
| 1 | Density Distribution | Best-fit PDF, AIC/BIC, QQ-plot, CVaR, CVXPY portfolio weights |
| 2 | Extreme Value Theory | GEV block-maxima, GPD POT excesses, VaR/CVaR at 95%/99% |
| 3 | Monte Carlo Options | GBM / Merton / Heston paths, Call price, Greeks, IV smile |
| 9 | Volatility Models | GARCH family comparison, persistence, leverage (GJR) |
| 12 | Advanced Options | CRR binomial, barrier/Asian exotics, IV surface |
| 13 | Portfolio Optimizer | Markowitz + risk parity |
| 14 | Quantile Trading | Regime-gated quantile breakout signals |
| 15 | Regime Detection | HMM market regime classification |
| 16 | Backtesting Engine | MA cross, mean-reversion, quantile, regime-conditioned, ML forecast, and TradePlanner (Script 17's actual logic, walk-forward) strategies vs buy-and-hold |
| 17 | Trade Planner | Direction, leverage, SL1/SL2/TP1/TP2, position size, R:R — synthesizes regime/vol/forecast/ML/Bayesian-detection/LQR |
| 18 | Copula Risk | Tail-dependence concentration risk across open positions |
| 20 | Adaptive Forecast | Kalman observer + MRAC forecast |
| 21 | Optimal Control | LQR/H-infinity optimal position sizing |
| 23 | ML Alpha Model | Ridge/Lasso with bias-variance validation |
| 24 | Classification Signals | Perceptron/SVM/MLP directional signals |
| 25 | ML Forecast Signal | Confidence-gated logistic regression, auto-selected bar interval |
| 26 | Walk-Forward Validation | Naive/HistMean/EWMA/AR1/Ensemble/Kalman forecast comparison |
| 27 | Momentum Screener | Breakout/exhaustion screener across the wide Hyperliquid universe |
| 28 | Pairs Trading | Cointegration-based statistical arbitrage |
| 29 | Live Accuracy Check | Paper-trade log + ML/Bayesian-detection prediction grading, running hit rates |
| 30 | Live Executor | **Real order placement** on Hyperliquid — dry-run by default |
| 31–47 | Bayesian / Statistical Methods | Estimation theory (CRLB, MLE, Jeffreys priors), detection theory (Bayesian, Neyman-Pearson, multiple hypothesis testing), approximate inference, sampling methods, Gaussian processes, Kalman smoothing, LPPL bubble model |

---

## Customising Tickers

Add to `COMMON_SYMBOLS` in `data_loader.py`:

```python
COMMON_SYMBOLS = {
    "BTC":  "BTC/USDC:USDC",
    "DOGE": "DOGE/USDC:USDC",   # add any live Hyperliquid perp
    # ...
}
```

Any Hyperliquid perpetual market works. The default dynamic universe (`SYMBOLS`, top gainers + top volume) doesn't need editing — it rebuilds itself every run.

---

## Notes

- All scripts import `data_loader.py` from the same directory — run them from inside this folder, or use `run.py`.
- Crypto trades 24/7, so annualization throughout the suite uses √365, not √252.
- Parquet OHLCV cache (`.cache/`) refreshes every 12 hours; `run.py --clear-cache` forces a re-fetch.
- Never commit `config.json` — it holds your Hyperliquid signing key. `config.json.example` documents the required fields.
#   H y p e . b o t . F  
 