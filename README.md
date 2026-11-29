# Hype.bot

Quantitative research suite and live trading bots for **Hyperliquid perpetuals**.

It covers:

- Distribution, risk, and volatility analysis
- Forecasting, ML, and Bayesian signal models
- Walk-forward backtesting
- Live order execution through the Hyperliquid SDK

All market data comes from Hyperliquid via `ccxt`. The project is crypto-only and does not trade equities.

> **Warning:** `30_live_executor.py --live` and `new_listing_sniper.py --live` place real orders with real money. Everything defaults to dry run. Read the [Live Trading](#live-trading) section before you pass `--live`.

---

## Quick Start

```bash
pip install ccxt pandas numpy scipy matplotlib seaborn statsmodels \
            scikit-learn arch cvxpy
python run.py                  # full research run, combined PDF report
python run.py --list           # list available scripts
```

Optional extras:

| Package | Needed for |
|---|---|
| `cvxpy` | Portfolio optimisation (scripts 1, 13). Recommended. |
| `hyperliquid-python-sdk eth-account python-dotenv` | Live execution (script 30, Scout) only |
| `streamlit plotly` | Live dashboard only |
| `pytest` | Test suite only |

---

## Asset Universe

`data_loader.py` builds its `SYMBOLS` universe dynamically. On each run it fetches every native Hyperliquid perp and takes the top 24h gainers plus the top 24h-volume names. The universe therefore changes between runs, and majors like BTC and ETH appear through the volume ranking.

If the live fetch fails, or you pass `--tickers`, the suite falls back to `COMMON_SYMBOLS`. To add a fixed market, add it there:

```python
COMMON_SYMBOLS = {
    "BTC": "BTC/USDC:USDC",
    "DOGE": "DOGE/USDC:USDC",   # any live Hyperliquid perp works
}
```

---

## Project Layout

```
hype.bot/
├── run.py                      # master runner and CLI; combined PDF report
├── data_loader.py              # shared ccxt/Hyperliquid data fetcher and cache
├── 17_trade_planner.py         # synthesises all signals into trade plans
├── 30_live_executor.py         # live executor (dry run by default)
├── hyperliquid_broker.py       # order-execution wrapper around the Hyperliquid SDK
├── new_listing_sniper.py       # Scout: standalone new-listing bot
├── run_all_bots.py             # launches several bot profiles at once
├── log_rotator.py              # archives old closed rows out of order logs
├── dashboard/                  # read-only Streamlit dashboard
├── tests/                      # pytest suite for the core math
├── _deprecated/                # retired scripts (4, 8, 11, 19, 22), kept for reference
└── config.*.json.example       # config templates (copy, then fill in)
```

Scripts are numbered by category. Filenames begin with the number, so run them from inside this folder.

---

## Research Scripts

Run them all with `python run.py`, or pick some with `python run.py --scripts 1 3 9`. Script 17 and script 29 always run last in a full run, because 17 combines the other outputs and 29 grades 17's plan.

| # | Script | Key output |
|---|---|---|
| 1 | Density distribution | Best-fit PDF, AIC/BIC, CVaR, CVXPY portfolio weights |
| 2 | Extreme value theory | GEV block maxima, GPD peaks-over-threshold, VaR/CVaR |
| 3 | Monte Carlo options | GBM / Merton / Heston paths, call price, Greeks, IV smile |
| 9 | Volatility models | GARCH family comparison, persistence, GJR leverage effect |
| 12 | Advanced options | CRR binomial, barrier and Asian exotics, IV surface |
| 13 | Portfolio optimiser | Markowitz and risk parity |
| 14 | Quantile trading | Regime-gated quantile breakout signals |
| 15 | Regime detection | HMM market regime classification |
| 16 | Backtesting | Several strategies vs buy-and-hold, walk-forward |
| 17 | Trade planner | Direction, leverage, SL1/SL2/TP1/TP2, size, R:R |
| 18 | Copula risk | Tail-dependence concentration across open positions |
| 20 | Adaptive forecast | Kalman observer and MRAC forecast |
| 21 | Optimal control | LQR and H-infinity position sizing |
| 23–26 | ML models | Ridge/Lasso, perceptron/SVM/MLP, logistic regression, walk-forward validation |
| 27 | Momentum screener | Breakout and exhaustion screen across the universe |
| 28 | Pairs trading | Cointegration-based statistical arbitrage |
| 29 | Live accuracy check | Paper-trade log and prediction grading with hit rates |
| 30 | Live executor | Real order placement (dry run by default) |
| 31–47 | Bayesian and statistical methods | Estimation and detection theory, sampling, Gaussian processes, Kalman smoothing, LPPL bubble model |

Scripts numbered 50 and above (replay engine, Hawkes cascade model, pairs and fade strategies, and others) are not in this table. Each file's docstring describes it.

---

## Live Trading

`30_live_executor.py` turns script 17's trade plans into Hyperliquid orders through `hyperliquid_broker.py`. It is not part of `run.py`, so it never runs as a side effect of a routine report.

### Setup

1. Create a separate **API/agent wallet** for each profile at `app.hyperliquid.xyz/API`. Use a revocable signing key, not your main wallet key.
2. Copy the matching template and fill in `secret_key` and `account_address`:

   ```bash
   cp config.json.example config.json                       # main
   cp config.aggressive.json.example config.aggressive.json
   cp config.conservative.json.example config.conservative.json
   ```

   Each profile needs its own wallet. Never reuse a key across profiles.

All config files are gitignored. Never commit them.

### Risk tiers

One engine runs all three tiers. A tier only changes how much leverage and margin headroom the stack may use. It never changes how the signals are generated.

| | `main` | `aggressive` | `conservative` |
|---|---|---|---|
| Max risk per trade | 8% | 15% | 3% |
| Leverage ceiling | 15x | 25x | 5x |
| Max position size | 50% | 65% | 30% |
| Portfolio margin utilisation ceiling | 60% | 75% | 35% |
| Bounded 2-tranche averaging | on | on | off |

### Modes

```bash
python 30_live_executor.py                           # dry run, main, full universe
python 30_live_executor.py --tickers BTC             # dry run, one ticker
python 30_live_executor.py --live                    # places real orders, once
python 30_live_executor.py --live --loop             # places real orders every 15 min
python 30_live_executor.py --live --loop --interval 5
python 30_live_executor.py --profile aggressive --live --loop
python 30_live_executor.py --profile conservative --live --loop
```

### Safety behaviour

- **Entries are limit orders** within 1.5% of the planned price. An unfilled entry is cancelled. The executor never chases price.
- The entry price is anchored to a live mid price. It is tightened toward the real book when that is better than the flat band.
- A plan is **skipped** if its daily-bar anchor has drifted more than 5% from the live price. That keeps stale stop-loss and take-profit levels out of the market.
- Every entry gets a reduce-only stop-market at SL1 and two reduce-only take-profits (half size each) at TP1 and TP2.
- If stop placement fails after entry, the executor retries and then logs an `UNPROTECTED` warning.
- New entries below **$25 notional** or **$10 margin** are skipped.
- When capital is limited, the executor puts it into the single best signal (`MAX_CONCURRENT_NEW_ENTRIES`) rather than spreading it thin.
- A book-wide margin ceiling blocks new entries once committed margin passes the tier's limit.
- Each run reconciles previous orders against actual fills. Realised P&L goes to `live_orders_log.csv` (or `aggressive_` / `conservative_orders_log.csv`).

---

## Running Several Bots (`run_all_bots.py`)

```bash
python run_all_bots.py                               # dry run, main/aggressive/conservative, once
python run_all_bots.py --live --loop                 # real orders on all three, simultaneously
python run_all_bots.py --profiles main aggressive    # a subset
python run_all_bots.py --profiles main aggressive conservative scout --live --loop   # include Scout
```

- Each profile runs as its own subprocess, with its output going to `bot_logs/<profile>.log`.
- **Auto-restart:** a crashed subprocess restarts after a 30-second backoff. It is capped at 5 restarts per hour per profile. Past that cap the supervisor stops and sends an alert.
- Restarts are logged to `bot_logs/supervisor.log`.
- Ctrl+C stops every child process.
- The supervisor covers subprocess crashes only. If `run_all_bots.py` itself dies, for example after a reboot, nothing restarts it. For that, `start_bots.ps1` can be registered as a Windows Task Scheduler task. Registration is a manual, one-time step, and the script does not do it for you.

---

## Scout (New-Listing Sniper)

`new_listing_sniper.py` is a standalone bot with its own wallet, log, and process.

- It detects new Hyperliquid listings by diffing the market list against a persisted cache.
- It waits for intraday history to build up.
- It enters long only after **+10% in the last hour** and a minimum volume floor.
- It uses a trailing stop and no fixed take-profit.
- Its bucket is capped at **$25 per listing and $50 total**, and it is excluded from the margin ceiling for the main tiers.

The entry check is a **heuristic**, not a trained model. A new asset has no history to fit against.

```bash
cp config.scout.json.example config.scout.json
python new_listing_sniper.py                         # dry run, once
python new_listing_sniper.py --live --loop           # real orders, every 5 min
python new_listing_sniper.py --profile testnet --live --loop
```

---

## Testnet

`--profile testnet` runs the same live logic, with main's risk preset, against Hyperliquid's sandbox. The fills are real order matching with fake funds.

1. Get a testnet wallet and faucet USDC at `app.hyperliquid-testnet.xyz`.
2. `cp config.testnet.json.example config.testnet.json` and fill it in. Never reuse a mainnet key here.
3. Fills log to `testnet_orders_log.csv`, separate from every mainnet log.

This is different from script 29, which simulates paper trades in CSV files with no exchange involved.

---

## Dashboard

```bash
streamlit run dashboard/app.py
```

A local, **read-only** dashboard. It only calls read methods on the broker (equity, positions, open orders, fills). It never places, cancels, or changes an order, so it is safe to run next to any live profile.

| Page | Shows |
|---|---|
| Overview | Live equity, open positions with SL/TP and leverage, equity curve, drawdown, alerts |
| Signals | Per-ticker hit rates from script 29's grading |
| Blotter | Live-orders log, filterable by mode, ticker, and status |
| Today | On-demand regeneration of script 17's plan for the selected tier |
| Pipeline | Every stage of `generate_plan()` per ticker, with a "would / wouldn't fill" badge |
| Scout | Scout's wallet, bucket use, and every tracked listing with P&L |

A sidebar picker switches between Main, Aggressive, Conservative, and Testnet. The current selection is always shown as a badge so real and paper funds are never mixed up. The dashboard also works without any config file; the Overview page then shows a "no live account" notice.

---

## Tests

```bash
pip install pytest
pytest
```

The tests cover two high-risk pieces of pure math:

- Tick-size rounding in `hyperliquid_broker.py`
- Position sizing, leverage, and gross exposure in `17_trade_planner.py`

They do not cover the analysis scripts, `generate_plan()` end to end, or the order-gating logic in `30_live_executor.py`. That logic is still inlined in `run_once()` and `_process_ticker()`.

---

## Log Rotation

Order-log CSVs grow indefinitely. `log_rotator.py` moves old **closed** rows into `logs_archive/`. Open rows and recent closed rows stay where they are.

```bash
python log_rotator.py                 # dry run: shows what would move
python log_rotator.py --apply         # rotates rows older than 180 days
python log_rotator.py --apply --days 90
```

It only archives and never deletes. It does not touch the `predictions`, `trade_outcomes`, or `pairs_outcomes` logs, because the dashboard's hit-rate stats need their full history. Run it by hand, ideally when no bot is mid-cycle. The suite has no file locking.

---

## Configuration and Secrets

- `config.json`, `config.aggressive.json`, `config.conservative.json`, `config.scout.json`, `config.testnet.json`, and `alerts_config.json` are all gitignored.
- The `*.example` files document the required fields.
- Never commit a config file. It holds a signing key.

---

## Notes

- Crypto trades 24/7, so annualisation uses √365, not √252.
- OHLCV data is cached in `.cache/` for 12 hours. Use `python run.py --clear-cache` to force a fresh fetch.
- `dead_mans_switch.py` and `transfer_funds.py` are standalone utilities and are not run by any bot loop.
