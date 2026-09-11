# Dashboard — user guide

Read-only Streamlit app. It never places, cancels, or resizes an order — it
only *reads* your Hyperliquid account (`get_equity`, `get_open_positions`,
`get_open_orders`, `get_fills_since`) and the CSV logs the bots already
write. Safe to run at any time alongside the live bots (`30_live_executor.py`,
`48_momentum_executor.py`, `54_scalp_trader.py`) — it never competes for a
write lock on their log files.

## Launch

```
python -m streamlit run dashboard/app.py
```

(Use `python -m streamlit`, not bare `streamlit` — the executable isn't
necessarily on PATH even when the package is installed; `python -m` always
works since it goes through the interpreter that has it installed.)

Opens at `http://localhost:8501` by default. Leave it running in its own
terminal — Risk Desk auto-refreshes itself every 60s on its own
(`st.fragment(run_every=...)`), and every page's data loaders additionally
cache for 30s; none of it needs the bots or the dashboard restarted when
the other one restarts.

To run on a different port (e.g. if 8501 is already used by something else):

```
python -m streamlit run dashboard/app.py --server.port 8502
```

## Profile picker

Every page except **Scout** has a **Profile** radio in the sidebar:
`Main` / `Aggressive` / `Conservative` / `Testnet`. This selects which
wallet/config/log file the page reads — it's the same `--profile` flag you
pass to `30_live_executor.py` / `48_momentum_executor.py` /
`54_scalp_trader.py` on the command line. The choice persists as you
navigate between pages (Streamlit session state), so pick it once.

If a page shows "No `config.X.json` found" or "showing paper/signal data
only," that profile's config file doesn't exist yet — copy the matching
`.example` file and fill in that wallet's account address. Nothing here can
read a private key or place an order regardless.

## Pages

### 1. Risk Desk (`app.py`)
The main page — quant risk math, not a trade log. Three rows:
1. **Portfolio risk** — VaR95/VaR99 in $ (EVT/GPD fat-tailed fit per
   position, reusing `2_extreme_value_analysis.py`'s own GPD estimator via
   `17_trade_planner.py`'s `gpd_var_levels()` — summed additively across
   positions, a conservative upper bound, *not* correlation-adjusted),
   gross/net exposure, realized Sharpe (suppressed below 10 closed trades —
   not enough samples for the number to mean anything), max drawdown, and
   the margin-utilization gauge vs. this profile's ceiling.
2. **Exposure & concentration** — signed exposure by position, and a 90-day
   log-return correlation heatmap across whatever's currently open (needs
   2+ positions).
3. **Open position math** — one compact row per open position: regime,
   trend, daily vol, 5-day forecast, ML signal+confidence, Bayesian
   signal+confidence, and **distance to liquidation** (straight from
   Hyperliquid's own `liquidationPx`) — `generate_plan()`'s own live
   outputs, the same function `30_live_executor.py` itself calls. Full
   stage-by-stage detail (Monte Carlo, quantile levels, leverage source) is
   on the Pipeline page. A red banner fires if any open position is within
   15% of its liquidation price.

Raw broker state (position table, SL/TP, resting orders) and the realized
P&L curve/drawdown/per-ticker chart are still here, just collapsed under an
expander / further down — reference data, not the headline.

The whole page auto-refreshes every 60s on its own — the expensive part
(regime/vol/ML fit per open ticker) is cached for 15 min separately, so the
60s refresh only re-fetches cheap things (equity, positions, live price),
not full model refits.

**Theme**: dark, monospace, terminal-style (`.streamlit/config.toml` at the
repo root) — applies to every page automatically since Streamlit reads it
from the process's working directory, not per-script.

### 2. Blotter
Every row `30_live_executor.py` has ever logged for the selected profile —
dry-run and live, meanrevert and momentum. Filterable by mode/ticker/status.
Rows with status `UNPROTECTED` / `ERROR` / `TP_FAILED` are surfaced up top
automatically — these are the ones worth checking against Hyperliquid
directly.

### 3. Today's Plan
Button-triggered (not auto-run — it's the one expensive page, a fresh
`generate_plan()` call per ticker). Shows what the systematic bot's planner
would do *right now* across the whole universe, sized against this
profile's real equity and risk tier. Use it to preview signals between
scheduled bot cycles without waiting for the next `--loop` iteration.

### 4. Pipeline
Per-ticker breakdown of every stage inside `generate_plan()` — regime gate,
volatility, forecast, quantile levels, trend confirmation, Monte Carlo,
ML confirmation, Bayesian confirmation, leverage, portfolio risk cut — with
real numbers instead of just the final decision. Auto-refreshes the cheap
parts (live price, fill-feasibility) on a timer; the plan itself only
recomputes on its own cache TTL. Use this when a signal looks wrong and you
need to see *which stage* produced it.

### 5. Scout
`new_listing_sniper.py` is a fully standalone bot (own wallet/config,
`config.scout.json`) — not one of the four risk-tier profiles above, so it
gets its own page and its own broker connection instead of using the
sidebar profile picker. Shows bucket usage vs. cap, open bets, realized P&L,
and the full bet log.

### 6. Scalp
`54_scalp_trader.py`'s own log (`{profile}_scalp_orders_log.csv`). Unlike
Scout, the scalp bot runs against the **same** four wallets as the
systematic bot (confirmed during the 2026-07-30 coexistence bug fix — e.g.
`main`'s scalp trades and `main`'s systematic trades share one account),
so this page uses the same sidebar profile picker as Blotter. Shows bucket
usage vs. the $20/scalp, $100 total cap, open scalp count, closed win rate
and realized P&L, and flags any `TP_FAILED`/`ERROR` rows needing attention.
Cross-check against Blotter on the same profile if a position's ownership
(scalp vs. systematic) is ever unclear.

## Notes

- All data loaders cache for 30s (`st.cache_data(ttl=30)`) — a manual
  browser refresh within that window won't re-hit the exchange API.
- The broker connection itself is cached per-profile for the life of the
  Streamlit process (`st.cache_resource`) — if you rotate a wallet or edit
  a config file, restart `streamlit run` to pick it up.
- If a page errors reaching Hyperliquid, it degrades to showing log/plan
  data only rather than crashing — check the error banner text for the
  real exception (rate limit, bad key, network) rather than assuming it's
  unconfigured.
