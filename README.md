# Crypto Bots Lab

Seven small, independent paper-trading bots, each running **one** frozen strategy
taken from the research in `Crypto.Quant.AI.Bot.Auto` (which is left untouched).
No news force-closes, squeeze guards, ML gates, LLM advice or cross-bot vetoes:
each bot tests one idea on its own, so the results say which idea works.

**Paper only.** The lab reads Hyperliquid's public market data and simulates
fills; it has no keys and cannot place a real order.

## The bots

| Bot | Idea | Bars | Exits | Risk/trade | From the parent repo |
|---|---|---|---|---|---|
| `b0_random_baseline` | Random coin, random side (control) | 4h | 1.5 ATR stop, 2R target, 48h | 1% | — the null every bot must beat |
| `b1_trend_donchian` | 20-day breakout, long & short | 1d | 2 ATR stop, 10-day channel trail | 0.75% | new: slow absolute trend (parent only had fast cross-sectional momentum) |
| `b2_pullback_in_trend` | Fade a 2σ stretch only *with* the 4h EMA50 trend | 4h | target SMA20, 2 ATR stop (≤10%), 72h | 1% | meanrevert's trend split: +0.11R with trend vs −0.18R against; 3-day stale exit |
| `b3_majors_breakout` | BTC/ETH 2h move ≥ 2.5σ of own history + volume, 2 bars | 15m | stop 0.5×move (1–5%), 1.7R target, 50% lock after 1R, 8h | 1% | `majors_breakout.py`, 2-scan rule (+0.38R in the 11/12 replay) |
| `b4_xsec_momentum` | Long top-5 / short bottom-5 by 7-day return, market-neutral | 1d | daily rebalance with top/bottom-10 buffer, 25% disaster stop | 1x gross | `cross_section_study.py` design A (rot_ret7_buf) |
| `b5_xsec_zfade` | Fade a coin's 24h move *relative to the market* at \|z\| ≥ 2.5 | 1h | 24h hold, 3 ATR disaster stop | 0.75% | `cross_section_study.py` design E |
| `b6_funding_carry` | Long spot + short perp when funding ≥ 15% APY | 1h | funding < 11% APY, 14 days, or perp +40% | 20%/leg | script 63 rule, never traded (no two-leg executor) |

Every bot starts with **$10,000 paper equity**. Costs are the same as the parent's
studies: 0.045% perp / 0.07% spot taker fee plus 0.02% slippage per side, real
hourly funding, stops filled at the stop (or the open, on a gap), and a bar that
touches both stop and target counts as the stop.

## What counts as an edge (written before any results)

These rules are set now, so the results can't be used to move the goalposts:

1. **Rules stay frozen.** Only bug fixes are allowed, and each one goes in `CHANGELOG.md` with its date.
   Changing a parameter means a new bot folder (e.g. `b2b_...`) with its own fresh record.
2. **First review: 2027-02-23** (90 days). At that point a trade bot is *promising* if
   its mean R > 0 **and** it beats `b0_random_baseline`. It is *proven* only when its
   95% CI on mean R is above zero, which `scoreboard.py`'s `n_for_0.1R` column
   says may take several hundred trades for a small edge.
3. Portfolio bots (b4, b6) are judged on daily-equity Sharpe and max drawdown,
   and on their correlation to BTC, not on win rate.
4. Going live needs a separate decision with its own risk caps, made only after a bot is *proven*.

## Running

```powershell
python run_all.py                    # all bots, loop forever (one process, shared data cache)
python run_all.py --once --force     # one immediate decision cycle per bot (smoke test)
python scoreboard.py                 # grades -> also writes scoreboard.md
python health.py                     # exit 1 if any bot is stale or erroring
python -m pytest -q tests            # fills, gaps, funding, group legs, each signal
.\start_lab.ps1                      # self-restarting loop (logs\lab_wrapper.log)
.\register_lab_task.ps1              # start the lab at log-on via Task Scheduler (run once)
```

Each bot writes to `bots/<bot>/data/`: `trades.csv` (one row per closed leg, with
R, MFE/MAE, fees and funding), `equity.csv` (every 15 min), `state.json` (open
positions, survives restarts), `heartbeat.json` and `bot.log`.

The first loop after a start takes ~6 min while history loads (rate-limited to
leave API room for the parent bot); later ticks take seconds.

## Layout

```
core/hl.py          public Hyperliquid data, shared cache, weight-based rate limiter
core/paper.py       paper broker: fills, fees, slippage, stops/targets on 5m bars, funding, group legs
core/runner.py      per-bot lifecycle: funding -> exits -> manage() -> on_cycle() -> equity/heartbeat
core/indicators.py  ema, atr
bots/bN_*/bot.py    CONFIG + on_cycle() (+ optional manage()); signal logic in pure functions
```

Adding a bot means a new folder with a `bot.py`. The runner discovers it automatically.
