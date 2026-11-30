# Changelog

Rules are frozen from launch (see README). Only bug fixes go here, each dated.
Any parameter change goes in a new bot folder instead.

## 2026-11-25 — launch
- Seven bots (b0–b6), $10,000 paper equity each, paper broker with real 5m-bar
  stop/target checks, hourly funding, and group-leg integrity.

## 2026-11-25 — shadow books + shadow ML (infrastructure, main-book rules unchanged)
- Every bot now has a second $10,000 **shadow** book that takes every signal the
  rules produce, ignoring the main book's position caps (one position per coin).
  b4/b6 have no caps to bypass and keep a main book only.
- Every signal is logged with a standard feature vector to `data/signals.csv`.
  Each bot trains its own model daily (after 40 graded signals, permutation-
  tested, FLAT unless significant) and logs a win probability on new signals.
  The ML never blocks or sizes a trade.
- Main-book behaviour is unchanged. b0 draws from the same coin list as before.
  b3's cooldown now reads the book's last exit time (same rule, kept per book).
- Launcher rewritten to mirror start_shadow_bot.ps1 (mutex, 60s restart, minimized window).

## 2026-11-25 — restart: 10 bots, moderate-plus risk, optimal control (fresh books)
- New bots ported from the parent's own strategies: b7_momentum (27 screener),
  b8_meanrevert (quantile-extreme + 4h EMA50 + ratchet + 3d stale), b9_short_squeeze (68).
- Optimal control (parent 21: LQR/RSLQR/H-inf) sizes every main book:
  x(1 + 0.5 tanh(3.5 * pull * side)). Shadow books stay flat-sized.
- Risk profile moderate-plus (core/risk.py): 1% base risk for every bot (b1/b5 were
  0.75%), 1x notional per trade, 3x gross per bot, 25% drawdown circuit breaker;
  b4 gross 1.0 -> 1.5, b6 legs 20% -> 25%.
- Because sizing changed for every bot, all books were restarted fresh at $10,000.
  The first ~2 hours of data (b0: 1 trade open, b4: 10 legs) moved to data_archive/2026-11-25_launch/.
  Rules are frozen from THIS restart.

## 2026-11-25 21:37 UTC-8 — live restart with 15 bots (rules frozen from here)
- Added five quant-literature bots: b10 vol-targeted TSMOM, b11 low-vol factor,
  b12 cross-sectional perp carry, b13 capitulation reversal, b14 GMM regime switching
  (core/portfolio.py rebalances the continuous-position bots).
- Added firm/ (bus, allocator, risk manager, netted paper executor, attribution),
  not connected to any bot.
- Stopped the original 7-bot process; its data and logs are in data_archive/2026-11-25_launch/.
  All 15 books started fresh at $10,000 (main and shadow).

## 2026-11-25 22:00 — debugging pass (bug fixes only; strategy rules unchanged)
- **HTTP 429 took b7 down for its first cycle.** A 429 now pauses every caller
  (global cooldown 15s → 2min) instead of failing a bot; the lab budget dropped from 500 to 350
  weight/min (the parent bot shares the IP); API stats and 429 counts are in each heartbeat.
- **~20 min warm-up on every restart.** Candle history now persists to
  %LOCALAPPDATA%\CryptoBotsLab\candles (outside OneDrive), so a restart only fetches new bars.
  A coin with no data is no longer re-requested on every call.
- **Pre-entry prices could trigger a false stop.** The first check used the 5m bar that contains
  the entry; it now uses 1m bars.
- **Partial data could close good positions.** A failed fetch for one coin made portfolio bots
  (b4, b10, b12) read it as target 0, b14 read thin history as "no regime" and flattened,
  and b9/b12 ranked on partial funding data. Event bots now skip the coin; portfolio bots
  abort the cycle and retry next tick.
- **Load:** funding is fetched once per hour after it is paid (was ~every 5 min per coin);
  disaster stops > 8% away with no target are bar-checked hourly, and the live mid updates MFE/MAE in between.
- health.py: "warming" for 30 min after a restart instead of false PROBLEMs.
- 6 regression tests (tests/test_debug_fixes.py); 44 total pass.

## 2026-11-26 — formula audit (bug fix)
- **b8 stop/target conversion fixed.** Log-return quantiles were turned into price moves with the same
  formula on both sides: SHORT stops came out too tight (q98 = 10% gave 9.5%, should be 10.5%),
  SHORT targets too far, and abs() could flip a quantile on the wrong side of zero. Signed, side-aware
  conversions now; regression test added. The 2 open b8 shorts keep the stops they were opened with.
- New `audit.py`: independent recomputation of accounting, risk limits, control multipliers, funding,
  stop monitoring, portfolio decisions (b4/b10/b11/b12), signal logging and liveness. 541/541 pass.
- Exit replay on 20h of real BTC/ETH 5m candles: 8/8 stop/target fills match a hand calculation.

## 2026-11-26 — crash fix + check scheduling (bug fixes)
- **The lab process crashed 5 times in ~1 hour** (22:19–22:58): OneDrive held state.json mid-sync,
  os.replace() raised PermissionError, and it escaped the per-bot error handling. The wrapper restarted
  it each time, so the heartbeats still looked healthy. Fixes:
  runtime data moved out of OneDrive to ~/.cryptobotslab/data/<bot>/ (core/paths.py);
  atomic writes retry on locks; a failed save is logged and retried next tick; run_all.py catches anything
  that escapes a bot; health.py reports wrapper crash-restarts from the last 24h.
- Bar checks are scheduled by distance to the nearest stop/target (≤3%: 5 min, ≤8%: 30 min, else hourly).
  Fills still replay every bar since the last check, so fill prices are unchanged; this only frees API budget
  (ticks were lagging up to 14 min).
- Regression tests for the lock retry and the save-failure path; 47 pass.

## 2026-11-26 — new bot b15_god_candle (no existing bot changed)
- Added `bots/b15_god_candle` (fresh $10,000 books; its rules are frozen from its first cycle). Long-only daily
  god-candle ride on the 8 report assets, from the 2026-11-25 event study: trigger at daily open + 2 ATR14,
  1-ATR stop, 1.5-ATR trail, exit 4 days after the trigger day's open, one trigger per coin per day.
  Triggers more than 1 ATR past the level, or on a coin already held, go to `skips.csv` instead of being traded.
- tests/test_god_candle.py (5 tests); 52 pass.

## 2026-11-26 00:45 — unattended operation (no strategy changes)
- b15_god_candle added from another session (commits 736f9cb/aa084c4); the lab now runs 16 bots.
- daily_review.ps1 runs health, audit, scoreboard and promotion, checks the lab + parent processes, restarts the
  lab if it is down, and writes reports/review_<date>.md plus reports/LATEST.txt. It is scheduled as
  CryptoBotsLabReview at 10:30 and 18:30 daily (wakes the PC, runs late if missed).
- keepalive.ps1, every 30 min (CryptoBotsLabKeepAlive): starts the lab if it isn't running. It replaces the
  at-log-on task, which needs admin.
- health.py: exit code -1 (a deliberate Stop-Process) is no longer counted as a crash.
- firm/promotion.py (README promotion rules in code; nothing promoted) and core/publish.py
  (book -> target batch, switched off). audit.py: a holding that left today's universe is a WARN.

## 2026-11-26 12:25 — new bots b16–b19 (no existing bot changed)
- `b16_xsec_reversal_1d` (portfolio, main book only), `b17_drift_reversal`, `b18_funding_crowding_fade`,
  `b19_spike_continuation` -- fresh $10,000 books; rules frozen from their first cycle (forced 12:17–12:23 local).
  Sources and rules are in each bot's docstring and the README table.
- `core/drift.py`: self-contained port of the parent's adaptive_forecast_v2 (matches it to ~1e-16 on test series).
- tests/test_new_bots_b16_b19.py (5 tests); 59 pass. The lab now runs 20 bots.

## 2026-11-27 09:09 — new bots b20–b23 (no existing bot changed)
- `b20_support_break_short`, `b21_weekly_rsi_short` (event bots, main + shadow), `b22_unlock_prefade`,
  `b23_pair_relative_fade` (portfolio, main book only) -- fresh $10,000 books; rules frozen from their first
  cycle (forced 09:08 local). Each is copied from a parent study; sources in each docstring and the README.
- Considered and NOT built, from the parent's own month of shadow results: vol breakout (-0.06%/trade, n=81),
  Kalman spread pairs (-1.21%, n=45), peer pairs (-0.5%, n=16); CPI/FOMC calendar (needs a live
  actual-vs-consensus feed the lab doesn't have; edges marginal after multiple testing).
- b22 reads the parent's token_unlock_calendar.csv read-only (covers to 2027-03-21).
- tests/test_new_bots_b20_b23.py (4 tests); 63 pass. The lab now runs 24 bots.

## 2026-11-27 — edge research: collectors, validation toolkit, studies (no bot rules changed)
- `docs/EDGE_RESEARCH_PLAN.md`: five structural edge sources (positioning/liquidation maps,
  maker-first execution, cross-venue funding, lead-lag, meta-labeling), with tests and kill
  rules written before the data existed.
- `run_collectors.py` + `collectors/` (census, market, ws_recorder; own 250 weight/min
  budget, read-only), started by `start_collectors.ps1`; `keepalive.ps1` now restarts both
  the lab and the collectors. Data in `~/.cryptobotslab/collect/`. `health.py` checks them.
- `core/validation.py`: PSR/deflated Sharpe, purged k-fold, stationary bootstrap, BH, cluster t.
- `research/edge/`: execution, lead-lag (1m), funding spread, positioning, meta-label studies.
  The evening `daily_review.ps1` run adds execution (cumulative), positioning and meta-label.
- Fix (same day, before any study used the data): liquidation-map bins used floor(d/BIN)
  in float, so a position exactly on a bin edge (e.g. -0.50%) landed one bin further out.

## 2026-11-27 — bots b24-b28 (edge forward tests) + broker maker-fill option
- New bots b24_momentum_maker, b25_liq_magnet, b26_crowding_fade, b27_smart_money_follow,
  b28_xvenue_funding (see README). Existing bots' rules unchanged.
- core/paper.py: Book.open/close accept fill_px and fee_rate (maker fills, PERP_MAKER 1.5bp);
  a position with meta maker_target fills its target only on a trade-through, at maker fee.
  Without those options every fill is exactly as before (tests unchanged and passing).
- core/runner.py: Ctx.emit passes fill_px/fee_rate through. core/census_feed.py reads the
  census_latest.json the collectors now publish every 5 minutes.
- Fix: census account states are now saved with the address book and reloaded on start
  (a restart left the map at ~0% coverage for up to 6h because nothing was due for re-poll).

## 2026-11-27 — historical replay (research tooling; no bot or broker behaviour changed)
- research/replay/: fetch_history.py (HL history, own 250/min budget, pauses during edge
  studies), engine.py (as-of market data + clock for the unchanged bots and paper broker),
  run_replay.py (parallel, writes ~/.cryptobotslab/replay/runs/<stamp>/), report.py
  (deflated Sharpe ranking + live-fidelity check). tests/test_replay.py.

## 2026-11-28 — b33_momentum_short_v2 (new bot; b7 unchanged)
- research/distribution/b7_timeframes.py replays b7's own scoring (verified identical) on
  15m / 1h / 4h / 1d and reports EV with day-clustered CIs, R quantiles, density, MFE/MAE,
  target-quantile calibration and EV by score quartile, per book.
- Findings on b7 (rules frozen, so not changed there): the vol stop sits at its 3% cap on
  81% of 15m trades (~100% on 1h+); the 85th-pct target, estimated from 88 overlapping moves,
  is beaten 23-28% of the time instead of 15%; a higher score never meant a higher EV, yet
  the main book fills slots by explosion score (shorts by the long score); longs lose on
  every timeframe. Only 15m is above zero (+0.056R/trade shadow, CI includes 0).
- b33 = b7 shorts only, lowest exhaustion first, stop cap 25%, target from 720 moves.
  Replay 15m before launch: main +0.056R/trade (b7 main +0.014R), shadow +0.066R.

## 2026-11-28 — copy-trader bots b34–b43 (new bots; no existing bot changed)
- Ten portfolio bots that mirror Hyperliquid accounts and vaults picked by research/copytrade/SELECTION_2026-11-28.md (leaderboard + vaults -> whole-history consistency -> copyability; market makers, near-flat and dormant books excluded).
- core/copytrade.py: every 5 min read the leader's clearinghouseState, target = leader notional / leader equity x our equity, per-coin 1x and 3x gross caps (scaled across the whole book), traded by core/portfolio.rebalance (30% band, 25% disaster stop). The leader's book is logged each cycle to data/<bot>/leader_book.csv for a later imitation model. Control multiplier off (sizes follow the leader).
- Leaders are frozen; a different leader is a new bot.

## 2026-11-28 — funding booked from one hourly snapshot (performance fix, no rule change)
- **Problem:** `Book.accrue_funding` made one `fundingHistory` call (weight 20) per held
  coin every hour. With the copy-trader bots holding 161 coins, that was ~3,200 weight per
  hour, about 9 minutes of the lab's 350/min budget. Because the bots tick one after
  another, a full pass took ~50 minutes and every bot's signals were late. Fills were not
  affected: a late check replays the missed bars.
- **Fix:** `core/hl.py` takes one `metaAndAssetCtxs` snapshot at :59:00 and :59:40 every
  hour on a background thread started by run_all.py, so it's one request for every coin.
  The broker books each hour from that snapshot and falls back to `fundingHistory` when
  none is usable: after lab downtime, for a new listing, and in the replay, which never
  starts the thread.
- **Accuracy, checked against 400 settled coin-hours:** the last pre-hour sample is 60%
  exact and its total error is 0.6% of funding paid. Samples at minute 55 and 50 were 5%
  and 10% off, so snapshots older than 2 minutes are not used.
- **Double-booking guard:** payments are now matched by hour rather than by raw ms.
  fundingHistory stamps land 3–70 ms after the hour, so mixing the two sources could
  otherwise book one hour twice. Tests: tests/test_funding_snapshot.py.

## 2026-11-28 — copy bots: disaster stop on the live mid (performance fix, no rule change)
- copy bots: disaster stop checked on the live mid every cycle (core/copytrade.disaster_check)
  instead of the broker bar-checking each position, ~6,500 weight/h saved; run_all.py writes
  logs/tick_cost.csv (seconds and weight per bot per pass).

## 2026-11-28 — b46_imitate_leaders (new bot; no existing bot changed)
- Model of WHEN the b34–b43 leaders open positions, frozen in bots/b46_imitate_leaders/model.pkl
  (research/copytrade/train_b46.py: a year of their fills -> 4,491 opens/adds on 50 coins vs 67k
  no-entry hours; features in core/imitation.py, shared by training and live). Hourly: enter a
  coin whose P(long/short) clears the training 99.5th percentile; 24h hold, 3x-vol stop, 1% risk.
- Study before launch (research/copytrade/out/imitate_*.md): AUC 0.66, but test trades not better
  than random, and the leaders' own entries taken an hour late lost. Runs as a live test.
- research/copytrade/imitate_study.py: leader trades are rebuilt from fills grouped per
  millisecond (pieces of one order were mis-ordered by tid) and include scale-ins; P&L matches
  Hyperliquid's closedPnl. run_all.py --once no longer writes logs/tick_cost.csv.

## 2026-11-28 — duplicate trades after a stale state reload (bug fix + data repair)
- **Bug:** a close appends its trade row at once; state.json is saved at the end of the tick.
  When that save failed (Windows "Access is denied", the file held open by another process
  for longer than atomic_write's ~10 s of retries) and the lab restarted before a later save
  worked -- or the lab was killed between the two -- the reloaded state still held the
  position, which was then closed a second time and its P&L counted twice. Found by audit.py
  check A: b7 shadow had 5 duplicate rows (+$295 overstated), b24 shadow 2.
- **Fix:** `Book._reconcile_closed` (core/paper.py) runs on every load: a position whose id is
  already in trades.csv is dropped and cash takes the close as the row booked it; the runner
  logs a WARNING and saves. Test: tests/test_debug_fixes.py.
- **Repair (done with the lab stopped, files backed up as *.bak_2026-11-28_dups):** kept the
  first row of each duplicated trade; cash reset to the audit invariant: b7 shadow
  11611.33 -> 11606.86, b24 shadow 10994.74 -> 10994.66, b33 shadow (a close in flight when the
  lab was stopped) 9972.02 -> 9867.78. equity.csv history between the duplicate closes and the
  repair is left as it was logged.
- **audit.py check E (funding):** payments are matched by hour, not raw ms (the hourly snapshot
  books an hour at exactly h*3600000; fundingHistory stamps it 3-70 ms later, so the last
  snapshot-booked hour was dropped from "expected"), and expected uses each hour's price.

## 2026-11-28 — alpha: BTC factor test, alpha book, hedged promotion gate, b47 (this session)
- research/factors/btc_beta.py: every replayed book's daily return on BTC and EW-alts-minus-BTC
  (Newey-West), plus b7/b33 per trade vs BTC's move over the trade. b7's short profits were
  entirely BTC falling (alpha -0.002R/trade, t -0.05); b33 +0.016R, t 0.6 (not significant).
- research/alpha/alpha_opt.py: b7's signal BTC-hedged, walk-forward alpha estimates, slots by a
  0/1 knapsack (scipy milp), quarter-Kelly. Hedged, every signal cell loses on 1h (3.6 years);
  the optimiser correctly declines 99% of trades.
- research/alpha/bot_allocator.py + firm/alpha_book.py: most alpha for a fixed daily CVaR_95
  budget (Rockafellar-Uryasev LP), BTC-hedged, walk-forward monthly: 13.0%/yr, Sharpe 0.91,
  beta 0.00 out of sample (equal weight -14%/yr); depends on b18 + b21 (without both ~0).
  firm/alpha_book.py runs it on paper from daily_review.ps1 (~/.cryptobotslab/alpha_book/).
- **Replay finding:** the 25% circuit breaker halts main books for good, and in the 2022+ replay
  b1 (Dec 2022), b14 (Aug 2024), b8 (Nov 2025) and others sat flat for years afterwards. Their
  main-book replay returns are truncated; firm/alpha_book.strategy_returns uses shadow books
  (never halted), else the main book cut at its halt.
- firm/promotion.py: PROVEN now also needs BTC-hedged alpha t > 1.65 (per trade for trade bots,
  daily for portfolio bots); a bot that passes the old rules but not this one is graded BETA.
- New bot b47_crowd_fade_oi (see README), from research/alpha/oi_flow.py.
- firm/alpha_book.py out-of-venue check: a bot with negative BTC-hedged alpha on the Hyperliquid
  replay gets no capital until it has 90 live days (b18 won on Binance-2025 only, -138%/yr on HL).
  By-year hedged alpha (Binance): b21 positive every year 2022-26 (t 2.75 overall, HL t 1.87),
  b8 4 of 5 years, b20 every year; b17 and b31 decayed to negative in 2025-26.
- research/evt/evt_stops.py: b21's and b8's replayed shadow trades re-walked with POT/GPD stops
  (re-walk matches replay R at corr >= 0.99). b21: worse (-0.087R/trade, t -2.2; its ATR stops are
  already wide) -> no twin. b8: better per unit of tail risk on both venues -> new bot b48.

## 2026-11-28 — on-chain studies, b52
- research/onchain/listing_drift.py: every HL perp listing since 2023-09 (delisted included), coin vs BTC from the
  first full day's close. Medians negative at every horizon; means only from 2025. Shorts must be stopped: the
  unstopped average short loses ~10% to a few 5-9x listings. New bot b52_listing_fade (see README).
- research/onchain/vault_rotation.py: vault performance does NOT persist. Top-10 vaults by trailing 4w return
  made -6.8% the next 4w (t -1.82, 25 periods), all vaults -1.6%, bottom-10 +2.1% (t 0.3, two outliers); rank IC ~0.
  Re-picking copy leaders by recent returns would lose; the frozen b34-b43 leaders were picked on whole-history
  consistency instead (not tested here). New bot b63_fade_hot_vaults takes the other side of the hot vaults.
- New quant bots b53-b58 (see README): PCA stat-arb, variance-ratio regime switch, Ledoit-Wolf
  mean-variance trend, MAX lottery factor, BTC lead-lag catch-up, hour-of-day seasonality.

## 2026-11-29 — whole-lab promotion test; the firm runs the alpha book (paper); two studies, no new bots
- firm/promotion.py: one Benjamini-Hochberg family (q 0.10) over every bot's BTC-hedged alpha;
  PROVEN without a family discovery -> UNCONFIRMED. A bot's p enters only once it has 50 trades /
  60 days (b5's 10-trade t of 6.0 came from 6 day-clusters). Twin table (new rule vs parent, daily
  return difference, NW t, 60-day minimum) for b33, b44, b45, b48, b49, b50, b51, b59, b60, b61, b62.
- firm/feed.py + run_firm --alpha-book: bot books -> bus -> allocator (alpha-book weights) -> risk ->
  one netted paper ledger. First pass: b19's WIF/XAI longs, b8's WIF long, -$655 BTC hedge.
  The first version hedged by the full beta even when a bot was flat (a flat b21 put +$1.2k BTC on
  the firm); fixed by scaling with gross exposure now / replay-year average.
- research/hedge/kalman_beta.py: Kalman (random-walk) beta vs b47's 168h OLS for the next-24h hedge,
  80 alts. Delta chosen on Binance 2022-25 (0.995): hedge MSE -0.76% (t -3.6) on Binance 2025-26,
  -0.47% (t -1.2) on Hyperliquid. Real but far too small to tell apart live -> no b47 twin.
- research/ou/ou_hold.py: b8's hold set from each coin's OU half-life (~6 days) vs fixed 72h, on b8's
  replayed shadow trades (re-walk corr 0.99). Half-life and 2x half-life both worse on both venues
  (-0.003R / -0.009R); fixed 48h better on Binance (t 1.75) but worse on HL -> no b8 twin.

## 2026-11-29 — prediction-market bots b64–b71 (new process, nothing else changed)
- New folder `predbots/` and process `run_predmkt.py` (wrapper `start_predmkt.ps1`, added
  to `keepalive.ps1`). The lab's `run_all.py` does not load these bots; no lab restart.
- Four strategies (`core/predmkt/strategies.py`: fair_value, late, momentum, maker), each
  run as two bots with identical parameters: Polymarket Up/Down (b64/b66/b68/b70) and
  Hyperliquid HIP-4 outcomes (b65/b67/b69/b71).
- Pessimistic paper fills (`core/predmkt/book.py`): takes execute on the next book
  snapshot; maker bids fill only when a seller reaches them. Polymarket taker fee
  rate*p*(1-p) read per market; Hyperliquid settlement fee assumed 0.07%/0.14%.
- Model confidence capped at 97% (99% for `late`) after the smoke test showed the
  lognormal model far too sure about far-away touches.
- Every book snapshot + model fair value recorded to `collect/predmkt/`, results to
  `collect/predmkt_settle/` (calibration and ML training data). `predmkt_board.py`
  scores the bots and checks calibration; `health.py` checks the runner.
- Hyperliquid weight budget 100/min for this process, one thread per venue: the smoke
  test hit an IP-wide 429 whose back-off froze both venues for ~11 min.

## 2026-11-29 — two gap-filling bots for the firm: b72 (FOMC follow) and b73 (quiet breakout)
- research/macro/macro_events_study.py: 12 pre-registered tests (NFP / CPI / FOMC x pre-drift, day,
  first-move follow 6h / 24h) on BTC+ETH 1h bars 2022-26 vs the same rule on ordinary days; BH
  across the 12. Only FOMC FOLLOW6 passed (+0.50%/meeting net, q 0.025, both halves, BTC and ETH,
  every neighbouring setting positive) -> b72. Fading by year; without the 3 best meetings +0.23%.
  Release dates: research/macro/data/ (BLS archive for NFP, the main repo's BLS/Fed date files).
- research/volbreak/vol_breakout.py: 30-bar 4h breakout with vs without a relative-quiet filter.
  Quiet: +0.113R (t 1.69) vs control +0.044R on Binance, +0.84R vs +0.14R on HL, hedged alpha > 0
  on both, and +1.23R on trades before a >10% BTC move -> b73. The gain over the control is all in
  the second half of the Binance sample.
- Numbered b72/b73: b64-b71 are the prediction-market bots in predbots/ (another session).

## 2026-11-29 — firm map, bear-market study, b74
- research/firm_map/firm_map.py: 21 replayed bots = ~7.8 independent bets (BTC-hedged correlation
  eigenvalues); the Donchian family (b1/b44/b45/b49/b61) is one bet (rho 0.93). The alpha book
  earns +7.5%/yr (t 0.46) on BEAR days (BTC 30d < -10%) vs +28% chop / +27% bull.
- research/bear/bear_study.py: rally-fade short, breakdown short, crowded-short squeeze long on bear
  days -- no BTC-hedged alpha (q 0.56 each); their raw profit is BTC falling. b73's quiet breakout
  also loses on bear days (-0.29R, 191 trades). No bear bot.
- New bot b74 (b44 with no new entries on bear days): b44's bear-day entries -0.078R vs +0.214R,
  negative 4 of 5 years (positive in 2026). Twin of b44 in firm/promotion.TWINS.

## 2026-11-29 — debugging pass (bug fixes only, no rule changes)
- Lab: the hourly funding snapshot is saved to `~/.cryptobotslab/funding_snapshots.json`
  and reloaded at start. Before, a restart between the :59 snapshot and the booking pass
  sent every open position to fundingHistory (~6,300 weight, ~20 min of budget; stops
  unchecked up to 80 min after the 10:10 restart). Takes effect at the next lab restart.
- predbots: a restart between a settlement and the next state save settled the position
  twice (5 duplicate b64 rows, 3 b70). Cash was right; the trade log was not. Settlements
  now save state at once, and a loaded position already in trades.csv is booked from it.
  The duplicate rows were removed (backups: trades.csv.bak_2026-11-29_dups); both books
  reconcile to the cent.
- audit.py: b51's shadow book is ML-sized on purpose; check its size is within 0.5x-1.5x
  instead of failing it as "not flat-sized".
- Checked and fine: Polymarket strike estimate and spot (final S >= K matched 37/38
  settled results, the miss an exact tie), Hyperliquid 13/13; predbot accounting; tests.

## 2026-11-29 — prediction-market bots b75–b84: five math approaches (new bots only)
- `core/predmkt/mathbots.py`: no-arbitrage (b75/b76), Student-t fat tails (b77/b78),
  Avellaneda-Stoikov maker (b79/b80), joint quarter-Kelly sizing (b81/b82), Merton
  jump-diffusion (b83/b84). Each on both venues with identical parameters; the fat-tail,
  Kelly and jump bots copy b64/b65's entry rules so they differ only in the math.
- Reused from Crypto.Quant.AI.Bot.Auto (read only): Merton paths
  (3_montecarlo_options_pricing.py), the 3-sigma jump rule (51_hawkes_cascade_model.py).
- Ledger (`core/predmkt/book.py`): positions keyed market|side; arb and AS-maker books may
  hold both sides of one market; share-sized takes for matched arb legs. Existing states
  are migrated on load (b64-b71 unchanged in behaviour).
- Hyperliquid markets carry a settlement-price reference so ladders only pair markets
  settling on the same price; Polymarket ladders need a 3bp strike gap (strikes estimated).

## 2026-11-29 — prediction-market math audit (bug fixes, no rule changes)
- Merton touch Monte Carlo looked at the path only at grid points (one look per ~9 min on a
  31h market) and under-stated touches by 10-30%. Added the Brownian-bridge crossing
  correction; now matches the exact formula within noise (100 steps, 10,000 paths, 0.3 s).
- Touch markets: once the price is past the target the touch has happened (YES = 1) even
  before settlement; the distance formula priced it as untouched. The runner now records
  which side the price started on and prices a crossed target at 1 in every model.
- Merton bots: jump variance now scaled to live volatility (total variance = the lognormal
  model's, split by the 25h jump share) instead of mixing live and 25h-average levels.
- Joint Kelly: touch legs valued at their current bid instead of a flat 50c.
- Ledger: a position filled in several pieces (AS maker) records share-weighted fair/edge.
- Verified: every formula re-derived (digital, TWAP variance, Student-t scale, Merton
  compensator, reflection, Kelly fee terms, arbitrage payoffs, A-S signs); 400 random
  scenarios x 3 models -- all prices in [0,1], decreasing in strike; every recorded trade of
  b64-b84 consistent with its rules (edges, sides, fees, payouts 0/1, R).

## 2026-11-29 — anti-bots b85-b87 (the three worst bots, mirrored)
- core/anti.py runs a parent's own on_cycle with emit() mirrored: side flipped, stop at the parent's
  target, target at the parent's stop (no target -> same distance, other side); parent manage() not run.
- Replay of the parents' shadow trades, mirrored, per trade net of 13bp round-trip costs:
  b13 -> +0.1bp Binance / -14.6bp HL; b5 -> +3.9bp / +11.2bp; b29 -> -8.0bp (68% wins), no HL replay.
  A mirror only wins when the parent's loss is its signal, not its costs.
- Twins vs their parents in firm/promotion.TWINS.

## 2026-11-29 — b88–b96: CryptoCartel guidebook technical-analysis bots (new bots only)
- Source: the user's `cryptobible.pdf` (CryptoCartel guidebook 2018, 97 pages, read in full).
  Rules fixed from the book before any test; page references in each bot's docstring.
- `core/ta.py`: Guppy MMA (trader 3-15 / investor 30-60 EMAs), Countback Line trailing stop,
  fractal swings / market structure, order blocks ("magic rectangles"), shared scan loop.
- b88 Guppy flip, b89 Guppy pullback, b90 Guppy squeeze breakout + volume, b91 Guppy bubble
  fade (daily, short only), b92 order-block retest, b93 breaker, b94 13EMA x 30MA cross + break
  of resistance, b95 golden/death cross (daily 50/200), b96 higher-high/higher-low continuation.

## 2026-11-29 — predbots b104–b111 (new inputs), b115–b119 (anti-bots); Binance mirror (fix)
- FIX: api.binance.com / fapi.binance.com answer HTTP 451 "restricted location" from this
  machine since ~12:00 PST (3,184 of 3,535 requests failed; Polymarket bots had no fair
  value 12:00-13:43 PST and sat out). All prediction-market Binance requests now go to
  data-api.binance.vision (Binance's public market-data mirror; spot, max 1,000 bars).
- b104/b105 GARCH(1,1)-t vol, b106/b107 Deribit DVOL implied vol (BTC/ETH), b108/b109
  Hawkes-intensity jumps, b110/b111 Guppy direction -- each on both venues; the first three
  change one input of fair_value (b64/b65) and keep its rules. Reuses the main bot's GARCH
  setup (non-converged fits rejected) and its Hawkes fit (51_hawkes_cascade_model.py).
- b115-b119: anti-bots of b80, b71, b79, b81, b68 (user's request): buy the opposite outcome
  of every new parent fill at its own ask (core/predmkt/anti.py).

## 2026-11-29 — ports of the main bot's uncovered methods (b97-b103), anti-bots b112-b114, b120-b123
- Audit of the main bot (134 modules) against the lab: every traded strategy already had a bot; the
  uncovered methods are now ported with a replay each (research/ports/): Kalman cointegration pairs
  (b97), chart patterns (b98), confidence-gated ML (b99), implied-vol timing with Deribit DVOL (b100),
  Hawkes cascades (b101), GARCH quiet test (b102, twin of b73), HMM regimes (b103, twin of b14),
  risk parity with PAXG (b120), compression+crowding squeeze (b121), support/resistance bounce (b122),
  Wald SPRT trend detection (b123). Not ported (failed in the main bot or not tradable here): critical
  transitions, LPPL, spectral cycles, Kalman/MRAC forecast, LST arb, options pricing, copula, OBLTR.
- Replays: no port has a significant positive edge. b122 is strongly NEGATIVE (-0.179R, t -4.5): tested
  levels usually break. b97 -0.46%/package. b120 improves risk (Sharpe 0.45, maxDD -41% vs BTC -67%).
- Anti-bots via core/anti.py: b112 (anti-b98), b113 (anti-b7); b114 mirrors b97's packages (spread
  continuation). The prediction-market anti-bots b115-b119 are the other session's.
- Twins: b102 vs b73, b103 vs b14 (firm/promotion.TWINS).

## 2026-11-29 - predbots b124-b136: seven concepts from the quant folder (new bots only)
- core/predmkt/empirical.py: filtered historical simulation (b126/b127) and FHS with
  Generalized-Pareto tails (EVT, b124/b125). Returns are de-meaned first: the unit test
  showed the window's own trend shifting a 0.63 contract to 0.56.
- core/predmkt/models3.py: 2-state Gaussian HMM variance mixture (b128/b129; closed-form
  expected variance; fixing the HMM means at 0 made hmmlearn's variances explode, so the default
  fit is used), hour-of-day/weekend vol profile (b130/b131), Binance order-book imbalance
  direction (b132/b133), logistic calibration on our own settled snapshots, active only while it
  beats the market's Brier score on the newest 20% of markets (b134/b135).
- b136 cross-venue arbitrage (venue "both"): Hyperliquid binaryPriceExternal contracts settle on
  Chainlink's BTC/USD 60s TWAP like Polymarket's Up/Down windows; YES(lower strike) + NO(higher
  strike) across venues. The runner shares every venue's snapshots and locks the bot's ledger.
- Sources (read only): Crypto.Quant.AI.Bot.Auto scripts 1, 2, 15/36/56-57, 25/31-32, 58 and the
  main bot's order-book imbalance study.

## 2026-11-29 — debug pass over the day's new bots (bug fixes only)
- All 46 bots added since Nov 28 checked live: fresh heartbeats, no errors since the 14:23 restart;
  open positions' stops/targets on the right side (incl. the mirrored anti-bots); event bots dry-run
  on real past data with a fake context (b72 on the Oct 28 FOMC, b100 on Nov 24, b47 at the current
  hour) -- all produce the intended orders; b97/b114 gates verified on live pairs.
- b47: the daily rebalance needed the snapshot from EXACTLY 24h earlier; one missed hourly cycle (a
  stalled pass, a restart) skipped the day. Now takes the nearest snapshot within 2h. Rule unchanged.
- b100: the 168h hold expired at the same minute as the next Tuesday's decision, so the old position
  could block the new week's signal. Hold 166h.

## 2026-11-29 - b137-b140 (main-bot ports), predbots b144-b151, background model fits
- b137 Kalman local-linear-trend t-stat (scripts 20/42, forward only), b138 Gaussian-process
  3-day forecast (37), b139 residual momentum (59), b140 random-forest direction (24).
  Binance 2022-2026 replay (run 2026-11-29_1437): none has an edge. Shadow books: b137 -98%
  (5,264 trades, -0.046R), b138 -93% (9,376, -0.002R), b140 -76% (1,283, -0.069R, t -1.75,
  LOSES). Main books: b137 +9% (104 trades, t 0.65), b139 +4% (t 0.51), b138 -20%, b140 -22%.
  Kept as data-collection bots; no parameter was changed after the replay.
- Predbots b144/b145 Gaussian process, b146/b147 copula cross-coin, b148/b149 Kalman-fused spot
  (late window), b150/b151 Thompson-sampling meta-bot (core/predmkt/models4.py, mathbots4.py).
- core/predmkt/bgfit.py: GP, HMM, GARCH, Hawkes, FHS and calibration fits run in one background
  thread; strategies use the last finished fit (none yet = no trade). Fitting inside the venue
  loops had stalled both for 2+ minutes after a restart.
- Known issue, not fixed: b136 (cross-venue arbitrage) legs fill independently. Its first 4
  settled legs were not hedged (one leg missing, or 56 vs 6.9 shares), so its P&L so far is
  unhedged directional exposure, not arbitrage.

## 2026-11-29 - b88-b96 replay results; correction to the b137-b140 entry (no code change)
- CORRECTION: the b137-b140 main-book returns above are NOT 4.8-year results. Every one hit the
  25% circuit breaker and stopped opening trades: b139 2022-05-16, b137 2022-06-27, b140
  2023-11-12, b138 2023-11-26. The shadow books ran the full period, but they are uncapped and can
  hold many positions at once, so their returns are not a guide to real-money returns. The mean R
  figures are the report's, which weight days equally, not trades.
- b88-b96 (Binance 2022-2026, run 2026-11-29_1206): no proven edge. 7 of 9 main books hit the
  breaker (b92 2022-03-01, b88 2022-03-16, b93 2022-04-19, b96 2022-08-30, b94 2022-09-16, b90
  2022-09-24, b95 2025-02-25). Full-period main books: b89 +9.6% (117 trades, t 0.09) and b91
  +3.9% (94 trades, t 1.09). Best shadow book: b90, MAYBE (+263%, max drawdown -50%, deflated
  Sharpe 0.40; +0.075R per trade but -0.01R when days are weighted equally, t -0.3). b92's shadow
  book loses significantly (t -3.9, passes BH 10%), in line with b122 (support/resistance
  bounce, t -4.5). Also graded LOSES: b93's shadow book (t -2.2) and b88's main book (t -1.4).
- The 1 ATR floor on the Countback Line trail (b88, b89, b90, b96) is a rule change, not a bug
  fix: the live trail matches the bots' written rules. It is being replayed in a separate copy of
  the lab (run 2026-11-29_1834). Live core/ta.py is unchanged; if it helps, it becomes new bots.

## 2026-11-29 18:36 - shadow ML for every prediction-market bot (logging only, trading rules unchanged)
- All 52 predbots now have their own shadow ML (core/predmkt/ml.py, attached in run_predmkt.load_bots).
  Before this, none did. Bots in bots/ already get core/ml.py from core/runner.py.
- Each new position logs the features known when its order was decided, the all-in break-even price
  and the model's probability to signals.csv. Older trades are not used for training: their logged
  fair/edge can be averaged over later fills.
- It does not use core/ml.py's AUC test, because a binary's price alone predicts its win rate. The
  break-even price is a fixed offset. SIGNAL needs better out-of-sample log loss than that offset
  plus an intercept (one-sided sign-flip test over expiry-hour totals, p < 0.10, 12+ test hours).
  Every bot is tested daily, so some SIGNALs will be luck.
- Arbitrage bots: it grades each leg's outcome, not the package.
- Retraining is daily, one bot at a time, in the main thread (not in the venue loops or bgfit).
  ML errors are caught and shown as ml_error in the bot's heartbeat. predmkt_board.py shows ml and ml_n.
- run_predmkt was restarted at 18:36 to load this.

## 2026-11-29 — safe one-time lab restart; GARCH and HMM replay results
- safe_restart.py stops only run_all.py (start_lab.ps1 restarts it 60s later), and only when every check
  holds: time window and deadline, one lab process under the wrapper, required commits present and newer
  than the running lab, no newer uncommitted lab code, expected bot count and clean imports, recent
  funding snapshots, a finished pass. Then it verifies the new process, bot count and first pass.
  --dry-run makes every check and stops nothing. Task CryptoBotsLab-SafeRestart runs it once, Mon Nov 30
  1:10pm PST, giving up untouched at 3:52pm (b137-b140, b47, b100). Log: logs/safe_restart.log.
- b102 (GARCH quiet test) replay: +0.050R (1,617 trades) vs +0.044R for every breakout (5,888) and
  +0.113R for b73's filter (1,473). b103 (HMM) replay: Sharpe 0.66, maxDD -46% vs b14's 0.99, -37%
  over 1,791 days. Neither beats its original; both stay as paper comparisons.
