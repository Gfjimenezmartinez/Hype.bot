# Edge research plan: five structural sources (2026-11-27)

Written before any of the data below exists, so the tests and kill rules can't be bent to fit results.
Scope: paper only, read-only public APIs, nothing connected to firm/, parent repo untouched.

**The rule for every idea:** name who loses to us and why. Beat b0's random entries, net of
costs. Haircut the result for the number of variants tried (deflated Sharpe, Benjamini–Hochberg).
Be positive in both halves of the sample.

## 0. What the APIs give us (verified 2026-11-27)

| Fact | Consequence |
|---|---|
| Every HL trade carries `users: [buyer, seller]` | Can discover every active address from the WebSocket trade stream |
| `clearinghouseState(user)` returns each position's size, entry, leverage and **`liquidationPx`** (weight 2, no batch call) | A real liquidation map and crowding census, not a model of one |
| Budget: ~250 weight/min for collectors (the lab takes 350, the parent bot the rest of 1200) | ~6,000 account polls/hour: big accounts every few minutes, small ones hourly |
| `predictedFundings` returns HL + Binance + Bybit predicted funding in one call | Cross-venue funding with no extra exchange API |
| `metaAndAssetCtxs`: funding, premium, OI, mark, oracle, impact prices | The premium that becomes next hour's funding |
| `stats-data.hyperliquid.xyz/Mainnet/leaderboard` (~39 MB, all accounts, PnL/ROI by window) | Smart-money list |
| Binance futures, Coinbase, Bybit and OKX public market data reachable | Lead–lag leaders. **Data only**: we never trade or log in on a non-HL venue |

## 1. Positioning and liquidation maps ("who is forced to trade")

**Thesis.** Leveraged traders are forced sellers or buyers at prices visible in advance.
- (a) **Magnet:** large liquidation clusters near the price get hunted, because hitting them pays whoever triggers the cascade.
- (b) **Cascade:** price that enters a dense cluster moves further and faster.
- (c) **Exhaustion:** after a cluster is cleared, the forced flow is gone, so the move reverses.
- (d) **Crowding:** a heavy, high-leverage one-sided book unwinds against the crowd.
- (e) **Smart money:** consistently profitable accounts' position changes lead price.

**Who loses:** over-leveraged traders, and anyone trading without the map.

**Data** (collectors/census.py):
- Address book: trades stream plus the daily leaderboard.
- Each address's latest state.
- Every 5 min, per coin:
  - long and short notional by liquidation distance, in bins of 0.25% out to ±20% of mark;
  - tracked long/short notional, leverage-weighted crowding and account count;
  - coverage = tracked OI ÷ exchange OI;
  - smart-money net notional.

**Validity gate:** a coin is only studied while coverage is ≥ 40%. If coverage stays below that, the map isn't trustworthy, and the study says so instead of guessing.

**Tests** (after ≥ 7 days, research/edge/positioning_study.py):
- Event study on 5-min snapshots: forward 15m / 1h / 4h returns and realised volatility conditioned on:
  - cluster notional within X% above vs below, as a fraction of OI;
  - entry into a cluster;
  - a cluster just cleared;
  - crowding z-score;
  - 1h change in smart-money net.
- Thresholds come from data deciles; no hand-picked numbers.
- Errors clustered by date.
- Compared against random 5-min timestamps on the same coins.

**Kill rule:** no conditioned bucket beats random by ≥ 2× its standard error in both halves after Benjamini–Hochberg across the variants tested.

## 2. Execution: maker-first entries ("stop paying the spread")

**Thesis.** Hyperliquid's base taker fee is 4.5 bp and maker is 1.5 bp. A taker round trip with slippage costs about 13 bp; with passive limits it's about 4–5 bp. For 15m/1h bots that difference is larger than their expected edge.

**Who loses:** nobody. It's a cost we stop paying. The catch is **adverse selection**: passive orders fill more often when price is moving against you, and miss the trades that run away.

**Data:** the lab's own signals; 1m candles (available now); 1s trade-through bars from collectors/ws_recorder.py for a stricter re-test.

**Test** (research/edge/execution_study.py, runnable now). For every lab signal:
- post a limit at the reference price minus k × half-spread;
- it fills only if price trades **through** the limit within W minutes (a conservative queue assumption);
- otherwise chase as taker at minute W.

Grid: k ∈ {0, 1, 2}, W ∈ {1, 5, 15}. Report fill rate, fees saved, the adverse-selection P&L of filled vs missed trades, and the net bp per trade against all-taker. Exits: targets as resting limits (maker), stops stay taker.

**Kill rule:** net saving ≤ 0 bp at every k and W. If it survives, the policy becomes firm/executor's entry mode (when firm/ is connected) and a cost option for new bots. Frozen bots keep their accounting.

## 3. Funding beyond b6, b12 and b18

b18 already fades funding extremes against a coin's own history, so this section covers what's missing:
- **(a) Cross-venue spread:** HL predicted funding minus the Binance/Bybit average. When HL is much richer than the CEXs, HL longs are locally crowded; does HL then underperform?
- **(b) Premium → next funding:** HL funding is the hourly average premium plus an interest term. The current premium predicts the next print. That's not a trade by itself, but it gives carry bots an earlier and better carry estimate.
- **(c) The funding trap:** do high carry *and* a crowded positioning census together predict a reversal larger than the carry earned?

**Who loses:** leveraged traders paying to stay in crowded positions.

**Data:** collectors/market.py (1-min asset contexts, 5-min predictedFundings); HL fundingHistory (back to listing) and Binance fundingRate history for the historical part of (a).

**Tests:** for (a), quintiles of the spread against forward 8h/24h HL returns and HL-minus-Binance price convergence, historically and then live. (b) is a regression R² and needs no test. (c) waits for 7 days of census data.

**Kill rule:** quintile spread return not significant after BH, or not positive in both halves.

## 4. Lead–lag ("Hyperliquid follows")

**Thesis.** Price discovery happens on Binance futures and Coinbase, and Hyperliquid reprices with a lag that's larger for alts.

**Who loses:** HL resting orders that are slow to update, or nobody if the lag is shorter than our ~0.2–1 s round trip.

**Data:** collectors/ws_recorder.py records 1s mids for 12 coins on HL (bbo), Binance futures (bookTicker) and Coinbase (ticker). There's also a 1m historical version from klines.

**Tests:**
- Cross-correlation of 1s returns, HL vs leader, at lags 1–60 s.
- A conditional rule: the leader moves > q99 in 5 s while HL hasn't moved yet. Measure HL's next 5–60 s move against 2× the taker fee plus half-spread.

**Kill rule:** the conditional HL move doesn't exceed costs plus 1 s of latency slippage. Prior: majors die at the seconds level, but slow-oracle alts might survive. The 1m historical test tells us within a day whether anything exists at a horizon a laptop can trade.

## 5. Meta-labeling and signal combination ("trust the right signals")

**Thesis.** Predicting price direction from price failed (the main bot's ML: 50.4% without the gate). Predicting *which of a bot's own signals work*, given context, is easier: a known setup is filtered by information the setup didn't use.

**Who loses:** whoever takes the other side of our bad signals, which we stop sending.

**Data:** every lab bot's signals.csv plus its trade outcomes (triple-barrier labels by construction: stop, target or time), joined to the context snapshot at signal time: funding, premium, cross-venue spread, crowding, liquidation distance on each side, leader move.

**Method** (research/edge/meta_label.py plus core/validation.py):
- purged k-fold with an embargo (no label overlap between train and test);
- logistic and gradient boosting, evaluated by the expected R of signals taken vs skipped, not by accuracy;
- deflated Sharpe on the filtered stream.

At firm level the same machinery gives combination weights (inverse-variance on each bot's validated information coefficient).

**Kill rule:** taken-minus-skipped expected R isn't > 0 with purged-CV p < 0.05. Until a bot has ≥ 200 graded signals, the report says INSUFFICIENT rather than producing a number.

## Shared tools: core/validation.py

- probabilistic and deflated Sharpe (Bailey & López de Prado);
- purged/embargoed k-fold;
- stationary block bootstrap CI;
- Benjamini–Hochberg;
- date-clustered t-test.

Every study uses these, so no study can grade itself more kindly.

## Build order and timeline

| When | What |
|---|---|
| Now | Collectors (census, market, ws_recorder) running 24/7 next to the lab; validation tools plus tests; execution study (#2) and 1m lead–lag study (#4) and historical funding-spread study (#3a), all runnable today |
| +7 days (~12-04) | Positioning study (#1), funding trap (#3c), seconds-level lead–lag (#4), first meta-label dataset (#5) |
| After the studies | Only ideas that pass get a bot (b24+), with thresholds taken from the study and then frozen. Execution policy goes to firm/ when the user connects it |

## Storage and limits

- Everything lives in `~/.cryptobotslab/collect/<stream>/<date>.csv.gz`, outside OneDrive.
- Expected size: ~50–150 MB/day, mostly 1s bars.
- `collectors/retention` keeps 60 days of raw data; aggregates are kept forever.

## Update 2026-11-27 (user: "there is no current risk, all this is to explore data")
Everything is paper, so the ideas whose rules could be written down a priori went live as
forward tests the same day instead of waiting for the offline studies (as b18 did):
b24 (#2, b7 + maker-first), b25 (#1a liquidation magnet), b26 (#1d crowding fade),
b27 (#1e smart-money flow), b28 (#3a cross-venue funding). The offline studies still run
and decide what a bot's rules SHOULD have been; a bot whose study fails is retired, not tuned.
Not launched: lead-lag (needs a sub-minute loop the lab doesn't have; waits for the study)
and meta-labeling (a filter on other bots; needs 200 graded signals with context).
Census coverage is logged with every b25-b27 signal (bots use >= 10%; the study's bar is 40%).

## Results log
| Date | Study | Result | Verdict |
|---|---|---|---|
| 11-27 | #2 execution (281 lab signals, 38 signal-hours) | maker-first 0-10bp offset, 5-15 min wait, then chase: +4 to +8 bp/trade, BH-significant; 1-min waits lose 1-3bp; fills are adversely selected (filled trades -40 to -90bp vs missed) | PROMISING -- 2 days only; b24 is the live A/B |
| 11-27 | #4a lead-lag 1m (22 coins, 3.4 days) | HL closes the Binance gap on 22/22 coins; 5-min catch-up after extreme gaps beats 13bp on 11 | SUSPECT -- 1m closes are last TRADES (stale on thin coins); #4b decides |
| 11-27 | #4b lead-lag on 1s QUOTES (preview, 1h, majors) | gross catch-up +0.5 to +1.1bp vs ~9.5bp fees+spread | preview FAIL; full test at >= 6h, now incl. the alts |
| 11-27 | #3a funding spread HL vs Binance (23 coins, 119 days) | long/short quintile spread +0.1bp/day price (t=0.00), +6.5bp with funding (t=0.27); halves disagree | FAIL -- per the rule above b28 should be retired (user to decide) |

## Update 2026-11-27 evening -- historical replay (user: "how can we speed up, can't we backtest")
research/replay/ runs each bot's UNCHANGED bot.py over Hyperliquid history through the live
paper broker (engine.py patches core.hl and the clock to answer "as of T"; no look-ahead --
tests/test_replay.py). fetch_history.py downloads the top-60 perps: 1h (~208 days), 15m
(~52 days), 1d (since listing), hourly funding. run_replay.py replays all replayable bots in
parallel; report.py ranks books by DEFLATED Sharpe (N = all books), BH across books, and a
FIDELITY column: how many of the bot's live signals the replay reproduced over the overlap.
Verdict bar: EDGE = deflated >= 0.95; LOSES = PSR <= 0.10 (retirement candidate, user decides).
Not replayable: b6, b15, b24, b25-b27, b28 (their inputs were never recorded historically).
Replayed signals also feed meta-labeling (#5) without waiting for live grading.
| 11-27 | Replay, 22 bots x ~163 days (b3/b7: 45), 36 books, deflated N=36 | no book clears deflated 0.95. b2 pullback-in-trend best: +53% main, +0.48R/trade t=4.5, DD -4.7%, deflated 0.93; b19 spike continuation +112% shadow but per-trade t=1.36. Reliably losing (PSR <= 0.10): b3, b5 main, b18 shadow (and b0, the random control) | b2 = the one candidate; rest NO EDGE. One regime (falling market) -- not proof |
| 11-27 | Look-ahead audit (audit.py) b2, b19 | entries 100% known at entry time; independent raw-bar re-walk agrees 100% on exits; b2 +0.48 -> +0.43 -> +0.40R with 1h/2h entry delay, positive 6/6 months (Aug flat) | b2 PASSES the leak checks |
| 11-27 | Replay fidelity, fresh start at each live book's creation | b10 14/14, b23 5/5, b0 6/6, b17 5/6, b3 2/2 (misses = MOVE, outside the top-60 history). b7 103/178: cross-sectional ranks shift with universe and live-vs-settled funding | replay trusted except b7 (approximate) |
| 11-27 | #5 meta-labeling A on 9,772 replayed signals (22 bots) | purged-CV lift +0.009R/signal, permutation p=0.21 | FAIL -- the bots' own features cannot pick their good signals; B (context) waits for collector history |
| 11-28 | b2 on Binance USD-M 2022-01..2026-11 (373 perps incl. delisted, 1747 days) | shadow +60%, Sharpe 0.61, PSR 0.91, DSR 0.79, DD -25%, 966 trades +0.05R net (t 1.4); main (control-sized) -20%, 96 trades. Audit 100% known entries / 100% re-walk; gross +0.07R decays smoothly with delay. By year gross R: 2022 +0.01, 2023 +0.07, 2024 +0.17, 2025 -0.02, 2026 +0.12; Jul-Nov 2026 +0.3..0.6R/month | MAYBE -- the HL +0.46R window was its best stretch, not its norm; small real edge, regime-dependent; keep running live |
| 11-28 | 22 bots on Binance 2022-01..2026-11 (36 books, N=36) | none clears DSR 0.95. MAYBE: b20 (33 trades, +0.74R t 2.3, DD -5%; audit delay decays smoothly), b21 shadow (+496% but DD -71%; 2022/2025 only), b1 shadow (+0.27R t 2.4, DD -60%; 2025 -0.28R), b19 shadow, b14, b18 (37 trades, lumpy), b8 shadow. LOSES: b13 (shadow -100%, t -8), b5 (again), b30, b23, b11, b29 shadow, b0 control (fees -- sanity check OK). Not testable on this data: b9 (no OI history, 2 trades), b12 (0 trades), b22 (unlock calendar only recent). Audits b20/b21/b1: 100% known entries. Controller-sized main books trail their flat shadow books on b1, b2, b19, b21 | keep all running (user: no retirements); b20 is the best risk-adjusted candidate but too few trades to trust |
| 11-28 | per-bot shadow ML, walk-forward (monthly refit, OOS only) on replayed signals (Binance 4.8y; b3/b7 on HL) | AUC beats chance (p<0.01) on b10, b13, b17, b19, b29, b31, b8, b2, b7, b5, but R lift is mostly 0.01-0.04R. Real lift: b31 +0.13R (0.01->0.14), b7 +0.08R (0.08->0.16), b19 +0.03R (0.03->0.06). HARMFUL: b1 -0.25R, b21 -0.09R (win/loss label penalises fat-tailed trend trades). b13 AUC 0.75 is stop/target geometry, kept trades still -0.08R | ML stays shadow; a gate is only worth trying on b31/b7/b19, never on b1/b21; label should become R, not win/loss |
| 11-28 | fixing ML for fat-tailed bots (b1, b21): 6 designs walk-forward (win/loss, |R|-weighted, R-regression, big-winner, skip-worst-25%, sizing), + regime features, + post-entry early-exit rules | b1: no design beats taking every trade (top 10% of trades = 291% of total R); best sizing keeps 89%. b21: big-winner model D +0.04R/trade, both halves positive (small). Regime features worsen every design (1-2 cycles in 5y = overfit). Early exit: b1 day-5 open R sorts final R (-0.56/-0.14/+0.55/+1.76) but only one rule helps (day 5, open R<0: +154 -> +178R) and its neighbours lose -- fragile; b21 every early cut hurts | ML must never gate b1/b21; next test for b1 is adding to day-5 winners (new bot folder); per-bot designs (b31 A, b19 C/F, b2 E, b21 D) were picked from 42 comparisons -> confirm live before use |
| 11-28 | b1: add one unit to clear winners (16-cell grid: day 3/5/7/10 x open R 0.5/1/1.5/2; add-on stop at original entry; costs+funding) and anatomy of its 45 R>=3 winners | every cell adds R (+39..+93R on +154R base); return/drawdown better in 15/16 cells, 11/16 without the +47R XRP trade; robust region day 7-10 and >= +1.5R (ratio 2.84 -> 3.9-4.1; 1.84 -> 2.2-2.6 without XRP); day 5 / +1R only adds leverage. Winners: 4.7% of trades = +331R, rest -177R; 37/45 LONG; longs +184R vs shorts -30R; calm entries (ATR% quintiles 1-2) +219R vs wild -65R; 45 winners = 10 episodes, 2 of them (Oct 2023, Sep 2024) = +188R. Causal calm/wild split: calm longs +193R but 209R came from 2023-24 | pyramiding at day 7-10 / >= 1.5R is the best b1 variant to run live (new folder); calm-only filter plausible but bull-dependent; keep shorts (they earn in bear years) |
| 11-28 | b44 (b1 + one add-on at day 10 if open R >= +1.5) and b45 (b1, skip entries with ATR% > 0.060) replayed next to b1, same run, Binance 4.8y | shadow books: b1 +167% / Sharpe 0.65 / DD -60%; b44 +265% / 0.74 / -62% (84 adds, +$10.4k, same 967 entries as b1 -- matches the research); b45 +296% / 0.89 / -38% on 519 trades. Main books (controller-sized, ~75 trades) all ~flat: b1 +4%, b44 -10%, b45 +4%. Deflated 0.63 / 0.74 (N=6) | both live from 2026-11-28; b45 threshold is in-sample, so its live record is the real test; judge on the shadow books |
| 11-28 | b49-b51 and b59-b62 built from the replay findings (all live 2026-11-28) and replayed on Binance 2022-2026 vs their parents (shadow books) | b49 (calm+add-on) +443% vs b1 +167%; b61 (b1 long-only) +207% / DD -45% vs +167% / -60% (fair test); b60 (b2 + skip-worst-25% ML) +122% / Sharpe 1.15 / DD -18% vs +60% / 0.61 / -25%; b59 (b21 + big-winner ML) +525% / DD -59% vs +496% / -71%; b50 (b31 + ML gate) +78% vs -6%; b51 (b19 + ML sizing) +3872% vs +168%; b62 (b17 calm-only) -7% vs -24%. ML bots are IN-SAMPLE (frozen models fit on this replay) -- walk-forward estimates are the honest numbers: b50 +0.01->+0.11R, b51 1.8x total R, b59 +0.20->+0.24R, b60 118% total R | judge each on its shadow vs the parent shadow, live |
