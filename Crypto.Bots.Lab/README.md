# Crypto Bots Lab

Fifteen small, independent paper-trading bots, each running **one** frozen strategy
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
| `b6_funding_carry` | Long spot + short perp when funding ≥ 15% APY | 1h | funding < 11% APY, 14 days, or perp +40% | 25%/leg | script 63 rule, never traded (no two-leg executor) |
| `b7_momentum` | **The parent's momentum screener**: EXPLOSION / EXHAUSTION cross-sectional scores ≥ 65, trend + chase-RSI vetoes | 15m | 1.75σ·√32 stop (≤3%), q85 target, 50% lock after 1R, 12h | 1% | `27_momentum_screener.py` + executor momentum rules |
| `b8_meanrevert` | **The parent's meanrevert**: daily return beyond the fitted t-dist 10th/90th pct, daily trend veto, 4h EMA50 filter | 1d | q2/q98 stop (≤10%), q75 target, ratchet 2.5%→80%, 3 days | 1% | `17_trade_planner.quantile_extreme_signal` + 11/4, 11/12, 11/14 rules |
| `b9_short_squeeze` | **The parent's short squeeze**: crowded negative funding (top 15%) + 24h box buy-stop | 1h | box-mid stop, 2R target, 48h | 1% | `68_short_squeeze.py`, unchanged |

| `b10_vol_target_tsmom` | **Vol-targeted time-series momentum** (Moskowitz-Ooi-Pedersen): sign of 1/3/6-month returns, sized to 40%/yr vol per coin | 1d | continuous targets, 30% resize band, 25% disaster stop | ≤2.5× gross | new (CTA core strategy) |
| `b11_low_vol_factor` | **Low-volatility / betting-against-beta**: long 5 lowest-vol, short 5 highest-vol, risk-balanced | weekly | rebalance Mondays, 30% disaster stop | 1.5× gross | new (Frazzini-Pedersen); parent factor_study tested it |
| `b12_funding_carry_xsec` | **Cross-sectional perp carry**: short highest funding, long most negative, market-neutral | 1d | top/bottom-10 buffer, 25% disaster stop | 1.5× gross | new (Koijen et al. "Carry") |
| `b13_capitulation_reversal` | **Liquidity provision after forced flow**: fade a ≥3σ hourly candle with ≥2.5σ volume | 1h | beyond-the-wick stop, 50% retrace target, 12h | 1% × control | new (Nagel 2012 short-term reversal) |
| `b14_regime_switching` | **Gaussian-mixture regime model** on BTC (walk-forward): risk-on long / risk-off short BTC+ETH | 1d | 30% resize band, 20% disaster stop | 60% long / 30% short per coin | parent's 15/36 regime models, used as the signal |
| `b15_god_candle` | **God-candle ride**, long only, on the 8 report assets (BTC ETH SOL XRP HYPE ZEC PAXG PENGU): buy when price is 2 ATR above today's daily open; skip if already >1 ATR past the trigger | 1d levels, checked every 5m | 1 ATR stop, 1.5 ATR trail, exit 4 days after the trigger day's open | 1% × control | new: 2026-11-25 god-candle study (+0.46R/trade over ~2 yrs; every short and 1h/4h version lost) |
| `b16_xsec_reversal_1d` | **Cross-sectional 1-day reversal basket**: long the 6 biggest vol-normalised losers of yesterday, short the 6 biggest winners, 60 liquid perps | 1d | rebalanced daily, 25% disaster stop | 1.5x gross, equal notional | new: parent 2026-11-26 forecast study (reversal on 45/55 coins, cross-sectional t=2.2 in 2nd half) |
| `b17_drift_reversal` | **Fade significant drift**: core/drift.py (= parent's adaptive_forecast_v2); trade against the forecast only when its James-Stein shrinkage is > 0 | 1d | 2.5 ATR stop, 5-day time stop | 1% × control, max 6 | new: parent 2026-11-26 study (IC -0.12 when non-zero, both halves) |
| `b18_funding_crowding_fade` | **Funding-crowding fade**: 8h mean funding >= 3 sd from its own prior 20 days -> fade the crowded side | 1h | 3 ATR stop, 48h time stop | 1% × control, max 5 | new, untested before launch |
| `b19_spike_continuation` | **Post-drop spike continuation**, long only: 1h move above the coin's 30d q99 right after a >=3% 24h drop | 1h | 2.5 ATR stop, 8h time stop | 1% × control, max 4 | parent entry_guards study (+0.84%/8h, n=288, t=2.4) |
| `b20_support_break_short` | **Support-break short**, BTC/ETH, bear regime only (< 200-day avg and >= 40% off the top): short the first daily close below an unbroken swing low (10-180 days old) | 1d | stop 2% above the level, target -10%, 30-day time stop | 1% × control | parent support_break_scenarios study, rule A (+0.45R, n=83, PF 1.96) |
| `b21_weekly_rsi_short` | **Weekly RSI short**: weekly RSI(14) crosses down through 50, shorted Monday | 1d (acts Mondays) | 2.5 ATR stop, 2R target, 28-day time stop | 1% × control, max 6 | parent weekly_rsi_study "trend_down" (+0.15R vs random, n=305, CI touched 0) |
| `b22_unlock_prefade` | **Token-unlock pre-fade**: short a coin vs long BTC for the 7 days before a >= 2%-of-supply cliff unlock, closed at the unlock-day close | 1h | 25% disaster stop per leg | 15% equity per leg, max 5 packages | parent token_unlocks study (-2.1% / -3.7% BTC-relative pre-unlock drift, t -1.9 / -2.3) |
| `b23_pair_relative_fade` | **Pair relative-move fade**: in 6 curated correlated pairs, a 24h gap >= 2.5% -> short the winner, long the loser | 1h | 120h hold or the gap widens 2.5% more | 20% equity per leg, netted | parent script 64 relative_move (live shadow +0.09%/trade, n=49; its Kalman and peer-pair siblings lost and were not ported) |
| `b24_momentum_maker` | **b7's signals with maker-first execution** (A/B test of execution): rest a limit 5bp better than mid; fill only on a trade-through within 15 min, else chase as taker; targets rest as maker limits | 15m | identical to b7 | identical to b7 | new: edge #2, research/edge/execution_study.py (+6.9bp/trade at 5bp/15min, 281 signals) |
| `b25_liq_magnet` | **Liquidation magnet**: short liquidations within 2% above >= 3x the long ones below (and >= 2% of tracked notional) -> LONG toward the cluster (mirror SHORT) | 15m | target = far edge of the densest liq bin, stop same distance, 4h | 1% × control, max 5 | new, untested: edge #1a (census of HL positions) |
| `b26_crowding_fade` | **Positioning-crowding fade**: tracked long/short imbalance z >= 2.5 vs its own 7-day history, crowded side also the more levered -> fade | 1h | 3 ATR stop, 24h | 1% × control, max 5 | new, untested: edge #1d (crowding read directly, not via funding) |
| `b27_smart_money_follow` | **Follow smart-money flow**: 1h change in profitable whales' net position, z >= 2.5 vs its own history, >= 5 smart accounts | 1h | 3 ATR stop, 24h | 1% × control, max 5 | new, untested: edge #1e (changes only; levels are hedger-dominated) |
| `b28_xvenue_funding` | **Cross-venue funding spread**: short the 5 coins where HL funding is richest vs Binance/Bybit, long the 5 cheapest, market-neutral | 4h | top/bottom-10 buffer, 25% disaster stop | 1.5x gross | new, untested: edge #3a (HL predictedFundings) |
| `b29_mayne_monday_range` | **Trader Mayne's Monday Range** (@Tradermayne on X): Monday NY high/low/open; with the daily SuperTrend, (1) a 1h close beyond the Monday high/low then back inside, or (2) a sweep of the Monday open + close back across it (longs: open in the bottom half, green close; shorts mirrored) | 1h | stop at the sweep extreme, target the far side of the range, >= 2R or no trade; (1) stop to break-even at the midpoint; no trades Fri/Sat; max 2 attempts per coin per week; closed at next Monday 00:00 NY | 1% × control, max 4 | copy-trader: Mayne's published checklist (FX Replay guide); his results are self-reported, this tests them |
| `b30_cme_gap_fill` | **CME weekend gap fill** (Daan Crypto Trades, @DaanCrypto): BTC/ETH price at Fri 17:00 NY vs Sun 18:00 NY reopen; gap >= 1% -> trade back toward the Friday close | 1h (Sun reopen only) | target = the fill, stop = gap size beyond entry, 72h | 1% × control | copy-trader: Daan's "gaps tend to fill within 1-3 days"; stop/time/min gap are ours |
| `b31_td_sequential` | **TD Sequential 9 / 13** (Tone Vays, @ToneVays): perfected buy/sell setup 9 or qualified countdown 13 on daily bars -> fade the exhausted move | 1d | stop beyond the count's extreme, 2R target, 4d (9) / 10d (13) | 1% × control, max 5 | copy-trader: standard DeMark rules (Vays' variant is unpublished, ~99% the same counts) |
| `b32_ict_silver_bullet` | **ICT Silver Bullet** (@I_Am_The_ICT): NY windows 03-04, 10-11, 14-15; sweep of the 2h pre-window high/low, displacement FVG, entry on the first return into the FVG | 5m (windows only) | stop beyond the sweep, target = opposite liquidity or 2R if further, 4h | 1% × control, max 3 | copy-trader: strict reading of a discretionary model; tests whether the hours matter in 24/7 crypto |
| `b33_momentum_short_v2` | **b7's signal, shorts only, statistics fixed**: lowest qualifying exhaustion first for the 5 main slots; vol stop no longer pinned at 3% (cap 25%); 85th-pct target from the last 720 32-bar moves instead of 88 | 15m | vol stop (1.75 × 15m vol × √32), q85 target, b7's lock + 12h | 1% × control, max 5 | new: research/distribution/b7_timeframes.py (replay 15m: main +0.056R vs b7 +0.014R; CI includes 0) |
| `b34_copy_0xfce053` | **Copy account 0xfce0…c4f0 (BTC/ETH/HYPE, 9× gross)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b35_copy_0x418aa6` | **Copy account 0x418a…8888 (ETH/ENA, 6× gross)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b36_copy_0x8e0969` | **Copy account 0x8e09…70c9 (BTC/ETH, 7× gross)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b37_copy_wonderland` | **Copy vault Wonderland (10 alts, 1.6×)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b38_copy_long_hype_short_garbage` | **Copy vault Long HYPE & BTC / Short Garbage (40 positions, 1.6×)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b39_copy_futurai_medvol` | **Copy vault FuturAI Labs High Sharpe, Medium Vol (40 positions, 2.1×)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b40_copy_hyperneutral1` | **Copy vault HyperNeutral #1 (115 positions, market-neutral)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b41_copy_quant_mkt_neutral` | **Copy vault Quantitative Market Neutral (166 positions)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b42_copy_22cap` | **Copy vault 22Cap (5 positions, 0.2×)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b43_copy_systemic_hypergrowth` | **Copy vault Systemic Strategies HyperGrowth (37 positions, 1.3×)**: every 5 min, hold the leader's open perp book at the leader's leverage scaled to $10k (core/copytrade.py) | 5m | leader exits = our exits; 30% resize band, 25% disaster stop | leader leverage, capped 1× per coin / 3× gross | copy-trader (Hyperliquid on-chain): research/copytrade/SELECTION_2026-11-28.md |
| `b46_imitate_leaders` | **Trade like the copy leaders**: a frozen model of when b34–b43's leaders open positions (a year of their fills, 4,491 entries); each hour, enter a coin whose P(leader long/short) clears the 99.5th percentile of training scores | 1h | 24h time stop; stop 3× 24h vol (5–25%) | 1% risk, flat (controller off); shadow book | imitation ML: research/copytrade/imitate_study.py (AUC 0.66, test trades not better than random) |
| `b47_crowd_fade_oi` | **Crowd fade on open interest, BTC-hedged**: daily, crowd = 24h change in ln OI × sign of the 24h move; short the top quintile, long the bottom, BTC hedge to zero net beta | 1h snapshots, daily rebalance | 25% disaster stop, 30% band | 1.5x gross | new: research/alpha/oi_flow.py (IC −0.088, t −3.0, BH pass, both halves; only 10 days). Pre-registered kill rule in bot.py |
| `b48_meanrevert_evt` | **b8 with extreme-value stops**: same signal, filters, target and ratchet as b8; stop at the GPD-fitted 95th percentile of the coin's worst 3-day move against the side (730 days, peaks over the 90th pct), 1-35% | 1d | POT/GPD stop, b8's target (>= 0.5R), ratchet, 3d | 1% x control, max 5 | new: research/evt/evt_stops.py (Sharpe 0.78 -> 1.11 Binance, 2.64 -> 3.37 HL; CVaR per day ~halved; gain P<=0: 0.17 / 0.01) |
| `b52_listing_fade` | **New-listing fade, BTC-hedged**: when a new perp appears, short it vs long BTC (equal notional) at the close of its first full day; a missed 24h window is skipped | 1h | 30% stop per leg, 30-day hold | 10% equity per leg, max 8 packages | new: research/onchain/listing_drift.py (149 HL listings since 2023-09: median -18.6% vs BTC over 30d, 70% negative; but unstopped shorts lose on the 5-9x tail -- with the 30% stop +2.9%/trade, t ~1.0, 2024-25 only) |
| `b53_pca_statarb` | **PCA statistical arbitrage** (Avellaneda & Lee 2010): top-3 eigenportfolios of 30 liquid perps (720 h); OU fit on each coin's cumulative residual (240 h, half-life <= 48 h); short s > 1.25, long s < -1.25, close at -0.5 / +0.75; BTC leg hedges beta | 1h | 15% disaster stop; exits on s | 10% equity per name, max 10 | new: textbook equity stat-arb; residual keeps its drift (scratch sim: SNR 3.4 vs 2.0 for the intercept form) |
| `b54_variance_ratio` | **Variance-ratio regime switch** (Lo & MacKinlay 1988): per coin, VR(5) on 180 daily returns, robust z*; z* > 1.645 follow the 20d trend, z* < -1.645 fade the 5d move, else flat | 1d | 25% disaster stop | 10% annualised risk per name (cap 50%) | new |
| `b55_meanvar_trend` | **Mean-variance trend** (Markowitz + Ledoit-Wolf 2004 shrinkage): trend signals (20/60/120d signs) on 20 liquid perps, w = Sigma^-1 mu, 20% ex-ante vol, +-50% per coin, 2x gross | 1d | 30% disaster stop | joint, risk-budgeted | new: b10's idea sized jointly across correlated coins |
| `b56_max_lottery` | **MAX lottery factor** (Bali, Cakici & Whitelaw 2011): weekly, short the 5 highest MAX5 (mean of 5 biggest daily gains in 30d), long the 5 lowest, inverse-vol, 1.5x gross | 1d (Mon) | 30% disaster stop | inverse-vol | new: right-tail only, vs b11's total vol |
| `b57_btc_leadlag` | **BTC lead-lag catch-up**: after a > 2.5-sigma BTC 15m move, buy/sell the 3 alts lagging their beta-implied move most (gap > 1.5 residual sigma) in BTC's direction | 15m | 6 sigma stop, 1 h time stop | 0.5% risk, max 6 | new |
| `b58_hour_seasonality` | **Hour-of-day seasonality**, re-estimated hourly on 6 majors' last 3,000 1h bars: trade the hour now opening only if \|t\| >= 2.5 and both sample halves agree | 1h | 4 sigma stop, 1 h time stop | 0.5% risk | new; at launch no coin-hour qualified (logs t-stats each hour) |
| `b63_fade_hot_vaults` | **Fade the hot vaults**: every 28 days pick the 10 Hyperliquid vaults with the best last month (stats-data, TVL >= $50k, >= 120 d, no HLP); hold the INVERSE of their combined book (mean notional / vault equity), coins >= 1% of equity | 1h | 25% disaster stop on the mid | lab caps 1x/coin, 3x gross | new: research/onchain/vault_rotation.py (727 vaults, 25 periods: top-10 trailing-4w vaults -6.8% next 4w, t -1.8, vs all -1.6%; rank IC ~0) |
| `b72_fomc_follow` | **FOMC first-move follow** (macro-event bot): at 16:00 NY on a scheduled FOMC decision day, take the side of BTC's and ETH's move since the 14:00 statement (press conference digested); dates in its fomc_dates.csv | 1h | 6h time stop; 4% disaster stop (wider than any historical path) | 1% risk, BTC + ETH | new: research/macro/macro_events_study.py, the only one of 12 NFP/CPI/FOMC tests to pass (+0.50%/meeting net, q 0.025, 39 meetings) -- but fading: 2025 +0.06%, 2026 -0.65% |
| `b73_quiet_breakout` | **Quiet-range breakout, both ways**: on 4h bars, a close beyond the prior 30-bar range while the coin's 5-day realised vol is in its own bottom 10% (180-day history) -- the firm's crash/squeeze payoff | 4h | range-side stop 1-15%, to entry at +1R, 120h time stop | 1% x control, max 6 (quietest first), 40 perps | new: research/volbreak/vol_breakout.py (Binance +0.113R t 1.69 vs every breakout +0.044R; HL +0.84R; +1.23R when BTC then moved >10%) |
| `b74_donchian_pyramid_bear_off` | **b44, standing aside in bear markets**: b44's code unchanged, but no new entries while BTC's daily close is > 10% below its close 30 days earlier (open trades managed as b44) | 1d | as b44 | as b44 | new: research/bear/bear_study.py + firm_map (b44 bear-day entries -0.078R vs +0.214R, negative 4 of 5 years, positive 2026; gate found by looking -- forward test) |
| `b85_anti_capitulation` | **Anti-b13**: every b13 trade mirrored (side flipped, stop at b13's target, target at b13's stop; core/anti.py) | 1h | b13's exits swapped | as b13 | data collection: replay mirror +0.1bp/trade Binance, -14.6bp HL (b13 loses to signal AND costs) |
| `b86_anti_zfade` | **Anti-b5 = relative-strength momentum**: follow a coin's >= 2.5 sd move vs the market instead of fading it | 1h | 24h time stop, 3 x ATR stop | as b5 | replay mirror +3.9bp/trade Binance (11,514), +11.2bp HL (725) -- positive on both venues |
| `b87_anti_mayne` | **Anti-b29**: Trader Mayne's Monday-range trades mirrored (b29's break-even move not mirrored) | 1h | b29's exits swapped | as b29 | data collection: replay mirror wins 68% but -8.0bp/trade |
| `b97_pairs_kalman` | **Kalman-hedge cointegration pairs** (main bot's 64/28): curated pairs, corr >= 0.75 and Engle-Granger p < 0.10, Kalman hedge ratio, Student-t spread; enter beyond the 10th/90th pct, target the median | 1h | stop beyond 1st/99th, 168h | 1% at the spread stop | replay -0.46%/package (t -1.8), 68% stopped out; main bot's live record 13 signals, 0 wins |
| `b98_chart_patterns` | **Classic chart patterns** (main bot's chart_pattern_study): triangles, wedges, head & shoulders, base reclaim, classic direction only, tagged per pattern | 1h | pattern stop (0.5-8%), 2R, 48h | 1% x control, max 6 | replay -0.048R/trade (15,433); only rising-wedge shorts beat random |
| `b99_ml_direction` | **ML direction** (main bot's 23/24/25): confidence-gated logistic regression on daily features, per-coin threshold by CV, permutation gate, monthly refit | 1d | 24h, 2 x ATR stop | 1% x control, max 6 | walk-forward replay -0.02%/trade (527), gate passes 11% of coin-months |
| `b100_iv_timing` | **Implied-vol timing**: Deribit DVOL minus 30d realised vol, causal terciles; top -> long, bottom -> short BTC/ETH weekly | 1d (Mon) | 7 days, 3 x ATR stop | 1% x control | replay +0.01%/trade (331), no edge |
| `b101_hawkes_cascade` | **Hawkes cascade** (main bot's 51): self-exciting jump intensity per direction, ratio >= 3 one way -> trade that way | 1d | 5 days, 2 x ATR stop | 1% x control, max 6 | replay +0.077R (656, t 1.3); up-cascade longs +0.21R |
| `b102_garch_quiet_breakout` | **b73 with a GARCH(1,1) quiet test** (main bot's 65): one-step vol forecast in the bottom 10% of its last 30 days | 4h | as b73 | as b73 | twin of b73: replay +0.050R (1,617 trades) vs b73's filter +0.113R and no filter +0.044R -- the GARCH test adds nothing |
| `b103_hmm_regime` | **b14 with a hidden Markov model** instead of a Gaussian mixture (main bot's 15/56/57) | 1d | as b14 | as b14 | twin of b14: same-code replay 20.3%/yr, Sharpe 0.66, maxDD -46% vs b14's 27.9%, 0.99, -37% -- worse |
| `b112_anti_chart_patterns` | **Anti-b98**: every chart-pattern trade mirrored (the failed-breakout trade) | 1h | b98's exits swapped | as b98 | data collection |
| `b113_anti_momentum` | **Anti-b7**: the momentum screener's trades mirrored | 15m | b7's exits swapped | as b7 | data collection (b7 is the worst main book live) |
| `b114_anti_pairs_kalman` | **Anti-b97 = spread continuation**: same signal, direction flipped, stop at b97's target, target at b97's stop | 1h | 168h | as b97 | replay mirror +0.02%/package, 68% wins (about break-even) |
| `b120_risk_parity` | **Risk parity BTC/ETH/SOL/PAXG** (main bot's 13): Ledoit-Wolf covariance, equal risk contributions, 30% vol target (<= 1.5x), weekly | 1d (Mon) | 25% disaster stop | portfolio | replay Sharpe 0.45, maxDD -41% vs BTC 0.35 / -67% |
| `b121_squeeze_combo` | **Compression + crowded funding breakout** (main bot's squeeze_compression_study COMP+CROWD) | 1h | range-mid stop, 2R, 48h | 1% x control, max 6 | replay +0.06R (2,103, t 0.5); main bot's study -0.08R |
| `b122_sr_bounce` | **Support/resistance bounce**: a tested-and-held untouched swing level -> fade off it | 1d | 2% beyond the level, 2R, 10d | 1% x control, max 6 | replay **-0.179R** (2,130, t -4.5): tested levels usually break |
| `b123_sprt_trend` | **Sequential detection (Wald SPRT)** of an hourly drift of 0.25 sd, 1% false-alarm / 10% miss | 1h | 24h, 2 x ATR stop | 1% x control, max 6 | replay -0.02R (583); longs +0.21R, shorts -0.31R |

### By strategy family

| Family | Bots | What differs |
|---|---|---|
| Momentum / trend | b7 (parent's screener), b1 (slow daily trend), b3 (BTC/ETH breakout), b4 (cross-sectional), b10 (vol-targeted TSMOM), b15 (god-candle ride), b19 (post-drop spike continuation) | speed (15m → daily), absolute vs relative, events vs continuous |
| Mean reversion | b8 (parent's quantile meanrevert), b2 (pullback with trend), b5 (fade vs the market), b13 (capitulation candles), b16 (daily reversal basket), b17 (fade significant drift), b23 (pair relative-move fade) | own history vs trend-aligned vs market-relative vs forced flow |
| Squeeze / crowding | b9 (parent's crowded-short squeeze), b18 (funding-crowding fade) | squeeze long only vs fade either crowded side |
| Carry | b6 (spot-perp hedged), b12 (cross-sectional perps), b28 (HL vs CEX funding spread) | hedged by its own spot vs by the other side of the book vs relative to other venues |
| Factor / regime | b11 (low-vol), b14 (regime switching) | cross-sectional anomaly vs time-series regime |
| Structure / events | b20 (support-break short), b21 (weekly RSI short), b22 (token-unlock pre-fade), b52 (new-listing fade) | price levels vs indicator regime vs known supply events |
| Positioning (HL census) | b25 (liquidation magnet), b26 (crowding fade), b27 (smart-money flow) | where forced orders sit vs who is crowded vs who is informed |
| Execution | b24 (= b7 + maker-first fills) | compare to b7 directly: same signals, different fills |
| Momentum v2 | b33 (= b7 shorts-only, fixed stop/target/slot order) | compare to b7 directly: same signal, corrected statistics |
| Copy-traders (X) | b29 (Trader Mayne's Monday range), b30 (Daan's CME gap fill), b31 (Tone Vays' TD Sequential), b32 (ICT Silver Bullet) | published rules of traders from the crypto community on X, tested as written |
| Copy-traders (Hyperliquid) | b34–b43 (top accounts and vaults, mirrored every 5 min); b46 (a model of when they enter) | real on-chain books copied live: what copying earns after a 0–5 min lag, taker fees and the lab's leverage caps |
| Control | b0 random | the null every bot must beat |

## Risk profile: moderate-plus (`core/risk.py`)

Per bot, main book: **1% base risk per trade × the optimal-control multiplier (0.5–1.5)**, so 0.5%–1.5% per trade;
at most 1× equity notional per trade and 3× gross per bot; a **circuit breaker** at 25% below peak stops new main
entries until reviewed (the shadow book keeps recording). Firm-level limits for the future executor: 4% daily loss,
20% max drawdown kill switch, 3× gross, ≤25% in one coin.

## Optimal control (`core/control.py`)

The parent's `21_optimal_control.py` (LQR, RSLQR, H∞ on the plant `[position, forecast, log vol]`, with the Kalman trend
from `20_adaptive_forecast.py`) is ported unchanged. Its pull matches the parent's own `get_optimal_position` to 5 decimals.
Two differences in how it's used:
- **Direction matters:** size × `1 + 0.5·tanh(3.5·pull·side)`. Bigger when the controller agrees with the trade,
  smaller when it disagrees. The parent only trimmed, and ignored the sign.
- **The scale comes from data:** the parent's `tanh(200·|pull|)` equals 1.0000 on every coin tested (real pulls are
  0.04–1.4), so in the parent the controller never changes a size. 3.5 puts a typical pull halfway to the limits.

Main books are control-sized and shadow books are flat. Every trade logs the multiplier, which makes "does optimal control add value?"
a measured question instead of an assumption.

## Shadow books and per-bot ML

Every bot (except the portfolio bots b4/b6) has a second $10,000 **shadow** book that takes every signal its rules produce,
ignoring position caps. That collects data faster, the same way the parent's shadow bot does. Every signal is logged with
the same feature vector (`core/features.py`). Each bot trains **its own** model daily once it has 40 graded signals
(time-ordered split, permutation test, FLAT unless significant). The model logs a win probability but never gates a trade.

Prediction-market bots have their own version (`core/predmkt/ml.py`), attached to every predbot by `run_predmkt.py`, so new
ones get it automatically. A contract's price already predicts its win rate, so that model starts from the all-in break-even
price and must add something beyond it. Features are taken when the order is decided. The test groups results by expiry hour,
needs at least 12 different hours, and shows WAITING or FLAT until it passes. It only logs; it never changes a trade.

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
5. **The whole lab is one test (added 2026-11-29).** With ~60 bots, about 3 with no edge would pass a
   t > 1.65 bar by luck. `firm/promotion.py` puts every bot's BTC-hedged alpha p-value into one
   Benjamini-Hochberg family (q = 0.10; a bot without its minimum sample counts as p = 1); a bot that
   passes alone but not the family is UNCONFIRMED, not PROVEN. One-rule twins (b48 vs b8, b33 vs b7,
   the ML-gate bots vs their parents, ...) are also compared head to head on the same days (daily
   return difference, Newey-West t; a verdict needs 60 days), on main and shadow books.

## Running

```powershell
python run_all.py                    # all bots, loop forever (one process, shared data cache)
python run_all.py --once --force     # one immediate decision cycle per bot (smoke test)
python scoreboard.py                 # grades -> also writes scoreboard.md
python health.py                     # exit 1 if any bot is stale or erroring
python audit.py                      # independent recomputation: accounting, risk, control, funding, decisions
python -m pytest -q tests            # fills, gaps, funding, group legs, each signal
.\start_lab.ps1                      # self-restarting loop (logs\lab_wrapper.log)
.\register_lab_task.ps1              # start the lab at log-on via Task Scheduler (run once)
```

Each bot writes to `C:\Users\lfjim\.cryptobotslab\data\<bot>\` (outside OneDrive, whose syncing caused file-lock crashes): `trades.csv` (one row per closed leg, with
R, MFE/MAE, fees and funding), `equity.csv` (every 15 min), `state.json` (open
positions, survives restarts), `heartbeat.json` and `bot.log`.

The first loop after a start takes ~6 min while history loads (rate-limited to
leave API room for the parent bot); later ticks take seconds.

## Prediction markets (`predbots/`, `run_predmkt.py`) -- b64-b71, paper only

Binary "will the price be up / above X at time T" contracts on two venues, same four
strategies on each so the venues compare like for like:

| strategy | Polymarket | Hyperliquid | idea |
|---|---|---|---|
| fair_value | b64 | b65 | buy any side >= 4c (after fees) below the model's fair value |
| late | b66 | b67 | last 20% of the window, likely winner only, >= 1.5c below fair |
| momentum | b68 | b69 | early in the window, bet a >= 1-sigma move continues (ML data source) |
| maker | b70 | b71 | rest bids 3c under fair on both sides, no taker fee |

Five more, each a different piece of math (`core/predmkt/mathbots.py`), same pairing:

| approach | Polymarket | Hyperliquid | control | math |
|---|---|---|---|---|
| no-arbitrage | b75 | b76 | -- | riskless YES+NO / strike-ladder combinations (payoff >= $1 in every outcome) |
| fat tails | b77 | b78 | b64/b65 | fair_value priced with a Student-t (nu = 4) |
| Avellaneda-Stoikov | b79 | b80 | b70/b71 | inventory-skewed reservation price, spread from payoff variance f(1-f) |
| joint Kelly | b81 | b82 | b64/b65 | quarter-Kelly stakes over correlated scenarios of every open bet |
| jump-diffusion | b83 | b84 | b64/b65 | Merton (3-sigma jump calibration from 1m returns; touches by Monte Carlo) |

- **Polymarket:** BTC/ETH/SOL/XRP Up or Down, 5m/15m/1h/4h/daily, resolved on Chainlink's
  60s TWAP (end >= start). Taker fee shares*rate*p*(1-p): rate 0.05 on 5m/15m, 0.01 otherwise.
- **Hyperliquid HIP-4:** daily recurring BTC/ETH/SOL/HYPE binaries (06:00 UTC, mark >= target),
  deployer threshold markets (5m to weekly) and touch markets. No fee to open.
- Fair value: `core/predmkt/pricing.py` (lognormal, Binance 1m volatility, TWAP-aware), capped
  at 97% confidence. Fills: `core/predmkt/book.py` (next-snapshot takes, conservative maker fills).
- Data: `~/.cryptobotslab/collect/predmkt/` (every book + model value), `predmkt_settle/`
  (results). Score: `python predmkt_board.py`. Health: `python health.py` (predmkt lines).
- Going live later needs a venue key (Polymarket API key / Hyperliquid agent wallet) and
  a separate, reviewed executor -- nothing in this folder can place an order.

## Layout

```
core/hl.py          public Hyperliquid data, shared cache, weight-based rate limiter
core/paper.py       paper broker: fills, fees, slippage, stops/targets on 5m bars, funding, group legs
core/runner.py      per-bot lifecycle: funding -> exits -> manage() -> on_cycle() -> equity/heartbeat
core/indicators.py  ema, atr
bots/bN_*/bot.py    CONFIG + on_cycle() (+ optional manage()); signal logic in pure functions
```

Adding a bot means a new folder with a `bot.py`. The runner discovers it automatically.

## The firm (`firm/`) -- built, NOT connected

The main execution bot from `docs/QUANT_FIRM_OUTLINE.md`, paper only:
`bus.py` (SQLite target-position bus; batches expire, so a silent bot goes flat) →
`allocator.py` (only promoted bots get capital, equal weight; nets across bots) →
`riskman.py` (firm kill switch 20%, daily loss 4%, ≤25% per coin, ≤3× gross; veto only) →
`executor.py` (one netted account, trades only the difference to target, $10 minimum + 5% band;
per-bot virtual ledgers and implementation shortfall for attribution).

No bot publishes to the bus yet (user: let them run on their own for data first), and
`PROMOTED` in `firm/run_firm.py` is empty. `python -m firm.run_firm --demo --once` runs the
whole pipeline on three synthetic bots. There is no live order code.

**Alpha-book mode (2026-11-29).** `firm/feed.py` reads the books of the bots the alpha book
allocates to (shadow book if any, as the alpha book scores) and publishes them to the bus with each
bot's BTC hedge (-beta x equity, scaled by the bot's gross now vs its replay-year average, so a flat
bot carries no hedge). `python -m firm.run_firm --alpha-book --once` then runs the alpha book's
weights through one netted, risk-checked paper ledger in `~/.cryptobotslab/firm_alpha/`
(hourly at :20 via the Windows task `CryptoBotsLab-FirmAlpha` -> `firm/run_firm_alpha.ps1`, and once per `daily_review.ps1`).

## Edge research (`docs/EDGE_RESEARCH_PLAN.md`) -- collectors running; bots b24-b28 are the forward tests
`run_collectors.py` (via `start_collectors.ps1`, kept alive by `keepalive.ps1`) records the
Hyperliquid positioning census and liquidation map, funding/premium/OI, cross-venue predicted
funding, 1s trade bars and 1s HL/Binance/Coinbase mids into `~/.cryptobotslab/collect/`.
Studies live in `research/edge/` and must use `core/validation.py`. A study's thresholds are
frozen into a new bot (b24+) only if it passes its pre-written kill rule.
