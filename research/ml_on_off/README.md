# Main bot ML: on vs off (walk-forward replay, 2026-11-26)

Pure candle backtest of Crypto.Quant.AI.Bot.Auto's own `get_ml_signal()` (imported read-only).
51 coins x 90 days (2026-08-27 -> 11-24), daily bars, data through each day's close only; 4,590 calls.
`walkforward.py` makes out/calls.csv, `analyze.py` grades it -> out/results.txt.

Result:
- Live (gated) ML acts on 3.5% of coin-days; 53.1% hit rate on 162 calls; +0.21 bp per
  position-day, t = 0.96, so there's no evidence it helps or hurts.
- It resized none of the 42 replayable real trades since CLEAN_DATA_START, so ON = OFF on real P&L.
- Event-only windows (FOMC/CPI +-1d) are worse: 48.4% on 31 calls. High-vol 52% (n=25). Shock days n=9.
  Alternate days is just half of ON.
- With the permutation gate removed (RAW_ON) it's a coin flip: 50.4% on 2,013 calls, and it
  would have cost the real trades $2.12 (-9.15 -> -11.27). So the gate is doing its job.
- The drift flag carries no information: hit rate 49.8% flagged vs 49.8% not flagged.
  The PSI is driven by raw-volume lags (non-stationary), the Bayes/adaptive state features, and vol_20.

Limits: daily bars only (live picks 1h/1d/1w per coin and adds funding), 90 days, one regime.
At ~1.8 acted calls/day, proving a 53% hit rate (one-sided 5%) needs ~700 calls, about a year.
