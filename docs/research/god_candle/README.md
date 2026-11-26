# God-candle event study (2026-11-25) — the basis for b15_god_candle

Research only. Read-only public Hyperliquid data. This study is the reason b15 exists and is long only.

## Re-run

```
python fetch.py      # downloads candles (15m/1h/4h/1d) + hourly funding into ./data (git-ignored)
python analyze.py    # catalog, ride test (all triggers), precursors  -> results.txt
python robust.py     # stress tests on the daily-long result          -> robust.txt
python god_count.py  # raw +/-10/20/30% candle counts
```

## Setup
- **Assets:** the 8 report assets (BTC ETH SOL XRP HYPE ZEC PAXG PENGU).
- **Definition:** an intrabar move from the open of at least 4 x ATR14. ATR uses prior bars only.
- **Why volatility-scaled:** raw +30% candles are too rare on these coins. There were 0 on 1h in 209 days and 2 on 4h in 2 years. The roughly 17 daily ones in 2 years were almost all ZEC or PENGU.
- **Ride test:** a trigger fires when price reaches open ± m x ATR inside the bar, walked on lower-timeframe sub-bars. Every trigger is counted, not only the bars that became god candles.
- **Exits:** a 1-ATR stop, plus exit at the bar close or a 1.5-ATR trail (up to 3 extra bars).
- **Costs:** per-coin slippage, 0.045% fee each side, and 0.2% extra slippage on stops.

## Result
- **Every scenario lost except daily longs:** 1h, 4h and 1d, long and short (shorts ride confirmed breakdowns, never buy dips).
- **Daily long** (trigger open + 2 ATR, trail exit): n = 120, +0.46R per trade (t = 2.7), 48% win rate, positive on 7 of 8 coins.
- **It survives:**
  - filling at the trigger-bar close (+0.43R),
  - 2x slippage (+0.41R),
  - 1h sub-bars (+0.93R, over 209 days).
- **Caveats:**
  - It is the best of 54 configurations.
  - Aug–Nov 2026 contributed 39 of the 55R. Excluding that stretch, it makes about +0.17R per trade.
  - Without the top 5 winners it makes +0.19R.
- **Crash candles reverse**, mostly liquidation wicks such as 2025-10-10. Daily shorts lost.
- **Precursors** (momentum, near the 20-day high, BTC rising) roughly triple the daily event rate, but they did not improve the trades when used as a filter.
