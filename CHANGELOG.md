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
