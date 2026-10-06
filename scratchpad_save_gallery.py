"""One-off script: regenerates 16_backtesting.py's own dashboard chart
(equity curves + drawdown + comparison bars + metrics table) for specific
tickers and saves each as a PNG into strategy_gallery/, instead of the
blocking plt.show() 16_backtesting.py's own main() normally does.
Not part of the production suite -- a throwaway helper for this request."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys
from importlib import import_module as _im

_r16 = _im("16_backtesting")
import data_loader as dl

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategy_gallery")
os.makedirs(OUT_DIR, exist_ok=True)

TICKERS = sys.argv[1:] or ["BTC", "ETH", "SOL", "ATOM"]

for ticker in TICKERS:
    symbol = dl.COMMON_SYMBOLS.get(ticker, f"{ticker}/USDC:USDC")
    df = dl.fetch_ohlcv(symbol)
    if df is None or len(df) < 60:
        print(f"{ticker}: insufficient data, skipping")
        continue
    results = {}
    for name, strat_fn in _r16.STRATEGIES.items():
        try:
            if name in ("MLForecast", "TradePlanner", "TradePlannerFade"):
                signals = strat_fn(df, ticker)
            else:
                signals = strat_fn(df)
            equity, trades = _r16.backtest(df, signals)
            metrics = _r16.calc_metrics(equity, df)
            tstats = _r16.trade_stats(trades)
            results[name] = (equity, trades, metrics, tstats)
            print(f"  {ticker} {name}: ret={metrics['total_return']:+.1f}%")
        except Exception as e:
            print(f"  {ticker} {name}: FAILED ({e})")
    if not results:
        continue
    _r16.plot_backtest(ticker, df, results)
    fig = plt.gcf()
    out_path = os.path.join(OUT_DIR, f"{ticker}_backtest_dashboard.png")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

print("Done.")
