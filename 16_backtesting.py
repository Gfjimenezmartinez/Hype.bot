"""
================================================================
Script 16 — Backtesting Engine
================================================================
Event-driven backtester that tests multiple strategies on each
asset and compares vs buy-and-hold.

Strategies:
  1. MA Crossover (trend-following)
  2. Mean-Reversion (Bollinger Band bounce)
  3. Quantile Breakout (distribution-based)
  4. Regime-Conditioned (uses Script 15's regime labels)

Metrics: total return, Sharpe, max drawdown, win rate, profit
factor, trade count.  Equity curve + drawdown plot.
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS

try:
    from importlib import import_module as _im
    _r15 = _im("15_regime_detection")
    detect_regime = _r15.detect_regime
    REGIME_NAMES = _r15.REGIME_NAMES
    REGIME_AVAILABLE = True
except Exception:
    REGIME_AVAILABLE = False
    REGIME_NAMES = {0: "Low-Vol Trend", 1: "Mean-Revert", 2: "Crisis"}

PLOT_STYLE = "seaborn-v0_8-darkgrid"

COMMISSION  = 0.001
SLIPPAGE    = 0.0005
INITIAL_CAP = 100_000


# ============================================================
# Strategy Signals — each returns array of +1 / -1 / 0
# ============================================================
def strat_ma_crossover(df, fast=10, slow=30):
    close = df["close"].values
    ma_f  = pd.Series(close).rolling(fast).mean().values
    ma_s  = pd.Series(close).rolling(slow).mean().values
    sig   = np.zeros(len(close))
    for i in range(slow, len(close)):
        if ma_f[i] > ma_s[i]:
            sig[i] = 1
        elif ma_f[i] < ma_s[i]:
            sig[i] = -1
    return sig


def strat_mean_reversion(df, window=20, n_std=2.0):
    close = df["close"].values
    ma    = pd.Series(close).rolling(window).mean().values
    std   = pd.Series(close).rolling(window).std().values
    sig   = np.zeros(len(close))
    for i in range(window, len(close)):
        upper = ma[i] + n_std * std[i]
        lower = ma[i] - n_std * std[i]
        if close[i] < lower:
            sig[i] = 1
        elif close[i] > upper:
            sig[i] = -1
        else:
            sig[i] = sig[i - 1] * 0.5
    sig = np.sign(sig)
    return sig


def strat_quantile(df, lookback=60):
    returns = df["log_return"].values
    sig     = np.zeros(len(returns))
    for i in range(lookback, len(returns)):
        window = returns[i - lookback:i]
        try:
            params = stats.t.fit(window)
            q10    = stats.t.ppf(0.10, *params)
            q90    = stats.t.ppf(0.90, *params)
            if returns[i] < q10:
                sig[i] = 1
            elif returns[i] > q90:
                sig[i] = -1
        except Exception:
            pass
    return sig


def strat_regime_conditioned(df, fast=10, slow=30, vol_window=20):
    """MA crossover in low-vol, mean-revert in high-vol, flat in crisis."""
    close   = df["close"].values
    returns = df["log_return"].values
    vol     = pd.Series(returns).rolling(vol_window).std().values
    vol_q   = pd.Series(vol).rolling(120).rank(pct=True).values

    ma_sig  = strat_ma_crossover(df, fast, slow)
    mr_sig  = strat_mean_reversion(df, vol_window, 2.0)

    sig = np.zeros(len(close))
    for i in range(max(120, slow), len(close)):
        if np.isnan(vol_q[i]):
            continue
        if vol_q[i] > 0.85:
            sig[i] = 0
        elif vol_q[i] < 0.35:
            sig[i] = ma_sig[i]
        else:
            sig[i] = mr_sig[i]
    return sig


STRATEGIES = {
    "MA_Cross":   strat_ma_crossover,
    "MeanRevert": strat_mean_reversion,
    "Quantile":   strat_quantile,
    "RegimeCond": strat_regime_conditioned,
}


# ============================================================
# Backtester Core
# ============================================================
def backtest(df, signals, initial_cap=INITIAL_CAP,
             commission=COMMISSION, slippage=SLIPPAGE):
    close    = df["close"].values
    n        = len(close)
    cash     = initial_cap
    position = 0.0
    equity   = np.zeros(n)
    trades   = []
    entry_price_rec = 0.0

    for i in range(n):
        port_val = cash + position * close[i]
        equity[i] = max(port_val, 0.01)

        if i == 0:
            continue

        target = signals[i]
        current_pos = 1 if position > 0 else (-1 if position < 0 else 0)

        if target != current_pos:
            if position != 0:
                sell_price = close[i] * (1 - slippage * np.sign(position))
                proceeds   = position * sell_price
                cost       = abs(proceeds) * commission
                pnl        = proceeds - cost - position * entry_price_rec
                cash      += proceeds - cost
                position   = 0.0
                trades.append({"pnl": pnl})

            if target != 0 and cash > 100:
                alloc       = cash * 0.95
                entry_price = close[i] * (1 + slippage * target)
                shares      = (alloc / abs(entry_price)) * target
                cost        = abs(shares * entry_price) * commission
                cash       -= shares * entry_price + cost
                position    = shares
                entry_price_rec = entry_price

        equity[i] = cash + position * close[i]

    # Close final position
    if position != 0:
        cash += position * close[-1] * (1 - slippage * np.sign(position))
        position = 0
    equity[-1] = cash

    return equity, trades


# ============================================================
# Performance Metrics
# ============================================================
def calc_metrics(equity, df):
    returns  = np.diff(equity) / equity[:-1]
    returns  = returns[np.isfinite(returns)]
    total_r  = (equity[-1] / equity[0] - 1) * 100
    ann_r    = ((equity[-1] / equity[0]) ** (252 / max(len(equity), 1)) - 1) * 100
    vol      = float(np.std(returns) * np.sqrt(252) * 100) if len(returns) > 1 else 0
    sharpe   = float(np.mean(returns) / np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0

    peak     = np.maximum.accumulate(equity)
    dd       = (equity - peak) / peak
    max_dd   = float(dd.min() * 100)

    # Buy and hold comparison
    close    = df["close"].values
    bh_ret   = (close[-1] / close[0] - 1) * 100

    return {
        "total_return": total_r,
        "ann_return":   ann_r,
        "ann_vol":      vol,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "buy_hold":     bh_ret,
        "alpha":        total_r - bh_ret,
    }


def trade_stats(trades):
    if not trades:
        return {"n_trades": 0, "win_rate": 0, "profit_factor": 0}
    pnls    = [t.get("pnl", 0) for t in trades if "pnl" in t]
    wins    = [p for p in pnls if p > 0]
    losses  = [p for p in pnls if p < 0]
    n       = len(pnls)
    wr      = len(wins) / n * 100 if n > 0 else 0
    pf      = sum(wins) / abs(sum(losses)) if losses else float("inf")
    return {"n_trades": n, "win_rate": wr, "profit_factor": round(pf, 2)}


# ============================================================
# Plotting
# ============================================================
def plot_backtest(ticker, df, results):
    plt.style.use(PLOT_STYLE)
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.30)

    colors = {"MA_Cross": "royalblue", "MeanRevert": "darkorange",
              "Quantile": "teal", "RegimeCond": "purple"}

    # [0,0:1] Equity curves
    ax0 = fig.add_subplot(gs[0, :])
    bh  = df["close"].values / df["close"].values[0] * INITIAL_CAP
    ax0.plot(df.index, bh, color="gray", lw=1, alpha=0.6, label="Buy & Hold")
    for name, res_tuple in results.items():
        equity = res_tuple[0]
        ax0.plot(df.index, equity, color=colors.get(name, "black"),
                 lw=1.5, label=name)
    ax0.set_ylabel("Portfolio Value ($)")
    ax0.legend(fontsize=8)
    ax0.set_title(f"{ticker} — Strategy Equity Curves", fontsize=11)
    ax0.grid(alpha=0.3)

    # [1,0] Drawdown
    ax1 = fig.add_subplot(gs[1, 0])
    for name, res_tuple in results.items():
        equity = res_tuple[0]
        peak = np.maximum.accumulate(equity)
        dd   = (equity - peak) / peak * 100
        ax1.plot(df.index, dd, color=colors.get(name, "black"), lw=1, label=name)
    ax1.set_ylabel("Drawdown (%)")
    ax1.legend(fontsize=7)
    ax1.set_title("Drawdown", fontsize=10)
    ax1.grid(alpha=0.3)

    # [1,1] Returns bar chart
    ax2    = fig.add_subplot(gs[1, 1])
    names  = list(results.keys())
    rets   = [results[n][2]["total_return"] for n in names]
    bh_r   = results[names[0]][2]["buy_hold"]
    all_n  = names + ["Buy&Hold"]
    all_r  = rets + [bh_r]
    bars_c = [colors.get(n, "gray") for n in names] + ["gray"]
    y_pos  = range(len(all_n))
    ax2.barh(y_pos, all_r, color=bars_c, alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(all_n, fontsize=8)
    for i, v in enumerate(all_r):
        ax2.text(v + 0.5, i, f"{v:+.1f}%", va="center", fontsize=7)
    ax2.set_xlabel("Total Return (%)")
    ax2.set_title("Strategy Comparison", fontsize=10)
    ax2.grid(axis="x", alpha=0.3)

    # [2,0:1] Metrics table
    ax3 = fig.add_subplot(gs[2, :])
    ax3.axis("off")
    rows = []
    for name in names:
        m  = results[name][2]
        ts = results[name][3] if len(results[name]) > 3 else {}
        rows.append([
            name,
            f"{m['total_return']:+.1f}%",
            f"{m['ann_return']:+.1f}%",
            f"{m['ann_vol']:.1f}%",
            f"{m['sharpe']:.2f}",
            f"{m['max_drawdown']:.1f}%",
            f"{m['alpha']:+.1f}%",
            f"{ts.get('n_trades', '?')}",
            f"{ts.get('win_rate', 0):.0f}%",
        ])
    rows.append([
        "Buy & Hold",
        f"{bh_r:+.1f}%", "-", "-", "-", "-", "-", "-", "-",
    ])
    table = ax3.table(
        cellText=rows,
        colLabels=["Strategy", "Return", "Ann.Ret", "Ann.Vol",
                   "Sharpe", "MaxDD", "Alpha", "Trades", "Win%"],
        loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)
    ax3.set_title(f"{ticker} — Performance Metrics", fontsize=10, pad=15)

    fig.suptitle(f"{ticker} — Backtesting Dashboard", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("BACKTESTING ENGINE")
    print(f"Strategies: {', '.join(STRATEGIES.keys())}")
    print(f"Commission: {COMMISSION*100:.2f}%  Slippage: {SLIPPAGE*100:.2f}%")
    print(f"Initial Capital: ${INITIAL_CAP:,.0f}")
    print("=" * 65)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    all_summary = []

    for ticker, df in assets_data.items():
        print(f"\n{'─'*50}")
        regime_str = ""
        if REGIME_AVAILABLE:
            try:
                rid, rname, _ = detect_regime(df)
                regime_str = f"  [{rname}]"
            except Exception:
                pass
        print(f"  {ticker}   ${df['close'].iloc[-1]:.2f}{regime_str}")
        print(f"{'─'*50}")

        try:
            results = {}
            for name, strat_fn in STRATEGIES.items():
                signals = strat_fn(df)
                equity, trades = backtest(df, signals)
                metrics = calc_metrics(equity, df)
                tstats  = trade_stats(trades)

                results[name] = (equity, trades, metrics, tstats)

                alpha_str = f"{metrics['alpha']:+.1f}%"
                print(f"  {name:<12}: ret={metrics['total_return']:+.1f}%  "
                      f"sharpe={metrics['sharpe']:.2f}  "
                      f"maxDD={metrics['max_drawdown']:.1f}%  "
                      f"alpha={alpha_str}  "
                      f"trades={tstats['n_trades']}")

            bh = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
            print(f"  {'Buy&Hold':<12}: ret={bh:+.1f}%")

            best = max(results.items(), key=lambda x: x[1][2]["total_return"])
            all_summary.append({
                "Ticker": ticker,
                "Best": best[0],
                "Return%": f"{best[1][2]['total_return']:+.1f}",
                "Sharpe": f"{best[1][2]['sharpe']:.2f}",
                "MaxDD%": f"{best[1][2]['max_drawdown']:.1f}",
                "Alpha%": f"{best[1][2]['alpha']:+.1f}",
                "BuyHold%": f"{bh:+.1f}",
            })

            plot_backtest(ticker, df, results)

        except Exception as e:
            print(f"  Error: {e}")

    if all_summary:
        print("\n" + "=" * 65)
        print("BACKTESTING SUMMARY — BEST STRATEGY PER ASSET")
        print("=" * 65)
        print(pd.DataFrame(all_summary).to_string(index=False))

        strat_wins = {}
        for s in all_summary:
            b = s["Best"]
            strat_wins[b] = strat_wins.get(b, 0) + 1
        print(f"\n  Strategy win count:")
        for s, c in sorted(strat_wins.items(), key=lambda x: -x[1]):
            print(f"    {s}: {c}/{len(all_summary)} assets")

    print("\nBacktesting complete.")


if __name__ == "__main__":
    main()
