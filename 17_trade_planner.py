"""
================================================================
Script 17 — Trade Planner (Manual Execution)
================================================================
Synthesizes data from across the suite to produce exact,
actionable trade parameters for each asset:

  • Direction (LONG / SHORT / NO TRADE)
  • Leverage (1x–5x based on regime + vol + conviction)
  • Entry zone
  • Stop Loss 1 (tight) & Stop Loss 2 (disaster)
  • Take Profit 1 (conservative) & Take Profit 2 (full target)
  • Position size (% of capital)
  • Risk:Reward ratio
  • Confidence score

Data sources used:
  - Regime detection (Script 15) → trade/don't-trade gate
  - GARCH volatility (Script 9 approach) → adaptive SL/TP widths
  - Quantile levels (Script 14 approach) → support/resistance
  - ARIMA forecast (Script 4 approach) → directional bias
  - Monte Carlo VaR (Script 3 approach) → disaster stop
  - Trend detection → confirmation filter
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from data_loader import load_all_assets, LOOKBACK_DAYS, DISPLAY_NAMES

try:
    from importlib import import_module as _im
    _r15 = _im("15_regime_detection")
    detect_regime = _r15.detect_regime
    REGIME_NAMES = _r15.REGIME_NAMES
    REGIME_AVAILABLE = True
except Exception:
    REGIME_AVAILABLE = False
    REGIME_NAMES = {0: "Low-Vol Trend", 1: "Mean-Revert", 2: "Crisis"}
    def detect_regime(df):
        return 1, "Mean-Revert", "MEAN-REVERT"

try:
    _r18 = _im("18_copula_risk")
    get_concentration_adjustment = _r18.get_concentration_adjustment
    COPULA_AVAILABLE = True
except Exception:
    COPULA_AVAILABLE = False

try:
    _r20 = _im("20_adaptive_forecast")
    adaptive_forecast_fn = _r20.adaptive_forecast
    ADAPTIVE_AVAILABLE = True
except Exception:
    ADAPTIVE_AVAILABLE = False

try:
    _r21 = _im("21_optimal_control")
    get_optimal_position = _r21.get_optimal_position
    CONTROL_AVAILABLE = True
except Exception:
    CONTROL_AVAILABLE = False

try:
    _r25 = _im("25_ml_forecast_signal")
    get_ml_signal = _r25.get_ml_signal
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False

from statsmodels.tsa.arima.model import ARIMA

PLOT_STYLE    = "seaborn-v0_8-darkgrid"
CAPITAL       = 100_000
RF            = 0.05
MAX_RISK_PCT  = 0.02       # max 2% of capital per trade
MAX_POSITION_PCT     = 20.0   # hard ceiling on any single position, % of capital
MAX_GROSS_EXPOSURE_PCT = 100.0  # hard ceiling on sum of all position_pct across the book
MC_PATHS      = 10_000
MC_STEPS      = 21         # ~1 month of trading days
HORIZON_DAYS  = 21


# ============================================================
# Volatility Estimation (GARCH or rolling)
# ============================================================
def estimate_volatility(returns):
    ann_vol = float(returns.std() * np.sqrt(252))
    daily_vol = float(returns.std())
    garch_vol = None

    if ARCH_AVAILABLE and len(returns) > 60:
        try:
            res = arch_model(returns * 100, mean="Constant", vol="GARCH",
                             p=1, q=1, dist="normal").fit(disp="off")
            garch_vol = float(np.sqrt(res.forecast(horizon=1)
                              .variance.iloc[-1].values[0])) / 100
        except Exception:
            pass

    current_vol = garch_vol if garch_vol else daily_vol
    return {
        "ann_vol": ann_vol,
        "daily_vol": daily_vol,
        "garch_vol": garch_vol,
        "current_vol": current_vol,
    }


# ============================================================
# Forecast — adaptive (Script 20) with ARIMA fallback
# ============================================================
def forecast_return(returns, horizon=5, df=None):
    # Try adaptive observer + MRAC first
    if ADAPTIVE_AVAILABLE and df is not None:
        try:
            result = adaptive_forecast_fn(df, horizon=horizon)
            last_price = float(df["close"].iloc[-1])
            fc_prices = result["fc_prices"]
            fc_rets = np.diff(np.log(np.concatenate([[last_price], fc_prices])))
            return float(np.sum(fc_rets)), fc_rets
        except Exception:
            pass
    # ARIMA fallback
    try:
        res = ARIMA(returns.values, order=(1, 0, 1)).fit()
        fc  = np.asarray(res.forecast(horizon))
        return float(np.sum(fc)), fc
    except Exception:
        return float(returns.mean() * horizon), np.full(horizon, returns.mean())


# ============================================================
# Quantile Levels
# ============================================================
def quantile_levels(returns, price, lookback=60):
    r = returns.iloc[-lookback:].values
    best_dist, best_params = None, None
    best_aic = np.inf
    for name, dist in [("t", stats.t), ("laplace", stats.laplace),
                       ("logistic", stats.logistic), ("norm", stats.norm)]:
        try:
            params = dist.fit(r)
            ll = float(np.sum(dist.logpdf(r, *params)))
            aic = 2 * len(params) - 2 * ll
            if aic < best_aic:
                best_aic, best_dist, best_params = aic, dist, params
        except Exception:
            continue

    levels = {}
    if best_dist:
        for q in [0.02, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98]:
            qr = float(best_dist.ppf(q, *best_params))
            levels[q] = price * np.exp(qr)
    return levels


# ============================================================
# Monte Carlo Disaster Levels
# ============================================================
def mc_var_levels(price, daily_vol, horizon=MC_STEPS, n_paths=MC_PATHS):
    dt  = 1.0
    Z   = np.random.default_rng(42).standard_normal((n_paths, horizon))
    log_ret = (RF / 252 - 0.5 * daily_vol**2) * dt + daily_vol * np.sqrt(dt) * Z
    final   = price * np.exp(np.cumsum(log_ret, axis=1)[:, -1])

    var_95  = float(np.percentile(final, 5))
    var_99  = float(np.percentile(final, 1))
    upside_95 = float(np.percentile(final, 95))
    upside_99 = float(np.percentile(final, 99))
    return {
        "mc_var_95": var_95, "mc_var_99": var_99,
        "mc_up_95": upside_95, "mc_up_99": upside_99,
        "mc_median": float(np.median(final)),
    }


# ============================================================
# Trend Detection
# ============================================================
def detect_trend(close, fast=10, slow=30):
    if len(close) < slow:
        return "NEUTRAL", 0.0
    ma_f = float(close.rolling(fast).mean().iloc[-1])
    ma_s = float(close.rolling(slow).mean().iloc[-1])
    c    = float(close.iloc[-1])
    if c > ma_f > ma_s:
        strength = (c - ma_s) / ma_s
        return "BULLISH", strength
    if c < ma_f < ma_s:
        strength = (ma_s - c) / ma_s
        return "BEARISH", strength
    return "NEUTRAL", 0.0


# ============================================================
# Leverage — LQR optimal + regime scaling
# ============================================================
def calc_leverage(regime_id, ann_vol, conviction, df=None):
    """
    Base leverage from regime + vol + conviction (always meaningful).
    LQR optimal-control signal (Script 21) acts as a secondary modulator
    reflecting the controller's directional conviction, scaled via tanh
    so it never collapses to a constant floor.
    """
    regime_cap = {0: 5.0, 1: 3.0, 2: 1.0}.get(regime_id, 1.0)
    vol_scale  = max(0.3, min(1.0, 0.30 / max(ann_vol, 0.05)))
    conv_scale = 0.5 + conviction * 0.5
    leverage   = regime_cap * vol_scale * conv_scale

    if CONTROL_AVAILABLE and df is not None:
        try:
            ctrl = get_optimal_position(df, method="lqr")
            # Raw LQR pull is tiny by construction (heavily cost-penalized);
            # tanh-squash it into a [0.7, 1.0] modulator instead of letting
            # it dominate or collapse to a useless floor.
            lqr_pull = abs(ctrl["position_frac"])
            ctrl_mod = 0.7 + 0.3 * np.tanh(lqr_pull * 200)
            leverage *= ctrl_mod
        except Exception:
            pass

    return round(max(1.0, min(leverage, 5.0)), 1)


# ============================================================
# Position Sizing
# ============================================================
def calc_position_size(capital, price, stop_pct, leverage, max_risk_pct=MAX_RISK_PCT,
                        max_position_pct=MAX_POSITION_PCT):
    risk_amount = capital * max_risk_pct
    risk_per_share = price * abs(stop_pct)
    if risk_per_share < 0.001:
        return 0.0, 0.0
    shares = risk_amount / risk_per_share
    notional = shares * price
    position_pct = notional / capital * 100

    capped_pct = min(position_pct, leverage * 100, max_position_pct)
    if position_pct > 0:
        shares *= capped_pct / position_pct

    return round(shares, 4), round(capped_pct, 1)


# ============================================================
# Core: Generate Trade Plan
# ============================================================
def generate_plan(ticker, df, capital=CAPITAL):
    price   = float(df["close"].iloc[-1])
    returns = df["log_return"].dropna()

    # 1. Regime
    regime_id, regime_name, regime_strat = detect_regime(df)

    # 2. Volatility
    vol = estimate_volatility(returns)

    # 3. Forecast (adaptive observer + MRAC → ARIMA fallback)
    fc_total, fc_daily = forecast_return(returns, horizon=5, df=df)

    # 4. Quantile levels (60-day and 20-day)
    q60 = quantile_levels(returns, price, lookback=60)
    q20 = quantile_levels(returns, price, lookback=20)

    # 5. Monte Carlo
    mc = mc_var_levels(price, vol["current_vol"])

    # 6. Trend
    trend, trend_strength = detect_trend(df["close"])

    # ── Direction Decision ──────────────────────────────────
    direction = "NO TRADE"
    conviction = 0.0

    if regime_id == 2:
        direction = "NO TRADE"
        conviction = 0.0
    elif regime_id == 0:  # trending
        if trend == "BULLISH" and fc_total > 0:
            direction = "LONG"
            conviction = min(0.3 + trend_strength * 5 + abs(fc_total) * 4, 1.0)
        elif trend == "BEARISH" and fc_total < 0:
            direction = "SHORT"
            conviction = min(0.3 + trend_strength * 5 + abs(fc_total) * 4, 1.0)
    elif regime_id == 1:  # mean-reverting
        if q60 and price <= q60.get(0.10, price * 0.95):
            direction = "LONG"
            conviction = min(0.4 + abs(price - q60[0.10]) / price * 10, 1.0)
        elif q60 and price >= q60.get(0.90, price * 1.05):
            direction = "SHORT"
            conviction = min(0.4 + abs(price - q60[0.90]) / price * 10, 1.0)
        elif fc_total > 0.005 and trend in ("BULLISH", "NEUTRAL"):
            direction = "LONG"
            conviction = min(0.2 + abs(fc_total) * 3, 0.85)
        elif fc_total < -0.005 and trend in ("BEARISH", "NEUTRAL"):
            direction = "SHORT"
            conviction = min(0.2 + abs(fc_total) * 3, 0.85)

    # ── No trade → return early ─────────────────────────────
    if direction == "NO TRADE":
        return {
            "ticker": ticker, "price": price, "direction": direction,
            "regime": regime_name, "trend": trend, "conviction": 0,
            "leverage": 1.0, "entry": "-", "sl1": "-", "sl2": "-",
            "tp1": "-", "tp2": "-", "position_pct": 0, "shares": 0,
            "rr": 0, "vol": vol, "mc": mc, "q60": q60, "q20": q20,
            "fc_total": fc_total, "ml": None,
        }

    # ── ML confirmation (Script 25) — bounded conviction modulator ──
    # Same pattern as the LQR leverage modulator below: a validated
    # secondary signal that sharpens or softens conviction, never a
    # replacement for the regime/trend/quantile decision above and
    # never enough on its own to flip a trade (+/-30% of its own
    # confidence, and conviction stays capped at 1.0).
    ml_result = None
    if ML_AVAILABLE:
        try:
            ml_result = get_ml_signal(df)
            agrees    = (ml_result["signal"] == "LONG"  and direction == "LONG") or \
                        (ml_result["signal"] == "SHORT" and direction == "SHORT")
            disagrees = (ml_result["signal"] == "LONG"  and direction == "SHORT") or \
                        (ml_result["signal"] == "SHORT" and direction == "LONG")
            if agrees:
                conviction = min(conviction * (1.0 + 0.3 * ml_result["confidence"]), 1.0)
            elif disagrees:
                conviction = conviction * (1.0 - 0.3 * ml_result["confidence"])
            # ml_result["signal"] == "FLAT" -> model itself isn't confident, no adjustment
        except Exception:
            pass

    # ── Leverage ────────────────────────────────────────────
    leverage = calc_leverage(regime_id, vol["ann_vol"], conviction, df=df)

    # ── Stop Loss & Take Profit ─────────────────────────────
    cv = vol["current_vol"]
    # TP multipliers scale with conviction: stronger setups get wider
    # profit targets, so R:R reflects actual signal strength instead of
    # being a fixed constant.
    atr_mult_sl1 = 1.5
    atr_mult_sl2 = 3.0
    atr_mult_tp1 = 1.5 + conviction * 1.5   # R:R ranges ~1.0R to ~2.0R
    atr_mult_tp2 = 3.0 + conviction * 3.0   # R:R2 ranges ~2.0R to ~4.0R

    if direction == "LONG":
        entry = price
        sl1   = price * (1 - atr_mult_sl1 * cv)
        sl2   = max(mc["mc_var_95"], price * (1 - atr_mult_sl2 * cv))
        tp1   = price * (1 + atr_mult_tp1 * cv)
        tp2   = min(q60.get(0.90, price * 1.10),
                    price * (1 + atr_mult_tp2 * cv))

        # Clamp TP to quantile resistance if lower
        if q60.get(0.75):
            tp1 = max(tp1, q60[0.75])
        if q60.get(0.95):
            tp2 = min(tp2, q60[0.95]) if q60[0.95] > tp1 else tp2

        # Clamp SL to quantile support if higher
        if q20.get(0.05):
            sl2 = max(sl2, q20[0.05])

    else:  # SHORT
        entry = price
        sl1   = price * (1 + atr_mult_sl1 * cv)
        sl2   = min(mc["mc_up_95"], price * (1 + atr_mult_sl2 * cv))
        tp1   = price * (1 - atr_mult_tp1 * cv)
        tp2   = max(q60.get(0.10, price * 0.90),
                    price * (1 - atr_mult_tp2 * cv))

        if q60.get(0.25):
            tp1 = min(tp1, q60[0.25])
        if q60.get(0.05):
            tp2 = max(tp2, q60[0.05]) if q60[0.05] < tp1 else tp2

        if q20.get(0.95):
            sl2 = min(sl2, q20[0.95])

    # ── Position Sizing ─────────────────────────────────────
    stop_pct = abs(entry - sl1) / entry
    shares, position_pct = calc_position_size(capital, price, stop_pct, leverage)

    # ── Risk:Reward ─────────────────────────────────────────
    risk   = abs(entry - sl1)
    reward = abs(tp1 - entry)
    rr     = round(reward / risk, 2) if risk > 0.001 else 0.0

    return {
        "ticker": ticker, "price": price, "direction": direction,
        "regime": regime_name, "trend": trend,
        "conviction": round(conviction, 2),
        "leverage": leverage,
        "entry": round(entry, 2),
        "sl1": round(sl1, 2), "sl2": round(sl2, 2),
        "tp1": round(tp1, 2), "tp2": round(tp2, 2),
        "position_pct": position_pct, "shares": shares,
        "rr": rr,
        "vol": vol, "mc": mc, "q60": q60, "q20": q20,
        "fc_total": fc_total, "ml": ml_result,
    }


# ============================================================
# Display
# ============================================================
def print_plan(plan):
    t = plan["ticker"]
    d = plan["direction"]

    icon = {"LONG": ">>", "SHORT": "<<", "NO TRADE": "--"}.get(d, "--")
    print(f"\n{'='*60}")
    print(f"  {icon}  {t}  |  {d}  |  ${plan['price']:,.2f}")
    print(f"{'='*60}")
    print(f"  Regime:     {plan['regime']}")
    print(f"  Trend:      {plan['trend']}")
    print(f"  Conviction: {plan['conviction']:.0%}")
    print(f"  5d Forecast:{plan['fc_total']:+.4f} ({plan['fc_total']*100:+.2f}%)")
    fc_src = "Adaptive (Kalman+MRAC)" if ADAPTIVE_AVAILABLE else "ARIMA fallback"
    lev_src = "LQR optimal" if CONTROL_AVAILABLE else "heuristic"
    print(f"  Sources:    forecast={fc_src}  leverage={lev_src}")
    ml = plan.get("ml")
    if ml:
        print(f"  ML confirm: {ml['signal']}  (conf={ml['confidence']:.0%}, "
              f"recent_acc={ml['recent_test_acc']:.0%})")

    if d == "NO TRADE":
        print(f"  Action:     STAY OUT — regime/conditions unfavorable")
        v = plan["vol"]
        print(f"  Vol:        daily={v['daily_vol']*100:.2f}%  ann={v['ann_vol']*100:.1f}%"
              f"  garch={'%.2f%%' % (v['garch_vol']*100) if v['garch_vol'] else 'N/A'}")
        return

    print(f"  {'─'*56}")
    print(f"  Leverage:   {plan['leverage']}x")
    print(f"  Entry:      ${plan['entry']:>12,.2f}")
    print(f"  Stop Loss 1:${plan['sl1']:>12,.2f}  ({abs(plan['entry']-plan['sl1'])/plan['entry']*100:>+.2f}%)")
    print(f"  Stop Loss 2:${plan['sl2']:>12,.2f}  ({abs(plan['entry']-plan['sl2'])/plan['entry']*100:>+.2f}%)")
    print(f"  Take Profit1:${plan['tp1']:>11,.2f}  ({abs(plan['tp1']-plan['entry'])/plan['entry']*100:>+.2f}%)")
    print(f"  Take Profit2:${plan['tp2']:>11,.2f}  ({abs(plan['tp2']-plan['entry'])/plan['entry']*100:>+.2f}%)")
    print(f"  {'─'*56}")
    print(f"  Risk:Reward: {plan['rr']}R")
    print(f"  Position:    {plan['position_pct']:.1f}% of capital  ({plan['shares']:.4f} shares)")
    print(f"  Max Risk:    ${CAPITAL * MAX_RISK_PCT:,.0f} ({MAX_RISK_PCT*100:.0f}% of ${CAPITAL:,.0f})")

    v = plan["vol"]
    print(f"  Vol:         daily={v['daily_vol']*100:.2f}%  ann={v['ann_vol']*100:.1f}%"
          f"  garch={'%.2f%%' % (v['garch_vol']*100) if v['garch_vol'] else 'N/A'}")

    mc = plan["mc"]
    print(f"  MC 21d:      95%ile=${mc['mc_var_95']:,.2f}–${mc['mc_up_95']:,.2f}"
          f"  median=${mc['mc_median']:,.2f}")


def plot_plan(plan):
    if plan["direction"] == "NO TRADE":
        return

    plt.style.use(PLOT_STYLE)
    fig, ax = plt.subplots(figsize=(10, 4))
    t  = plan["ticker"]
    p  = plan["price"]
    d  = plan["direction"]

    levels = [
        ("SL2",  plan["sl2"], "#B71C1C", "--"),
        ("SL1",  plan["sl1"], "#F44336", "-"),
        ("Entry", plan["entry"], "white", "-"),
        ("TP1",  plan["tp1"], "#4CAF50", "-"),
        ("TP2",  plan["tp2"], "#1B5E20", "--"),
    ]
    if d == "SHORT":
        levels = levels[::-1]

    y_vals = [l[1] for l in levels]
    y_min, y_max = min(y_vals) * 0.995, max(y_vals) * 1.005

    for label, val, color, ls in levels:
        ax.axhline(val, color=color, linestyle=ls, lw=2, alpha=0.8)
        side = y_max if val > p else y_min
        ax.text(0.02, val, f"  {label}: ${val:,.2f}", transform=ax.get_yaxis_transform(),
                va="bottom" if val < p else "top", fontsize=9, fontweight="bold", color=color)

    # Fill zones
    ax.axhspan(plan["sl1"], plan["entry"], alpha=0.08, color="red")
    ax.axhspan(plan["entry"], plan["tp1"], alpha=0.08, color="green")

    mc = plan["mc"]
    ax.axhspan(mc["mc_var_95"], mc["mc_up_95"], alpha=0.04, color="blue",
               label=f"MC 95% range")

    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_ylabel("Price ($)", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{t}  |  {d} {plan['leverage']}x  |  "
                 f"R:R={plan['rr']}  |  Conv={plan['conviction']:.0%}  |  "
                 f"{plan['regime']}", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("  TRADE PLANNER — MANUAL EXECUTION SHEET")
    print(f"  Capital: ${CAPITAL:,.0f}  |  Max Risk/Trade: {MAX_RISK_PCT*100:.0f}%")
    print(f"  Horizon: {HORIZON_DAYS}d  |  MC Paths: {MC_PATHS:,}")
    print("=" * 60)

    assets_data = load_all_assets(period_days=LOOKBACK_DAYS)
    plans = []

    for ticker, df in assets_data.items():
        try:
            plan = generate_plan(ticker, df)
            plans.append(plan)
            print_plan(plan)
            plot_plan(plan)
        except Exception as e:
            print(f"\n  {ticker}: Error — {e}")

    # ── Summary Table ───────────────────────────────────────
    trades   = [p for p in plans if p["direction"] != "NO TRADE"]
    no_trade = [p for p in plans if p["direction"] == "NO TRADE"]

    # ── Gross Exposure Cap ───────────────────────────────────
    # Per-position sizing is risk-based (2% risk per trade) with no
    # awareness of how many other trades are open simultaneously, so the
    # book-wide sum can exceed 100% of capital. Scale every position down
    # proportionally so the total never exceeds the gross cap.
    raw_total_alloc = sum(p["position_pct"] for p in trades)
    if raw_total_alloc > MAX_GROSS_EXPOSURE_PCT:
        gross_scale = MAX_GROSS_EXPOSURE_PCT / raw_total_alloc
        for p in trades:
            p["position_pct"] *= gross_scale
            p["shares"] *= gross_scale
        print(f"\n  !! GROSS EXPOSURE {raw_total_alloc:.1f}% exceeds "
              f"{MAX_GROSS_EXPOSURE_PCT:.0f}% cap — scaling all positions "
              f"by {gross_scale:.2f}x")

    print(f"\n\n{'='*60}")
    print("  TRADE SHEET SUMMARY")
    print(f"{'='*60}")

    if trades:
        print(f"\n  ACTIONABLE ({len(trades)} assets):")
        print(f"  {'Ticker':<10} {'Dir':<6} {'Lev':>4} {'Entry':>12} "
              f"{'SL1':>12} {'TP1':>12} {'R:R':>5} {'Conv':>5} {'Pos%':>6}")
        print(f"  {'─'*78}")
        for p in sorted(trades, key=lambda x: -x["conviction"]):
            print(f"  {p['ticker']:<10} {p['direction']:<6} {p['leverage']:>3.0f}x "
                  f"${p['entry']:>10,.2f} ${p['sl1']:>10,.2f} "
                  f"${p['tp1']:>10,.2f} {p['rr']:>4.1f}R "
                  f"{p['conviction']:>4.0%} {p['position_pct']:>5.1f}%")

    if no_trade:
        print(f"\n  NO TRADE ({len(no_trade)} assets): "
              f"{', '.join(p['ticker'] for p in no_trade)}")

    total_alloc = sum(p["position_pct"] for p in trades)
    print(f"\n  Total allocation: {total_alloc:.1f}% of capital")
    print(f"  Remaining cash:  {max(0, 100 - total_alloc):.1f}%")
    print(f"  Gross cap:       {MAX_GROSS_EXPOSURE_PCT:.0f}%  |  "
          f"Per-position cap: {MAX_POSITION_PCT:.0f}%")

    # ── Copula Concentration Risk ──────────────────────────
    if COPULA_AVAILABLE and trades:
        print(f"\n  {'─'*56}")
        print(f"  CONCENTRATION RISK CHECK (Copula Tail Dependence)")
        print(f"  {'─'*56}")
        try:
            positions = [(p["ticker"], p["direction"], p["position_pct"])
                         for p in trades]
            risk_mult, pair_risks = get_concentration_adjustment(
                assets_data, positions)
            print(f"  Risk multiplier: {risk_mult:.2f}x")
            if risk_mult > 1.3:
                adj_factor = 1.0 / risk_mult
                print(f"  !! CONCENTRATED — reduce all positions by {(1-adj_factor)*100:.0f}%")
                for p in trades:
                    p["position_pct"] *= adj_factor
                    p["shares"] *= adj_factor
                adjusted_alloc = sum(p["position_pct"] for p in trades)
                print(f"  Adjusted allocation: {adjusted_alloc:.1f}% of capital")
            else:
                print(f"  Concentration OK — no adjustment needed.")
            if pair_risks:
                print(f"  Correlated pairs (tail dep > 15%):")
                for pair, td in sorted(pair_risks.items(), key=lambda x: -x[1]):
                    print(f"    {pair}: {td:.3f}")
        except Exception as e:
            print(f"  Copula check failed: {e}")

    print("\nTrade planner complete.")


if __name__ == "__main__":
    main()
