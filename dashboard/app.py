"""
================================================================
dashboard/app.py — Risk Desk
================================================================
Read-only quant risk view, not a trade blotter (see pages/2_Blotter.py for
the raw order log). This page answers "what's the actual risk math right
now": portfolio VaR95/VaR99 (EVT/GPD fat-tailed, not Gaussian), gross/net
exposure, realized Sharpe, drawdown, cross-position correlation, distance
to liquidation, aggregate BTC-beta exposure + hedge recommendation, and a
compact per-open-position signal readout (regime/vol/forecast/ML/Bayes) --
reusing 17_trade_planner.py's own generate_plan(), 2_extreme_value_
analysis.py's own GPD fit, and 59_beta_hedge.py's own beta calculation,
never reimplemented, so this page can never silently drift from what the
live executor (or the standalone analysis scripts) actually compute.

VaR is additive across positions (sum of each position's own GPD tail
estimate), NOT covariance-adjusted -- a real portfolio VaR would need the
same correlation matrix shown below folded into the tail estimate itself.
Additive is a conservative upper bound (ignores diversification benefit),
labeled as such rather than presented as more precise than it is.

Auto-refreshes every REFRESH_SECONDS via st.fragment(run_every=...), same
pattern as pages/4_Pipeline.py -- only the cheap parts (broker equity/
positions/liquidation price, live price) actually re-fetch that often; the
expensive part (_ticker_risk_math: OHLCV fetch + generate_plan + GPD fit)
is cached on its own RISK_MATH_CACHE_TTL and does not re-run every refresh.

See _shared.py's module docstring for the read-only constraint this whole
dashboard operates under.

Run with:
    streamlit run dashboard/app.py
================================================================
"""

import os
import sys
from importlib import import_module

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import _shared
from _shared import (get_broker, load_live_orders, summarize_live_performance, select_profile,
                      config_filenames, live_log_filename, generate_plan, gpd_var_levels,
                      fetch_live_price, compute_beta, compute_portfolio_beta_hedge)

dl = import_module("data_loader")

st.set_page_config(page_title="Hype.bot — Risk Desk", layout="wide")
st.title("Hype.bot — Risk Desk")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN — real funds",
    "aggressive": "🔥 AGGRESSIVE — real funds, higher leverage/risk tier",
    "conservative": "🛡️ CONSERVATIVE — real funds, lower leverage/risk tier",
    "testnet": "🧪 TESTNET — Hyperliquid sandbox, no real funds at risk",
}
st.caption(_CAPTIONS[profile])

REFRESH_SECONDS = 60        # matches Pipeline page's own refresh cadence -- Hyperliquid's
                             # API has already rate-limited this suite once today (429) at
                             # import time; not going faster than this without a real reason.
RISK_MATH_CACHE_TTL = 900   # 15 min -- regime/vol/ML/GPD tail don't meaningfully change
                             # faster than that; only equity/positions/price refresh every cycle.
LIQ_DISTANCE_ALERT_PCT = 15.0   # flag a position if live price is within this % of its
                                  # liquidation price -- a rough desk-level tripwire, not
                                  # tied to any existing script constant (none exists yet).


@st.cache_data(ttl=RISK_MATH_CACHE_TTL)
def _ticker_risk_math(ticker):
    """Cached per TICKER, not per profile/position -- the underlying market
    math (regime, vol, GPD tail, ML/Bayes signal) is the same regardless of
    which profile happens to hold it, so a position shared across two
    profiles' dashboards only costs one fetch+fit."""
    symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
    if symbol is None:
        return None
    df = dl.fetch_ohlcv(symbol)
    if df is None or df.empty:
        return None
    try:
        plan = generate_plan(ticker, df)
    except Exception:
        plan = None
    return {"plan": plan, "returns": df["log_return"].dropna(), "price": float(df["close"].iloc[-1])}


@st.cache_data(ttl=RISK_MATH_CACHE_TTL)
def _btc_returns():
    """BTC's own log-return history -- the market-factor proxy 59_beta_hedge.py
    regresses every other position against. Cached separately from
    _ticker_risk_math since it's fetched once per refresh regardless of how
    many (or whether any) open positions there are."""
    symbol = dl.SYMBOLS.get("BTC") or dl.COMMON_SYMBOLS.get("BTC")
    df = dl.fetch_ohlcv(symbol) if symbol else None
    return df["log_return"].dropna() if df is not None and not df.empty else None


@st.fragment(run_every=REFRESH_SECONDS)
def render():
    broker, broker_error = get_broker(profile)

    if broker is None:
        config_name, example_name = config_filenames(profile)
        if os.path.exists(os.path.join(_shared.SUITE_DIR, config_name)):
            st.error(
                f"`{config_name}` exists but the broker failed to initialize — showing "
                f"paper/signal data only. Real error: {broker_error}"
            )
        else:
            st.warning(
                f"No `{config_name}` found — showing paper/signal data only. "
                f"Copy `{example_name}` to `{config_name}` and fill in your account address "
                "to see live equity and positions here."
            )
        positions, open_orders = {}, []
        total = None
    else:
        try:
            perps = broker.get_perps_equity()
            spot = broker.get_spot_usdc_balance()
            vaults = broker.get_vault_equity()
            # The bot's own equity figure (spot + vaults, 2026-10-28): on this
            # unified account spot USDC IS the perp collateral, so adding perps
            # accountValue on top double-counted it (broker docstring: +$250).
            total = broker.get_equity()
            positions = broker.get_open_positions()
            try:
                open_orders = broker.get_open_orders()
            except Exception:
                open_orders = []
        except Exception as e:
            st.error(f"Couldn't reach Hyperliquid: {e}")
            positions, open_orders = {}, []
            perps = spot = vaults = total = None

        if total is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Perps account value", f"${perps:,.2f}")
            c2.metric("Spot USDC (collateral)", f"${spot:,.2f}")
            c3.metric("Vault equity", f"${vaults:,.2f}")
            c4.metric("Equity (bot sizes off this)", f"${total:,.2f}")
            # The old "only $X deposited as Perps margin -- transfer funds" warning
            # is gone: on a unified account perps accountValue reads ~$0 by design
            # and spot USDC collateralizes perps directly, so it always fired.

    # ── Realized-performance series, computed once, feeds both the KPI strip
    # and the Performance section further down. ──
    live_log = load_live_orders(profile)
    perf_result = summarize_live_performance(live_log)
    cum_pnl = pd.Series(dtype=float)
    sharpe = None
    max_dd_dollar = None
    if perf_result is not None:
        summary, closed, open_pos, unprotected, errors = perf_result
        if summary["n_closed"]:
            closed_sorted = closed.sort_values("exit_time").copy()
            closed_sorted["exit_date"] = pd.to_datetime(closed_sorted["exit_time"]).dt.date
            cum_pnl = closed_sorted["realized_pnl"].astype(float).cumsum()
            drawdown_series = cum_pnl - cum_pnl.cummax()
            max_dd_dollar = float(drawdown_series.min())

            # Below MIN_TRADES_FOR_SHARPE, an annualized Sharpe off a handful
            # of trades is noise dressed up as a number (e.g. 4 trades
            # produced 58.8 in testing) -- suppressed rather than shown
            # misleadingly precise.
            MIN_TRADES_FOR_SHARPE = 10
            daily_pnl = closed_sorted.groupby("exit_date")["realized_pnl"].sum().astype(float)
            if summary["n_closed"] >= MIN_TRADES_FOR_SHARPE and len(daily_pnl) >= 2 and daily_pnl.std() > 0:
                sharpe = float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(365))

    # ── Per-open-position risk math: GPD tail VaR, correlation inputs,
    # distance-to-liquidation, and a compact regime/vol/ML/Bayes readout --
    # computed once, reused across the three Risk Desk rows below. ──
    var95_total = var99_total = 0.0
    gross_exposure = net_exposure = 0.0
    corr_series = {}
    math_rows = []
    liq_alerts = []
    betas = {}
    btc_returns = _btc_returns()
    for coin, pos in positions.items():
        gross_exposure += abs(pos["position_value"])
        net_exposure += pos["position_value"] * (1 if pos["side"] == "LONG" else -1)

        symbol = dl.SYMBOLS.get(coin) or dl.COMMON_SYMBOLS.get(coin)
        live_price = fetch_live_price(symbol) if symbol else None
        liq_px = pos.get("liquidation_px")
        liq_dist_pct = None
        if live_price and liq_px:
            liq_dist_pct = abs(live_price - liq_px) / live_price * 100
            if liq_dist_pct < LIQ_DISTANCE_ALERT_PCT:
                liq_alerts.append((coin, liq_dist_pct))

        rm = _ticker_risk_math(coin)
        if rm is None or rm["plan"] is None:
            math_rows.append({"Coin": coin, "Side": pos["side"], "Regime": "n/a (fetch/plan failed)",
                               "Liq. Distance": f"{liq_dist_pct:.1f}%" if liq_dist_pct is not None else "n/a"})
            continue
        plan, returns, price = rm["plan"], rm["returns"], rm["price"]
        pv = pos["position_value"]

        # plan["gpd"] IS gpd_var_levels(returns, price) at the default
        # quantile=0.95 -- generate_plan() already computed it internally
        # (for sl2), reused here instead of re-fitting the same GPD tail a
        # second time. Only the 99% quantile needs a fresh fit.
        g95 = plan.get("gpd")
        g99 = gpd_var_levels(returns, price, quantile=0.99)
        if g95 and g99:
            if pos["side"] == "LONG":
                pct95 = max(0.0, (price - g95["gpd_down"]) / price)
                pct99 = max(0.0, (price - g99["gpd_down"]) / price)
            else:
                pct95 = max(0.0, (g95["gpd_up"] - price) / price)
                pct99 = max(0.0, (g99["gpd_up"] - price) / price)
            var95_total += pv * pct95
            var99_total += pv * pct99

        corr_series[coin] = returns.tail(90)
        betas[coin] = compute_beta(returns, btc_returns) if btc_returns is not None else None

        ml = plan.get("ml") or {}
        bd = plan.get("bayes_detect") or {}
        vol = plan.get("vol") or {}
        beta_val = betas[coin]
        math_rows.append({
            "Coin": coin, "Side": pos["side"],
            "Regime": plan.get("regime"), "Trend": plan.get("trend"),
            "Daily Vol": f"{vol['daily_vol']*100:.2f}%" if vol.get("daily_vol") is not None else "n/a",
            "Forecast 5d": f"{plan['fc_total']*100:+.2f}%" if plan.get("fc_total") is not None else "n/a",
            "ML signal": f"{ml['signal']} ({ml['confidence']:.0%})" if ml else "n/a",
            "Bayes signal": f"{bd['signal']} ({bd['confidence']:.0%})" if bd else "n/a",
            "Beta (BTC)": f"{beta_val:+.2f}" if beta_val is not None else "n/a",
            "Liq. Distance": f"{liq_dist_pct:.1f}%" if liq_dist_pct is not None else "n/a",
        })

    if liq_alerts:
        alert_txt = ", ".join(f"{coin} ({dist:.1f}%)" for coin, dist in liq_alerts)
        st.error(f"⚠️ Within {LIQ_DISTANCE_ALERT_PCT:.0f}% of liquidation: {alert_txt}")

    # ══════════════════════════════════════════════════════════════
    # Row 1 — KPI strip
    # ══════════════════════════════════════════════════════════════
    st.subheader("Portfolio risk")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("VaR 95% (EVT/GPD)", f"-${var95_total:,.2f}" if positions else "n/a")
    k2.metric("VaR 99% (EVT/GPD)", f"-${var99_total:,.2f}" if positions else "n/a")
    k3.metric("Gross exposure", f"${gross_exposure:,.2f}" if positions else "$0.00")
    k4.metric("Net exposure", f"${net_exposure:+,.2f}" if positions else "$0.00")
    k5.metric("Realized Sharpe (ann.)", f"{sharpe:.2f}" if sharpe is not None else "n/a (<10 trades)")
    k6.metric("Max drawdown",
              f"-${abs(max_dd_dollar):,.2f}" if max_dd_dollar else "$0.00" if max_dd_dollar is not None else "n/a")
    st.caption("VaR is additive across positions (each position's own EVT/GPD fat-tailed tail estimate, "
               "summed) — a conservative upper bound, NOT adjusted for the correlation shown below.")

    existing_margin_used = sum(p.get("margin_used", 0.0) for p in positions.values())
    utilization_pct = (existing_margin_used / total * 100) if total else None
    utilization_ceiling = _shared.RISK_PROFILES[profile]["max_portfolio_utilization_pct"]
    if utilization_pct is not None:
        at_cap = utilization_pct >= utilization_ceiling
        ug1, ug2 = st.columns([1, 3])
        ug1.metric("Margin utilization", f"{utilization_pct:.1f}% / {utilization_ceiling:.0f}%",
                   delta="AT CAP — new entries blocked" if at_cap else None, delta_color="inverse")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=utilization_pct, number={"suffix": "%"},
            gauge={"axis": {"range": [0, max(100, utilization_ceiling)]},
                   "bar": {"color": "#e34948" if at_cap else "#2a78d6"},
                   "threshold": {"line": {"color": "#e34948", "width": 3}, "value": utilization_ceiling},
                   "steps": [{"range": [0, utilization_ceiling], "color": "rgba(42,120,214,0.12)"},
                             {"range": [utilization_ceiling, max(100, utilization_ceiling)],
                              "color": "rgba(227,73,72,0.12)"}]}))
        fig_gauge.update_layout(height=110, margin=dict(t=10, b=10, l=20, r=20))
        ug2.plotly_chart(fig_gauge, width="stretch")

    # ══════════════════════════════════════════════════════════════
    # Row 2 — Exposure & concentration
    # ══════════════════════════════════════════════════════════════
    if positions:
        st.subheader("Exposure & concentration")
        ec1, ec2 = st.columns(2)

        exp_coins = list(positions.keys())
        exposure = [pos["position_value"] * (1 if pos["side"] == "LONG" else -1) for pos in positions.values()]
        fig_exp = go.Figure(go.Bar(
            x=exposure, y=exp_coins, orientation="h",
            marker_color=["#2a78d6" if v >= 0 else "#e34948" for v in exposure]))
        fig_exp.update_layout(title="Exposure by position ($, long +/short -)",
                               height=max(220, 32 * len(exp_coins)), margin=dict(t=40, b=20))
        ec1.plotly_chart(fig_exp, width="stretch")

        if len(corr_series) >= 2:
            corr_df = pd.DataFrame(corr_series).dropna()
            if len(corr_df) > 10:
                corr_matrix = corr_df.corr()
                fig_corr = go.Figure(go.Heatmap(
                    z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.columns,
                    colorscale="RdBu", zmid=0, zmin=-1, zmax=1, text=corr_matrix.round(2).values,
                    texttemplate="%{text}"))
                fig_corr.update_layout(title="Correlation (90d log returns, open positions)",
                                        height=max(220, 32 * len(corr_matrix)), margin=dict(t=40, b=20))
                ec2.plotly_chart(fig_corr, width="stretch")
            else:
                ec2.caption("Not enough overlapping history to compute a correlation matrix yet.")
        else:
            ec2.caption("Need 2+ open positions to compute a correlation matrix.")

    # ══════════════════════════════════════════════════════════════
    # Market-neutral hedge (BTC beta) -- 59_beta_hedge.py
    # ══════════════════════════════════════════════════════════════
    if positions:
        hedge = compute_portfolio_beta_hedge(positions, betas)
        if hedge["contributions"]:
            st.subheader("Market-neutral hedge (BTC beta)")
            hc1, hc2 = st.columns([2, 1])

            beta_coins = list(hedge["contributions"].keys())
            beta_contribs = list(hedge["contributions"].values())
            fig_beta = go.Figure(go.Bar(
                x=beta_contribs, y=beta_coins, orientation="h",
                marker_color=["#2a78d6" if v >= 0 else "#e34948" for v in beta_contribs]))
            fig_beta.update_layout(title="Dollar-beta contribution to BTC ($)",
                                    height=max(220, 32 * len(beta_coins)), margin=dict(t=40, b=20))
            hc1.plotly_chart(fig_beta, width="stretch")

            hc2.metric("Aggregate dollar-beta", f"${hedge['aggregate_dollar_beta']:+,.2f}")
            if hedge["hedge_side"] == "FLAT":
                hc2.caption("Book is already ~beta-neutral.")
            else:
                hc2.metric(f"Suggested hedge ({hedge['hedge_side']})", f"${hedge['hedge_notional']:,.2f}")
                hc2.caption("BTC-perp notional that nets aggregate dollar-beta to ~$0.")
            if hedge["skipped"]:
                hc2.caption(f"Excluded (insufficient beta history): {hedge['skipped']}")
            st.caption("Analysis only — see 59_beta_hedge.py. NOT wired into 30_live_executor.py; "
                       "placing this hedge is a separate, explicit action.")

    # ══════════════════════════════════════════════════════════════
    # Row 3 — Per-open-position math
    # ══════════════════════════════════════════════════════════════
    st.subheader("Open position math")
    if not positions:
        st.caption("No open positions.")
    else:
        st.dataframe(pd.DataFrame(math_rows), width="stretch")
        st.caption("Regime/vol/forecast/ML/Bayes are generate_plan()'s own live outputs for each open "
                   "ticker — the same function 30_live_executor.py itself calls. Liq. Distance is "
                   "|live price - liquidation price| / live price, straight from Hyperliquid's own "
                   "account state. Full stage-by-stage breakdown (Monte Carlo, quantile levels, "
                   "leverage source, portfolio-risk cut) is on the Pipeline page.")

    with st.expander("Raw broker state (positions / resting orders)"):
        if positions:
            rows = []
            for coin, pos in positions.items():
                latest = None
                if not live_log.empty and "coin" in live_log.columns:
                    # Same index-alignment bug fixed in new_listing_sniper.py's
                    # _bucket_used_usd() (2026-09-14) -- pd.Series(dtype=bool) as
                    # a fallback default doesn't align with live_log's real
                    # index, so (mask & <empty series>) silently evaluates to
                    # all-False (never matches a real open row) instead of the
                    # intended "treat as not closed" default.
                    closed_col = (live_log["closed"] if "closed" in live_log.columns
                                 else pd.Series(False, index=live_log.index))
                    match = live_log[(live_log["coin"] == coin) & (~closed_col.fillna(False))]
                    if len(match):
                        latest = match.sort_values("timestamp").iloc[-1]
                rows.append({
                    "Coin": coin, "Side": pos["side"], "Size": pos["szi"], "Entry": pos["entry_px"],
                    "Unrealized P&L": pos["unrealized_pnl"], "Liquidation Px": pos.get("liquidation_px"),
                    "SL1": latest.get("sl1") if latest is not None else None,
                    "TP1": latest.get("tp1") if latest is not None else None,
                    "TP2": latest.get("tp2") if latest is not None else None,
                    "Leverage": latest.get("leverage") if latest is not None else None,
                    "Status": latest.get("status") if latest is not None else None,
                })
            st.dataframe(pd.DataFrame(rows), width="stretch")
        else:
            st.caption("No open positions.")
        if open_orders:
            st.markdown("**Resting entry brackets (not yet filled)**")
            st.dataframe(pd.DataFrame(open_orders), width="stretch")

    # ══════════════════════════════════════════════════════════════
    # Performance — realized P&L history
    # ══════════════════════════════════════════════════════════════
    st.subheader("Realized performance")
    if perf_result is None:
        st.caption("No live trades yet — nothing to show until Script 30 runs with `--live`.")
    else:
        log_name = live_log_filename(profile)
        if summary["n_unprotected"]:
            st.error(f"{summary['n_unprotected']} UNPROTECTED row(s) in {log_name} — "
                     "check Hyperliquid directly, these may have no live stop-loss.")
        if summary["n_errors"]:
            st.warning(f"{summary['n_errors']} ERROR row(s) — entries that failed to place.")

        if summary["n_closed"]:
            c1, c2, c3 = st.columns(3)
            c1.metric("Closed trades", summary["n_closed"])
            c2.metric("Win rate", f"{summary['win_rate']:.1%}")
            c3.metric("Total realized P&L", f"${summary['total_pnl']:+,.2f}")

            drawdown_series = cum_pnl - cum_pnl.cummax()
            pc1, pc2 = st.columns(2)
            fig = go.Figure(go.Scatter(y=cum_pnl.values, mode="lines", line=dict(color="#2a78d6", width=2)))
            fig.update_layout(title="Cumulative realized P&L ($)", xaxis_title="Closed trade #",
                               yaxis_title="$", height=280, margin=dict(t=40, b=20))
            pc1.plotly_chart(fig, width="stretch")

            fig_dd = go.Figure(go.Scatter(y=drawdown_series.values, mode="lines", fill="tozeroy",
                                           line=dict(color="#e34948", width=1)))
            fig_dd.update_layout(title="Drawdown ($)", height=280, margin=dict(t=40, b=20))
            pc2.plotly_chart(fig_dd, width="stretch")

            per_ticker = closed.groupby("ticker")["realized_pnl"].sum().sort_values()
            colors = ["#e34948" if v < 0 else "#2a78d6" for v in per_ticker.values]
            fig_t = go.Figure(go.Bar(x=per_ticker.values, y=per_ticker.index, orientation="h",
                                      marker_color=colors))
            fig_t.update_layout(title="P&L by ticker ($)", height=max(220, 30 * len(per_ticker)),
                                 margin=dict(t=40, b=20))
            st.plotly_chart(fig_t, width="stretch")
        else:
            st.caption("No closed live trades yet.")

        if summary["n_open"]:
            st.caption(f"Currently open live positions: {summary['n_open']}")


render()
