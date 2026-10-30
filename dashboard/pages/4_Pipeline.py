"""
================================================================
dashboard/pages/4_Pipeline.py — Decision Pipeline (live)
================================================================
Every stage generate_plan() (17_trade_planner.py) runs through, per
ticker, with real numbers instead of module names:

    regime gate -> volatility -> forecast -> quantile levels ->
    trend confirmation -> Monte Carlo -> ML confirmation ->
    Bayesian confirmation -> leverage -> portfolio risk cut

Deliberately shows what the model WOULD trade even when the real
account doesn't have enough margin to fill it -- direction/SL/TP/
conviction/leverage never depend on account size, only the final
"shares" figure does (see _capital_independent_plan() below). A
missing-margin account still gets the full breakdown, just with an
honest "wouldn't fill" badge instead of a hidden/blank row.

Auto-refreshes every REFRESH_SECONDS via st.fragment(run_every=...) --
only the cheap parts (live price, account equity, fill-feasibility)
actually re-run that often. The plan itself is daily-bar-based (same
note Script 30 makes about its own --loop --interval): recomputing it
faster than PLAN_CACHE_TTL doesn't get fresher signals, just burns CPU
re-running GARCH/Monte Carlo/ML fits across the whole universe.

Read-only, same as every other page here -- see _shared.py's docstring.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

from importlib import import_module

import numpy as np
import pandas as pd
import streamlit as st

from _shared import (
    get_broker, generate_plan, apply_portfolio_risk_adjustments, CAPITAL,
    snapshot_status, fetch_live_price, MIN_TRADE_NOTIONAL_FLOOR, MIN_TRADE_MARGIN_FLOOR,
    MIN_EQUITY_FLOOR, RISK_PROFILES, select_profile,
)

dl = import_module("data_loader")

st.set_page_config(page_title="Hype.bot — Decision Pipeline", layout="wide")
st.title("Decision Pipeline (live)")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN", "aggressive": "🔥 AGGRESSIVE",
    "conservative": "🛡️ CONSERVATIVE", "testnet": "🧪 TESTNET (sandbox)",
}
st.caption(
    f"{_CAPTIONS[profile]}  ·  generate_plan()'s full internal breakdown, per ticker — regime, "
    "volatility, forecast, quantile levels, trend, Monte Carlo, ML/Bayesian confirmation, "
    "leverage, and the portfolio-risk cut, using this profile's own risk tier. Shows what the "
    "model would trade even when there isn't enough margin to actually fill it."
)

REFRESH_SECONDS = 60
PLAN_CACHE_TTL = 900   # 15 min -- matches Script 30's own polling rationale


@st.cache_data(ttl=PLAN_CACHE_TTL)
def compute_pipeline(profile):
    """The whole plan is capital-INdependent except the final absolute
    'shares' figure (position_pct, the %-of-capital sizing everything
    else is expressed in, scales out cleanly) -- so this always computes
    at generate_plan's own default CAPITAL, once per profile, cached
    (cached per-profile since aggressive/conservative genuinely compute a
    different plan -- different leverage ceiling/risk-pct, not just
    different position sizing). Real-equity sizing is rescaled from
    position_pct afterward (see render() below) without ever re-running the
    expensive per-ticker analysis."""
    preset = RISK_PROFILES[profile]
    plan_kwargs = {k: v for k, v in {
        "max_risk_pct": preset["max_risk_pct"],
        "max_leverage": preset["max_leverage"],
        "max_position_pct": preset["max_position_pct"],
        "quantile_extreme_pct": preset["quantile_extreme_pct"],
    }.items() if v is not None}

    assets_data = dl.load_all_assets(period_days=dl.LOOKBACK_DAYS)
    plans, errors = [], []
    for ticker, df in assets_data.items():
        try:
            plans.append(generate_plan(ticker, df, **plan_kwargs))
        except Exception as e:
            errors.append({"ticker": ticker, "error": str(e)})

    trades = [p for p in plans if p["direction"] in ("LONG", "SHORT")]
    pre_pct = {p["ticker"]: p["position_pct"] for p in trades}
    apply_portfolio_risk_adjustments(trades, assets_data)   # mutates in place
    for p in trades:
        p["_pre_portfolio_position_pct"] = pre_pct[p["ticker"]]

    return plans, errors


def _fmt_pct(x, decimals=2):
    return f"{x*100:+.{decimals}f}%" if x is not None else "n/a"


def _executability(plan, equity, utilization_pct, utilization_ceiling):
    """Mirrors 30_live_executor.py's own gates, in the same order run_once()
    checks them (MIN_EQUITY_FLOOR -> this profile's portfolio utilization
    ceiling -> per-ticker MIN_TRADE_NOTIONAL_FLOOR -> MIN_TRADE_MARGIN_FLOOR),
    reusing its constants/presets rather than re-guessing them, so this
    badge can never say 'would fill' on a plan Script 30 would actually
    reject this cycle for this profile."""
    if equity is None:
        return "unknown", "no live account connected"
    if equity <= MIN_EQUITY_FLOOR:
        return "no", f"equity ${equity:,.2f} at/below the ${MIN_EQUITY_FLOOR:,.0f} halt floor"
    if utilization_pct is not None and utilization_pct >= utilization_ceiling:
        return "no", (f"portfolio margin utilization {utilization_pct:.1f}% >= "
                       f"{utilization_ceiling:.0f}% ceiling")
    notional = plan["position_pct"] / 100 * equity
    if notional < MIN_TRADE_NOTIONAL_FLOOR:
        return "no", f"notional ${notional:,.2f} below the ${MIN_TRADE_NOTIONAL_FLOOR:,.0f} worth-doing floor"
    margin = notional / plan["leverage"]
    if margin < MIN_TRADE_MARGIN_FLOOR:
        return "no", f"margin ${margin:,.2f} below the ${MIN_TRADE_MARGIN_FLOOR:,.0f} floor"
    return "yes", f"notional ${notional:,.2f} (margin ${margin:,.2f})"


@st.fragment(run_every=REFRESH_SECONDS)
def render():
    utilization_ceiling = RISK_PROFILES[profile]["max_portfolio_utilization_pct"]
    broker, broker_error = get_broker(profile)
    equity = None
    open_position_count = 0
    utilization_pct = None
    if broker is not None:
        try:
            equity = broker.get_equity()   # unified account: perps value reads ~$0 (2026-10-28)
            open_positions = broker.get_open_positions()
            open_position_count = len(open_positions)
            existing_margin_used = sum(p.get("margin_used", 0.0) for p in open_positions.values())
            utilization_pct = (existing_margin_used / equity * 100) if equity else None
        except Exception:
            equity = None
    elif broker_error:
        st.warning(f"No live account connected ({broker_error}) — showing signals without a fill-feasibility check.")

    plans, errors = compute_pipeline(profile)
    trades = [p for p in plans if p["direction"] in ("LONG", "SHORT")]
    no_trade = [p for p in plans if p["direction"] == "NO TRADE"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Live account equity", f"${equity:,.2f}" if equity is not None else "n/a (no config file)")
    c2.metric("Actionable signals", len(trades))
    c3.metric("Analyzed / errored", f"{len(plans)} / {len(errors)}")
    c4.metric("Open positions", open_position_count)
    c5.metric("Margin utilization", f"{utilization_pct:.1f}% / {utilization_ceiling:.0f}%"
              if utilization_pct is not None else "n/a")

    if errors:
        with st.expander(f"{len(errors)} ticker(s) failed to analyze"):
            st.dataframe(pd.DataFrame(errors), width="stretch")

    if not trades:
        st.caption("No actionable signals this cycle.")
    for plan in sorted(trades, key=lambda p: -p["conviction"]):
        ticker = plan["ticker"]
        fill_ok, fill_reason = _executability(plan, equity, utilization_pct, utilization_ceiling)
        badge = {"yes": "✅ would fill", "no": "🚫 wouldn't fill", "unknown": "❔ unknown"}[fill_ok]
        icon = ">>" if plan["direction"] == "LONG" else "<<"

        symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
        live_price = fetch_live_price(symbol) if symbol else None
        status = snapshot_status(plan, live_price)

        with st.expander(
            f"{icon} {ticker} — {plan['direction']}  "
            f"(conviction {plan['conviction']:.0%}, {badge})",
            expanded=False,
        ):
            left, right = st.columns(2)

            with left:
                st.markdown("**Regime gate** — 15_regime_detection (HMM)")
                st.write(f"{plan['regime']}  ·  trend: {plan['trend']}")

                v = plan["vol"]
                garch_txt = f"{v['garch_vol']*100:.2f}%" if v["garch_vol"] else "n/a"
                st.markdown("**Volatility** — GARCH (arch) or rolling std")
                st.write(f"daily {v['daily_vol']*100:.2f}%  ·  ann {v['ann_vol']*100:.1f}%  ·  "
                         f"GARCH {garch_txt}")

                fc_target = plan["price"] * np.exp(plan["fc_total"])
                st.markdown(f"**Forecast** — {plan['fc_source']}")
                st.write(f"{_fmt_pct(plan['fc_total'])} over 5d  ->  {fc_target:,.4g}")

                q60 = plan.get("q60") or {}
                st.markdown("**Quantile levels** — own scipy.stats fit (SL/TP support-resistance)")
                if q60:
                    shown = {q: round(px, 4) for q, px in sorted(q60.items())
                             if q in (0.10, 0.50, 0.90)}
                    st.write(shown)
                else:
                    st.write("n/a")

                mc = plan.get("mc") or {}
                st.markdown("**Monte Carlo** — 10,000-path GBM (SL2 disaster bound)")
                if mc:
                    st.write(f"VaR95 {mc['mc_var_95']:,.4g}  ·  VaR99 {mc['mc_var_99']:,.4g}  ·  "
                             f"median {mc['mc_median']:,.4g}")
                else:
                    st.write("n/a")

            with right:
                ml = plan.get("ml")
                st.markdown("**ML confirmation** — 25_ml_forecast_signal")
                if ml:
                    st.write(f"{ml['signal']}  conf={ml['confidence']:.0%}  "
                             f"recent_acc={ml.get('recent_test_acc', float('nan')):.0%}")
                else:
                    st.write("n/a")

                bd = plan.get("bayes_detect")
                st.markdown("**Bayesian confirmation** — 43_bayesian_detection_chernoff")
                if bd:
                    st.write(f"{bd['signal']}  conf={bd['confidence']:.0%}  "
                             f"P(up|x)={bd['p_up']:.0%}  prior={bd['prior_p_up']:.0%}")
                else:
                    st.write("n/a")

                lev_src = {"lqr": "LQR optimal", "rslqr": "RSLQR optimal",
                           "hinf": "H-inf optimal"}.get(plan.get("controller_method"),
                                                          plan.get("controller_method", "heuristic"))
                st.markdown(f"**Leverage** — {lev_src}")
                st.write(f"{plan['leverage']}x")

                pre_pct = plan.get("_pre_portfolio_position_pct", plan["position_pct"])
                st.markdown("**Portfolio risk** — 18_copula_risk + gross-exposure cut")
                if abs(pre_pct - plan["position_pct"]) > 0.01:
                    st.write(f"{pre_pct:.1f}% -> {plan['position_pct']:.1f}% of capital "
                             "(cut for concentration/gross exposure)")
                else:
                    st.write(f"{plan['position_pct']:.1f}% of capital — no adjustment needed")

            st.divider()
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Entry", f"{plan['entry']:,.4g}")
            m2.metric("SL1 / SL2", f"{plan['sl1']:,.4g} / {plan['sl2']:,.4g}")
            m3.metric("TP1 / TP2", f"{plan['tp1']:,.4g} / {plan['tp2']:,.4g}")
            m4.metric("R:R", f"{plan['rr']:.2f}")
            m5.metric("Live price", f"{live_price:,.4g}" if live_price is not None else "n/a")

            notional_txt = fill_reason if equity is not None else "no live account connected"
            st.caption(f"At your equity: {notional_txt}  ·  live status: {status}")

    with st.expander(f"{len(no_trade)} ticker(s) with no actionable signal this cycle"):
        if no_trade:
            st.dataframe(
                pd.DataFrame([{"Ticker": p["ticker"], "Regime": p["regime"], "Trend": p["trend"]}
                              for p in no_trade]),
                width="stretch",
            )
        else:
            st.caption("None.")


if st.button("Force recompute now (ignores the 15-min cache)"):
    compute_pipeline.clear()

render()
