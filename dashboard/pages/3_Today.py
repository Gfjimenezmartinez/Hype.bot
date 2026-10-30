"""
================================================================
dashboard/pages/3_Today.py — Today's trade plan (on demand)
================================================================
Runs Script 17's generate_plan() across the cached universe. Button-
gated rather than auto-run on every page load/rerun -- this is the one
moderately expensive call on the dashboard (data_loader's own parquet
cache has a 12h TTL, so repeat clicks within that window are cheap, but
a cold cache still means fetching every ticker's OHLCV).

Read-only: never places, cancels, or sizes-for-execution an order --
this only calls generate_plan(), the same planning function Script 30
calls before deciding whether to act on it.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

from importlib import import_module

import pandas as pd
import streamlit as st

from _shared import get_broker, generate_plan, snapshot_status, fetch_live_price, select_profile, RISK_PROFILES

dl = import_module("data_loader")

st.set_page_config(page_title="Hype.bot — Today's Plan", layout="wide")
st.title("Today's Trade Plan")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN", "aggressive": "🔥 AGGRESSIVE",
    "conservative": "🛡️ CONSERVATIVE", "testnet": "🧪 TESTNET (sandbox)",
}
st.caption(f"{_CAPTIONS[profile]}  ·  Regenerates Script 17's trade plan against the cached universe, "
           f"using this profile's own risk tier. Read-only — nothing here places an order.")

if st.button("Generate today's plan"):
    broker, broker_error = get_broker(profile)
    if broker_error:
        st.warning(f"No live account connected ({broker_error}) — sizing against generate_plan's default capital instead.")
    capital = None
    if broker is not None:
        try:
            capital = broker.get_equity()   # unified account: perps value reads ~$0 (2026-10-28)
        except Exception:
            capital = None

    # None values mean "use 17_trade_planner.py's own module constants" --
    # only pass an override when this profile actually sets one, matching
    # 30_live_executor.py's own plan_kwargs construction exactly, so this
    # page can never show a different plan than what the live executor
    # would actually act on for the same profile.
    preset = RISK_PROFILES[profile]
    plan_kwargs = {k: v for k, v in {
        "max_risk_pct": preset["max_risk_pct"],
        "max_leverage": preset["max_leverage"],
        "max_position_pct": preset["max_position_pct"],
        "quantile_extreme_pct": preset["quantile_extreme_pct"],
    }.items() if v is not None}

    with st.spinner("Loading cached OHLCV and generating plans..."):
        assets_data = dl.load_all_assets(period_days=dl.LOOKBACK_DAYS)
        rows = []
        for ticker, df in assets_data.items():
            try:
                # `is not None`, not truthiness -- a real $0 equity (no margin)
                # must still be passed through as $0, not silently swapped for
                # generate_plan's $100k default, or the sizing shown would lie
                # about what capital the plan is actually based on.
                plan = (generate_plan(ticker, df, capital=capital, **plan_kwargs) if capital is not None
                        else generate_plan(ticker, df, **plan_kwargs))
            except Exception as e:
                st.warning(f"{ticker}: plan error — {e}")
                continue
            symbol = dl.SYMBOLS.get(ticker) or dl.COMMON_SYMBOLS.get(ticker)
            live_price = fetch_live_price(symbol) if symbol else None

            # generate_plan()'s NO TRADE branch returns the string "-" for
            # entry/sl1/tp1/tp2 (vs. real floats for actionable trades) --
            # left as-is, that mixes floats and strings in one column, which
            # pandas stores as dtype=object and Streamlit's Arrow serializer
            # then can't render at all (not just display oddly). Normalize
            # to None/NaN instead so each column stays a clean float64.
            def _num(x):
                return x if isinstance(x, (int, float)) else None

            rows.append({
                "Ticker": ticker, "Direction": plan["direction"], "Conviction": plan.get("conviction"),
                "Leverage": plan.get("leverage"), "Entry": _num(plan.get("entry")),
                "SL1": _num(plan.get("sl1")), "TP1": _num(plan.get("tp1")), "TP2": _num(plan.get("tp2")),
                "Live price": live_price, "Status": snapshot_status(plan, live_price),
                "Regime": plan.get("regime"),
            })
        st.session_state["todays_plan"] = pd.DataFrame(rows)

if "todays_plan" in st.session_state:
    df = st.session_state["todays_plan"]
    actionable = df[df["Direction"].isin(["LONG", "SHORT"])]
    st.subheader(f"{len(actionable)} actionable signal(s)")
    if len(actionable):
        st.dataframe(actionable.sort_values("Conviction", ascending=False), width="stretch")
    else:
        st.caption("No actionable signals this run.")
    with st.expander("Show all tickers (including NO TRADE)"):
        st.dataframe(df, width="stretch")
else:
    st.info("Click the button above to generate today's plan.")
