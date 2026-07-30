"""
================================================================
dashboard/pages/2_Blotter.py — Live order blotter
================================================================
Every row Script 30 (30_live_executor.py) has ever logged, dry-run and
live, filterable. Read-only -- displays live_orders_log.csv, never
writes to it.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import streamlit as st

from _shared import load_live_orders, select_profile

st.set_page_config(page_title="Hype.bot — Blotter", layout="wide")
st.title("Live Order Blotter")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN", "aggressive": "🔥 AGGRESSIVE",
    "conservative": "🛡️ CONSERVATIVE", "testnet": "🧪 TESTNET (sandbox)",
}
st.caption(f"{_CAPTIONS[profile]}  ·  Every row Script 30 (`30_live_executor.py`) has ever logged — dry-run and live.")

log = load_live_orders(profile)
if log.empty:
    st.caption("No orders logged yet.")
else:
    c1, c2, c3 = st.columns(3)
    modes = sorted(log["mode"].dropna().unique())
    mode_sel = c1.multiselect("Mode", modes, default=modes)
    ticker_sel = c2.multiselect("Ticker", sorted(log["ticker"].dropna().unique()))
    status_sel = c3.multiselect("Status", sorted(log["status"].dropna().unique()))

    view = log[log["mode"].isin(mode_sel)] if mode_sel else log
    if ticker_sel:
        view = view[view["ticker"].isin(ticker_sel)]
    if status_sel:
        view = view[view["status"].isin(status_sel)]

    attention = view[view["status"].isin(["UNPROTECTED", "ERROR", "TP_FAILED"])]
    if len(attention):
        st.error(f"{len(attention)} row(s) need attention (UNPROTECTED / ERROR / TP_FAILED).")
        st.dataframe(attention.sort_values("timestamp", ascending=False), width="stretch")

    st.subheader(f"All logged rows ({len(view)})")
    st.dataframe(view.sort_values("timestamp", ascending=False), width="stretch")
