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
    # News strategy highlight (2026-09-14, added the same day --enable-news
    # went live-wired) -- whale_actor/headline_title are real columns on
    # every news row but easy to miss buried among the other ~40 columns
    # meanrevert/momentum rows carry instead (swing_score, structure_level,
    # etc., all blank for news). This is a genuinely new, still-unbacktested
    # live-money surface (see 30_live_executor.py's own NEWS_* comment) --
    # worth a dedicated, legible glance before it gets lost in the general
    # table below, not a replacement for that table.
    news_rows = log[log.get("strategy", "") == "news"] if "strategy" in log.columns else log.iloc[0:0]
    if len(news_rows):
        st.warning(f"📰 {len(news_rows)} news-strategy row(s) on this profile -- unbacktested signal, "
                   f"live-wired 2026-09-14. Worth watching closely.")
        with st.expander(f"News strategy trades ({len(news_rows)})", expanded=True):
            news_cols = [c for c in ["timestamp", "ticker", "direction", "status", "conviction",
                                     "whale_actor", "headline_title", "entry_price", "sl1", "tp1",
                                     "closed", "exit_price", "realized_pnl", "detail"]
                        if c in news_rows.columns]
            st.dataframe(news_rows[news_cols].sort_values("timestamp", ascending=False),
                        width="stretch", hide_index=True,
                        column_config={"headline_title": st.column_config.TextColumn(width="large"),
                                       "detail": st.column_config.TextColumn(width="medium")})
        st.divider()

    c1, c2, c3, c4 = st.columns(4)
    modes = sorted(log["mode"].dropna().unique())
    mode_sel = c1.multiselect("Mode", modes, default=modes)
    strategies = sorted(log["strategy"].dropna().unique()) if "strategy" in log.columns else []
    strategy_sel = c2.multiselect("Strategy", strategies)
    ticker_sel = c3.multiselect("Ticker", sorted(log["ticker"].dropna().unique()))
    status_sel = c4.multiselect("Status", sorted(log["status"].dropna().unique()))

    view = log[log["mode"].isin(mode_sel)] if mode_sel else log
    if strategy_sel:
        view = view[view["strategy"].isin(strategy_sel)]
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
