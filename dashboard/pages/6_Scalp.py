"""
================================================================
dashboard/pages/6_Scalp.py — Scalp bot (54_scalp_trader.py) blotter
================================================================
Read-only view of the scalp bot's own log ({profile}_scalp_orders_log.csv).
Unlike Scout, Scalp runs against the SAME four wallets/profiles as the
systematic bot (confirmed 2026-07-30 during the scalp/main coexistence
bug investigation) -- so this page reuses select_profile()'s picker, same
as Blotter, rather than getting its own dedicated wallet like Scout does.

Never places, cancels, or sizes an order -- displays the log 54_scalp_
trader.py itself writes, nothing more.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import pandas as pd
import streamlit as st

from _shared import (load_scalp_orders, select_profile, scalp_log_filename,
                      SCALP_BET_SIZE_USD, SCALP_BUCKET_CAP_USD)

st.set_page_config(page_title="Hype.bot — Scalp", layout="wide")
st.title("Scalp Bot (54_scalp_trader.py)")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN", "aggressive": "🔥 AGGRESSIVE",
    "conservative": "🛡️ CONSERVATIVE", "testnet": "🧪 TESTNET (sandbox)",
}
st.caption(f"{_CAPTIONS[profile]}  ·  ${SCALP_BET_SIZE_USD:,.0f}/scalp, "
           f"${SCALP_BUCKET_CAP_USD:,.0f} total bucket cap  ·  "
           f"same wallet as the systematic bot on this profile — see Blotter for its trades.")

log = load_scalp_orders(profile)
if log.empty:
    st.caption(f"No scalp trades logged yet ({scalp_log_filename(profile)} not found or empty).")
else:
    for col in ("closed", "exit_price", "realized_pnl", "exit_time"):
        if col not in log.columns:
            log[col] = None
    log["closed"] = log["closed"].fillna(False).astype(bool)

    open_mask = log["status"].isin(["PENDING", "OPEN", "TP_FAILED"]) & (~log["closed"])
    open_rows = log[open_mask]
    bucket_used = float((open_rows["size"].astype(float) * open_rows["entry_price"].astype(float)).sum()) if len(open_rows) else 0.0
    closed_rows = log[log["closed"]]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bucket used", f"${bucket_used:,.2f} / ${SCALP_BUCKET_CAP_USD:,.0f}")
    c2.metric("Open scalps", len(open_rows))
    if len(closed_rows):
        pnl = closed_rows["realized_pnl"].astype(float)
        c3.metric("Closed scalps", len(closed_rows))
        c4.metric("Win rate", f"{(pnl > 0).mean():.1%}")
        st.metric("Realized P&L (closed scalps)", f"${pnl.sum():+,.2f}")
    else:
        c3.metric("Closed scalps", 0)
        c4.metric("Win rate", "n/a")

    attention = log[log["status"].isin(["TP_FAILED", "ERROR"]) & (~log["closed"])]
    if len(attention):
        st.error(f"{len(attention)} row(s) need attention (TP_FAILED / ERROR).")
        st.dataframe(attention.sort_values("timestamp", ascending=False), width="stretch")

    status_sel = st.multiselect("Status", sorted(log["status"].dropna().unique()))
    view = log[log["status"].isin(status_sel)] if status_sel else log

    st.subheader(f"All logged rows ({len(view)})")
    st.dataframe(view.sort_values("timestamp", ascending=False), width="stretch")
