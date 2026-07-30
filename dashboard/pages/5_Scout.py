"""
================================================================
dashboard/pages/5_Scout.py — Scout (new-listing sniper) bucket view
================================================================
Read-only view of Scout's own wallet + bet log. Scout is a standalone bot
(its own config.scout.json, own process: new_listing_sniper.py --profile
scout), not one of the systematic RISK_PROFILES tiers, so it gets its own
page instead of living in the main Profile picker on the other pages --
its log is bet/trailing-stop rows, not planner-decision rows.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import pandas as pd
import streamlit as st

import _shared
from _shared import get_broker, load_scout_log, config_filenames, SCOUT_BET_SIZE_USD, SCOUT_BUCKET_CAP_USD

st.set_page_config(page_title="Hype.bot — Scout", layout="wide")
st.title("Scout — New Listing Sniper")
st.caption(f"🔭 Standalone bot, own wallet · ${SCOUT_BET_SIZE_USD:,.0f}/bet, ${SCOUT_BUCKET_CAP_USD:,.0f} total bucket cap")

broker, broker_error = get_broker("scout")

if broker is None:
    config_name, example_name = config_filenames("scout")
    if os.path.exists(os.path.join(_shared.SUITE_DIR, config_name)):
        st.error(f"`{config_name}` exists but the broker failed to initialize — showing "
                 f"bet log only. Real error: {broker_error}")
    else:
        st.warning(f"No `{config_name}` found — showing bet log only (if any). "
                   f"Copy `{example_name}` to `{config_name}` and fill in Scout's own wallet "
                   "to see live equity here.")
else:
    try:
        total = broker.get_equity()
        st.metric("Scout wallet equity", f"${total:,.2f}")
    except Exception as e:
        st.error(f"Couldn't reach Hyperliquid: {e}")

log = load_scout_log()
if log.empty:
    st.caption("No listings detected/bet on yet.")
else:
    for col in ("closed", "exit_price", "realized_pnl", "exit_time"):
        if col not in log.columns:
            log[col] = None
    open_mask = (log["status"] == "OPEN") & (~log["closed"].fillna(False).astype(bool))
    open_rows = log[open_mask]
    bucket_used = float((open_rows["size"].astype(float) * open_rows["entry_price"].astype(float)).sum()) if len(open_rows) else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Bucket used", f"${bucket_used:,.2f} / ${SCOUT_BUCKET_CAP_USD:,.0f}")
    c2.metric("Open bets", len(open_rows))
    closed_rows = log[log["closed"].fillna(False).astype(bool)]
    c3.metric("Realized P&L (closed bets)", f"${closed_rows['realized_pnl'].astype(float).sum():+,.2f}" if len(closed_rows) else "$0.00")

    st.subheader("All tracked listings")
    st.dataframe(log.sort_values("detected_at", ascending=False), width="stretch")
