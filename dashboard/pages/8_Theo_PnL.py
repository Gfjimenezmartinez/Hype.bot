"""
================================================================
dashboard/pages/8_Theo_PnL.py — Position theoretical-value P/L
================================================================
Per open position: exchange uPnL vs what closing NOW would realize
(walk the live L2 book for the full size, minus taker fee), plus the
resting stop/TP bracket in $ and its driftless TP-first probability.
Logic lives in position_theo.py (see its docstring).

Read-only: reads positions, frontend open orders and public L2 books;
never places, cancels, or modifies an order.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import streamlit as st

from _shared import get_broker, select_profile

import position_theo as pt

st.set_page_config(page_title="Hype.bot — Theo P/L", layout="wide")
st.title("Position Theo P/L")

profile = select_profile()
broker, err = get_broker(profile)
if broker is None:
    st.warning(f"No broker for `{profile}`: {err}")
    st.stop()

if st.button("Refresh"):
    st.rerun()

try:
    df = pt.theo_table(broker.get_open_positions(), broker.get_frontend_open_orders())
except Exception as e:
    st.error(f"Couldn't reach Hyperliquid: {e}")
    st.stop()

if df.empty:
    st.info("No open positions.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mark uPnL", f"${df.upnl_mark.sum():,.2f}")
c2.metric("Close-now value", f"${df.upnl_exit.sum():,.2f}", f"-${df.exit_cost.sum():,.2f} exit cost",
          delta_color="off")
c3.metric("If every stop fills", f"${df.to_sl.fillna(0).sum():,.2f}")
c4.metric("If every TP fills", f"${df.to_tp.fillna(0).sum():,.2f}")

no_tp = df[df.uncovered_sz > 0]
if not no_tp.empty:
    st.warning("No take-profit resting for: " + ", ".join(
        f"{r.coin} ({r.uncovered_sz:g} of {r.size:g})" for r in no_tp.itertuples()))
thin = df[~df.book_depth_ok]
if not thin.empty:
    st.error("Top-20 book levels can't absorb the full size: " + ", ".join(thin.coin))

st.dataframe(
    df.rename(columns={"upnl_mark": "uPnL mark $", "upnl_micro": "uPnL micro $", "upnl_exit": "close now $",
                       "exit_cost": "exit cost $", "to_sl": "at SL $", "to_tp": "at TP $",
                       "p_tp_first": "P(TP first)", "liq_dist_%": "liq dist %"}),
    hide_index=True, width="stretch",
    column_config={"P(TP first)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

st.caption("Close now = walk the live L2 book for the whole size, minus 0.045% taker fee. "
           "At SL / at TP assume fills at the order price minus fee (real stop fills slip further). "
           "P(TP first) is a driftless random-walk probability — under zero drift any bracket's expected "
           "value equals the current price, so it shows how lopsided the bracket is, not an edge.")
