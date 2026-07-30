"""
================================================================
dashboard/app.py — Overview / Risk page
================================================================
Read-only live view: account equity, open positions, and realized
performance from live_orders_log.csv. See _shared.py's module docstring
for the read-only constraint this whole dashboard operates under.

Run with:
    streamlit run dashboard/app.py
================================================================
"""

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import _shared
from _shared import get_broker, load_live_orders, summarize_live_performance, select_profile, config_filenames, live_log_filename

st.set_page_config(page_title="Hype.bot — Overview", layout="wide")
st.title("Hype.bot — Live Risk Overview")

profile = select_profile()
_CAPTIONS = {
    "main": "🟢 MAIN — real funds",
    "aggressive": "🔥 AGGRESSIVE — real funds, higher leverage/risk tier",
    "conservative": "🛡️ CONSERVATIVE — real funds, lower leverage/risk tier",
    "testnet": "🧪 TESTNET — Hyperliquid sandbox, no real funds at risk",
}
st.caption(_CAPTIONS[profile])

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
else:
    try:
        perps = broker.get_perps_equity()
        spot = broker.get_spot_usdc_balance()
        vaults = broker.get_vault_equity()
        total = perps + spot + vaults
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
        c1.metric("Perps equity (margin)", f"${perps:,.2f}")
        c2.metric("Spot USDC", f"${spot:,.2f}")
        c3.metric("Vault equity", f"${vaults:,.2f}")
        c4.metric("Combined equity", f"${total:,.2f}")

        # Same gap hyperliquid_broker.get_equity() itself warns about --
        # surfaced here as a banner instead of a print() only visible in
        # the terminal running `streamlit run`.
        if total > 0 and perps < total:
            st.warning(
                f"Combined equity is ${total:,.2f}, but only ${perps:,.2f} is actually "
                "deposited as Perps margin. An order sized off the combined total may be "
                "rejected or under-collateralized — see `transfer_funds.py`."
            )

    st.subheader("New-entry gates (30_live_executor.py)")
    n_open = len(positions)
    existing_margin_used = sum(p.get("margin_used", 0.0) for p in positions.values())
    utilization_pct = (existing_margin_used / total * 100) if total else None
    utilization_ceiling = _shared.RISK_PROFILES[profile]["max_portfolio_utilization_pct"]
    g1, g2 = st.columns(2)
    g1.metric("Open positions", n_open)
    if utilization_pct is not None:
        at_cap = utilization_pct >= utilization_ceiling
        g2.metric("Margin utilization",
                  f"{utilization_pct:.1f}% / {utilization_ceiling:.0f}%",
                  delta="AT CAP — new entries blocked" if at_cap else None, delta_color="inverse")
    else:
        g2.metric("Margin utilization", "n/a")

    st.subheader("Open positions (live, on Hyperliquid)")
    if not positions:
        st.caption("No open positions.")
    else:
        live_log = load_live_orders(profile)
        rows = []
        for coin, pos in positions.items():
            latest = None
            if not live_log.empty and "coin" in live_log.columns:
                match = live_log[(live_log["coin"] == coin)
                                  & (~live_log.get("closed", pd.Series(dtype=bool)).fillna(False))]
                if len(match):
                    latest = match.sort_values("timestamp").iloc[-1]
            # .get(), not [] -- a profile's log file can predate a schema
            # change (columns added since it was last written, e.g. `tp2`/
            # `regime`) and still be the file actually on disk for that
            # profile; unconditional [] indexing crashed this whole page
            # for any profile whose log hadn't been rewritten since (2026-07-28).
            rows.append({
                "Coin": coin, "Side": pos["side"], "Size": pos["szi"],
                "Entry": pos["entry_px"],
                "SL1": latest.get("sl1") if latest is not None else None,
                "TP1": latest.get("tp1") if latest is not None else None,
                "TP2": latest.get("tp2") if latest is not None else None,
                "Leverage": latest.get("leverage") if latest is not None else None,
                "Conviction": latest.get("conviction") if latest is not None else None,
                "Regime": latest.get("regime") if latest is not None else None,
                "Status": latest.get("status") if latest is not None else None,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch")

    if open_orders:
        st.subheader("Resting entry brackets (not yet filled)")
        st.dataframe(pd.DataFrame(open_orders), width="stretch")

st.subheader("Live trading performance (real fills only)")
live_log = load_live_orders(profile)
result = summarize_live_performance(live_log)
if result is None:
    st.caption("No live trades yet — nothing to show until Script 30 runs with `--live`.")
else:
    summary, closed, open_pos, unprotected, errors = result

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

        closed_sorted = closed.sort_values("exit_time")
        cum_pnl = closed_sorted["realized_pnl"].astype(float).cumsum()
        drawdown = cum_pnl - cum_pnl.cummax()

        fig = go.Figure(go.Scatter(y=cum_pnl.values, mode="lines",
                                    line=dict(color="#2a78d6", width=2)))
        fig.update_layout(title="Cumulative realized P&L ($)", xaxis_title="Closed trade #",
                           yaxis_title="$", height=320, margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

        fig_dd = go.Figure(go.Scatter(y=drawdown.values, mode="lines", fill="tozeroy",
                                       line=dict(color="#e34948", width=1)))
        fig_dd.update_layout(title="Drawdown ($)", height=220, margin=dict(t=40, b=20))
        st.plotly_chart(fig_dd, width="stretch")

        per_ticker = closed.groupby("ticker")["realized_pnl"].sum().sort_values()
        # Diverging blue/red -- this bar encodes polarity (profit vs loss
        # around zero), not category identity.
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
