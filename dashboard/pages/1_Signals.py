"""
================================================================
dashboard/pages/1_Signals.py — Signal scoreboard
================================================================
Every number on this page comes from grading Script 29 already did --
this page only aggregates predictions_log.csv / trade_outcomes_log.csv /
pairs_outcomes_log.csv, it never re-derives correctness itself.
================================================================
"""

import os
import sys

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from _shared import load_predictions, load_trade_outcomes, load_pairs_outcomes

st.set_page_config(page_title="Hype.bot — Signals", layout="wide")
st.title("Signal Scoreboard")
st.caption(
    "Which of the suite's signals are actually earning their keep right now, "
    "not just in a one-off backtest."
)

# ── ML / Bayesian directional calls ─────────────────────────
st.subheader("Directional signal accuracy (predictions_log.csv)")
preds = load_predictions()
if preds.empty:
    st.caption("No predictions logged yet.")
else:
    graded = preds.dropna(subset=["ml_correct"]).copy()
    if graded.empty:
        st.caption("No graded calls yet — grading happens once the next bar's close is available.")
    else:
        graded["ml_correct"] = graded["ml_correct"].astype(bool)
        st.metric("Overall ML hit rate", f"{graded['ml_correct'].mean():.1%}",
                   help=f"{int(graded['ml_correct'].sum())}/{len(graded)} graded calls")

        per_ticker = (graded.groupby("ticker")["ml_correct"]
                      .agg(hit_rate="mean", n="count").sort_values("hit_rate"))
        fig = go.Figure(go.Bar(x=per_ticker["hit_rate"].values, y=per_ticker.index,
                                orientation="h", marker_color="#2a78d6"))
        fig.update_layout(title="ML signal hit rate by ticker", xaxis_tickformat=".0%",
                           height=max(220, 28 * len(per_ticker)), margin=dict(t=40, b=20))
        st.plotly_chart(fig, width="stretch")

        rolling = graded.sort_values("date")["ml_correct"].expanding().mean()
        fig2 = go.Figure(go.Scatter(y=rolling.values, mode="lines", line=dict(color="#2a78d6", width=2)))
        fig2.update_layout(title="Running ML hit rate over time (all tickers)",
                            yaxis_tickformat=".0%", height=280, margin=dict(t=40, b=20))
        st.plotly_chart(fig2, width="stretch")

    if "bayes_correct" in preds.columns:
        bayes_graded = preds.dropna(subset=["bayes_correct"]).copy()
        if len(bayes_graded):
            bayes_graded["bayes_correct"] = bayes_graded["bayes_correct"].astype(bool)
            st.metric("Overall Bayes-detect hit rate", f"{bayes_graded['bayes_correct'].mean():.1%}",
                       help=f"{int(bayes_graded['bayes_correct'].sum())}/{len(bayes_graded)} graded calls")

    if "quantile_correct" in preds.columns:
        quantile_graded = preds.dropna(subset=["quantile_correct"]).copy()
        if len(quantile_graded):
            quantile_graded["quantile_correct"] = quantile_graded["quantile_correct"].astype(bool)
            st.metric("Overall Quantile mean-reversion hit rate",
                       f"{quantile_graded['quantile_correct'].mean():.1%}",
                       help=f"{int(quantile_graded['quantile_correct'].sum())}/{len(quantile_graded)} graded calls "
                            f"-- only calls where price was at/beyond the 10th/90th percentile "
                            f"(17_trade_planner.py's Mean-Revert regime branch), not every Mean-Revert call")

# ── Paper trades (SL/TP) ─────────────────────────────────────
st.subheader("Paper trade win rate (trade_outcomes_log.csv)")
trades = load_trade_outcomes()
resolved = trades[trades["status"] != "OPEN"].copy() if not trades.empty else trades
if resolved.empty:
    st.caption("No resolved paper trades yet.")
else:
    resolved["win"] = resolved["status"].isin(["TP1_HIT", "TP2_HIT"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Resolved trades", len(resolved))
    c2.metric("Win rate", f"{resolved['win'].mean():.1%}")
    c3.metric("Avg return", f"{resolved['return_pct'].astype(float).mean():+.2%}")

    per_ticker = (resolved.groupby("ticker")["win"]
                  .agg(win_rate="mean", n="count").sort_values("win_rate"))
    fig = go.Figure(go.Bar(x=per_ticker["win_rate"].values, y=per_ticker.index,
                            orientation="h", marker_color="#2a78d6"))
    fig.update_layout(title="Paper trade win rate by ticker", xaxis_tickformat=".0%",
                       height=max(220, 28 * len(per_ticker)), margin=dict(t=40, b=20))
    st.plotly_chart(fig, width="stretch")

# ── Pairs trading ────────────────────────────────────────────
st.subheader("Pairs trading (pairs_outcomes_log.csv)")
pairs = load_pairs_outcomes()
pairs_resolved = pairs[pairs["status"] != "OPEN"].copy() if not pairs.empty else pairs
if pairs_resolved.empty:
    st.caption("No resolved pairs trades yet.")
else:
    pairs_resolved["win"] = pairs_resolved["return_pct"].astype(float) > 0
    c1, c2 = st.columns(2)
    c1.metric("Resolved pairs trades", len(pairs_resolved))
    c2.metric("Win rate", f"{pairs_resolved['win'].mean():.1%}")
    st.dataframe(pairs_resolved.sort_values("exit_date", ascending=False), width="stretch")
