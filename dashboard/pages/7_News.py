"""
================================================================
dashboard/pages/7_News.py — News & Macro Events (live)
================================================================
The "Bloomberg terminal" view (2026-08-19, explicit user request):
surfaces the two inputs macro_events.py's live-executor dampener
actually reads, side by side, instead of leaving them buried in log
lines you'd only see mid-trading-cycle --

  1. Live headlines (news_feed.py -- CoinDesk/CoinTelegraph RSS,
     ~10min cache, tagged by ticker + high-impact keyword).
  2. The scheduled calendar (macro_events.py -- FOMC 2026 + known
     crypto-policy dates).

...plus a "dampener status" strip that runs the SAME get_event_risk()
call the live executors call every cycle, against your open positions
plus a fixed watchlist, so you can see at a glance whether the bot's
next --live cycle will be trading at a raised floor/cut conviction for
a given ticker right now, and why.

Read-only, same as every other page here -- see _shared.py's
docstring. Never fetches/reruns news_feed.py's network call directly;
goes through its own get_or_refresh_cache TTL exactly like a live
executor cycle would, so this page can never show something the bot
itself wouldn't also be seeing.
================================================================
"""

import os
import sys
from datetime import datetime, timedelta

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, DASHBOARD_DIR)

from importlib import import_module

import pandas as pd
import streamlit as st

from _shared import select_profile, get_broker
import clock

macro_events = import_module("macro_events")
news_feed = import_module("news_feed")

st.set_page_config(page_title="Hype.bot — News", layout="wide")
st.title("News & macro events")
st.caption(
    "Live RSS headlines + the FOMC/crypto-policy calendar -- the same two inputs "
    "macro_events.get_event_risk() feeds into every momentum-executor entry decision. "
    "If something's flagged here, the next --live cycle is trading it at a raised "
    "score floor and cut conviction."
)

REFRESH_SECONDS = 120   # page-level refresh; underlying data is itself cached at
                         # news_feed.py's own ~10min TTL, so this just keeps the
                         # page feeling live without hammering the RSS feeds.

# Watchlist for the dampener-status strip: this account's actual current
# positions (read-only, via the profile picker) plus a fixed set of majors
# so the strip is never empty on a flat account.
_WATCHLIST_DEFAULT = ["BTC", "ETH", "SOL", "XRP", "UNI", "AVAX", "HYPE"]


@st.fragment(run_every=REFRESH_SECONDS)
def render_headlines():
    st.subheader("Live headlines")
    try:
        headlines = news_feed.get_recent_headlines()
    except Exception as e:
        st.error(f"News feed unavailable: {e}")
        return
    if not headlines:
        st.caption("No recent headlines in the cache window.")
        return

    rows = []
    for h in headlines:
        age = ""
        try:
            dt = datetime.strptime(h["pubDate"], "%a, %d %b %Y %H:%M:%S %z")
            mins = (datetime.now(dt.tzinfo) - dt).total_seconds() / 60
            age = f"{mins:.0f}m ago" if mins < 60 else f"{mins/60:.1f}h ago"
        except Exception:
            age = "?"
        rows.append({
            "When": age,
            "Source": h["source"],
            "Headline": h["title"],
            "Tickers": ", ".join(h["tickers"]) if h["tickers"] else "—",
            "High-impact": "🔴" if h["impact"] else "",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True,
                 column_config={"Headline": st.column_config.TextColumn(width="large")})


@st.fragment(run_every=REFRESH_SECONDS)
def render_dampener_strip(watchlist):
    st.subheader("Dampener status right now")
    # 2026-09-16: was datetime.now() -- naive LOCAL time -- passed DIRECTLY as
    # get_event_risk()'s as_of override below, defeating that function's own
    # already-fixed UTC default and reintroducing the exact bug it was fixed
    # for (could show the wrong dampener status by ~7h on this machine).
    now = clock.utc_now_naive()
    rows = []
    for ticker in watchlist:
        r = macro_events.get_event_risk(ticker, now)
        rows.append({
            "Ticker": ticker,
            "Dampened": "🟠 yes" if r["active"] else "🟢 no",
            "Score floor": f"+{r['score_bump']:.0f}" if r["active"] else "—",
            "Conviction": f"×{r['conviction_mult']:.2f}" if r["active"] else "—",
            "Why": r["reason"].split(" -- ")[0].split(f"({ticker}): ", 1)[-1] if r["active"] else "",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                 column_config={"Why": st.column_config.TextColumn(width="large")})


def render_calendar():
    st.subheader("Upcoming calendar")
    # 2026-09-16: was datetime.now() -- naive LOCAL time -- could show/hide
    # calendar events a day off near the UTC midnight boundary.
    today = clock.utc_now_naive().replace(hour=0, minute=0, second=0, microsecond=0)
    rows = []
    for ev in macro_events.EVENT_CALENDAR:
        end = macro_events._parse(ev["end_date"] or ev["date"])
        if end < today:
            continue   # past events don't clutter an "upcoming" list
        start = macro_events._parse(ev["date"])
        days_out = (start - today).days
        scope = "ALL" if ev["scope"] == "ALL" else ", ".join(ev["scope"])
        rows.append({
            "Date": ev["date"] + (f" – {ev['end_date']}" if ev["end_date"] else ""),
            "In": "today/ongoing" if days_out <= 0 else f"{days_out}d",
            "Event": ev["label"],
            "Kind": ev["kind"],
            "Scope": scope,
        })
    rows.sort(key=lambda r: r["Date"])
    if not rows:
        st.caption("Nothing upcoming in the calendar.")
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


profile = select_profile()
watchlist = list(_WATCHLIST_DEFAULT)
broker, broker_error = get_broker(profile)
if broker is not None:
    try:
        positions = broker.get_open_positions()
        for coin in positions:
            if coin not in watchlist:
                watchlist.append(coin)
    except Exception:
        pass   # dampener strip still works off the fixed watchlist alone

render_headlines()
st.divider()
render_dampener_strip(watchlist)
st.divider()
render_calendar()
