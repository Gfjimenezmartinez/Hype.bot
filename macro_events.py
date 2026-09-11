"""
================================================================
Macro Events — Known-Date Catalyst Dampener (FOMC + crypto policy)
================================================================
2026-08-19: the account took real losses (see MEMORY's 2026-08-19 loss
diagnosis) holding SHORT exposure straight through a publicly-telegraphed
White House crypto summit (CLARITY Act discussion + a strategic Bitcoin
reserve executive order the day before) -- a catalyst that had been
flagged in the press three days in advance. None of the bot's signal
stacks (momentum screener, meanrevert quantile/GARCH, seasonal_bias.py)
have any concept of a scheduled macro/political catalyst at all.

This is the same risk category the user already tracks manually for
FOMC ("classic crypto pump-and-dump" -- see MEMORY). This module
generalizes that to a maintained calendar of KNOWN, DATED events --
deliberately NOT a live news feed. A live feed (polling a news API
every trading cycle) is a heavier, separate, less reliable thing this
suite has no infrastructure for (no API key, no caching contract, and
"was there breaking news in the last 3 minutes" is a much harder,
flakier question than "is today within N days of a date we already
know about"). This gives most of the same protection -- FOMC and the
handful of scheduled crypto-policy dates are exactly the events that
matter most and are known well in advance -- for a fraction of the
complexity and zero new failure modes.

Backtest case studies behind the dampener design (2026-08-19, BTC/ETH
daily closes, Binance spot -- see project_2026_fomc_calendar memory for
the numbers): FOMC day-of return has a real but thin downside skew
(n=5, BTC mean -1.5%, ETH mean -2.2%, 3-4/5 negative) -- too small to
trust as a hard directional bet, but enough to treat the day itself as
elevated-volatility/event-risk and dampen BOTH directions rather than
picking a side (unlike seasonal_bias.py's Aug/Sep dampener, which had
enough sample to justify a one-sided LONG dampener specifically).

Calendar entries are typed (fomc / crypto_policy / token_unlock /
econ_data / central_bank) with a `scope` -- "ALL" dampens every ticker,
a specific list dampens only those (e.g. a HYPE token unlock is a
HYPE-specific supply-side event, not a market-wide one).
================================================================
"""

from datetime import datetime, timedelta

import news_feed

# ============================================================
# Calendar -- update as new dates become known. Each entry:
#   date: "YYYY-MM-DD" (event start; multi-day meetings use the first day)
#   end_date: "YYYY-MM-DD" or None (single-day events)
#   label: human-readable, shows up in log lines
#   kind: "fomc" | "crypto_policy" | "token_unlock" | "econ_data" | "central_bank"
#   scope: "ALL" or a list of tickers this specifically concerns
#   window_days_before: how many days ahead of `date` the dampener starts
# ============================================================
EVENT_CALENDAR = [
    # --- FOMC 2026 (full year, confirmed 2026-08-19 -- see
    # project_2026_fomc_calendar memory) ---
    {"date": "2026-01-27", "end_date": "2026-01-28", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-03-17", "end_date": "2026-03-18", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-04-28", "end_date": "2026-04-29", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-06-16", "end_date": "2026-06-17", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-07-28", "end_date": "2026-07-29", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    # 2026-09-15/16 is a DOUBLE catalyst -- FOMC + CLARITY Act cloture vote
    # land the same day. Two calendar entries, same dates, so either one
    # matching is enough to trigger the dampener, and the log line makes
    # the stacking visible rather than silently deduping it away.
    {"date": "2026-09-15", "end_date": "2026-09-16", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-10-27", "end_date": "2026-10-28", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-12-08", "end_date": "2026-12-09", "label": "FOMC meeting", "kind": "fomc", "scope": "ALL", "window_days_before": 1},

    # --- Crypto policy (as they become known) ---
    {"date": "2026-08-19", "end_date": None, "label": "White House crypto summit (CLARITY Act, strategic BTC reserve EO)",
     "kind": "crypto_policy", "scope": "ALL", "window_days_before": 2},
    {"date": "2026-09-15", "end_date": None, "label": "CLARITY Act Senate cloture vote",
     "kind": "crypto_policy", "scope": "ALL", "window_days_before": 3},

    # --- Token unlocks (ticker-specific, supply-side pressure, bearish bias) ---
    {"date": "2026-09-06", "end_date": None, "label": "HYPE ~$589M token unlock cliff (HyperLabs)",
     "kind": "token_unlock", "scope": ["HYPE"], "window_days_before": 3},

    # --- Scheduled US/global macro data (added 2026-09-10) ---
    # User supplied a list of "upcoming events" for this same week that was
    # mostly wrong -- 7 of 9 dates collapsed onto a single day (Sep 11) by
    # whatever aggregator produced it, including claiming FOMC is Sep 11
    # when it's already correctly Sep 15-16 above (Fed's own official
    # schedule, confirmed 2026-08-19). Every date below was individually
    # re-verified via web search against the actual releasing agency
    # (BLS/BEA/Census/Fed/BOJ/BoE) on 2026-09-10 before being added --
    # do NOT trust a scraped calendar list without doing this again.
    {"date": "2026-09-10", "end_date": None, "label": "US PPI (Aug 2026) release",
     "kind": "econ_data", "scope": "ALL", "window_days_before": 0},
    {"date": "2026-09-11", "end_date": None, "label": "US CPI (Aug 2026) release",
     "kind": "econ_data", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-09-16", "end_date": None, "label": "US Retail Sales (Aug 2026) release",
     "kind": "econ_data", "scope": "ALL", "window_days_before": 0},
    {"date": "2026-09-17", "end_date": "2026-09-18", "label": "Bank of Japan (BOJ) policy meeting",
     "kind": "central_bank", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-09-17", "end_date": None, "label": "Bank of England (BoE) MPC decision",
     "kind": "central_bank", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-09-30", "end_date": None, "label": "US PCE price index (Aug 2026) + Q2 GDP third estimate",
     "kind": "econ_data", "scope": "ALL", "window_days_before": 1},
    # NFP (Aug 2026) already released 2026-09-04 -- past by the time this
    # was added, not included. This calendar needs the same monthly
    # top-up as the FOMC list: CPI/PPI/NFP/PCE/Retail Sales recur every
    # month and only these specific Sep 2026 dates are populated so far.
]

# Dampener magnitudes -- same soft-dampener shape as seasonal_bias.py
# (raise the score floor, trim conviction; never a hard block). Applied
# to BOTH directions here (see module docstring for why this differs
# from seasonal_bias's one-sided LONG dampener).
SCORE_BUMP = 6.0
CONVICTION_MULT = 0.80


def _parse(d):
    return datetime.strptime(d, "%Y-%m-%d")


def get_event_risk(ticker: str, as_of: datetime = None, include_live: bool = True) -> dict:
    """
    Returns {"active": bool, "score_bump": float, "conviction_mult": float,
    "reason": str, "events": [labels]}. `score_bump`/`conviction_mult` are
    0.0/1.0 (no-op) when inactive, so callers can always apply them
    unconditionally.

    Merges TWO sources (2026-08-19):
      1. The static EVENT_CALENDAR below (dated, scheduled -- FOMC,
         known crypto-policy votes).
      2. news_feed.py's live RSS headline check -- catches anything
         UNSCHEDULED the calendar can't (today's real example: Trump's
         live "CFTC is working to bring Hyperliquid to the U.S." quote,
         which no calendar entry predicted and which moved HYPE 11% in
         minutes).
    If both fire, this takes the MORE conservative of the two magnitudes
    (max score_bump, min conviction_mult) rather than stacking them --
    there's no basis to believe two simultaneous flags are exactly
    additive, only that "at least one real signal is active" matters.
    A news_feed failure (feed down, parse error) never blocks the
    calendar check -- that half is pure local date arithmetic and
    always available regardless of network state.

    `include_live` (default True): news_feed.py has NO concept of
    `as_of` -- it only ever checks REAL current headlines, there's no
    historical replay of "what was in the news on date X." Live
    executors should always leave this True (they call with
    as_of=now() anyway, so it's correct by construction). Any FUTURE
    backtest/case-study script that calls this with a PAST `as_of` --
    the way seasonal_bias.py and the squeeze/structure vetoes were
    validated earlier the same day -- MUST pass include_live=False, or
    every historical date will silently get contaminated with today's
    actual headlines instead of being calendar-only.
    """
    as_of = as_of or datetime.now()
    today = as_of.replace(hour=0, minute=0, second=0, microsecond=0)

    hits = []
    for ev in EVENT_CALENDAR:
        scope = ev["scope"]
        if scope != "ALL" and ticker not in scope:
            continue
        start = _parse(ev["date"]) - timedelta(days=ev["window_days_before"])
        end = _parse(ev["end_date"] or ev["date"])
        if start <= today <= end:
            hits.append(ev)

    calendar_active = bool(hits)
    calendar_labels = [h["label"] for h in hits]

    if not include_live:
        live = {"active": False, "score_bump": 0.0, "conviction_mult": 1.0, "reason": "", "headlines": []}
    else:
        try:
            live = news_feed.get_live_event_risk(ticker)
        except Exception as e:
            live = {"active": False, "score_bump": 0.0, "conviction_mult": 1.0,
                    "reason": f"live news check failed ({e})", "headlines": []}

    if not calendar_active and not live["active"]:
        return {"active": False, "score_bump": 0.0, "conviction_mult": 1.0, "reason": "", "events": []}

    score_bump = max(SCORE_BUMP if calendar_active else 0.0, live["score_bump"])
    conviction_mult = min(CONVICTION_MULT if calendar_active else 1.0, live["conviction_mult"])

    reason_parts = []
    if calendar_active:
        reason_parts.append("calendar: " + "; ".join(calendar_labels))
    if live["active"]:
        reason_parts.append(live["reason"].split(" -- ")[0])   # headline summary, drop its own magnitude tail
    reason = (f"macro-event caution ({ticker}): " + " | ".join(reason_parts)
              + f" -- score floor +{score_bump:.0f}, conviction x{conviction_mult:.2f}")

    return {"active": True, "score_bump": score_bump, "conviction_mult": conviction_mult,
            "reason": reason, "events": calendar_labels + [h["title"] for h in live.get("headlines", [])]}
