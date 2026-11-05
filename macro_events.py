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

from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo   # stdlib (3.9+) -- DST-aware ET->UTC conversion,
                                     # not a hardcoded UTC-4/-5 offset that would be
                                     # wrong half the year
except ImportError:
    ZoneInfo = None   # fails open -- see _event_time_utc()'s own comment

import news_feed

# ============================================================
# Calendar -- update as new dates become known. Each entry:
#   date: "YYYY-MM-DD" (event start; multi-day meetings use the first day)
#   end_date: "YYYY-MM-DD" or None (single-day events)
#   label: human-readable, shows up in log lines
#   kind: "fomc" | "crypto_policy" | "token_unlock" | "econ_data" | "central_bank" | "election"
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
    # land the same day (09-15). Split into TWO single-day entries
    # (2026-09-15, changed from the original one 2-day 09-15/16 span) --
    # web-verified 2026-09-15: the actual rate decision + Summary of
    # Economic Projections release at 2:00 PM ET, press conference 2:30 PM
    # ET, are on day 2 (09-16), not day 1. _event_time_utc() only ever
    # applies `event_time_et` to an entry's own `date`, so the original
    # single 09-15/09-16 entry had no way to express "the sharp moment is
    # on the LAST day, not the first" -- meaning TIGHT_WINDOW_* never
    # applied to the actual announcement at all, only the flat whole-day
    # dampener (same gap already fixed for the CLARITY Act entry below on
    # 2026-09-14 -- this is the same fix, applied to the day-2 FOMC entry
    # it was never extended to). Day 1 keeps window_days_before=1 (the
    # original lead-in); day 2 uses window_days_before=0 since day 1's
    # window already covers the day before (09-14) -- giving day 2 its
    # own separate window_days_before=1 would just re-cover 09-15, which
    # day 1's entry already does.
    {"date": "2026-09-15", "end_date": None, "label": "FOMC meeting (day 1 of 2, no decision yet)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-09-16", "end_date": None, "label": "FOMC meeting (day 2 -- rate decision + SEP)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 0,
     "event_time_et": "14:00"},
    # 10/27-28 and 12/8-9 split the same way as 09-15/16 above (2026-10-26:
    # found while prepping for 10/28 -- the single 2-day entries carried no
    # event_time_et, so the tight window never covered the 2:00 PM ET decision).
    {"date": "2026-10-27", "end_date": None, "label": "FOMC meeting (day 1 of 2, no decision yet)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-10-28", "end_date": None, "label": "FOMC meeting (day 2 -- rate decision + press conference)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 0, "event_time_et": "14:00"},
    {"date": "2026-12-08", "end_date": None, "label": "FOMC meeting (day 1 of 2, no decision yet)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-12-09", "end_date": None, "label": "FOMC meeting (day 2 -- rate decision + SEP)",
     "kind": "fomc", "scope": "ALL", "window_days_before": 0, "event_time_et": "14:00"},

    # --- Crypto policy (as they become known) ---
    {"date": "2026-08-19", "end_date": None, "label": "White House crypto summit (CLARITY Act, strategic BTC reserve EO)",
     "kind": "crypto_policy", "scope": "ALL", "window_days_before": 2},
    {"date": "2026-09-15", "end_date": None, "label": "CLARITY Act Senate cloture vote",
     "kind": "crypto_policy", "scope": "ALL", "window_days_before": 3,
     # 2026-09-14, web-verified (see chat this was added in): a cloture
     # vote (motion to proceed, needs 60/100 -- not final passage) at
     # 2:15 PM ET on the vote's own day. `event_time_et` is optional and
     # ONLY meaningful on `date` itself -- see _event_time_utc()'s own
     # comment for why this doesn't affect the lead-in days.
     "event_time_et": "14:15"},

    # U.S. midterm election day is Nov 3 local time; keep the market-wide
    # uncertainty window through Nov 4 UTC for overnight vote counting.
    # Non-directional: uses the standard event dampener, not a long/short bias.
    {"date": "2026-11-03", "end_date": "2026-11-04",
     "label": "U.S. midterm election (results/uncertainty)",
     "kind": "election", "scope": "ALL", "window_days_before": 0},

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
    # BOJ split into two single-day entries (2026-09-16, same fix as the
    # FOMC day-1/day-2 split above and for the same reason -- event_time_et
    # only ever applies to an entry's own `date`, and the BOJ meeting's
    # actual decision/press conference lands on the SECOND day, not the
    # first). Web-verified 2026-09-16: unlike the Fed, the BOJ does not
    # publish its policy statement at a fixed clock time -- it typically
    # lands somewhere in an 11:45-13:00 JST window on day 2, with the
    # Governor's press conference at a fixed 15:30 JST afterward. Anchored
    # on the press conference (the one time that IS fixed) rather than the
    # variable statement window -- means the tight window can start a
    # couple hours AFTER the real market reaction to the statement itself
    # already began, a real limitation worth knowing about, not silently
    # assumed away. 15:30 JST -> 06:30 UTC -> 02:30 ET (JST has no DST).
    {"date": "2026-09-17", "end_date": None, "label": "Bank of Japan (BOJ) policy meeting (day 1, no decision yet)",
     "kind": "central_bank", "scope": "ALL", "window_days_before": 1},
    {"date": "2026-09-18", "end_date": None, "label": "Bank of Japan (BOJ) policy decision + Governor press conference",
     "kind": "central_bank", "scope": "ALL", "window_days_before": 0,
     "event_time_et": "02:30"},
    # BoE: web-verified 2026-09-16, published at a fixed 12:00 London time
    # (BST, UTC+1 in September) -> 11:00 UTC -> 07:00 ET.
    {"date": "2026-09-17", "end_date": None, "label": "Bank of England (BoE) MPC decision",
     "kind": "central_bank", "scope": "ALL", "window_days_before": 1,
     "event_time_et": "07:00"},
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

# Explicit, opt-in, PER-RUN override (2026-09-11, explicit user request on
# a quiet CPI day) -- lets a caller dial the dampener's strength down (or
# off) for a single run without touching the constants above, which stay
# the real, permanent default for every other day. None (default) = full
# normal strength, unchanged behavior. 1.0 = unchanged. 0.0 = dampener
# fully defanged (score_bump forced to 0, conviction_mult forced to 1.0)
# but "active"/reason/events keep reporting normally -- the caution is
# still visible in every log line, it just no longer holds anything back.
# Deliberately module-level + explicit set_dampener_strength() call (set
# from 30_live_executor.py's --macro-dampener-strength flag) rather than
# just editing SCORE_BUMP/CONVICTION_MULT directly -- this is a same-day,
# reversible dial the user has to actively reach for each time, not a
# silent, permanent weakening of a defense built for a real incident
# pattern (FOMC/CPI pump-and-dump -- see user_fomc_trading_experience
# memory) that a future session might otherwise inherit without noticing.
DAMPENER_STRENGTH_OVERRIDE = None


def set_dampener_strength(strength):
    """strength in [0.0, 1.0], or None to restore full normal strength.
    See DAMPENER_STRENGTH_OVERRIDE's own comment above."""
    global DAMPENER_STRENGTH_OVERRIDE
    if strength is not None:
        strength = max(0.0, min(1.0, float(strength)))
    DAMPENER_STRENGTH_OVERRIDE = strength


# Tight-window boost (2026-09-14, explicit user request after asking
# what TIME the CLARITY Act vote actually is): the whole-day dampener
# above treats every hour of an event's day identically, but a known,
# specific-time event (a scheduled vote, a rate decision) has its real
# resolution moment concentrated in a narrow window, not spread evenly
# across the day -- the reaction right around that moment is where the
# FOMC/CPI "pump then reversal" pattern the user keeps flagging actually
# happens. Stronger than the whole-day dampener, ONLY active within
# TIGHT_WINDOW_MINUTES of a calendar entry's own `event_time_et` (most
# entries don't have one and just get the flat whole-day dampener as
# before -- this is additive, not a replacement).
TIGHT_WINDOW_MINUTES = 90
TIGHT_WINDOW_SCORE_BUMP = 10.0
TIGHT_WINDOW_CONVICTION_MULT = 0.60


def _event_time_utc(ev: dict):
    """Converts ev["event_time_et"] (an "HH:MM" ET wall-clock time on
    ev["date"]) to a naive UTC datetime -- DST-aware via zoneinfo
    (America/New_York), not a hardcoded UTC-4/-5 offset that would be
    wrong for half the calendar. Returns None (fails open, same
    contract as every other check in this module) when the entry has
    no event_time_et, zoneinfo/tzdata isn't available, or the value is
    malformed -- a caller then just falls back to the whole-day
    dampener, never raises."""
    t = ev.get("event_time_et")
    if not t or ZoneInfo is None:
        return None
    try:
        hh, mm = (int(x) for x in t.split(":"))
        y, mo, d = (int(x) for x in ev["date"].split("-"))
        local_dt = datetime(y, mo, d, hh, mm, tzinfo=ZoneInfo("America/New_York"))
        return local_dt.astimezone(timezone.utc).replace(tzinfo=None)
    except Exception:
        return None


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
    # TIMEZONE FIX (2026-09-11, real bug found via live TCA analysis): every
    # call site in this suite was passing datetime.now() -- naive LOCAL
    # system time (this machine: Pacific, UTC-7) -- while EVENT_CALENDAR's
    # dates are meant as UTC calendar days (the standard convention for a
    # global econ-release calendar; CPI/PPI/FOMC don't happen "at local
    # midnight" anywhere). Confirmed directly: comparing a live_orders_log
    # entry's local timestamp against Hyperliquid's own (UTC) fill records
    # showed a 7h gap. That same 7h skew applied here means the dampener
    # could activate/deactivate up to 7h off the real UTC day boundary.
    # Fixed at the SOURCE (this function's own default) rather than at
    # every call site, so a caller passing nothing is correct by
    # construction -- callers were updated to stop passing datetime.now()
    # explicitly (see git history), but this default is the real fix even
    # if a future caller forgets and passes local time again... except it
    # can't: as_of is still accepted for backtest/replay callers that
    # deliberately pass a specific historical moment (already expected to
    # supply it in UTC, per this same convention).
    as_of = as_of or datetime.now(timezone.utc).replace(tzinfo=None)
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

    # Tight-window check (see TIGHT_WINDOW_MINUTES's own comment) -- only
    # ever matters on a hit whose OWN event_time_et is set; most entries
    # don't have one and this is a no-op for them. Checked against as_of
    # directly (a real UTC instant), not the day-truncated `today` used
    # for the calendar-day matching above -- this needs actual time-of-day
    # precision, that's the whole point.
    tight_hit = None
    for h in hits:
        ev_time = _event_time_utc(h)
        if ev_time is not None and abs((as_of - ev_time).total_seconds()) <= TIGHT_WINDOW_MINUTES * 60:
            tight_hit = h
            break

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

    calendar_score_bump = TIGHT_WINDOW_SCORE_BUMP if tight_hit else (SCORE_BUMP if calendar_active else 0.0)
    calendar_conviction_mult = (TIGHT_WINDOW_CONVICTION_MULT if tight_hit
                                else (CONVICTION_MULT if calendar_active else 1.0))
    score_bump = max(calendar_score_bump, live["score_bump"])
    conviction_mult = min(calendar_conviction_mult, live["conviction_mult"])

    if DAMPENER_STRENGTH_OVERRIDE is not None:
        strength = DAMPENER_STRENGTH_OVERRIDE
        score_bump = score_bump * strength
        conviction_mult = 1.0 - (1.0 - conviction_mult) * strength

    reason_parts = []
    if calendar_active:
        reason_parts.append("calendar: " + "; ".join(calendar_labels))
    if tight_hit:
        reason_parts.append(f"WITHIN {TIGHT_WINDOW_MINUTES}min of the scheduled "
                            f"{tight_hit['event_time_et']} ET {tight_hit['label']} -- extra caution")
    if live["active"]:
        reason_parts.append(live["reason"].split(" -- ")[0])   # headline summary, drop its own magnitude tail
    reason = (f"macro-event caution ({ticker}): " + " | ".join(reason_parts)
              + f" -- score floor +{score_bump:.0f}, conviction x{conviction_mult:.2f}")

    return {"active": True, "score_bump": score_bump, "conviction_mult": conviction_mult,
            "reason": reason, "events": calendar_labels + [h["title"] for h in live.get("headlines", [])]}
