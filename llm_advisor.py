"""
================================================================
LLM Advisor — Claude-based contextual review of proposed entries
================================================================
2026-09-11, explicit user request after researching AI-Trader (the
multi-agent-LLM crypto trading repo). Built the SAFE version of that
idea, not a copy of it: AI-Trader's own documentation discloses NO
enforced risk mechanism outside the LLM's own judgment (checked
directly against its repo/docs -- see the chat this was built in). This
module is deliberately NOT that. It never places an order, never
bypasses any existing gate (loss-streak guard, cooldown period, spread
filter, drawdown kill switches, Kelly-fraction cap -- all still apply,
completely untouched), and never independently decides anything. It is
ONE MORE conviction-adjustment input feeding the SAME pipeline
news_feed.py / macro_events.py's dampeners already feed -- same
"advisory, not authority" role, same {"active"/conviction_mult"/"reason"}-
shaped contract, just backed by an LLM call instead of a keyword match.

Deliberately called ONLY for a ticker that has ALREADY cleared every
deterministic screen and is genuinely about to be entered -- one call
per real decision point per cycle (typically 0-2 candidates per cycle
per this account's own live output), not one per scanned ticker.

Requires ANTHROPIC_API_KEY in .env. Fails open -- returns a no-op
multiplier -- on a missing key, any API error, or a malformed response.
An LLM call breaking a real trade decision would be a categorically
worse failure mode than simply not getting the extra opinion this cycle.

2026-09-11 API-usage audit (before going live, explicit user request --
checked this file against the actual claude-api skill reference, not
just "does it work"): three real gaps found and fixed here.
  1. NO PROMPT CACHING -- the full instructional framing was re-sent and
     re-billed in full on every single call, even though it's identical
     every time (only ticker/direction/context vary). Split into a static
     `system` block with cache_control, correctly excluding ticker/
     direction/context (those live in the per-call user message instead --
     necessary for the block to be cacheable at all).
     CORRECTION (2026-09-11, found auditing 50 real calls that all showed
     zero cache_read/cache_write tokens): this does NOT actually save
     anything at the current size, and the "matters even at this account's
     low volume" claim above was wrong. Measured directly via Anthropic's
     free count_tokens endpoint: the cacheable prefix (system + tool
     schema) is 868 tokens -- below the 1,024-token minimum Claude
     Sonnet/Opus require before caching activates AT ALL. This isn't a
     timing issue (calls too far apart to hit the 5-min cache window) --
     it's structural: a block this small can never be cached regardless of
     call frequency. Left the cache_control marking in place (harmless,
     zero cost even when it can't activate) rather than ripping it out --
     it becomes a real, working optimization for free the moment this
     grows past ~1,024 tokens, e.g. if a second advisory lens is added and
     shares this same static system block.
  2. FREE-TEXT JSON VIA REGEX -- fragile, could plausibly fail to parse a
     well-formed but slightly-off-format answer even though the model
     "did its job" (before falling back to no-op, this suite's overall
     fail-open contract stays true, but that's a wasted call/opinion).
     Replaced with a forced tool call + strict:true JSON-schema
     validation -- the response IS the parsed structure, no regex, no
     parse-failure path left to trigger.
  3. NO USAGE VISIBILITY -- there was no way to see the actual dollar
     burn rate against the $5 trial credit without checking the Anthropic
     console. Now logs every call's real token usage (+ an estimated $
     cost from this file's own PRICING table) to llm_advisor_usage_log.csv.

SECOND LENS (2026-09-11): get_llm_bear_case_check() -- a deliberately
adversarial second opinion, not another vote in the same direction as
get_llm_conviction_adjustment(). That function's own system prompt already
allows a "caution" read, but it's framed as one open-ended judgment call;
asking the SAME call to also play devil's advocate risks blending a
supportive read and a critical one into one softened answer instead of
truly stress-testing the trade. This is a SEPARATE call, explicitly
instructed to construct the single strongest concrete argument AGAINST the
trade and grade how real it is -- structurally forced skepticism, not
another "vote in favor with occasional doubt."

Deliberately ONE-SIDED: can only ever DAMPEN conviction (1.0 = found
nothing real, same as -- but never below -- MIN_MULT), never boost it. A
skeptic finding nothing wrong is "no news," not "good news" -- boosting on
an absence of objections would let a lazy or empty bear case accidentally
count as support, exactly the kind of manufactured signal both lenses'
prompts explicitly warn against.

Both lenses now share ONE static, cacheable prefix (same SYSTEM_PROMPT,
BOTH tool schemas passed on every call, `tool_choice` picks which one
actually fires per call) rather than two separately-small system blocks --
this is what pushes the cacheable portion past the 1,024-token minimum
documented above, so caching finally activates for real instead of being a
no-op. Combining them into ONE call instead of two was considered and
rejected: asking one turn to both support AND attack the same trade risks
the same anchoring/blending problem a single combined judgment already
has -- two separate turns (still one shared cache entry) keep the
adversarial framing genuinely isolated while still fixing the caching gap.

Merge with the first lens: min(conviction_mult, bear_case_mult) -- most
conservative wins, same "don't stack independent opinions as if additive"
principle macro_events.py already uses to merge its own calendar + live-
news checks, not a multiplicative stack of two independent LLM judgments.
================================================================
"""

import os
import csv
import time
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Model tier split (2026-09-14, inspired by TradingAgents' deep_think_llm/
# quick_think_llm pattern after the user asked to look at open-source LLM-
# trading repos for ideas -- see chat this was added in). Real usage data
# was the actual trigger, not just copying the pattern: "conviction" and
# "bear_case" fire far more often (2,786 real calls in <4 days -- 1,418 +
# 1,368 -- vs 2 for "autonomous") and both are narrow, structured tool-call
# classifications with a small bounded output (a mult/strength enum + a
# short reasoning string) -- not the kind of open-ended judgment that
# needs the top-tier model. "autonomous" is the rare, high-stakes
# exception: deciding to open a BRAND-NEW position off a raw headline with
# NO deterministic screen behind it at all (see get_llm_autonomous_
# headline_read's own docstring) -- that one keeps the strongest model.
# Opus-5 is 5x Haiku 4.5's price on both input and output (see PRICING
# below) -- this directly explains a real, measured $7.85/day cost spike
# that traced back to every call, regardless of kind, running on Opus-5.
# Separate env vars (not one) so either tier can be overridden independently.
QUICK_MODEL = os.environ.get("LLM_ADVISOR_QUICK_MODEL", "claude-haiku-5-5")   # 2026-10-23: was the dated
                                    # Haiku 4.5 ID; current Haiku is 10x cheaper ($0.10/$0.50 per 1M)
DEEP_MODEL = os.environ.get("LLM_ADVISOR_MODEL", "claude-opus-5")   # env var name kept from before this split, for backward compat
MODEL_BY_CALL_KIND = {
    "conviction": QUICK_MODEL,
    "bear_case": QUICK_MODEL,
    "autonomous": DEEP_MODEL,
}
# NOTE on prompt caching (see module docstring's caching sections): Anthropic's
# server-side cache is scoped per-model, so this split does NOT break caching
# for the high-volume pair -- conviction and bear_case both run on QUICK_MODEL
# and still share one cache lineage with each other, exactly as before.
# autonomous now has its own separate (Opus-5) cache lineage instead of
# sharing with the other two, but at ~2 calls total that was never where the
# caching benefit came from anyway.

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
USAGE_LOG_PATH = os.path.join(SUITE_DIR, "llm_advisor_usage_log.csv")

# Daily cost guardrail (2026-09-14, defense-in-depth on top of the model-
# tier split above) -- that fix addresses the KNOWN cost driver (every
# call running on the expensive model); this addresses the UNKNOWN one --
# some future bug causing runaway call volume regardless of which model
# it's billed against. $10/day default sits comfortably above real
# measured usage even at the OLD, pre-split all-Sonnet-5 cost ($7.85 on
# the single heaviest day logged) and well above the expected post-split
# cost (conviction/bear_case now on Haiku, roughly half that), while
# still catching a genuine 2-3x+ blowup rather than silently re-running
# the exact cost spike that started this. 0 or negative disables the
# check entirely (unlimited spend, the behavior before this existed).
# Env override, same pattern as QUICK_MODEL/DEEP_MODEL above.
DAILY_COST_BUDGET_USD = float(os.environ.get("LLM_ADVISOR_DAILY_BUDGET_USD", "10.00"))
_daily_cost_cache = {"date": None, "total": 0.0, "checked_at": 0.0}
_DAILY_COST_CHECK_TTL_SECONDS = 60.0   # re-reads the usage log at most once a minute --


def _todays_cost_so_far() -> float:
    """Best-effort running total of today's (UTC) LLM spend, summed from
    USAGE_LOG_PATH's own est_cost_usd column -- reads the persistent log
    rather than an in-process counter specifically because this suite is
    normally run single-cycle-per-invocation (see this repo's own "No
    --loop on live runs" convention), so a per-process counter would
    reset every cycle and never actually accumulate a real daily total.
    Cached for _DAILY_COST_CHECK_TTL_SECONDS so a burst of calls within
    one cycle doesn't re-read/re-sum the whole file per call. Returns
    0.0 on any read failure -- fails OPEN, exactly like every other check
    in this module: a wrong answer here must never itself be the reason
    a trade decision loses its LLM opinion, so the guardrail this feeds
    only ever ERRS TOWARD allowing calls, never toward silently blocking
    them on a bug in the accounting itself."""
    today = datetime.now(timezone.utc).date().isoformat()
    now = time.time()
    if (_daily_cost_cache["date"] == today
            and now - _daily_cost_cache["checked_at"] < _DAILY_COST_CHECK_TTL_SECONDS):
        return _daily_cost_cache["total"]
    total = 0.0
    try:
        if os.path.exists(USAGE_LOG_PATH):
            with open(USAGE_LOG_PATH, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if (row.get("timestamp") or "").startswith(today):
                        try:
                            total += float(row.get("est_cost_usd") or 0)
                        except ValueError:
                            pass
    except Exception:
        total = 0.0
    _daily_cost_cache["date"] = today
    _daily_cost_cache["total"] = total
    _daily_cost_cache["checked_at"] = now
    return total

# $/1M tokens (input, output, cache_write, cache_read) -- cached 2026-09-11
# from the claude-api skill's own pricing table. Only the models this file
# is actually likely to be pointed at; an unlisted model just logs $0.00
# rather than crashing (cost estimate, not a billing source of truth --
# the Anthropic console is that).
PRICING = {
    "claude-opus-5":   {"in": 5.00, "out": 25.00, "cache_write": 6.25, "cache_read": 0.50},
    "claude-sonnet-5": {"in": 2.00, "out": 10.00, "cache_write": 2.50, "cache_read": 0.20},
    # BUG FIXED 2026-09-14 (found auditing this module for dead/stale LLM code):
    # the real, billable model ID is "claude-haiku-4-5-20251001" (date-suffixed --
    # unlike opus-5/sonnet-5, which aren't), not the bare "claude-haiku-4-5" this
    # key used to be. Since PRICING.get(model, {...zeros...}) in _log_usage()
    # fails open to an all-zero estimate on a miss (model was the global
    # LLM_MODEL constant at the time this was found; now the per-call model
    # from MODEL_BY_CALL_KIND -- same lookup, same failure mode either way),
    # LLM_ADVISOR_MODEL ever actually being set to the real haiku ID would
    # have silently logged every call's cost as $0.00 --
    # never crashed, just wrong, exactly the kind of failure this module's own
    # usage-log feature exists to prevent. Kept the bare alias too in case a
    # future/different invocation convention uses it.
    "claude-haiku-4-5-20251001": {"in": 1.00, "out": 5.00, "cache_write": 1.25, "cache_read": 0.10},
    "claude-haiku-4-5": {"in": 1.00, "out": 5.00, "cache_write": 1.25, "cache_read": 0.10},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_write": 0.125, "cache_read": 0.01},   # <=100K-token prompts
}

# Same live-ness bar as news_feed.py/whale_wallets.py's own caches -- a
# ticker that stays actionable across several consecutive cycles (common
# for momentum's signal-persistence gate) shouldn't re-spend an API call
# every single cycle for what's very likely the same answer. Separate
# from Anthropic's own SERVER-SIDE prompt cache (which only ever caches
# the shared system-prompt PREFIX, not this call's final answer) -- this
# one skips the network call entirely for a repeat (ticker, direction).
CACHE_TTL_MINUTES = 10.0
_cache = {}   # {(ticker, direction, kind): (expires_at_utc, result_dict)}

MIN_MULT = 0.6   # "caution" floor -- never more than a moderate size CUT from this alone
MAX_MULT = 1.3   # "support" ceiling -- never more than a moderate size-UP from this alone
BEAR_CASE_MODERATE_MULT = 0.85   # a real but not alarming specific concern
BEAR_CASE_STRONG_MULT = MIN_MULT   # shares the same floor as the support/caution lens --
                                     # no single LLM opinion, from either lens, cuts size by
                                     # more than this alone

# Fully static -- NO per-call interpolation (ticker/direction/context all
# move to the user turn instead) -- this is what makes the system block
# cacheable at all. A single byte of variation anywhere in a cached
# prefix invalidates the whole thing. Covers BOTH lenses now (2026-09-11)
# -- see module docstring's "SECOND LENS" section for why they share one
# static prefix instead of each having their own separately-small one.
SYSTEM_PROMPT = (
    "You are a risk-aware trading assistant for a small crypto perpetuals account. The "
    "user message tells you which of three tasks this specific turn is:\n\n"
    "1) conviction_assessment -- for ONE proposed entry a separate, deterministic risk "
    "system has ALREADY approved on technical/statistical grounds; it will size and "
    "execute it regardless of your answer, subject to its own hard risk limits which you "
    "cannot override. Flag whether there's a real reason, visible to you specifically and "
    "not already reflected in the raw technical numbers given in the context (the "
    "deterministic system already accounted for those), to be more or less confident in "
    "this SPECIFIC setup than the technicals alone suggest. \"neutral\" is a completely "
    "valid, expected, and often correct answer -- do not manufacture a signal that isn't "
    "really there just to have something to say.\n\n"
    "2) bear_case_assessment -- for that SAME already-approved entry, deliberately argue "
    "AGAINST it. Construct the single strongest, most specific, most concrete reason this "
    "exact setup could fail -- not generic hedging like \"crypto is volatile\" or "
    "\"anything can happen.\" Then honestly grade how strong that argument actually is. "
    "\"weak\" is a completely valid, expected, and often correct answer when you genuinely "
    "can't find a real specific objection -- do not inflate a weak case into a moderate or "
    "strong one just to seem thorough.\n\n"
    "3) autonomous_trade_decision -- DIFFERENT from the other two: here NO trade has been "
    "proposed by anything else. You are given a raw news headline mentioning a ticker and "
    "must decide, entirely on your own judgment, whether it justifies opening a BRAND-NEW "
    "position. This is a small, fixed-size, hard-capped bet (full downside is bounded and "
    "known regardless of your answer) -- but real money, and your decision is the ONLY "
    "screen it passes through. Default to should_trade=false. Only answer true when the "
    "headline gives a specific, concrete, ticker-relevant reason to expect a near-term "
    "directional move -- not a vague mention, not something already old news, not general "
    "market commentary. Being wrong by saying false costs nothing; being wrong by saying "
    "true risks real capital on a bad call, so the bar for true is deliberately high. When "
    "genuinely uncertain, say false.\n\n"
    "Whichever task this turn is, call ONLY the matching tool. Never call the other two."
)

CONVICTION_TOOL = {
    "name": "conviction_assessment",
    "description": "Report your assessment of the proposed trade setup (task 1).",
    "input_schema": {
        "type": "object",
        "properties": {
            "assessment": {"type": "string", "enum": ["support", "neutral", "caution"],
                            "description": "support = more confidence than technicals alone; "
                                           "caution = less; neutral = nothing stands out either way."},
            "confidence": {"type": "number",
                            "description": "0.0 to 1.0 -- strict:true tool schemas don't support "
                                            "numeric min/max, so this is clamped defensively in code "
                                            "regardless of what the model actually returns."},
            "reasoning": {"type": "string", "maxLength": 300},
        },
        "required": ["assessment", "confidence", "reasoning"],
        "additionalProperties": False,
    },
    "strict": True,
}

BEAR_CASE_TOOL = {
    "name": "bear_case_assessment",
    "description": "Construct and grade the single strongest argument AGAINST this trade (task 2).",
    "input_schema": {
        "type": "object",
        "properties": {
            "bear_case_strength": {"type": "string", "enum": ["weak", "moderate", "strong"],
                                     "description": "weak = nothing beyond generic market risk, no "
                                                     "real objection found; moderate = a real, "
                                                     "specific concern worth some caution; strong = "
                                                     "a concrete reason this setup could fail that "
                                                     "isn't already priced into the deterministic "
                                                     "system's own numbers."},
            "bear_case_summary": {"type": "string", "maxLength": 300,
                                    "description": "The single strongest specific argument against "
                                                    "this trade. Must be specific to THIS ticker/"
                                                    "setup, not generic hedging."},
        },
        "required": ["bear_case_strength", "bear_case_summary"],
        "additionalProperties": False,
    },
    "strict": True,
}
AUTONOMOUS_TRADE_TOOL = {
    "name": "autonomous_trade_decision",
    "description": "Decide, on your own judgment, whether this headline justifies opening "
                    "a brand-new position (task 3). No other system has screened this.",
    "input_schema": {
        "type": "object",
        "properties": {
            "should_trade": {"type": "boolean",
                               "description": "true ONLY if this headline gives a specific, "
                                               "concrete, ticker-relevant reason to expect a "
                                               "near-term directional move. Default false."},
            "direction": {"type": "string", "enum": ["LONG", "SHORT", "none"],
                           "description": "Required direction if should_trade is true; "
                                           "'none' if should_trade is false."},
            "confidence": {"type": "number",
                            "description": "0.0 to 1.0 -- strict:true tool schemas don't support "
                                            "numeric min/max, so this is clamped defensively in code "
                                            "regardless of what the model actually returns."},
            "reasoning": {"type": "string", "maxLength": 300},
        },
        "required": ["should_trade", "direction", "confidence", "reasoning"],
        "additionalProperties": False,
    },
    "strict": True,
}
ALL_TOOLS = [CONVICTION_TOOL, BEAR_CASE_TOOL, AUTONOMOUS_TRADE_TOOL]   # ALL always sent on every
                                                  # call, regardless of which one tool_choice
                                                  # actually forces -- this is what keeps the
                                                  # cacheable prefix byte-identical across every
                                                  # lens's calls, so they share one
                                                  # cache entry instead of each getting their own
                                                  # (and each staying separately below the 1,024-
                                                  # token minimum).


# Quantile / support-resistance levels from quantile_ladder.py (2026-11-21, user request:
# "communicate with our Claude running on python" -> feed it the levels drawn on the
# TradingView chart). Read-only context for the reviewer, same role as every other
# llm_ctx entry: it can sharpen the opinion, it never gates or places anything.
# Historical forward-return ranges anchored at the as-of price -- NOT forecasts, and
# labelled that way to the model. Stale files are dropped, not shown with a warning:
# a 1d band anchored three days ago is a range around the wrong price.
_SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
QUANTILE_LADDER_CSV = os.path.join(_SUITE_DIR, "quantile_ladder_multi_horizon.csv")
SUPPORT_RESISTANCE_CSV = os.path.join(_SUITE_DIR, "support_resistance_levels.csv")
QUANTILE_MAX_AGE_HOURS = 48
_csv_cache = {}   # path -> (mtime, rows)


def _read_csv_cached(path):
    mtime = os.path.getmtime(path)
    hit = _csv_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    _csv_cache[path] = (mtime, rows)
    return rows


def _f(row, col):
    try:
        v = float(row.get(col, ""))
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def quantile_levels_context(coin: str, entry, now=None) -> dict:
    """llm_ctx entries describing where `entry` sits against quantile_ladder.py's
    levels for `coin`: the 1d band (fitted model where available), the 1w band,
    the 1d stops, and the nearest support/resistance (pivot / density / key).
    Returns {} -- never raises -- when the files are missing, stale
    (> QUANTILE_MAX_AGE_HOURS), lack this coin, or `entry` is unusable."""
    try:
        entry = float(entry)
        if not entry > 0:
            return {}
        rows = [r for r in _read_csv_cached(QUANTILE_LADDER_CSV)
                if str(r.get("asset", "")).upper() == str(coin).upper()]
        by_h = {r.get("horizon"): r for r in rows}
        day = by_h.get("1 day")
        if day is None:
            return {}
        as_of = datetime.strptime(day["as_of_utc"][:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        age_h = ((now or datetime.now(timezone.utc)) - as_of).total_seconds() / 3600
        if age_h > QUANTILE_MAX_AGE_HOURS or age_h < -1:
            return {}

        def pct(p):
            return f"{p:g} ({100 * (p / entry - 1):+.1f}% vs entry)"

        out = {"quantile_levels_note": (f"historical forward-return ranges anchored at the "
                                        f"{day['as_of_utc']} UTC price ({age_h:.0f}h old) -- "
                                        f"ranges, not forecasts")}
        q10 = _f(day, "model_q10_price") or _f(day, "q10_price")
        q50 = _f(day, "model_q50_price") or _f(day, "q50_price")
        q90 = _f(day, "model_q90_price") or _f(day, "q90_price")
        if q10 and q90 and q90 > q10:
            src = "fitted model" if _f(day, "model_q10_price") else "empirical"
            where = 100 * (entry - q10) / (q90 - q10)
            out["quantile_1d_band"] = (f"q10 {pct(q10)}, q50 {pct(q50) if q50 else 'n/a'}, q90 {pct(q90)} "
                                       f"[{src}]; entry sits at {where:.0f}% of the q10-q90 range")
        ls, ss = _f(day, "long_stop_beyond_dip_q10"), _f(day, "short_stop_beyond_spike_q90")
        if ls and ss:
            out["quantile_1d_stops"] = f"long stop {pct(ls)}, short stop {pct(ss)}"
        week = by_h.get("1 week")
        if week is not None and _f(week, "q10_price") and _f(week, "q90_price"):
            out["quantile_1w_band"] = f"q10 {pct(_f(week, 'q10_price'))}, q90 {pct(_f(week, 'q90_price'))}"

        try:
            sr = next((r for r in _read_csv_cached(SUPPORT_RESISTANCE_CSV)
                       if str(r.get("asset", "")).upper() == str(coin).upper()), None)
        except OSError:
            sr = None
        if sr is not None:
            today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
            key_ok = str(sr.get("key_levels_valid_until") or "9999-12-31")[:10] >= today
            srcs = ("pivot", "density", "key") if key_ok else ("pivot", "density")
            levels = [(v, k) for k in sr if k.split("_")[0] in srcs
                      and k.count("_") == 1 and (v := _f(sr, k))]
            below = max((l for l in levels if l[0] < entry), default=None)
            above = min((l for l in levels if l[0] > entry), default=None)
            if below:
                out["nearest_support"] = f"{pct(below[0])} [{below[1].replace('_', ' ')}]"
            if above:
                out["nearest_resistance"] = f"{pct(above[0])} [{above[1].replace('_', ' ')}]"
        return out if len(out) > 1 else {}
    except Exception:
        return {}


def _build_user_message(ticker: str, direction: str, context: dict, task_line: str) -> str:
    lines = [task_line, "", f"Ticker: {ticker}", f"Proposed direction: {direction}", "", "Context:"]
    for k, v in context.items():
        if v not in (None, ""):
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


_USAGE_LOG_COLS = ["timestamp", "ticker", "direction", "call_kind", "model", "input_tokens",
                    "output_tokens", "cache_write_tokens", "cache_read_tokens", "est_cost_usd",
                    "verdict", "reasoning"]


def _extract_verdict(kind: str, data) -> tuple:
    """Pulls a short, comparable label + the model's own reasoning text out
    of a call's raw tool_use.input -- added 2026-09-14 (after the user
    pointed at several LLM-trading repos -- TradingAgents, AutoHedge,
    Vibe-Trading -- that each independently keep some form of decision
    history/session memory of past calls). Before this, llm_advisor_
    usage_log.csv recorded only cost, never what the model actually SAID
    -- there was no way to look back and audit or calibrate past verdicts
    at all, which is the prerequisite for any track-record feedback, not
    the feedback loop itself (that's a separate, bigger follow-up: joining
    this against live_orders_log.csv's realized outcomes). Shape varies by
    `kind` since each tool has a different schema; returns ("", "") for a
    missing/malformed `data` rather than raising -- this is diagnostic
    logging, never worth failing the actual call over."""
    if not isinstance(data, dict):
        return "", ""
    try:
        if kind == "conviction":
            return str(data.get("assessment", "")), str(data.get("reasoning", ""))[:300]
        if kind == "bear_case":
            return str(data.get("bear_case_strength", "")), str(data.get("bear_case_summary", ""))[:300]
        if kind == "autonomous":
            direction = data.get("direction", "none")
            label = f"trade:{direction}" if data.get("should_trade") else "no_trade"
            return label, str(data.get("reasoning", ""))[:300]
    except Exception:
        pass
    return "", ""


def _migrate_usage_log_if_needed():
    """Two migrations layered on the same file, each additive and best-
    effort: 2026-09-11 added call_kind (9 cols -> 10), 2026-09-14 added
    verdict/reasoning (10 cols -> 12, see _extract_verdict's own docstring
    for why). Old rows backfill with an empty verdict/reasoning rather
    than losing history -- there was never a way to reconstruct what a
    past call's verdict actually was after the fact, only the cost."""
    if not os.path.exists(USAGE_LOG_PATH):
        return
    try:
        with open(USAGE_LOG_PATH, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        if not rows or rows[0] == _USAGE_LOG_COLS:
            return   # already fully migrated, or empty
        header, body = rows[0], rows[1:]
        if "call_kind" not in header:
            # 2026-09-11 migration: old shape had no call_kind column at all.
            body = [row[:3] + ["conviction"] + row[3:] for row in body if len(row) == 9]
        if "verdict" not in header:
            # 2026-09-14 migration: had call_kind but not verdict/reasoning yet.
            body = [row + ["", ""] for row in body if len(row) == 10]
        with open(USAGE_LOG_PATH, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(_USAGE_LOG_COLS)
            w.writerows(body)
    except Exception:
        pass   # migration is best-effort -- never worth breaking real usage logging over


def _log_usage(ticker: str, direction: str, call_kind: str, model: str, usage,
               verdict: str = "", reasoning: str = "") -> None:
    _migrate_usage_log_if_needed()
    price = PRICING.get(model, {"in": 0, "out": 0, "cache_write": 0, "cache_read": 0})
    in_tok = getattr(usage, "input_tokens", 0) or 0
    out_tok = getattr(usage, "output_tokens", 0) or 0
    cache_w = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_r = getattr(usage, "cache_read_input_tokens", 0) or 0
    cost = (in_tok * price["in"] + out_tok * price["out"]
            + cache_w * price["cache_write"] + cache_r * price["cache_read"]) / 1_000_000
    is_new = not os.path.exists(USAGE_LOG_PATH)
    try:
        # encoding="utf-8" explicit on BOTH this and the migration's opens
        # above (2026-09-14 bug, found via this exact file getting
        # corrupted): Python's default text-mode encoding on Windows is
        # the system codepage (cp1252 here), NOT utf-8. This file was
        # pure ASCII-safe before today (numbers + short enum-ish strings
        # only) so the gap was invisible; the moment `reasoning` started
        # carrying the model's own free-text output (which routinely
        # includes an em-dash or similar), a row got written as valid
        # cp1252 bytes that are NOT valid utf-8 -- and every reader in
        # this suite (pandas' own default, this file's own migration
        # reader above) assumes utf-8, so the very next read of the file
        # crashed with UnicodeDecodeError. Real, live-money-adjacent:
        # this file is the actual basis for this session's LLM cost
        # analysis.
        with open(USAGE_LOG_PATH, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(_USAGE_LOG_COLS)
            w.writerow([datetime.now(timezone.utc).isoformat(), ticker, direction, call_kind, model,
                        in_tok, out_tok, cache_w, cache_r, f"{cost:.6f}", verdict, reasoning])
    except Exception:
        pass   # usage logging is diagnostic only -- never worth breaking the actual call over


def _call_llm(ticker: str, direction: str, context: dict, kind: str, tool_name: str, task_line: str):
    """Shared caller for all three lenses -- guarantees they send a BYTE-
    IDENTICAL system+tools prefix (see module docstring's "SECOND LENS"
    section for why that's what makes caching actually activate), varying
    only the per-call task_line (which tells the model, and only the
    model, which tool to use) and tool_choice (which technically enforces
    it). The actual MODEL also varies by `kind` now (see MODEL_BY_CALL_KIND
    above) -- conviction/bear_case run on the cheaper QUICK_MODEL, only
    autonomous still uses DEEP_MODEL. Returns the raw tool_use.input dict,
    or None on any failure/cache-miss-worthy condition -- callers apply
    their own no-op shape and caching. Also the daily cost guardrail's
    enforcement point (see DAILY_COST_BUDGET_USD above) -- checked here,
    before the network call, so a budget-exceeded skip costs nothing at
    all rather than making one more call past the ceiling."""
    if DAILY_COST_BUDGET_USD > 0:
        spent_today = _todays_cost_so_far()
        if spent_today >= DAILY_COST_BUDGET_USD:
            print(f"[llm_advisor] daily cost budget (${DAILY_COST_BUDGET_USD:.2f}) already reached "
                  f"(${spent_today:.2f} logged today) -- skipping this {kind} call for {ticker}, "
                  f"no-op (fails open, same as a missing API key or a network error).")
            return None
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    model = MODEL_BY_CALL_KIND.get(kind, DEEP_MODEL)
    resp = client.messages.create(
        model=model,
        # 2026-10-23: thinking is on by default on current models and can't be combined
        # with a forced tool_choice, so auto + the task line naming the tool (tools are
        # strict:true, so a call that does happen is schema-valid). Room for thinking.
        max_tokens=2000,
        output_config={"effort": "high" if kind == "autonomous" else "low"},
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        tools=ALL_TOOLS,
        tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": _build_user_message(ticker, direction, context, task_line)}],
    )
    if resp.stop_reason == "refusal":
        _log_usage(ticker, direction, kind, model, resp.usage, "refusal", "")
        return None
    tool_use = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"
                     and b.name == tool_name), None)
    data = tool_use.input if tool_use is not None else None
    verdict, reasoning = _extract_verdict(kind, data)
    _log_usage(ticker, direction, kind, model, resp.usage, verdict, reasoning)
    return data


# 2026-10-23: the API key went invalid ~9/15 and every call failed open (x1.0)
# silently for 5+ weeks. Still fails open, but now says so: printed + sent to
# FAILURE_ALERT (the executor sets it to send_alert) once per error type per
# FAILURE_ALERT_REPEAT_H.
FAILURE_ALERT = None
FAILURE_ALERT_REPEAT_H = 6.0
_failure_last = {}


def _report_failure(e):
    kind = f"{type(e).__name__}:{getattr(e, 'status_code', '')}"
    now = datetime.now(timezone.utc)
    last = _failure_last.get(kind)
    if last and (now - last).total_seconds() < FAILURE_ALERT_REPEAT_H * 3600:
        return
    _failure_last[kind] = now
    msg = (f"[llm_advisor] calls are FAILING ({type(e).__name__}: {str(e)[:160]}) -- advisor is "
           f"running as a no-op (x1.0) until fixed")
    print(f"  {msg}")
    if FAILURE_ALERT is not None:
        try:
            FAILURE_ALERT(msg)
        except Exception:
            pass


def get_llm_conviction_adjustment(ticker: str, direction: str, context: dict) -> dict:
    """
    Returns {"active": bool, "conviction_mult": float, "reasoning": str}.
    conviction_mult is always 1.0 (no-op) when active=False -- callers can
    always multiply by it unconditionally, same contract as macro_events.
    get_event_risk()'s score_bump/conviction_mult. Call ONLY for a
    ticker/direction that has ALREADY cleared every deterministic gate
    and is genuinely about to be entered this cycle.
    """
    no_op = {"active": False, "conviction_mult": 1.0, "reasoning": ""}
    if not ANTHROPIC_API_KEY:
        return no_op

    key = (ticker, direction, "conviction")
    now = datetime.now(timezone.utc)
    cached = _cache.get(key)
    if cached and cached[0] > now:
        return cached[1]

    try:
        data = _call_llm(ticker, direction, context, "conviction", "conviction_assessment",
                          "TASK 1: use the conviction_assessment tool.")
        if data is None:
            result = {**no_op, "reasoning": "no tool_use block in response -- no-op"}
        else:
            assessment = data["assessment"]
            confidence = max(0.0, min(1.0, float(data["confidence"])))
            reasoning = str(data["reasoning"])[:300]
            if assessment == "neutral":
                result = {"active": False, "conviction_mult": 1.0, "reasoning": reasoning}
            elif assessment == "support":
                mult = 1.0 + confidence * (MAX_MULT - 1.0)
                result = {"active": True, "conviction_mult": mult, "reasoning": reasoning}
            else:   # "caution"
                mult = 1.0 - confidence * (1.0 - MIN_MULT)
                result = {"active": True, "conviction_mult": mult, "reasoning": reasoning}
    except Exception as e:
        _report_failure(e)
        result = {**no_op, "reasoning": f"LLM advisor call failed ({e}) -- no-op"}

    _cache[key] = (now + timedelta(minutes=CACHE_TTL_MINUTES), result)
    return result


def combine_lenses(conviction_result: dict, bear_case_result: dict) -> dict:
    """Bear-case only ever ACTS when it's active (found a real, specific
    objection) -- NOT a plain min(), because the conviction lens can go
    ABOVE 1.0 (a support read) while bear-case can only ever go at or
    below 1.0. A plain min() would mean bear-case's neutral 1.0 no-op
    permanently caps every support signal at 1.0 even when the skeptic
    found nothing wrong -- exactly the "absence of objections silently
    counts as a ceiling" bug this needs to avoid. When bear-case IS
    active, min() is the right merge (most conservative of two real
    signals wins, same principle macro_events.py uses for its own
    calendar + live-news merge) -- it can then correctly cap a support
    read or deepen an existing caution read."""
    conv_mult = conviction_result.get("conviction_mult", 1.0)
    if not bear_case_result.get("active"):
        return dict(conviction_result)   # bear-case found nothing -- conviction lens stands as-is
    bear_mult = bear_case_result.get("conviction_mult", 1.0)
    if bear_mult <= conv_mult:
        final_mult, reasoning = bear_mult, bear_case_result.get("reasoning", "")
    else:
        final_mult, reasoning = conv_mult, conviction_result.get("reasoning", "")
    return {"active": True, "conviction_mult": final_mult, "reasoning": reasoning}


def get_llm_bear_case_check(ticker: str, direction: str, context: dict) -> dict:
    """
    Second, deliberately adversarial lens -- see module docstring's
    "SECOND LENS" section. Returns {"active": bool, "conviction_mult":
    float, "reasoning": str}, SAME shape/contract as
    get_llm_conviction_adjustment(), but conviction_mult here is ALWAYS
    <= 1.0 -- this lens can only ever dampen, never boost (a skeptic
    finding nothing wrong is "no news," not "good news"). Callers should
    combine the two via min(), not multiply -- see module docstring.
    """
    no_op = {"active": False, "conviction_mult": 1.0, "reasoning": ""}
    if not ANTHROPIC_API_KEY:
        return no_op

    key = (ticker, direction, "bear_case")
    now = datetime.now(timezone.utc)
    cached = _cache.get(key)
    if cached and cached[0] > now:
        return cached[1]

    try:
        data = _call_llm(ticker, direction, context, "bear_case", "bear_case_assessment",
                          "TASK 2: use the bear_case_assessment tool.")
        if data is None:
            result = {**no_op, "reasoning": "no tool_use block in response -- no-op"}
        else:
            strength = data["bear_case_strength"]
            summary = str(data["bear_case_summary"])[:300]
            if strength == "weak":
                result = {"active": False, "conviction_mult": 1.0, "reasoning": summary}
            elif strength == "moderate":
                result = {"active": True, "conviction_mult": BEAR_CASE_MODERATE_MULT, "reasoning": summary}
            else:   # "strong"
                result = {"active": True, "conviction_mult": BEAR_CASE_STRONG_MULT, "reasoning": summary}
    except Exception as e:
        _report_failure(e)
        result = {**no_op, "reasoning": f"LLM bear-case check failed ({e}) -- no-op"}

    _cache[key] = (now + timedelta(minutes=CACHE_TTL_MINUTES), result)
    return result


def get_llm_autonomous_headline_read(ticker: str, headline_title: str, context: dict) -> dict:
    """
    THIRD lens (2026-09-13, built for a bounded one-day autonomy trial --
    see news_entry_bot.py's --ai-autonomous flag). Fundamentally
    different from the two above: those both review a trade some OTHER
    system already proposed. This one has no proposal to review -- it is
    given a raw, otherwise-unscreened headline and decides for itself
    whether a brand-new position is warranted at all, and which direction.

    Explicit, deliberate design boundary: this function ONLY ever
    produces a judgment. It cannot place an order, choose a size, or pick
    a stop-loss -- the caller (news_entry_bot.py) still applies the exact
    same fixed BET_SIZE_USD/BUCKET_CAP_USD and always-atomic SL as every
    other entry in that bot, regardless of what this returns. The
    "autonomy" here is real (this decides WHETHER/WHICH-DIRECTION, not
    just a conviction nudge on an already-approved trade) but it is
    autonomy over a decision with a small, fixed, pre-known worst case --
    never over how much is at risk.

    Returns {"active": bool, "direction": "LONG"/"SHORT"/None,
    "confidence": float, "reasoning": str}. active=False (direction=None)
    on a "should_trade": false answer, a missing API key, or any error --
    same fail-open contract as the other two lenses: a bug here can only
    ever mean skipping a candidate, never forcing one through.
    """
    no_op = {"active": False, "direction": None, "confidence": 0.0, "reasoning": ""}
    if not ANTHROPIC_API_KEY:
        return no_op

    key = (ticker, headline_title, "autonomous")
    now = datetime.now(timezone.utc)
    cached = _cache.get(key)
    if cached and cached[0] > now:
        return cached[1]

    full_context = {**context, "headline": headline_title}
    try:
        data = _call_llm(ticker, "(none proposed -- decide for yourself)", full_context,
                          "autonomous", "autonomous_trade_decision",
                          "TASK 3: use the autonomous_trade_decision tool.")
        if data is None:
            result = {**no_op, "reasoning": "no tool_use block in response -- no-op"}
        elif not data["should_trade"] or data["direction"] == "none":
            result = {**no_op, "reasoning": str(data["reasoning"])[:300]}
        else:
            confidence = max(0.0, min(1.0, float(data["confidence"])))
            result = {"active": True, "direction": data["direction"],
                      "confidence": confidence, "reasoning": str(data["reasoning"])[:300]}
    except Exception as e:
        _report_failure(e)
        result = {**no_op, "reasoning": f"LLM autonomous check failed ({e}) -- no-op"}

    _cache[key] = (now + timedelta(minutes=CACHE_TTL_MINUTES), result)
    return result
