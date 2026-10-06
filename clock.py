"""
Single source of truth for "what time is it" across this suite --
2026-09-16, explicit user request after an architecture review flagged
that the same bug CLASS had been independently found and fixed three
separate times in three different files: data_loader.py's cache-TTL
check, macro_events.py's dampener window default, and risk_guards.py's
cooldown/loss-streak guards (that last one stretched a 1h cooldown into
~8 REAL hours on this machine's own Pacific clock, live). Each fix was
correct in isolation but none of them stopped the next file from making
the exact same mistake -- `datetime.now()` and `pd.Timestamp.now()` both
silently return LOCAL wall-clock time with no timezone attached, which
reads exactly like "the current time" until it's compared against
something that actually is UTC (an exchange timestamp, a calendar date,
another module's own already-correct UTC value).

Use this module's functions instead of calling datetime.now()/
pd.Timestamp.now() directly, anywhere a real time comparison, cache
expiry, or `as_of` default is being computed. A grep-based check for
lingering bare calls lives in check_naive_datetime_now.py -- run it (or
wire it into a pre-commit hook) before trusting a new module against
this same bug class.
"""
from datetime import datetime, timezone


def utc_now() -> datetime:
    """Timezone-AWARE current UTC instant. Prefer this over
    datetime.now() (no tz) or datetime.now(timezone.utc) called ad hoc in
    a dozen different files -- one function, one place to audit."""
    return datetime.now(timezone.utc)


def utc_now_naive() -> datetime:
    """Timezone-NAIVE UTC instant (tzinfo stripped) -- for comparing
    against the naive timestamps already pervasive in this suite (ccxt
    OHLCV's pandas DatetimeIndex, existing log timestamp columns, etc.),
    which would raise or silently misbehave against an aware datetime.
    Still UTC in VALUE, unlike datetime.now() -- this is the naive
    equivalent of utc_now(), not local time with the label removed."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def utc_now_epoch() -> float:
    """Real UTC Unix epoch seconds (time.time()'s own value) -- for cache-
    TTL/age checks that compare against os.path.getmtime() or a stored
    epoch float. Explicitly NOT pd.Timestamp.now().timestamp(): that
    computes a naive LOCAL Timestamp first and only then calls
    .timestamp() on it, which (confirmed live, data_loader.py's own
    2026-09-10 fix) treats the local wall-clock value as if it already
    were UTC -- off by the machine's own UTC offset (~7h on this
    machine, America/Los_Angeles), always in the direction that makes a
    stale cache file look fresher than it is."""
    return datetime.now(timezone.utc).timestamp()
