"""
================================================================
new_listing_sniper.py — "Scout" — Bounded speculative bet on new Hyperliquid listings
================================================================
Standalone bot, its own wallet (config.scout.json), entirely separate from
30_live_executor.py's systematic bots (Rusty/Ziggy/Pebble) -- different risk
category, different capital source, own log, own process. Bets a flat, small
dollar amount on brand-new Hyperliquid listings the moment they're detected,
with a trailing stop and no fixed take-profit (the point is not capping a
genuine moonshot early).

Runs as its own independent process (python new_listing_sniper.py --profile
scout --live --loop) -- NOT invoked from inside the systematic bots' cycles.
Triggering it from 3 different processes each cycle would mean 3 processes
racing on one shared bucket/log for the same wallet; a dedicated wallet and
a single dedicated process avoids that entirely.

IMPORTANT — entry is UNCONDITIONAL on detection (2026-07-24, explicit user
choice): no momentum/volume observation window gates the entry anymore --
detect_new_listings() finding a symbol is the entire signal. An earlier
version required +10% momentum and a minimum volume floor over a 60-minute
observation window first; that version correctly caught and REJECTED both
CASHCAT and GRAM (2026-07-16) because each was actually DOWN in its first
hour, not pumping -- proof the gate worked as designed. Removing it is a
deliberate trade: no longer misses a fast pump that's mostly over by the
time +10% would have cleared, at the cost of also blindly entering listings
that dump immediately, exactly like CASHCAT/GRAM did. The flat $25 bet size
and $50 total bucket cap are what bound the downside now -- not a pre-entry
quality filter. There is no historical price data for a brand-new asset to
train or pattern-match against anyway (that data doesn't exist until the
asset has a past) -- this was never pattern recognition, just a bounded,
honest gamble, now an even more literal one.

Hyperliquid's API has no native trailing-stop order type (checked directly
against the installed SDK) -- this simulates one client-side: tracks the
highest price seen since entry, ratchets the stop up (never down) each
cycle by placing the new stop BEFORE cancelling the old one (never a
window with zero protection, same ordering reconcile_tranches() in
30_live_executor.py already uses for its own stop replacement).

Bucket-bounded: total speculative exposure across all concurrent bets is
capped (BUCKET_CAP_USD) -- the entire feature's worst-case loss is known
upfront regardless of how many new listings show up.

Usage:
    python new_listing_sniper.py                        # dry run, once (scout wallet)
    python new_listing_sniper.py --live                  # PLACES REAL ORDERS, once
    python new_listing_sniper.py --live --loop            # forever, every 5 min
    python new_listing_sniper.py --profile testnet --live --loop
================================================================
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import data_loader as dl
from hyperliquid_broker import HyperliquidBroker

# ── Bucket / bet sizing ─────────────────────────────────────
BET_SIZE_USD = 25.0          # flat dollar size per bet -- NOT risk-% sized like
                                # the systematic book, this is a fixed lottery-ticket
                                # amount by design.
BUCKET_CAP_USD = 50.0        # max total notional across ALL concurrent speculative
                                # bets at once -- the feature's whole worst-case loss,
                                # known upfront regardless of how many listings appear.

# ── Detection / observation ─────────────────────────────────
MAX_ENTRY_AGE_HOURS = 2.0    # only bet within this long of a listing's first
                                # candle (2026-10-27: a dry run would have bought XTEN
                                # ~20h and +72% after launch -- chasing, not sniping).
                                # Older listings are logged SKIPPED_TOO_OLD, never retried.
STALE_SNAPSHOT_HOURS = 6     # known-listings file older than this = Scout wasn't
                                # running; re-baseline instead of diffing (see
                                # detect_new_listings()).
YOUNG_LISTING_MAX_DAYS = 7   # a symbol with fewer than this many daily bars is
                                # treated as effectively new EVEN IF it was already
                                # present at cold-start (see _find_young_already_known)
                                # -- catches a listing that existed before this script
                                # ever ran but still has almost no trading history.

# ── Risk on each bet ─────────────────────────────────────────
INITIAL_STOP_PCT = 0.30      # wide initial stop (before trailing kicks in) --
                                # appropriate given extreme new-listing volatility;
                                # the flat $25 size already bounds the dollar loss
                                # regardless of how wide this is.
TRAILING_STOP_PCT = 0.20     # once trailing, never give back more than this much
                                # from the peak. Never ratchets down.
TRAILING_GRACE_HOURS = 24    # was 48 -- halved 2026-09-17, explicit user request
                                # ("48h is too long crypto moves fast") after watching
                                # PONS and USELESS both reach a real double-digit
                                # return-on-margin (+9.45%, +15.00%) and give it all
                                # back to a loss in real time, with nothing able to
                                # react during the grace window. Trailing stop doesn't
                                # start ratcheting until this long after entry --
                                # only the wide INITIAL_STOP_PCT applies during the
                                # grace window.
                                #
                                # Real-history replay (PONS, USELESS, CASHCAT, GRAM --
                                # see chat this was added in, 2026-09-11) showed the
                                # un-graced 20% trail exits on day ONE's first normal
                                # pullback even for a genuine multi-day runner: PONS
                                # peaked +39.5% intraday, got trailing-stopped 16h
                                # after entry for +11.6%, then ran to +205% (real ATH
                                # $0.9865) over the following 4 days it never got to
                                # participate in. 24h keeps that specific real win
                                # intact (16h < 24h) while halving the uncushioned-
                                # downside window a bad listing (CASHCAT, USELESS)
                                # rides before the trail can start protecting against
                                # a decline. Only "no grace" vs "48h" was ever
                                # backtested (see the original comment this replaced)
                                # -- 24h was NOT independently validated against the
                                # same 4-listing replay, it's the midpoint chosen to
                                # directly address "too long" while not undercutting
                                # the one real, confirmed win case. Revisit if a
                                # cleaner replay across more listings becomes
                                # available. Tradeoff, not a free lunch: does NOT
                                # change the worst case (still capped at
                                # INITIAL_STOP_PCT = -$7.50 on the flat $25 bet,
                                # exactly as before) -- it moves bad listings CLOSER
                                # to that same cap instead of exiting early, since
                                # there's no tightening stop to catch a decline
                                # during the window, just a shorter one now.
PARTIAL_TP_ROE_PCT = 0.12    # (2026-09-17, explicit user request after watching PONS
                                # and USELESS both reach a real double-digit return-on-
                                # margin and give it all back during the grace window,
                                # with nothing able to react -- "let's add a tp"). Sells
                                # HALF the position once unrealized ROE (pnl/margin_used,
                                # leverage-agnostic -- correct regardless of whatever
                                # ambient leverage this symbol happens to be running at,
                                # see get_max_leverage()'s own comment on this script
                                # never calling set_leverage) crosses this once; the
                                # other half keeps riding the EXACT SAME trailing-stop/
                                # grace-period logic untouched, uncapped -- this banks
                                # real profit on the common "pump and fade" case (this
                                # session's own PONS/USELESS) without capping the rare
                                # big-runner case (the historical PONS +205% incident
                                # TRAILING_GRACE_HOURS above was built around).
                                #
                                # 12%, not 15% (the first number floated): re-simulated
                                # against real 5m price data for THIS session's own PONS
                                # and USELESS since their actual entries -- both peaked
                                # in a tight 12.9%-13.4% ROE band, so 15% would have
                                # fired on NEITHER (0 benefit vs the no-partial-TP
                                # baseline), while 12% fired on BOTH: PONS's running
                                # total went from +$0.49 to +$1.45, USELESS's from
                                # -$1.77 to +$0.19 (flips it positive). 10% also fires on
                                # both but at a worse price than 12% in both cases (any
                                # threshold below the real peak that still hits works;
                                # closer to the peak is strictly better for the half
                                # that gets sold) -- 12% sits just under both real peaks
                                # with a small margin, not right at the edge.
                                # NOT independently validated beyond these 2 real,
                                # still-open, not-yet-fully-resolved trades -- revisit
                                # with a larger sample once more listings have closed.
ENTRY_CHASE_TOLERANCE = 0.02  # willing to pay up to this much more than the last
                                # observed price to actually fill -- a fast-moving new
                                # listing can run away from a plain at-the-touch limit
                                # order (same "don't chase an unbounded price, but do
                                # allow some tolerance" logic 30_live_executor.py uses).
MAX_SPREAD_PCT = 0.03        # 3% -- Freqtrade's "SpreadFilter" ported 2026-09-11, wider than
                                # 30_live_executor.py's own 0.5% cap since brand-new listings
                                # NORMALLY carry a wider spread than an established coin in their
                                # first hours -- this isn't meant to reject every young listing,
                                # only the genuinely broken/no-liquidity-yet ones (a real gap this
                                # wide means a market or limit chase-fill would land far worse than
                                # last_price suggests, on a strategy with no volume/momentum gate
                                # left to catch that a different way -- see this file's own
                                # docstring on why the observation window was removed).
STALE_ENTRY_MINUTES = 15     # cancel a chase-limit entry that never filled after this
                                # long (2026-07-28 fix) -- without this, an order that
                                # never gets touched rests on the exchange forever,
                                # status stuck "OPEN" (see try_enter()/reconcile_open_bets()),
                                # permanently eating BUCKET_CAP_USD capacity and blocking
                                # this symbol from ever being retried. Mirrors
                                # 54_scalp_trader.py's own STALE_ENTRY_MINUTES.

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
# Deliberately NOT profile-specific, unlike LOG_PATH below -- "is this symbol
# new on Hyperliquid" is a market-wide fact, the same regardless of which of
# the 3 wallets/profiles is asking. Only the bet log (this script's actual
# capital/risk) differs per profile.
KNOWN_LISTINGS_PATH = os.path.join(dl.CACHE_DIR, "known_hyperliquid_listings.json")
LOG_PATH = os.path.join(SUITE_DIR, "new_listing_bets_log.csv")   # Scout's own log (default profile); overridden per-profile -- see main()
LOG_COLS = ["symbol", "coin", "detected_at", "status", "entry_at", "entry_price",
            "size", "sl_oid", "peak_price", "current_stop_px", "detail",
            "closed", "exit_price", "realized_pnl", "exit_time",
            "partial_tp_done", "partial_tp_pnl"]

# Delisting tracking (2026-07-23) -- a symbol disappearing from Hyperliquid's
# own active market list, via the SAME known-listings snapshot this file
# already maintains for new-listing detection (just the other direction of
# the diff: known-but-no-longer-current, instead of current-but-not-known).
# Deliberately official-API-only, not a scrape of any announcement channel
# -- reliable, already-trusted data source, no new fragile dependency. Not
# just a research nicety: a coin an existing bot holds a position in and
# doesn't know just got delisted is a real live-risk gap this closes.
DELISTING_LOG_PATH = os.path.join(SUITE_DIR, "delisted_tickers_log.csv")
DELISTING_LOG_COLS = ["symbol", "delisted_detected_at"]

# Listing-history archival (2026-07-23) -- Hyperliquid's own OHLCV candle
# history has a hard ~208-day SERVER-SIDE retention limit (confirmed
# directly: even an explicit since=2020-01-01 request is ignored and
# silently clamped to ~208 days back) -- no client-side pagination can
# retrieve data the exchange has already discarded. The only way to ever
# have a real, growing dataset of "what a token's first days after
# listing actually looked like" is to bank each new listing's available
# history HERE, the moment it's first detected, before it ages out of that
# window. Permanent (parquet, own directory) -- not subject to
# data_loader's rolling 1h-TTL intraday cache eviction.
LISTING_ARCHIVE_DIR = os.path.join(SUITE_DIR, "listing_archive")


# ============================================================
# Persistence
# ============================================================
def _load_known_listings() -> set:
    if not os.path.exists(KNOWN_LISTINGS_PATH):
        return set()
    try:
        with open(KNOWN_LISTINGS_PATH) as f:
            return set(json.load(f))
    except Exception:
        return set()


def _save_known_listings(known: set):
    with open(KNOWN_LISTINGS_PATH, "w") as f:
        json.dump(sorted(known), f)


def _known_listings_age_hours():
    try:
        return (time.time() - os.path.getmtime(KNOWN_LISTINGS_PATH)) / 3600
    except OSError:
        return None


def _load_log() -> pd.DataFrame:
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLS)


def _append_log(rows):
    if not rows:
        return
    log_df = pd.concat([_load_log(), pd.DataFrame(rows)], ignore_index=True)
    log_df.to_csv(LOG_PATH, index=False)


def _load_delisting_log() -> pd.DataFrame:
    if os.path.exists(DELISTING_LOG_PATH):
        return pd.read_csv(DELISTING_LOG_PATH)
    return pd.DataFrame(columns=DELISTING_LOG_COLS)


def _append_delisting_log(symbols):
    if not symbols:
        return
    rows = [{"symbol": s, "delisted_detected_at": datetime.now(timezone.utc).isoformat()}
            for s in symbols]
    log_df = pd.concat([_load_delisting_log(), pd.DataFrame(rows)], ignore_index=True)
    log_df.to_csv(DELISTING_LOG_PATH, index=False)


def archive_listing_history(symbol):
    """Bank this symbol's currently-available hourly history permanently
    (own directory, parquet, cache-bypassing fetch) before Hyperliquid's
    ~208-day server-side retention ages it out -- see LISTING_ARCHIVE_DIR's
    own comment for why this has to happen at first-detection time, not
    later. Skips symbols already archived once, rather than overwriting an
    earlier (longer-back) snapshot with a later, shorter one."""
    os.makedirs(LISTING_ARCHIVE_DIR, exist_ok=True)
    safe = symbol.replace("/", "_").replace(":", "_")
    path = os.path.join(LISTING_ARCHIVE_DIR, f"{safe}.parquet")
    if os.path.exists(path):
        return
    try:
        df = dl.fetch_intraday_full_history(symbol, interval="1h", use_cache=False)
        if df is not None and len(df) > 0:
            df.to_parquet(path)
            print(f"[sniper] Archived {len(df)} hourly bar(s) for {symbol} -> {path}")
    except Exception as e:
        print(f"[sniper] Archive failed for {symbol}: {e}")


# ============================================================
# Detection
# ============================================================
def detect_new_listings() -> list:
    """Diffs the full current Hyperliquid perp market list (via data_loader's
    shared ccxt exchange -- already loads it, no new fetch path needed)
    against a persisted known-symbols set. COLD START: the very first call
    populates the known-set with everything currently listed and returns
    no "new" listings -- only a symbol appearing in a LATER call that
    wasn't in an earlier snapshot is a genuine new listing, not just the
    first time this script has ever run.

    Known gap this also covers: a listing that was already live (present in
    the very first cold-start snapshot) but still has almost no trading
    history -- caught for real (CASHCAT, still ~0 daily bars, was already
    in the market list before this script's first run and so never showed
    up as "new" under the pure diff above). See _find_young_already_known().

    ALSO detects delistings (2026-07-23) -- the other direction of the same
    diff: a symbol in `known` that's no longer in `current` at all. Logged
    to DELISTING_LOG_PATH; the known-set itself still only ever grows
    (unchanged `known | current` union below) so a later relisting isn't
    re-flagged as "new" -- delisting tracking is purely additive
    bookkeeping on top of the existing persistence, not a change to it.
    Every genuinely new symbol also gets its available history archived
    immediately (archive_listing_history()) -- see LISTING_ARCHIVE_DIR."""
    ex = dl._get_exchange()
    # Force a fresh market list (2026-10-27, missed XTEN): the shared client
    # only runs load_markets() once, at process start, so inside a --loop
    # run every listing that appears AFTER startup was invisible here --
    # XTEN listed 06:00 UTC into a run started 04:51 and was never seen.
    # A failed reload leaves ccxt's previous markets in place, so falling
    # back to the stale list is no worse than the old behavior.
    try:
        ex.load_markets(reload=True)
    except Exception as e:
        print(f"[sniper] market-list refresh failed ({e}) -- using the cached list this check.")
    current = {s for s, m in ex.markets.items() if m.get("swap") and m.get("active")}
    known = _load_known_listings()

    if not known:
        _save_known_listings(current)
        print(f"[sniper] Cold start -- recorded {len(current)} existing listings, "
              f"nothing flagged as new this run.")
        return []

    # Stale-snapshot re-baseline (2026-10-27): the snapshot only means "seen
    # since the last check" if a check actually ran recently. Scout was off
    # from 2026-09-18 to 10-27, so diffing against that file would have
    # flagged a month of old listings as "new" and spent the bucket on them.
    # Anything listed in the last YOUNG_LISTING_MAX_DAYS is still caught by
    # the young-listing sweep below.
    age_h = _known_listings_age_hours()
    if age_h is not None and age_h > STALE_SNAPSHOT_HOURS:
        print(f"[sniper] Known-listings snapshot is {age_h:.0f}h old (> {STALE_SNAPSHOT_HOURS}h) -- "
              f"re-baselining instead of treating everything since then as new.")
        _save_known_listings(known | current)
        young = _find_young_already_known(current)
        for symbol in young:
            archive_listing_history(symbol)
        return sorted(set(young))

    delisted_symbols = sorted(known - current)
    if delisted_symbols:
        _append_delisting_log(delisted_symbols)
        print(f"[sniper] DELISTED (no longer on Hyperliquid's active market list): {delisted_symbols}")

    new_symbols = sorted(current - known)
    # Saved every check (not only when something is new) so the file's
    # mtime marks the last check -- the stale-snapshot test above relies on it.
    _save_known_listings(known | current)

    new_symbols += _find_young_already_known(current & known)
    new_symbols = sorted(set(new_symbols))
    for symbol in new_symbols:
        archive_listing_history(symbol)
    return new_symbols


def _find_young_already_known(candidates: set) -> list:
    """Secondary check for listings that were already present at cold-start
    (so the pure known-set diff above can never catch them) but still have
    almost no trading history -- effectively "new" for this script's
    purposes even though they aren't new to the known-set file. Limited to
    symbols with nonzero recent ticker volume (data_loader.get_all_tickers,
    already ~90s-cached, cheap) so this doesn't do a full OHLCV pull across
    every illiquid market on the exchange every cycle -- only the ones
    actually trading are worth the check. Also skips anything already
    tracked in our own log (WATCHING/DETECTED/etc.), so a young listing
    that already failed its momentum check doesn't get re-flagged forever."""
    try:
        tickers = dl.get_all_tickers()
    except Exception:
        return []
    already_tracked = set()
    log_df = _load_log()
    if not log_df.empty:
        already_tracked = set(log_df["symbol"].dropna())

    young = []
    for symbol in candidates:
        if symbol in already_tracked:
            continue
        t = tickers.get(symbol)
        if not t or not t.get("quoteVolume"):
            continue
        try:
            df = dl.fetch_ohlcv(symbol, period_days=10)
        except Exception:
            continue
        # None means fetch_ohlcv found NO usable daily bars at all (not just
        # "a few") -- that's even more clearly a thin/young listing than a
        # short-but-nonzero history, not a reason to skip it.
        if df is None or len(df) < YOUNG_LISTING_MAX_DAYS:
            young.append(symbol)
    return young


# ============================================================
# Live price lookup -- detection alone is the entry signal now (no
# momentum/volume gate, see module docstring). Uses the cheap ~90s-
# cached ticker snapshot (data_loader.get_all_tickers), not
# fetch_intraday -- a brand-new listing may not have any 1m bars yet at
# all, but Hyperliquid's own ticker feed reflects it immediately.
# ============================================================
def get_live_price(symbol: str):
    """Returns last traded price, or None if the symbol isn't in the
    current ticker snapshot yet (caller should leave it WATCHING and
    retry next cycle)."""
    try:
        tickers = dl.get_all_tickers()
    except Exception:
        return None
    t = tickers.get(symbol)
    if t is None:
        return None
    last = t.get("last") or t.get("close")
    return float(last) if last else None


# ============================================================
# Bucket accounting
# ============================================================
def _bucket_used_usd(log_df: pd.DataFrame) -> float:
    if log_df.empty:
        return 0.0
    # BUG FIXED 2026-09-14 (found writing a test for this, before it was ever
    # exercised live): the fallback default here used to be pd.Series(dtype=
    # bool) -- an EMPTY series that does NOT align with log_df's own index.
    # (a & <empty series>) evaluates to all-False regardless of `a`'s real
    # values, so if "closed" were ever actually missing from the log, this
    # would silently report the bucket as fully empty ($0 used) even with
    # real open bets -- removing the bucket cap's protection entirely rather
    # than erring conservatively. Currently dormant in practice (the real
    # log's own LOG_COLS already includes "closed", so the fallback rarely
    # fires), but wrong regardless, and the failure mode if it ever does
    # fire is "silently allow unlimited new bets," not a loud error. A
    # same-length, index-aligned Series of False (index=log_df.index) is
    # what "no column at all" should actually default to: treat every row
    # as not-yet-closed, the conservative direction for a bucket-cap check.
    closed_col = (log_df["closed"] if "closed" in log_df.columns
                 else pd.Series(False, index=log_df.index))
    open_mask = (log_df["status"] == "OPEN") & (~closed_col.fillna(False))
    open_rows = log_df[open_mask]
    if open_rows.empty:
        return 0.0
    return float((open_rows["size"].astype(float) * open_rows["entry_price"].astype(float)).sum())


# ============================================================
# Reconciliation -- trailing stop ratchet + closed-position P&L
# ============================================================
def reconcile_open_bets(broker, args):
    log_df = _load_log()
    if log_df.empty:
        return log_df

    for col in ("closed", "exit_price", "realized_pnl", "exit_time"):
        if col not in log_df.columns:
            # exit_time holds an isoformat STRING once a close is recorded
            # below -- np.nan here would default it to float64, and pandas
            # now warns (future error) on assigning a string into a float64
            # column. object dtype accepts both the initial NaN and the
            # eventual string with no coercion.
            log_df[col] = pd.Series(np.nan, index=log_df.index, dtype=object if col == "exit_time" else float)
    # Also cast an ALREADY-existing exit_time column (e.g. read back from
    # CSV with every row still blank -- pandas infers float64 for an
    # all-NaN column) to object for the same reason as the freshly-created
    # case just above.
    if log_df["exit_time"].dtype != object:
        log_df["exit_time"] = log_df["exit_time"].astype(object)
    log_df["closed"] = log_df.get("closed", False)
    log_df["closed"] = log_df["closed"].fillna(False).astype(bool)

    open_mask = (log_df["status"] == "OPEN") & (~log_df["closed"])
    if not open_mask.any():
        return log_df

    open_positions = broker.get_open_positions()
    for idx in log_df[open_mask].index:
        row = log_df.loc[idx]
        coin = row["coin"]

        if coin not in open_positions:
            # Stop fired (or position closed some other way) -- compute realized P&L.
            entry_ts_ms = int(pd.Timestamp(row["entry_at"]).timestamp() * 1000)
            try:
                fills = broker.get_fills_since(coin, entry_ts_ms)
            except Exception:
                continue
            closes = [f for f in fills if "Close" in f.get("dir", "")]
            if not closes:
                # No close fills -- either this entry never filled at all
                # (still a resting chase-limit order) or a genuine close just
                # hasn't landed in the fills API yet (fills would be
                # non-empty in that case, from the original open fill).
                # `not fills` -- truly nothing has ever happened on this coin
                # since entry_at -- isolates the "never filled" case where a
                # stale-order timeout is actually safe to apply (2026-07-28
                # fix, mirrors 54_scalp_trader.py's STALE_ENTRY_MINUTES; see
                # that constant's own comment for why this mattered).
                if not fills:
                    age_min = (datetime.now(timezone.utc) - pd.Timestamp(row["entry_at"])).total_seconds() / 60.0
                    if age_min >= STALE_ENTRY_MINUTES:
                        if args.live:
                            try:
                                for o in broker.get_open_orders():
                                    if o.get("coin") == coin:
                                        broker.cancel_order(coin, int(o["oid"]))
                            except Exception:
                                pass
                        log_df.loc[idx, "status"] = "EXPIRED"
                        log_df.loc[idx, "closed"] = True
                        print(f"  {row['symbol']}: entry never filled, cancelled after {age_min:.0f}min (stale).")
                continue
            total_pnl = sum(float(f["closedPnl"]) for f in closes)
            total_sz = sum(float(f["sz"]) for f in closes)
            exit_px = (sum(float(f["px"]) * float(f["sz"]) for f in closes) / total_sz
                       if total_sz else None)
            log_df.loc[idx, "exit_price"] = exit_px
            log_df.loc[idx, "realized_pnl"] = total_pnl
            log_df.loc[idx, "exit_time"] = pd.Timestamp(max(f["time"] for f in closes), unit="ms").isoformat()
            log_df.loc[idx, "closed"] = True
            print(f"  {row['symbol']}: closed -- exit~${exit_px:,.6g}  pnl=${total_pnl:+,.2f}")
            continue

        # Still open -- first correct entry_price/peak_price from the actual
        # fill (Hyperliquid's own reported entry_px, already in hand from the
        # get_open_positions() call above -- no extra request needed) instead
        # of the pre-fill ESTIMATE (last_price at momentum-check time, which
        # bracket_entry's chase tolerance means the real fill can differ from
        # by a percent or two). Only corrects once -- an already-correct
        # entry_price would just be reassigned the same value again.
        real_entry_px = open_positions[coin].get("entry_px")
        if real_entry_px:
            real_entry_px = float(real_entry_px)
            if abs(real_entry_px - float(row["entry_price"])) > 1e-12:
                log_df.loc[idx, "entry_price"] = real_entry_px
                if float(row.get("peak_price", 0) or 0) <= float(row["entry_price"]):
                    log_df.loc[idx, "peak_price"] = real_entry_px
                row = log_df.loc[idx]   # refreshed view for the trailing-stop check below

        # Partial take-profit (2026-09-17, see PARTIAL_TP_ROE_PCT's own
        # comment) -- checked BEFORE the trailing-stop section below, using
        # real margin_used/unrealized_pnl from the exchange (leverage-
        # agnostic ROE = pnl/margin_used, same pattern 30_live_executor.py's
        # own profit ratchet uses) rather than assuming any particular
        # leverage, since this script never calls set_leverage(). Fires AT
        # MOST once per position (partial_tp_done latches) -- halves the
        # CURRENT size, replaces the resting stop with one sized for the
        # remaining half so it's never left protecting a size that no
        # longer exists, and leaves peak_price/current_stop_px/the grace
        # period entirely alone -- the remaining half rides the exact same
        # trailing-stop logic as before, just smaller.
        pos = open_positions[coin]
        margin_used = float(pos.get("margin_used", 0) or 0)
        if margin_used > 0 and not bool(row.get("partial_tp_done")):
            roe = float(pos["unrealized_pnl"]) / margin_used
            if roe >= PARTIAL_TP_ROE_PCT:
                full_sz = abs(float(pos["szi"]))
                half_sz = broker.round_size(coin, full_sz / 2)
                if half_sz <= 0:
                    pass   # too small to split -- leave whole, let the trailing stop handle it
                elif not args.live:
                    print(f"  [DRY RUN] {row['symbol']}: partial TP would sell {half_sz} "
                          f"(ROE {roe:+.1%} >= {PARTIAL_TP_ROE_PCT:.0%}) -- no order sent.")
                else:
                    try:
                        since_ms = int(datetime.now(timezone.utc).timestamp() * 1000) - 2000
                        broker.market_close(coin, sz=half_sz)
                        remaining_sz = round(full_sz - half_sz, 10)
                        current_stop = float(row.get("current_stop_px", 0) or 0)
                        if remaining_sz > 0 and current_stop > 0:
                            try:
                                new_oid = _new_stop_oid(broker.stop_loss(coin, False, remaining_sz, current_stop))
                                if pd.notna(row.get("sl_oid")):
                                    try:
                                        broker.cancel_order(coin, int(row["sl_oid"]))
                                    except Exception:
                                        pass   # harmless if already gone
                                log_df.loc[idx, "sl_oid"] = new_oid
                            except Exception as e:
                                print(f"  {row['symbol']}: partial TP filled but re-sizing the "
                                      f"resting stop FAILED: {e} -- old stop still covers the "
                                      f"original full size (over-protective, not under-), will "
                                      f"retry the resize next cycle.")
                        try:
                            fills = broker.get_fills_since(coin, since_ms)
                            partial_pnl = sum(float(f["closedPnl"]) for f in fills if "Close" in f.get("dir", ""))
                        except Exception:
                            partial_pnl = None
                        log_df.loc[idx, "size"] = remaining_sz
                        log_df.loc[idx, "partial_tp_done"] = True
                        log_df.loc[idx, "partial_tp_pnl"] = partial_pnl
                        row = log_df.loc[idx]
                        pnl_str = f"${partial_pnl:+,.2f}" if partial_pnl is not None else "unknown (fills lookup failed)"
                        print(f"  {row['symbol']}: partial TP -- sold {half_sz} at ROE {roe:+.1%} "
                              f"(realized {pnl_str}), {remaining_sz} remaining on the trailing stop.")
                    except Exception as e:
                        print(f"  {row['symbol']}: partial TP FAILED: {e} -- position unchanged, retrying next cycle.")

        # Check for a new peak and ratchet the trailing stop up. Uses the
        # cheap ~90s-cached ticker snapshot (data_loader.get_all_tickers),
        # NOT fetch_intraday -- that has a 1-hour cache TTL, far too stale to
        # react to a fast-moving new listing on a 5-minute loop.
        current_price = None
        try:
            tickers = dl.get_all_tickers()
            t = tickers.get(row["symbol"])
            if t is not None:
                last = t.get("last") or t.get("close")
                current_price = float(last) if last is not None else None
        except Exception:
            pass
        if not current_price or current_price <= 0:
            continue

        peak = max(float(row.get("peak_price", 0) or 0), current_price)
        current_stop = float(row.get("current_stop_px", 0) or 0)

        # Grace period (2026-09-11, see TRAILING_GRACE_HOURS's own comment) --
        # peak_price still updates every cycle regardless (so the eventual
        # first post-grace ratchet is based on the REAL peak seen, not just
        # whatever price happens to be current the moment grace ends), but
        # current_stop_px only ever tightens once the position has been open
        # at least this long. Before that, only the wide INITIAL_STOP_PCT
        # stop (already live from entry) protects the position.
        hours_held = (datetime.now(timezone.utc) - pd.Timestamp(row["entry_at"])).total_seconds() / 3600
        new_stop = peak * (1 - TRAILING_STOP_PCT) if hours_held >= TRAILING_GRACE_HOURS else current_stop

        # peak_price is recorded UNCONDITIONALLY (bug fixed 2026-09-11): this
        # used to live inside the `if new_stop > current_stop` block below,
        # which during the grace window above is never true (new_stop is
        # forced equal to current_stop while grace is active) -- so the
        # logged peak would silently freeze at whatever it was when grace
        # started, and the FIRST post-grace ratchet would then compute off
        # that stale, understated peak instead of the real one, making the
        # eventual trailing stop LOOSER than TRAILING_STOP_PCT intends, the
        # opposite of the goal. Recording it every cycle regardless of
        # whether the resting stop order itself moves this cycle fixes that.
        log_df.loc[idx, "peak_price"] = peak

        if new_stop > current_stop:
            if args.live:
                try:
                    sz = float(row["size"])
                    new_oid = _new_stop_oid(broker.stop_loss(coin, False, sz, new_stop))   # place new stop FIRST
                    if pd.notna(row.get("sl_oid")):
                        try:
                            broker.cancel_order(coin, int(row["sl_oid"]))
                        except Exception:
                            pass   # harmless if already gone -- new stop is what matters
                    log_df.loc[idx, "sl_oid"] = new_oid
                except Exception as e:
                    print(f"  {row['symbol']}: trailing stop update FAILED, keeping old stop: {e}")
                    new_stop = current_stop   # resting order unchanged -- don't log a stop we couldn't act on
            log_df.loc[idx, "current_stop_px"] = new_stop

    log_df.to_csv(LOG_PATH, index=False)
    return log_df


# ============================================================
# Entry
# ============================================================
def _new_stop_oid(resp):
    """oid of a just-placed stop; raises if Hyperliquid rejected it.

    2026-11-06 audit: both stop replacements here ignored the response, so a
    rejected new stop still cancelled the old one (position left naked), and
    sl_oid was never updated -- from the 2nd trail on, the cancel hit an
    already-gone oid and every earlier trailed stop stayed resting."""
    if not isinstance(resp, dict) or resp.get("status") == "err":
        raise RuntimeError(f"stop rejected: {resp}")
    statuses = resp.get("response", {}).get("data", {}).get("statuses", [])
    errors = [st["error"] for st in statuses if isinstance(st, dict) and "error" in st]
    if errors:
        raise RuntimeError("stop rejected: " + "; ".join(errors))
    oids = [st[k]["oid"] for st in statuses if isinstance(st, dict) for k in ("resting", "filled") if k in st]
    return oids[0] if oids else None


def _resolve_coin(symbol, broker):
    naive_coin = symbol.split("/")[0]
    try:
        return broker.resolve_native_coin(naive_coin)
    except KeyError:
        return None


def try_enter(broker, symbol, last_price, args, log_df):
    coin = _resolve_coin(symbol, broker)
    base_row = {"symbol": symbol, "coin": coin, "detected_at": datetime.now(timezone.utc).isoformat()}

    if coin is None:
        return {**base_row, "status": "SKIPPED", "detail": "no coin mapping"}

    # Dedup guard (2026-07-24) -- without the momentum/volume gate, a
    # perpetually-thin listing that never crosses YOUNG_LISTING_MAX_DAYS
    # (confirmed happening for real: CASHCAT/GRAM keep getting re-flagged
    # "new" by _find_young_already_known on every single cycle, since
    # their daily-bar count never grows past the threshold) would
    # otherwise get a fresh entry attempt every cycle -- repeatedly
    # spending bucket capacity on the SAME symbol instead of leaving room
    # for other, genuinely new listings. One open or already-pending bet
    # per symbol at a time.
    if not log_df.empty:
        # BUG FIXED 2026-09-14 (found writing a test for this): log_df.get(
        # "closed", False) returns a bare scalar False when the column is
        # missing, not a Series -- and bool has no .fillna(), so this raised
        # AttributeError outright (not a silent wrong-answer like
        # _bucket_used_usd's identical-shaped bug above) the moment a
        # non-empty log without a "closed" column hit a DRY_RUN row. Same
        # fix as that one: an index-aligned Series of False is the correct
        # "no column at all" default for "not yet closed".
        closed_col = (log_df["closed"] if "closed" in log_df.columns
                     else pd.Series(False, index=log_df.index))
        existing = log_df[(log_df["symbol"] == symbol) &
                           (log_df["status"].isin(["OPEN", "WATCHING"]) |
                            ((log_df["status"] == "DRY_RUN") & (~closed_col.fillna(False))))]
        if not existing.empty:
            return {**base_row, "status": "SKIPPED_ALREADY_BET",
                    "detail": f"already has a {existing.iloc[-1]['status']} bet logged, not re-entering"}

    # Already-held guard (2026-10-27): Scout runs on the shared main wallet,
    # so a coin the account already holds -- usually a manual position, like
    # the user's own XTEN that day -- would get a $25 bet stacked on top of
    # it, mixing a bot lot into a manual position. A failed lookup leaves the
    # symbol WATCHING (retried next check) rather than entering blind.
    try:
        held = broker.get_open_positions()
    except Exception as e:
        return {**base_row, "status": "WATCHING", "detail": f"position check failed ({e}), retrying"}
    if coin in held:
        print(f"  {symbol} ({coin}): account already holds a position -- not stacking a Scout bet on it.")
        return {**base_row, "status": "SKIPPED_ALREADY_HELD",
                "detail": "account already holds this coin (manual or other bot lot)"}

    bucket_used = _bucket_used_usd(log_df)
    if bucket_used + BET_SIZE_USD > BUCKET_CAP_USD:
        print(f"  {symbol}: bucket full (${bucket_used:,.2f} + ${BET_SIZE_USD:,.2f} > "
              f"${BUCKET_CAP_USD:,.2f} cap) -- skipping.")
        return {**base_row, "status": "SKIPPED_BUCKET_FULL",
                "detail": f"bucket ${bucket_used:,.2f} would exceed ${BUCKET_CAP_USD:,.0f} cap"}

    # SpreadFilter (2026-09-11, ported from Freqtrade) -- Scout had ZERO
    # order-book awareness before this: get_live_price() only ever reads
    # the last-trade ticker, never bid/ask. A brand-new listing with no
    # real liquidity yet can show a "last price" from a single stale/thin
    # trade while the actual tradeable spread is enormous -- the chase
    # limit above would fill far worse than last_price implies, or not at
    # all. MAX_SPREAD_PCT=3% here (vs 30_live_executor.py's 0.5%) since a
    # NORMAL young listing legitimately has a wider spread than an
    # established coin; this only rejects the genuinely-no-liquidity-yet
    # case.
    best_bid, best_ask = broker.get_best_bid_ask(coin)
    if best_bid and best_ask and best_bid > 0:
        spread_pct = (best_ask - best_bid) / best_bid
        if spread_pct > MAX_SPREAD_PCT:
            print(f"  {symbol} ({coin}): spread {spread_pct:.1%} exceeds {MAX_SPREAD_PCT:.0%} cap "
                  f"(bid ${best_bid:,.6g} / ask ${best_ask:,.6g}) -- no real liquidity yet, waiting.")
            return {**base_row, "status": "WATCHING",
                    "detail": f"spread {spread_pct:.1%} exceeds {MAX_SPREAD_PCT:.0%} cap, no liquidity yet"}

    sz = broker.round_size(coin, BET_SIZE_USD / last_price)
    if sz <= 0:
        return {**base_row, "status": "SKIPPED", "detail": "size rounds to 0"}

    initial_stop = last_price * (1 - INITIAL_STOP_PCT)
    chase_px = last_price * (1 + ENTRY_CHASE_TOLERANCE)
    print(f"  {symbol} ({coin}): LONG {sz} @ ~${last_price:,.6g} (up to ${chase_px:,.6g})  "
          f"initial stop ${initial_stop:,.6g}")

    status, detail, sl_oid, entry_price = "DRY_RUN", "no order sent", None, last_price
    if getattr(args, "shadow", False):
        # 30_live_executor.py --shadow (2026-11-21): log the would-be bet, send
        # nothing. Open-bet management only acts on status OPEN, so this row
        # is never treated as a real position.
        status, detail = "SHADOW", "SHADOW mode (--shadow) -- order NOT sent"
        print("  -> [SHADOW] scout entry NOT sent.")
    elif args.live:
        try:
            entry_resp = broker.bracket_entry(coin, True, sz, chase_px, initial_stop)
            # Two distinct rejection shapes, both must raise or a rejected
            # order gets logged as a success (caught for real tonight in
            # 30_live_executor.py: an unauthorized agent wallet returns
            # top-level {"status": "err", "response": "<string>"}, which has
            # no ["data"]["statuses"] at all).
            if isinstance(entry_resp, dict) and entry_resp.get("status") == "err":
                raise RuntimeError(str(entry_resp.get("response", "unknown top-level rejection")))
            statuses = entry_resp.get("response", {}).get("data", {}).get("statuses", [])
            errors = [s["error"] for s in statuses if isinstance(s, dict) and "error" in s]
            if errors:
                raise RuntimeError("; ".join(errors))
            oids = [s[k]["oid"] for s in statuses if isinstance(s, dict)
                    for k in ("resting", "filled") if k in s]
            sl_oid = oids[1] if len(oids) > 1 else None
            status, detail = "OPEN", str(entry_resp)
        except Exception as e:
            status, detail = "ERROR", f"entry failed: {e}"
            print(f"  -> ERROR: {e}")

    return {**base_row, "status": status, "detail": detail, "entry_at": datetime.now(timezone.utc).isoformat(),
            "entry_price": entry_price, "size": sz, "sl_oid": sl_oid,
            "peak_price": entry_price, "current_stop_px": initial_stop}


def _listing_age_hours(symbol: str) -> float:
    """Hours since the symbol's first hourly candle. Without `since`, ccxt
    asks for the last `limit` bars, so for anything younger than that the
    first bar returned IS the listing hour. No bars yet = just listed (0h)."""
    raw = dl._get_exchange().fetch_ohlcv(symbol, timeframe="1h", limit=200)
    if not raw:
        return 0.0
    return (time.time() * 1000 - raw[0][0]) / 3_600_000


def _entry_age_gate(symbol: str):
    """None if the listing is still young enough to enter, else the log row
    fields explaining why not. A failed age check waits (WATCHING) rather
    than entering blind."""
    try:
        age = _listing_age_hours(symbol)
    except Exception as e:
        return {"status": "WATCHING", "detail": f"listing-age check failed ({e}), retrying"}
    if age > MAX_ENTRY_AGE_HOURS:
        print(f"  {symbol}: listed ~{age:.1f}h ago (> {MAX_ENTRY_AGE_HOURS:g}h) -- missed the "
              f"launch window, not chasing it.")
        return {"status": "SKIPPED_TOO_OLD",
                "detail": f"listed ~{age:.1f}h ago, past the {MAX_ENTRY_AGE_HOURS:g}h entry window"}
    return None


# ============================================================
# Main
# ============================================================
def run_once(broker, args):
    print("=" * 70)
    _mode = "SHADOW" if getattr(args, "shadow", False) else ("LIVE" if args.live else "DRY_RUN")
    print(f"  SCOUT — NEW LISTING SNIPER  [{_mode}]  profile={args.profile}")
    print(f"  {datetime.now():%Y-%m-%d %H:%M}")  # naive-ok: cosmetic console header only
    print(f"  Bucket: ${BET_SIZE_USD:,.0f}/bet, ${BUCKET_CAP_USD:,.0f} total cap")
    print("=" * 70)

    print("\n  Reconciling open speculative bets (trailing stop + closed P&L)...")
    log_df = reconcile_open_bets(broker, args)

    print("\n  Checking for new listings...")
    new_symbols = detect_new_listings()
    log_df = _load_log()
    if new_symbols:
        new_rows = []
        for symbol in new_symbols:
            print(f"  DETECTED: {symbol}")
            gate = _entry_age_gate(symbol)
            if gate:
                new_rows.append({"symbol": symbol, "detected_at": datetime.now(timezone.utc).isoformat(),
                                  **gate})
                continue
            last_price = get_live_price(symbol)
            if last_price is None:
                # No ticker snapshot yet for a brand-new symbol -- leave it
                # WATCHING, retried (still with no momentum/volume gate,
                # just waiting for a price to exist at all) next cycle.
                print(f"  {symbol}: no ticker price yet, will enter next cycle")
                new_rows.append({"symbol": symbol, "detected_at": datetime.now(timezone.utc).isoformat(),
                                  "status": "WATCHING", "detail": "no ticker price yet"})
                continue
            entry_row = try_enter(broker, symbol, last_price, args, log_df)
            new_rows.append(entry_row)
        _append_log(new_rows)
        log_df = _load_log()

    print("\n  Retrying listings still awaiting a first price...")
    watching_mask = log_df["status"] == "WATCHING" if not log_df.empty else pd.Series(dtype=bool)
    for idx in log_df[watching_mask].index if not log_df.empty else []:
        row = log_df.loc[idx]
        gate = _entry_age_gate(row["symbol"])
        if gate:
            log_df.loc[idx, "status"] = gate["status"]
            log_df.loc[idx, "detail"] = gate["detail"]
            continue
        last_price = get_live_price(row["symbol"])
        if last_price is None:
            continue   # still no ticker snapshot -- keep watching

        entry_row = try_enter(broker, row["symbol"], last_price, args, log_df)
        log_df.loc[idx, "status"] = entry_row["status"]
        log_df.loc[idx, "detail"] = entry_row["detail"]
        for col in ("entry_at", "entry_price", "size", "sl_oid", "peak_price", "current_stop_px"):
            if col in entry_row:
                log_df.loc[idx, col] = entry_row[col]

    log_df.to_csv(LOG_PATH, index=False)
    print("\nNew listing sniper run complete.")


def main():
    p = argparse.ArgumentParser(description="Scout -- new-listing sniper, bounded speculative bucket, standalone bot with its own wallet")
    # "scout" (config.scout.json) is Scout's own real wallet and the default --
    # this script is Scout's entire identity, not a bolt-on invoked from
    # 30_live_executor.py anymore. "main"/"aggressive"/"conservative" remain
    # selectable here only so Scout's logic can be dry-run/tested against
    # one of those wallets' read-only data without needing a 4th wallet
    # funded yet; "testnet" is the sandbox. The known-listings cache stays
    # shared across all of them (see KNOWN_LISTINGS_PATH's own docstring
    # note -- market-wide fact, not per-wallet); only the bet log differs.
    p.add_argument("--profile", choices=["scout", "main", "aggressive", "conservative", "testnet"], default="scout")
    p.add_argument("--live", action="store_true", help="Actually place orders. Without this, dry-run only.")
    p.add_argument("--shadow", action="store_true",
                   help="Never open a NEW bet (logged as SHADOW instead); with --live, open bets are still managed.")
    p.add_argument("--loop", action="store_true", help="Run forever, sleeping --interval minutes between checks.")
    p.add_argument("--interval", type=int, default=5, metavar="MINUTES",
                   help="Minutes between checks in --loop mode (default 5 -- a fast-moving new "
                        "listing's trailing stop needs to react quickly).")
    args = p.parse_args()

    if args.profile != "scout":
        global LOG_PATH
        LOG_PATH = os.path.join(SUITE_DIR, f"{args.profile}_listing_bets_log.csv")

    broker = HyperliquidBroker(profile=args.profile)

    if not args.loop:
        run_once(broker, args)
        return

    print(f"[Scout] Continuous mode -- checking every {args.interval} minute(s). Ctrl+C to stop.\n")
    while True:
        try:
            run_once(broker, args)
        except Exception:
            import traceback
            print(f"\n[Scout] Iteration failed, will retry next cycle:\n{traceback.format_exc()}")
        try:
            time.sleep(args.interval * 60)
        except KeyboardInterrupt:
            print("\n[Scout] Stopped.")
            break


if __name__ == "__main__":
    main()
