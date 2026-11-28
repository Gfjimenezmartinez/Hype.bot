"""
================================================================
Crypto Quant Suite — Shared Data Loader (Hyperliquid / ccxt)
================================================================
Fetches OHLCV for Hyperliquid perpetuals via ccxt, with parquet
caching so each script re-uses the same files instead of hitting
the exchange repeatedly per run.

Universe is dynamic by default: top N by 24h % gain + top N by
24h notional volume on Hyperliquid perpetuals (majors like BTC/ETH
show up naturally via the volume ranking). Pass an explicit
`symbols` dict, or override via run.py --tickers, to pin a fixed
set instead.
================================================================
"""

import os
import sys
import time
import random
import math
import json
import hashlib
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import ccxt
import requests.adapters

# Windows' default console codepage (cp1252) can't encode the Unicode
# symbols (checkmarks, em-dashes, box-drawing) used in print statements
# throughout this suite -- without this, an error message trying to
# print e.g. a checkmark crashes with UnicodeEncodeError and masks
# whatever the ACTUAL error was. Every script imports this module first,
# so fixing stdout/stderr encoding here covers the whole suite. Wrapped
# in try/except since reconfigure() can fail on some redirected streams
# (e.g. certain CI/pipe setups) -- not worth hard-failing over.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ── Cache directory (same folder as this file) ─────────────────
_DIR      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_DIR, ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# ============================================================
# Generic JSON TTL Cache -- shared by every "which X won walk-forward
# validation, re-check at most once per ttl_hours" cache in this suite
# (Script 21's controller selection, Script 25's timeframe selection,
# Script 26's model selection, Script 28's pairs screen). These all had
# the same load-check-recompute-save shape independently copy-pasted
# once per script; centralized here since every script already imports
# this module for CACHE_DIR anyway.
# ============================================================
def load_json_cache(path: str) -> dict:
    """Best-effort JSON cache load -- returns {} on missing/corrupt file."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_json_cache(path: str, cache: dict):
    """Best-effort JSON cache save -- worst case, a later call just gets
    a miss and recomputes instead of failing outright."""
    try:
        with open(path, "w") as f:
            json.dump(cache, f)
    except Exception:
        pass


def get_or_refresh_cache(path: str, ttl_hours: float, compute_fn, key: str = None):
    """
    Generic TTL-cached compute. `key=None` treats the whole file as one
    entry (e.g. Script 28's universe-wide pairs screen); otherwise
    `cache[key]` is a per-item entry (e.g. per-ticker). Calls
    `compute_fn()` and caches its return value at most once per
    ttl_hours per key; every other call within that window returns the
    cached value without invoking `compute_fn`.
    """
    cache = load_json_cache(path)
    # time.time() (real UTC epoch), NOT pd.Timestamp.now().timestamp() -- a
    # naive pandas Timestamp's .timestamp() treats the local wall-clock
    # value AS IF it were already UTC, so it's off from a real epoch by
    # the system's UTC offset (confirmed: ~7h off on this machine). Self-
    # contained here (this ts is only ever compared against another ts
    # this same function wrote), so it was never a live bug in THIS
    # function specifically -- fixed anyway for consistency with the real
    # bugs the same pattern caused elsewhere in this file (see
    # _cache_valid and the `since` cursors below, both fixed 2026-09-14).
    now = time.time()
    entry = cache if key is None else cache.get(key)
    if entry and (now - entry.get("ts", 0)) / 3600 < ttl_hours:
        return entry["value"]

    value = compute_fn()
    new_entry = {"ts": now, "value": value}
    cache = new_entry if key is None else {**cache, key: new_entry}
    save_json_cache(path, cache)
    return value

# ============================================================
# CONFIG
# ============================================================
TIMEFRAME     = "1d"
LOOKBACK_DAYS = 365
N_GAINERS     = 5
N_VOLUME      = 5
MIN_QUOTE_VOL = 1_000_000   # filter out illiquid/dead perp markets
ALL_LIQUID_UNIVERSE = True  # scan every perp clearing MIN_QUOTE_VOL (~58 of
                             # 232 markets), not just today's top gainers/volume.
                             # Set False to fall back to the narrower N_GAINERS +
                             # N_VOLUME selection.
_QUIET        = False

# Well-known majors — used to resolve --tickers overrides even when a
# name isn't in today's dynamic top-gainers/top-volume snapshot. Every
# symbol below was live-verified against Hyperliquid's actual market
# list before being added here (ex.load_markets(), swap markets only).
COMMON_SYMBOLS = {
    "BTC":   "BTC/USDC:USDC",
    "ETH":   "ETH/USDC:USDC",
    "HYPE":  "HYPE/USDC:USDC",
    "PAXG":  "PAXG/USDC:USDC",
    "ZEC":   "ZEC/USDC:USDC",
    "PENGU": "PENGU/USDC:USDC",
    "XRP":   "XRP/USDC:USDC",
    "LIT":   "LIT/USDC:USDC",
    "SOL":   "SOL/USDC:USDC",
    "CRV":   "CRV/USDC:USDC",
    "SUI":   "SUI/USDC:USDC",
}

DISPLAY_NAMES = {
    "BTC":   "Bitcoin",
    "ETH":   "Ethereum",
    "HYPE":  "Hyperliquid",
    "PAXG":  "PAX Gold",
    "ZEC":   "Zcash",
    "PENGU": "Pudgy Penguins",
    "XRP":   "XRP",
    "LIT":   "Lighter",
    "SOL":   "Solana",
    "CRV":   "Curve DAO",
    "SUI":   "Sui",
}

def price_decimals(price: float) -> int:
    """
    Decimal places needed to keep a price meaningful for sub-$1 crypto
    assets -- e.g. 5 decimals for $0.02166 (PROMPT) rather than rounding
    to $0.02. Majors like BTC/ETH stay at the usual 2 decimals; sub-$1
    tokens get enough decimals for ~4 significant figures (capped at 8).

    A plain int (not a formatted string) so it can round an actual float
    used downstream -- e.g. Script 17's entry/SL/TP levels, not just a
    printed display. A fixed round(x, 2) on a sub-cent token like CHIP
    ($0.0316) collapses entry AND stop-loss to the same $0.03, putting
    the real stop at the entry price -- every fill then trips the stop
    on the very next tick.
    """
    ap = abs(price)
    if ap == 0 or ap >= 1:
        return 2
    return min(int(-math.floor(math.log10(ap) + 1e-12)) + 3, 8)


def format_price(price: float) -> str:
    """Format a price with enough decimals to stay meaningful for sub-$1
    crypto assets -- see price_decimals()."""
    return f"${price:,.{price_decimals(price)}f}"


_exchange = None


def _get_exchange():
    global _exchange
    if _exchange is None:
        # enableRateLimit (2026-08-11, confirmed live cause of a real
        # incident): this ONE shared client is reused across every worker
        # thread in this suite (GENERATE_PLAN_MAX_WORKERS=8 concurrent
        # generate_plan() calls in 30_live_executor.py, momentum's own
        # 20-worker intraday fetch, etc.) -- without this flag, ccxt applies
        # NO client-side pacing at all, so every thread just fires requests
        # as fast as it can. The only protection was reactive (retry-after-
        # 429-with-backoff in _fetch_with_retry/fetch_funding_history), which
        # under real concurrency means several threads independently retry
        # on roughly the same cadence and keep re-triggering the same rate
        # limit rather than avoiding it -- observed live as a 429 storm
        # across many DIFFERENT tickers simultaneously (JTO/ACE/ETHFI/TAO/
        # ONDO all in one burst), each burning up to ~40s of retry backoff,
        # making a cycle take many minutes instead of seconds. enableRateLimit
        # makes ccxt throttle every call THROUGH THIS SHARED INSTANCE to the
        # exchange's own documented pace automatically -- since every thread
        # uses the same _exchange object, this naturally serializes/paces
        # them instead of letting them pile up. Standard ccxt practice for
        # exactly this failure mode; doesn't change any request's content,
        # only its pacing.
        _exchange = ccxt.hyperliquid({"enableRateLimit": True})
        _exchange.load_markets()
        # Connection-pool sizing (2026-09-15, found reviewing a live run's
        # own log): ccxt's underlying requests.Session defaults to a
        # pool_maxsize of 10, but this ONE shared client (see this
        # function's own comment on why it's shared across every worker
        # thread) gets hit by up to MOMENTUM_MAX_WORKERS=20 concurrent
        # threads at once (27_momentum_screener.py's fetch_intraday) --
        # every request past the first 10 concurrently-open connections
        # was discarding its connection and opening a fresh one instead of
        # reusing the pool ("Connection pool is full, discarding
        # connection" warning, confirmed live 2026-09-15 on a real --live
        # run). Purely a session-tuning fix -- doesn't change what gets
        # requested or the enableRateLimit pacing above, just lets
        # concurrent requests actually reuse pooled connections. Sized
        # with headroom over the suite's largest concurrent worker count
        # (20) rather than matching it exactly. Wrapped in try/except,
        # same fail-open convention as everywhere else in this module --
        # worst case on failure is today's default pool sizing, never a
        # broken client.
        try:
            _adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
            _exchange.session.mount("https://", _adapter)
            _exchange.session.mount("http://", _adapter)
        except Exception:
            pass
    return _exchange


def _fetch_with_retry(fn, *args, max_retries=4, base_delay=3.0, **kwargs):
    """Retry a ccxt call with exponential backoff on ccxt.NetworkError
    (covers RateLimitExceeded/DDoSProtection/RequestTimeout/
    ExchangeNotAvailable -- all subclasses in ccxt's hierarchy). Without
    this, a single transient 429 permanently drops that ticker's data for
    the rest of the 12h cache window and every script that calls
    load_all_assets() in the meantime silently runs one ticker short --
    observed happening in practice during a full run.py pass across ~37
    scripts' worth of sequential fetches."""
    rate_limited_retries = 0
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn(*args, **kwargs)
        except (ccxt.RateLimitExceeded, ccxt.DDoSProtection):
            # 429s get their own longer, JITTERED schedule (2026-10-29, live:
            # 20-22 of 81 day-screener fetches lost every cycle -- all 20
            # momentum workers hit the 429 together and the fixed 3/6/9s
            # backoff retried them together too, re-tripping the same limit).
            rate_limited_retries += 1
            if rate_limited_retries > 6:
                raise
            time.sleep(min(30.0, base_delay * 2 ** (rate_limited_retries - 1)) * random.uniform(0.5, 1.5))
            attempt -= 1   # rate-limit waits don't use up the ordinary retry budget
        except ccxt.NetworkError:
            if attempt >= max_retries:
                raise
            time.sleep(base_delay * attempt)


# ============================================================
# CACHE HELPERS
# ============================================================

def _cache_path(symbol: str, period_days: int) -> str:
    key = hashlib.md5(f"{symbol}_{period_days}".encode()).hexdigest()[:10]
    safe = symbol.replace("/", "_").replace(":", "_")
    return os.path.join(CACHE_DIR, f"{safe}_{key}.parquet")


def _cache_valid(path: str, max_age_hours: float = 12.0) -> bool:
    if not os.path.exists(path):
        return False
    # BUG FIXED 2026-09-14 (found writing a test for this): os.path.getmtime
    # is a real UTC epoch; pd.Timestamp.now().timestamp() on a naive
    # Timestamp is NOT -- it treats the local wall-clock value as if it
    # were already UTC, landing off from a true epoch by the system's UTC
    # offset (confirmed ~7h off on this machine, America/Los_Angeles).
    # Comparing the two meant every cache file's computed age was wrong by
    # that same ~7h, in the direction that makes a cache look FRESHER than
    # it really is -- e.g. a file that's actually 13h old (should be
    # treated as expired past a 12h TTL) measured as only ~6h old and
    # served as still-valid, silently extending every cache TTL in this
    # suite by the local UTC offset. time.time() is a real epoch, matching
    # os.path.getmtime's own convention.
    age_h = (time.time() - os.path.getmtime(path)) / 3600
    return age_h < max_age_hours


def _written_since_utc_midnight(path: str) -> bool:
    """Daily-bar cache rule (2026-11-26): a file written before today's UTC
    midnight holds YESTERDAY's bar as a partial candle that now looks closed
    (drop_forming_bar can't tell -- its timestamp is a past day). Refetch once
    per symbol after each midnight so the closed bar has its real close."""
    midnight = pd.Timestamp(time.time(), unit="s").normalize().timestamp()
    return os.path.getmtime(path) >= midnight


def drop_forming_bar(df, interval: str = "1d"):
    """Return df without its last row if that row is a bar still forming
    right now (bar open + interval > current UTC time). ccxt/Hyperliquid
    candles are indexed by OPEN time and the last one updates intraday.
    Historical windows (backtests, replays) are returned unchanged.
    2026-11-26: signals in 17_trade_planner were judged on today's partial
    daily bar while every replay judged closed bars -- a 04:00 UTC quantile
    signal survived to the close only 57% of the time."""
    if df is None or len(df) == 0:
        return df
    try:
        last_open = pd.Timestamp(df.index[-1])
        if last_open.tzinfo is not None:
            last_open = last_open.tz_convert("UTC").tz_localize(None)
        now = pd.Timestamp(time.time(), unit="s")
        if last_open + pd.Timedelta(interval) > now:
            return df.iloc[:-1]
    except Exception:
        pass
    return df


def clear_cache():
    """Delete all cached parquet files."""
    for f in os.listdir(CACHE_DIR):
        if f.endswith(".parquet"):
            os.remove(os.path.join(CACHE_DIR, f))
    print("Cache cleared.")


_cache_write_warned = False

def _try_cache_write(df: "pd.DataFrame", cpath: str):
    """
    Best-effort cache write. Failures are non-fatal (fresh data still
    gets returned), but silently swallowing every failure forever hid a
    real bug for a long time: without pyarrow/fastparquet installed,
    every write fails and every run refetches from Hyperliquid with zero
    caching benefit, with no visible sign anything was wrong. Warn once
    per process instead of staying silent forever.
    """
    global _cache_write_warned
    try:
        df.to_parquet(cpath)
    except Exception as e:
        if not _cache_write_warned:
            print(f"[data_loader] WARNING: parquet cache write failed ({e}) — "
                  f"every run will refetch from Hyperliquid with no caching. "
                  f"Run: pip install pyarrow")
            _cache_write_warned = True


# ============================================================
# DYNAMIC UNIVERSE — top gainers + top volume
# ============================================================

_ticker_cache = {"data": None, "ts": 0.0}


def get_all_tickers(ttl: float = 90.0) -> dict:
    """
    Bulk fetch_tickers() for every native Hyperliquid crypto perp (swap
    markets), cached in-memory for `ttl` seconds. This single call is the
    slow part of any universe-wide operation (~10-15s for the full
    ~450-market book) — callers that need a full-universe snapshot
    (get_top_universe, the momentum screener) should go through this
    instead of calling ex.fetch_tickers() directly, so a burst of calls
    within the TTL window is nearly free.

    Each ticker's "info" dict also carries "funding" (current funding
    rate) and "openInterest" (base units) straight from Hyperliquid, at
    no extra request cost.
    """
    now = time.time()
    if _ticker_cache["data"] is not None and (now - _ticker_cache["ts"]) < ttl:
        return _ticker_cache["data"]

    ex = _get_exchange()
    # Hyperliquid also lists tokenized stocks, indices, forex, and
    # pre-IPO equity under hyphenated base symbols across several prefixes
    # (XYZ-TSLA, FLX-NVDA, VNTL-SPACEX, KM-EUR, MKTS-US500, CASH-BABA,
    # PARA-TOTAL2, ...) — every genuine native crypto perp is a plain
    # ticker with no hyphen, so filtering on that keeps this crypto-only
    # without having to enumerate (and keep re-discovering) every prefix.
    swap_symbols = [s for s, m in ex.markets.items()
                    if m.get("swap") and "-" not in s.split("/")[0]]
    tickers = _fetch_with_retry(ex.fetch_tickers, swap_symbols)
    _ticker_cache["data"] = tickers
    _ticker_cache["ts"] = now
    return tickers


UNIVERSE_SNAPSHOT_LOG_PATH = os.path.join(_DIR, "universe_snapshot_log.csv")


def log_universe_snapshot(tickers) -> None:
    """
    Point-in-time universe record -- 2026-09-11, real gap found reviewing
    this suite's backtest methodology against hedge-fund-quant practice:
    every backtest this session ran TODAY's tradeable coin list against
    historical prices, silently assuming every coin existed/was tradeable
    the whole lookback window. Confirmed live it wasn't true for at least
    5 of 75 currently-scanned assets (CASHCAT 62d real history, GRAM 71d,
    CHIP 142d, SKR 232d, LIT 263d) -- and there's no way to see, from
    today's data alone, what was tradeable but has since been DELISTED
    (pure survivorship bias, invisible from the current universe by
    construction).

    Can't be fixed retroactively -- Hyperliquid exposes no historical
    "what was listed on date X" API, and this suite never logged it
    before now. What this DOES do: start recording the real, point-in-
    time universe from today forward, so every FUTURE backtest has
    genuine historical universe membership to filter against instead of
    implicitly assuming today's list always existed.

    Append-only. Only writes a new row when the ticker SET actually
    changed since the last logged snapshot -- called every live cycle
    (every few minutes) but the real universe only changes rarely (a new
    listing, a delisting), so this stays cheap instead of rewriting the
    file every cycle for no reason. A corrupt/unreadable existing log
    never blocks live trading -- worst case it just re-logs fresh.
    """
    tickers = sorted(set(tickers))
    last_set = None
    if os.path.exists(UNIVERSE_SNAPSHOT_LOG_PATH):
        try:
            existing = pd.read_csv(UNIVERSE_SNAPSHOT_LOG_PATH)
            if not existing.empty:
                last_set = sorted(str(existing["tickers"].iloc[-1]).split(","))
        except Exception:
            pass
    if last_set == tickers:
        return

    row = pd.DataFrame([{
        "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "n_tickers": len(tickers),
        "tickers": ",".join(tickers),
    }])
    header = not os.path.exists(UNIVERSE_SNAPSHOT_LOG_PATH)
    try:
        row.to_csv(UNIVERSE_SNAPSHOT_LOG_PATH, mode="a", header=header, index=False)
    except Exception as e:
        print(f"  [universe snapshot] log write failed (non-fatal): {e}")


def get_top_universe(n_gainers: int = N_GAINERS, n_volume: int = N_VOLUME,
                      min_quote_vol: float = MIN_QUOTE_VOL, all_liquid: bool = ALL_LIQUID_UNIVERSE) -> dict:
    """
    Rank Hyperliquid perpetuals by 24h % change (previousClose -> last)
    and by 24h notional volume (quoteVolume).

    If all_liquid (default, see ALL_LIQUID_UNIVERSE below): returns every
    perp clearing min_quote_vol -- the full liquid tradeable universe
    (~58 markets as of this writing out of 232 total; the other ~174
    don't clear the $1M/24h liquidity bar and are excluded on purpose --
    thin books mean wide spreads, poor fills, and easier manipulation,
    not a real opportunity).

    Otherwise: top n_gainers + top n_volume, deduped and backfilled from
    the volume ranking to reach n_gainers+n_volume total when there's
    overlap (the original, narrower default).

    Returns dict {display_name: exchange_symbol}.
    """
    tickers = get_all_tickers()

    rows = []
    for sym, t in tickers.items():
        prev = t.get("previousClose")
        last = t.get("last") or t.get("close")
        qvol = t.get("quoteVolume") or 0.0
        if not prev or not last or qvol < min_quote_vol:
            continue
        rows.append({
            "symbol": sym,
            "pct_change": (last - prev) / prev,
            "quote_volume": qvol,
        })

    if not rows:
        raise RuntimeError("No valid Hyperliquid tickers returned — check connectivity.")

    df = pd.DataFrame(rows)

    if all_liquid:
        return {row.symbol.split("/")[0]: row.symbol for row in df.itertuples()}

    gainers   = df.sort_values("pct_change", ascending=False)
    by_volume = df.sort_values("quote_volume", ascending=False)

    chosen = list(gainers.head(n_gainers)["symbol"])
    for sym in by_volume["symbol"]:
        if len(chosen) >= n_gainers + n_volume:
            break
        if sym not in chosen:
            chosen.append(sym)

    return {sym.split("/")[0]: sym for sym in chosen}


# SYMBOLS defaults to the live dynamic universe at import time. run.py's
# --tickers flag (or a direct assignment) can replace this with a fixed
# subset; load_all_assets() falls back to this module global whenever it
# isn't given an explicit symbols dict.
#
# LAST_UNIVERSE_CACHE_PATH persists the last successfully-fetched dynamic
# universe to disk. Confirmed happening in practice, twice, on 2026-07-24
# during a live --loop run: a transient Hyperliquid 429 at import time
# used to fall straight back to the 11-name COMMON_SYMBOLS list -- a
# silent, much narrower universe than intended for the rest of that
# process's life (import only runs once per process; a 429 that clears
# 30 seconds later never gets retried). Falling back to YESTERDAY'S REAL
# universe instead is a far smaller behavior change than falling back to
# 11 fixed majors, and self-heals the next time the process restarts
# with the exchange reachable again.
LAST_UNIVERSE_CACHE_PATH = os.path.join(CACHE_DIR, "last_universe.json")


def _save_last_universe(symbols: dict):
    try:
        with open(LAST_UNIVERSE_CACHE_PATH, "w") as f:
            json.dump({"symbols": symbols, "ts": time.time()}, f)
    except Exception:
        pass   # best-effort -- a failed cache write shouldn't block startup


def _load_last_universe():
    """Returns (symbols, age_hours) or (None, None) if no cache exists /
    it's unreadable."""
    try:
        with open(LAST_UNIVERSE_CACHE_PATH) as f:
            saved = json.load(f)
        age_hours = (time.time() - saved["ts"]) / 3600
        return saved["symbols"], age_hours
    except Exception:
        return None, None


try:
    SYMBOLS = get_top_universe()
    _save_last_universe(SYMBOLS)
except Exception as e:
    _cached_symbols, _cache_age_h = _load_last_universe()
    if _cached_symbols:
        print(f"[data_loader] Could not fetch live universe at import ({e}) — "
              f"falling back to the last successfully-fetched universe "
              f"({len(_cached_symbols)} tickers, {_cache_age_h:.1f}h old).")
        SYMBOLS = _cached_symbols
    else:
        print(f"[data_loader] Could not fetch live universe at import ({e}) — "
              f"no prior cached universe exists yet, falling back to common majors.")
        SYMBOLS = dict(COMMON_SYMBOLS)


# ============================================================
# DATA FETCHER
# ============================================================

def fetch_ohlcv(symbol: str, period_days: int = LOOKBACK_DAYS,
                 use_cache: bool = True) -> "pd.DataFrame":
    """
    Fetch daily OHLCV for a Hyperliquid perp (e.g. 'BTC/USDC:USDC') via
    ccxt, with parquet caching.

    Returns DataFrame with columns:
        open, high, low, close, volume,
        log_return, simple_return, volatility_20d
    Index: DatetimeIndex (date). Returns None on failure.
    """
    cpath = _cache_path(symbol, period_days)

    # ── Try cache first ──────────────────────────────────────
    if use_cache and _cache_valid(cpath) and _written_since_utc_midnight(cpath):
        try:
            return pd.read_parquet(cpath)
        except Exception:
            pass  # fall through to fresh fetch

    # ── Fresh download ───────────────────────────────────────
    try:
        ex  = _get_exchange()
        raw = _fetch_with_retry(ex.fetch_ohlcv, symbol, timeframe=TIMEFRAME, limit=period_days + 30)
        if not raw or len(raw) < 30:
            print(f"  ✗ {symbol}: insufficient data")
            return None

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df.index.name = "timestamp"
        df = df[df["close"] > 0].copy()
        df = df.iloc[-period_days:]

        # Crypto trades 24/7 — annualize with 365, not the 252-trading-day
        # convention used for equities.
        df["log_return"]     = np.log(df["close"]).diff()
        df["simple_return"]  = df["close"].pct_change()
        df["volatility_20d"] = df["log_return"].rolling(20).std() * np.sqrt(365)
        df.dropna(subset=["log_return"], inplace=True)

        # Save to cache
        _try_cache_write(df, cpath)

        return df

    except Exception as e:
        print(f"  ✗ {symbol}: {e}")
        return None


def load_all_assets(
    symbols: dict = None,
    period_days: int = None,
    min_rows: int = 60,
    use_cache: bool = True,
    verbose: bool = None,
) -> dict:
    """
    Fetch data for every symbol. Uses parquet cache (12-hour TTL)
    so repeated calls within the same session are instant.
    Returns dict {name: DataFrame}.
    """
    if symbols is None:
        symbols = SYMBOLS
    if period_days is None:
        period_days = LOOKBACK_DAYS
    if verbose is None:
        verbose = not _QUIET

    if verbose:
        print("=" * 65)
        print("FETCHING MARKET DATA  (Hyperliquid / ccxt)")
        print("=" * 65)

    assets = {}
    for name, symbol in symbols.items():
        df = fetch_ohlcv(symbol, period_days, use_cache=use_cache)
        if df is not None and len(df) >= min_rows:
            assets[name] = df
            if verbose:
                price_str = f"{format_price(df['close'].iloc[-1]):>11}"
                print(f"  ✓ {name:<10} {symbol:<18} {len(df):>3}d  close={price_str}")
        else:
            if verbose:
                rows = len(df) if df is not None else 0
                print(f"  ✗ {name:<10} {symbol:<18} only {rows} rows — skipped")

    if verbose:
        print(f"\n  Loaded {len(assets)} / {len(symbols)} assets.\n")
    return assets


# ============================================================
# INTRADAY DATA
# ============================================================

INTRADAY_INTERVALS = {"1m": 7, "5m": 60, "15m": 60, "1h": 730}
_INTERVAL_MINUTES   = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}

def fetch_intraday(symbol: str, interval: str = "5m",
                   use_cache: bool = True, limit: int = None) -> "pd.DataFrame":
    """
    Fetch intraday OHLCV via ccxt/Hyperliquid.
    Limits: 1m=7 days, 5m/15m=60 days, 1h=730 days (unless `limit` — a
    direct bar count — is given, e.g. for a screener that only needs the
    last couple hundred bars and shouldn't pay for a full day-range pull).
    Returns DataFrame with same derived columns as daily, or None.
    """
    max_days = INTRADAY_INTERVALS.get(interval, 60)
    ckey     = hashlib.md5(f"{symbol}_{interval}_{limit}_intra".encode()).hexdigest()[:10]
    safe     = symbol.replace("/", "_").replace(":", "_")
    cpath    = os.path.join(CACHE_DIR, f"{safe}_{ckey}.parquet")

    if use_cache and _cache_valid(cpath, max_age_hours=1.0):
        try:
            return pd.read_parquet(cpath)
        except Exception:
            pass

    try:
        ex = _get_exchange()
        if limit is None:
            minutes = _INTERVAL_MINUTES.get(interval, 5)
            limit = min(int(max_days * 24 * 60 / minutes), 5000)
        raw = _fetch_with_retry(ex.fetch_ohlcv, symbol, timeframe=interval, limit=limit)
        if not raw or len(raw) < 20:
            return None

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df.index.name = "timestamp"
        df = df[df["close"] > 0].copy()

        df["log_return"]    = np.log(df["close"]).diff()
        df["simple_return"] = df["close"].pct_change()
        df["vwap"]          = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
        df.dropna(subset=["log_return"], inplace=True)

        _try_cache_write(df, cpath)
        return df
    except Exception as e:
        print(f"  [intraday] {symbol} {interval}: {e}")
        return None


INTRADAY_FULL_HISTORY_MAX_CALLS = 60   # safety cap; at limit=1000/call for 1h
                                         # bars, 60 calls = 60,000 bars =~ 6.8yrs
                                         # -- comfortably covers any Hyperliquid-
                                         # listed token's full lifetime


def fetch_intraday_full_history(symbol: str, interval: str = "1h", use_cache: bool = True,
                                 since_days_ago: int = 730,
                                 max_calls: int = INTRADAY_FULL_HISTORY_MAX_CALLS) -> "pd.DataFrame":
    """
    Paginated fetch reaching back to a token's ACTUAL first available bar
    (its real listing date on Hyperliquid) -- unlike fetch_intraday()'s
    single ex.fetch_ohlcv() call, which is capped at ~5000 bars per
    request (~208 days for 1h bars) REGARDLESS of how much history the
    exchange actually has for that symbol. Confirmed empirically
    (2026-07-23): every ticker older than ~208 days returns the exact
    same earliest timestamp from fetch_intraday(interval="1h", limit=5000)
    -- the fetch cap truncating the window, not the token's real listing
    date -- which made a "first days after listing" dataset impossible to
    assemble for anything older than ~208 days (HYPE, PENGU, FARTCOIN,
    TRUMP, etc. all hit this).

    Walks FORWARD via `since`-cursor pagination starting `since_days_ago`
    in the past (default 730 days -- comfortably before Hyperliquid
    itself existed as a perps venue), same pagination pattern this file's
    own fetch_funding_history() already uses (see that function): the
    exchange naturally returns nothing before a token's real listing, so
    starting far enough back and walking forward finds the true first bar
    without needing to already know the listing date in advance.

    Only worth calling when you specifically need FULL history for a
    ticker (e.g. building a new-listing behavior dataset) -- for routine
    use, fetch_intraday()'s single-call fetch is cheaper and sufficient.
    """
    ckey  = hashlib.md5(f"{symbol}_{interval}_full_intra".encode()).hexdigest()[:10]
    safe  = symbol.replace("/", "_").replace(":", "_")
    cpath = os.path.join(CACHE_DIR, f"{safe}_{ckey}.parquet")

    if use_cache and _cache_valid(cpath, max_age_hours=6.0):
        try:
            return pd.read_parquet(cpath)
        except Exception:
            pass

    try:
        ex = _get_exchange()
        # time.time(), not pd.Timestamp.now().timestamp() -- see
        # _cache_valid's comment above for why the latter is off from a
        # real epoch. This `since` is sent straight to the exchange API as
        # a real UTC epoch-ms cursor, so the same bug here would start
        # pagination from the wrong point in wall-clock time (self-
        # correcting in practice since this walks forward regardless, but
        # wrong regardless, and directly comparable to `last_ts` which
        # DOES come from the exchange as a true epoch).
        since = int((time.time() - since_days_ago * 86400) * 1000)
        records = []
        for _ in range(max_calls):
            batch = _fetch_with_retry(ex.fetch_ohlcv, symbol, timeframe=interval, since=since, limit=1000)
            if not batch:
                break
            records.extend(batch)
            last_ts = batch[-1][0]
            if len(batch) < 1000 or last_ts <= since:
                break   # caught up to "now", or the exchange has nothing more
            since = last_ts + 1

        if not records:
            return None

        df = pd.DataFrame(records, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop_duplicates(subset="timestamp").set_index("timestamp")
        df.index.name = "timestamp"
        df = df[df["close"] > 0].copy()

        df["log_return"]    = np.log(df["close"]).diff()
        df["simple_return"] = df["close"].pct_change()
        df["vwap"]          = (df["close"] * df["volume"]).cumsum() / df["volume"].cumsum()
        df.dropna(subset=["log_return"], inplace=True)

        _try_cache_write(df, cpath)
        return df
    except Exception as e:
        print(f"  [intraday-full] {symbol} {interval}: {e}")
        return None


def fetch_intraday_parallel(symbols: dict, interval: str = "15m", limit: int = 200,
                             use_cache: bool = False, max_workers: int = 20,
                             verbose: bool = True) -> dict:
    """
    Concurrent intraday fetch for wide-universe scans (e.g.
    a momentum screener pulling 100-300+ symbols at once). ccxt calls are
    blocking I/O, so a thread pool cuts wall-clock time roughly by
    max_workers vs fetching one symbol at a time.

    use_cache defaults to False: screeners want the freshest bars, and
    fetch_intraday's 1h cache TTL is too stale to be useful against 5m/15m
    candles anyway.
    """
    assets = {}
    if verbose:
        print(f"  Fetching intraday ({interval}, limit={limit}) for "
              f"{len(symbols)} symbols across {max_workers} workers ...")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(fetch_intraday, symbol, interval, use_cache, limit): name
            for name, symbol in symbols.items()
        }
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                df = fut.result()
            except Exception:
                df = None
            if df is not None and len(df) >= 20:
                assets[name] = df
    if verbose:
        print(f"  Loaded {len(assets)} / {len(symbols)} intraday in "
              f"{time.time()-t0:.1f}s.\n")
    return assets


# ============================================================
# FUNDING RATE HISTORY — perpetual-futures-specific signal (no equities
# equivalent). Hyperliquid's funding rate updates hourly and caps a
# single fetch_funding_rate_history call at ~500 records, so a full
# LOOKBACK_DAYS window needs pagination via `since` cursors.
# ============================================================
FUNDING_MAX_CALLS = 20   # safety cap: 20 calls * 500 records = ~416 days of hourly
                          # funding, comfortably covers LOOKBACK_DAYS=365


def fetch_funding_history(symbol: str, days: int = None, use_cache: bool = True) -> "pd.Series":
    """
    Paginated fetch of hourly funding rate history, resampled to one row
    per day (mean funding rate that day) to align with fetch_ohlcv's
    daily calendar. Returns a pd.Series (index=day, name="funding_rate"),
    or None on failure/no data.
    """
    days = days or LOOKBACK_DAYS
    ckey  = hashlib.md5(f"{symbol}_{days}_funding".encode()).hexdigest()[:10]
    safe  = symbol.replace("/", "_").replace(":", "_")
    cpath = os.path.join(CACHE_DIR, f"{safe}_{ckey}_funding.parquet")

    if use_cache and _cache_valid(cpath, max_age_hours=12.0):
        try:
            return pd.read_parquet(cpath)["funding_rate"]
        except Exception:
            pass

    try:
        ex = _get_exchange()
        # time.time(), not pd.Timestamp.now().timestamp() -- same real-epoch
        # fix as fetch_intraday_full_history's `since` above.
        since = int((time.time() - days * 86400) * 1000)
        records = []
        for _ in range(FUNDING_MAX_CALLS):
            batch = None
            for attempt in range(7):
                try:
                    batch = ex.fetch_funding_rate_history(symbol, since=since, limit=500)
                    break
                except Exception as e:
                    if "429" in str(e) and attempt < 6:
                        time.sleep(2.0 * (attempt + 1))   # backoff -- concurrent tickers
                        continue                            # all paginate at once, so
                    raise                                    # occasional 429s are expected
            if not batch:
                break
            records.extend(batch)
            last_ts = batch[-1]["timestamp"]
            if len(batch) < 500 or last_ts <= since:
                break   # caught up to "now" or exchange has nothing more
            since = last_ts + 1

        if not records:
            return None

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop_duplicates(subset="timestamp").set_index("timestamp")
        daily = df["fundingRate"].resample("1D").mean().rename("funding_rate")
        daily = daily.dropna()

        _try_cache_write(daily.to_frame(), cpath)
        return daily
    except Exception as e:
        print(f"  [funding] {symbol}: {e}")
        return None


def load_all_funding(symbols: dict = None, days: int = None, use_cache: bool = True,
                      max_workers: int = 4, verbose: bool = False) -> dict:
    """
    Concurrent version of fetch_funding_history for the whole universe --
    a cold sequential fetch is ~18s/ticker (pagination through hourly
    records), which would add 2-3 minutes to a 9-10 ticker run; a thread
    pool cuts that to roughly one ticker's worth of wall-clock time since
    ccxt calls are blocking I/O. Same 12h cache as fetch_funding_history,
    so only the first run after cache expiry pays this cost at all.
    Returns dict {name: pd.Series}, omitting any ticker that failed.
    """
    if symbols is None:
        symbols = SYMBOLS
    days = days or LOOKBACK_DAYS
    t0 = time.time()
    if verbose:
        print(f"  Fetching funding rate history for {len(symbols)} symbols "
              f"across {max_workers} workers ...")
    funding = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(fetch_funding_history, symbol, days, use_cache): name
            for name, symbol in symbols.items()
        }
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                series = fut.result()
            except Exception:
                series = None
            if series is not None and len(series) > 0:
                funding[name] = series
    if verbose:
        print(f"  Loaded funding for {len(funding)}/{len(symbols)} symbols "
              f"in {time.time()-t0:.1f}s.\n")
    return funding


def attach_funding(df: "pd.DataFrame", funding: "pd.Series") -> "pd.DataFrame":
    """
    Merges a daily funding-rate series onto `df` as a new 'funding_rate'
    column, forward-filled and left-joined so rows before funding history
    began (or on days funding data is missing) get NaN rather than
    silently dropping rows -- add_features' feature columns handle NaN
    the same way every other rolling-window feature already does.
    """
    out = df.copy()
    out["funding_rate"] = funding.reindex(out.index, method="ffill")
    return out


# ============================================================
# SUMMARY STATS
# ============================================================

def calculate_asset_metrics(data_dict: dict) -> dict:
    metrics = {}
    for name, df in data_dict.items():
        r = df["log_return"].dropna()
        metrics[name] = {
            "current_price":   float(df["close"].iloc[-1]),
            "n_obs":           len(r),
            "mean_return_pct": float(r.mean() * 100),
            "volatility_pct":  float(r.std() * 100),
            "ann_vol_pct":     float(r.std() * np.sqrt(365) * 100),
            "sharpe_ratio":    float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0,
            "skewness":        float(r.skew()),
            "kurtosis":        float(r.kurtosis()),
            "min_return_pct":  float(r.min() * 100),
            "max_return_pct":  float(r.max() * 100),
        }
    return metrics


# ============================================================
# QUICK SELF-TEST
# ============================================================
if __name__ == "__main__":
    assets  = load_all_assets()
    metrics = calculate_asset_metrics(assets)
    print("\nAsset Summary")
    print("-" * 85)
    hdr = f"{'Name':<10} {'Price':>12} {'AnnVol%':>9} {'Sharpe':>7} {'Skew':>7} {'Kurt':>7}"
    print(hdr)
    print("-" * 85)
    for name, m in metrics.items():
        print(
            f"{name:<10} "
            f"{format_price(m['current_price']):>12} "
            f"{m['ann_vol_pct']:>8.1f}% "
            f"{m['sharpe_ratio']:>7.2f} "
            f"{m['skewness']:>7.3f} "
            f"{m['kurtosis']:>7.3f}"
        )
