"""Underlying prices for the prediction-market bots (read-only public data).

  spot_pm(coin)    Binance spot mid (BTCUSDT...). Polymarket settles on Chainlink BTC/USD;
                   the strike is measured on the same Binance series, so the USDT basis
                   cancels in S/K.
  spot_hl(coin)    Hyperliquid perp mid (allMids, weight 2). HL outcomes settle on HL perp
                   mark/trades.
  var_per_s(coin)  per-second log variance from 1m Binance futures bars: half the last
                   60 min, half the last 4h (fast to react, not too noisy).
  ret(coin, secs)  log return over the last `secs` (from the same 1m bars + live spot).
  twap_binance(coin, t0_s, t1_s)  mean of 1s Binance spot closes over [t0, t1): the
                   Polymarket "price to beat" estimate (Chainlink 60s TWAP at the start).
"""
import math
import threading
import time

import requests

from core import hl

BN_SPOT = "https://api.binance.com/api/v3"
BN_FUT = "https://fapi.binance.com/fapi/v1"
_s = requests.Session()
_lock = threading.Lock()
_bars = {}        # coin -> (fetched_at, [(open_ms, close)])
_spot = {}        # coin -> (t, mid)
stats = {"bn_requests": 0, "bn_errors": 0}


def _get(url, params, timeout=10):
    stats["bn_requests"] += 1
    try:
        r = _s.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        stats["bn_errors"] += 1
        return None


def refresh_spot_pm(coins):
    """One request for every coin's Binance spot book ticker."""
    syms = [f"{c}USDT" for c in coins]
    d = _get(f"{BN_SPOT}/ticker/bookTicker", {"symbols": "[" + ",".join(f'"{s}"' for s in syms) + "]"})
    now = time.time()
    for row in d or []:
        try:
            mid = (float(row["bidPrice"]) + float(row["askPrice"])) / 2
        except (KeyError, ValueError):
            continue
        _spot[row["symbol"][:-4]] = (now, mid)


def spot_pm(coin, max_age=15):
    hit = _spot.get(coin)
    return hit[1] if hit and time.time() - hit[0] <= max_age else None


def spot_hl(coin):
    try:
        v = hl.mids(ttl_s=5).get(coin)
    except RuntimeError:
        return None
    return float(v) if v else None


def _bars_of(coin, ttl=120):
    with _lock:
        hit = _bars.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    d = _get(f"{BN_FUT}/klines", {"symbol": f"{coin}USDT", "interval": "1m", "limit": 241})
    bars = [(int(k[0]), float(k[4])) for k in d] if d else []
    if not bars:                                   # not on Binance futures: Hyperliquid 1m bars
        try:
            df = hl.candles(coin, "1m", 241)
            bars = [(int(t.value // 1_000_000), float(c)) for t, c in zip(df.index, df["c"])]
        except Exception:
            bars = []
    with _lock:
        _bars[coin] = (time.time(), bars)
    return bars


def var_per_s(coin):
    bars = _bars_of(coin)
    c = [b[1] for b in bars[:-1]]                  # drop the forming bar
    if len(c) < 61:
        return None
    lr = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i] > 0 and c[i - 1] > 0]
    def ms(x):
        return sum(v * v for v in x) / len(x) if x else None
    v60, vall = ms(lr[-60:]), ms(lr)
    return (0.5 * v60 + 0.5 * vall) / 60.0


def ret(coin, secs, spot=None):
    bars = _bars_of(coin)
    if not bars:
        return None
    now_ms = time.time() * 1000
    past = [c for t, c in bars if t + 60_000 <= now_ms - secs * 1000]
    last = spot or bars[-1][1]
    return math.log(last / past[-1]) if past and last else None


def twap_binance(coin, t0_s, t1_s):
    d = _get(f"{BN_SPOT}/klines", {"symbol": f"{coin}USDT", "interval": "1s",
                                   "startTime": int(t0_s * 1000), "endTime": int(t1_s * 1000) - 1, "limit": 1000})
    closes = [float(k[4]) for k in d or []]
    return sum(closes) / len(closes) if closes else None
