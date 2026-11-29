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

# Binance's own API (api.binance.com, fapi.binance.com) answers HTTP 451 "restricted location"
# from this machine since 2026-11-29 (3,184 of 3,535 requests failed before this was found).
# data-api.binance.vision is Binance's public market-data mirror: spot klines (1s..1d, max
# 1,000 bars), book tickers. Spot replaces futures for volatility/jumps (same prices).
BN_DATA = "https://data-api.binance.vision/api/v3"
BN_SPOT = BN_DATA
BN_FUT = BN_DATA
BN_MAX_BARS = 1000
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


_jumps = {}       # coin -> (fetched_at, params)


def jump_params(coin, ttl=1800):
    """Merton jump parameters from the last ~16.7h of 1m Binance returns.

    A jump is a 1m return beyond 3x the trailing 60-bar std (the rule of
    Crypto.Quant.AI.Bot.Auto/51_hawkes_cascade_model.py detect_jump_events). Returns
    lam (jumps per second), mu_j / sig_j (jump size mean / std, log) and diff_share (the
    non-jump part of the variance, used to split the live variance into diffusion + jumps).
    """
    hit = _jumps.get(coin)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    d = _get(f"{BN_FUT}/klines", {"symbol": f"{coin}USDT", "interval": "1m", "limit": BN_MAX_BARS})
    closes = [float(k[4]) for k in d] if d else []
    params = None
    if len(closes) > 200:
        lr = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i] > 0 and closes[i - 1] > 0]
        jumps, rest = [], []
        for i, r in enumerate(lr):
            w = lr[max(0, i - 60):i]
            if len(w) >= 20:
                sd = math.sqrt(sum(x * x for x in w) / len(w))
                (jumps if sd > 0 and abs(r) > 3 * sd else rest).append(r)
        if rest:
            n = len(jumps) + len(rest)
            var_all = sum(x * x for x in jumps + rest) / n
            var_rest = sum(x * x for x in rest) / len(rest) * len(rest) / n
            mu = sum(jumps) / len(jumps) if jumps else 0.0
            sj = math.sqrt(sum((x - mu) ** 2 for x in jumps) / len(jumps)) if len(jumps) > 1 else (abs(mu) or 0.0)
            params = {"lam": len(jumps) / (n * 60.0), "mu_j": mu, "sig_j": max(sj, 1e-6),
                      "rms_j": math.sqrt(sum(x * x for x in jumps) / len(jumps)) if jumps else 0.0,
                      "diff_share": min(1.0, max(0.2, var_rest / var_all)) if var_all > 0 else 1.0, "n_jumps": len(jumps)}
    _jumps[coin] = (time.time(), params)
    return params


def corr(coins):
    """Correlation of 1m log returns (last ~4h, Binance futures) between coins."""
    import numpy as np
    series = {}
    for c in coins:
        bars = _bars_of(c)
        series[c] = {t: v for t, v in bars[:-1]}
    common = sorted(set.intersection(*(set(s) for s in series.values()))) if series else []
    if len(coins) == 1 or len(common) < 31:
        return np.eye(len(coins))
    m = np.array([[series[c][t] for t in common] for c in coins])
    r = np.diff(np.log(m), axis=1)
    out = np.corrcoef(r)
    out = np.nan_to_num(out, nan=0.0)
    np.fill_diagonal(out, 1.0)
    return out
