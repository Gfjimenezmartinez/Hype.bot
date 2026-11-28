"""Replay engine: run a lab bot's UNCHANGED bot.py over history, through the same paper broker.

How: core.hl's market-data functions and the clock (runner.utcnow / paper.utcnow) are swapped
for versions that answer "as of time T" from the downloaded history (fetch_history.py). The
bot, core/paper.py (fills, fees, slippage, stops, funding), core/control.py sizing and
core/features.py run exactly as live. Nothing is tuned -- this is a test of the frozen rules.

Clock     T = every cycle boundary + 120s (live bots run seconds after the bar closes; +120s also
          lets the hourly funding payment book, as live). Exits/manage() run at least hourly.
No look-ahead
          candles() returns only bars CLOSED by T. include_forming=True appends the forming
          bar rebuilt from finer bars closed by T. Prices (mids) = last closed bar's close.
          Funding = rows stamped <= T. day_vlm = trailing 24 closed 1h bars of v*c.
Approximations (stated in the report)
  * exits are checked on 15m bars where HL still serves them (~52 days), else 1h. A bar that
    touches both stop and target counts as the stop (core/paper.py rule) -> coarser bars make
    results slightly WORSE, not better.
  * universe = today's top perps (survivorship); open interest is not historical (None).
  * ML is off (no trained model at replay time); the controller still sizes the main book.
Not replayable (data never existed historically): b6 spot carry, b15 (5m), b24 (1m maker
fills), b25-b27 (positions census), b28 (predicted funding). See SKIP.
"""
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core import hl, paper, runner                             # noqa: E402

HIST = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay", "hist")
SKIP = {"b6_funding_carry": "spot books not recorded", "b15_god_candle": "5m cycle (17 days of bars)",
        "b24_momentum_maker": "needs 1m bars for maker fills", "b25_liq_magnet": "positions census",
        "b26_crowding_fade": "positions census", "b27_smart_money_follow": "positions census",
        "b28_xvenue_funding": "predicted funding across venues"}
STEP_S = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
LAG_S = 120


class History:
    """Bars and funding per coin, with as-of lookups by binary search."""

    def __init__(self, root=HIST, coins=None):
        with open(os.path.join(root, "universe.json"), encoding="utf-8") as f:
            uni = json.load(f)
        self.root = root
        self.max_lev = uni.get("max_lev", {})
        self.bars, self.t, self.fund = {}, {}, {}
        for c in coins or uni["coins"]:
            for iv in ("15m", "1h", "1d"):
                p = os.path.join(root, f"{c}_{iv}.pkl")
                if os.path.exists(p):
                    df = pd.read_pickle(p)
                    if len(df):
                        self._put(c, iv, df)
            if (c, "1h") in self.bars:
                h = self.bars[(c, "1h")]
                four = h.resample("4h", origin="epoch", label="left", closed="left").agg(
                    {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"})
                n = h["c"].resample("4h", origin="epoch", label="left", closed="left").count()
                self._put(c, "4h", four[n == 4])
                ntl = (h["v"] * h["c"]).values
                self.cum_ntl = getattr(self, "cum_ntl", {})
                self.cum_ntl[c] = np.concatenate([[0.0], np.cumsum(ntl)])
            p = os.path.join(root, f"{c}_funding.pkl")
            if os.path.exists(p):
                f = pd.read_pickle(p)
                self.fund[c] = (f["t_ms"].values.astype(np.int64), f["rate"].values, f["premium"].values)
        self.coins = sorted({c for c, iv in self.bars if iv == "1h"})

    def _put(self, coin, iv, df):
        df = df[~df.index.duplicated()].sort_index().astype(float)
        self.bars[(coin, iv)] = df
        self.t[(coin, iv)] = df.index.values.astype("datetime64[ms]").astype(np.int64)

    def window(self, iv="1h"):
        """(first, last) bar open in ms, over coins (BTC defines it)."""
        t = self.t[("BTC", iv)]
        return int(t[0]), int(t[-1])

    def n_closed(self, coin, iv, T):
        t = self.t.get((coin, iv))
        if t is None:
            return 0
        return int(np.searchsorted(t, T - STEP_S[iv] * 1000, side="right"))

    def finest(self, coin, since_ms):
        t = self.t.get((coin, "15m"))
        return "15m" if t is not None and len(t) and since_ms >= t[0] else "1h"


class Replay:
    """Installs the as-of market-data functions into core.hl and the clock into runner/paper."""

    def __init__(self, hist):
        self.h, self.T = hist, 0
        self._px, self._ctx = {}, {}

    # ---- clock ----
    def set(self, T_ms):
        self.T, self._px, self._ctx = int(T_ms), {}, {}

    def now(self):
        return datetime.fromtimestamp(self.T / 1000, timezone.utc).replace(tzinfo=None)

    # ---- hl replacements ----
    def now_ms(self):
        return self.T

    def candles(self, coin, interval, bars, include_forming=False, max_age_s=None):
        iv = interval if interval in STEP_S else self.h.finest(coin, self.T - bars * 3_600_000)
        df = self.h.bars.get((coin, iv))
        if df is None:
            return pd.DataFrame(columns=["o", "h", "l", "c", "v"])
        k = self.h.n_closed(coin, iv, self.T)
        out = df.iloc[max(0, k - bars):k]
        if include_forming:
            step = STEP_S[iv] * 1000
            start = self.T // step * step
            fine = "15m" if iv != "15m" and (coin, "15m") in self.h.bars and \
                self.h.t[(coin, "15m")][0] <= start else ("1h" if iv in ("4h", "1d") else None)
            part = None
            if fine:
                f = self.h.bars[(coin, fine)]
                kf = self.h.n_closed(coin, fine, self.T)
                lo = int(np.searchsorted(self.h.t[(coin, fine)], start, side="left"))
                if kf > lo:
                    s = f.iloc[lo:kf]
                    part = {"o": s["o"].iloc[0], "h": s["h"].max(), "l": s["l"].min(), "c": s["c"].iloc[-1],
                            "v": s["v"].sum()}
            if part is None:
                px = self.price(coin)
                if px is not None:
                    part = {"o": px, "h": px, "l": px, "c": px, "v": 0.0}
            if part is not None:
                out = pd.concat([out, pd.DataFrame([part], index=[pd.Timestamp(start, unit="ms")])])
        return out.iloc[-bars:]

    def candles_since(self, coin, interval, since_ms):
        iv = self.h.finest(coin, since_ms)
        step = STEP_S[iv] * 1000
        t = self.h.t.get((coin, iv))
        if t is None:
            return pd.DataFrame(columns=["o", "h", "l", "c", "v"])
        lo = int(np.searchsorted(t, since_ms // step * step, side="left"))
        return self.h.bars[(coin, iv)].iloc[lo:self.h.n_closed(coin, iv, self.T)]

    def price(self, coin):
        if coin not in self._px:
            px = None
            for iv in ("15m", "1h"):
                k = self.h.n_closed(coin, iv, self.T)
                t = self.h.t.get((coin, iv))
                # only trust a bar that closed recently (a coin not yet listed has no price)
                if k and t[k - 1] + 2 * STEP_S[iv] * 1000 >= self.T:
                    px = float(self.h.bars[(coin, iv)]["c"].iat[k - 1])
                    break
            self._px[coin] = px
        return self._px[coin]

    def mids(self, ttl_s=None):
        return {c: p for c in self.h.coins if (p := self.price(c)) is not None}

    def perp_ctx(self, ttl_s=None):
        if not self._ctx:
            for c in self.h.coins:
                px = self.price(c)
                if px is None:
                    continue
                k = self.h.n_closed(c, "1h", self.T)
                cum = self.h.cum_ntl[c]
                vlm = float(cum[k] - cum[max(0, k - 24)])
                rate = prem = 0.0
                if c in self.h.fund:
                    ft, fr, fp = self.h.fund[c]
                    j = int(np.searchsorted(ft, self.T, side="right"))
                    if j:
                        rate, prem = float(fr[j - 1]), float(fp[j - 1])
                self._ctx[c] = {"funding": rate, "mark": px, "mid": px, "oracle": px, "premium": prem,
                                "day_vlm": vlm, "oi": None, "max_lev": self.h.max_lev.get(c)}
        return self._ctx

    def funding_history(self, coin, start_ms, ttl_s=None):
        if coin not in self.h.fund:
            return []
        ft, fr, _ = self.h.fund[coin]
        lo = int(np.searchsorted(ft, start_ms, side="left"))
        hi = int(np.searchsorted(ft, self.T, side="right"))
        return list(zip(ft[lo:hi].tolist(), fr[lo:hi].tolist()))

    def spot_markets(self, ttl_s=None):
        return []

    def info(self, body, weight=20, attempts=1):
        raise RuntimeError(f"info({body.get('type')}) is not available in replay")

    def install(self):
        for name in PATCHED:
            setattr(hl, name, getattr(self, name))
        runner.utcnow = paper.utcnow = self.now
        paper.Book._append = _buffered_append


PATCHED = ("now_ms", "candles", "candles_since", "mids", "perp_ctx", "funding_history", "spot_markets", "info")
_ORIGINAL = {n: getattr(hl, n) for n in PATCHED}
_ORIGINAL_NOW = paper.utcnow
_ORIGINAL_APPEND = paper.Book._append
_BUF = {}          # path -> (cols, [rows]): replay writes CSV rows once at the end, not per step


def _buffered_append(self, path, cols, row):
    _BUF.setdefault(path, (cols, []))[1].append(row)


def flush_csv():
    import csv
    for path, (cols, rows) in _BUF.items():
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerows(rows)
    _BUF.clear()


def uninstall():
    """Put the live functions back (tests; a replay process normally just exits)."""
    for n, f in _ORIGINAL.items():
        setattr(hl, n, f)
    runner.utcnow = paper.utcnow = _ORIGINAL_NOW
    paper.Book._append = _ORIGINAL_APPEND


# ---- controller pulls: bot-independent, so computed once per (coin, day) for all bots ----
def control_cache_path(hist_root=HIST):
    return os.path.join(os.path.dirname(hist_root.rstrip("/\\")), "control_cache.pkl")


def _pulls_for_coin(args):
    coin, root = args
    from core import control as ctl
    df = pd.read_pickle(os.path.join(root, f"{coin}_1d.pkl"))
    h = pd.read_pickle(os.path.join(root, f"{coin}_1h.pkl"))
    out = {}
    for day in pd.date_range(h.index[0].normalize(), h.index[-1].normalize(), freq="1D"):
        closes = df[df.index < day]["c"].values[-300:]            # = candles(coin, "1d", 300) on that day
        out[(coin, day.strftime("%Y-%m-%d"))] = ctl.pulls_from_closes(closes) if len(closes) >= 61 else None
    return out


def build_control_cache(hist_root=HIST, workers=4):
    """Precompute core.control.evaluate's per-day pulls (the slow Kalman/Riccati part)."""
    from multiprocessing import Pool
    with open(os.path.join(hist_root, "universe.json"), encoding="utf-8") as f:
        coins = [c for c in json.load(f)["coins"] if os.path.exists(os.path.join(hist_root, f"{c}_1d.pkl"))
                 and os.path.exists(os.path.join(hist_root, f"{c}_1h.pkl"))]
    cache = {}
    with Pool(workers) as pool:
        for d in pool.imap_unordered(_pulls_for_coin, [(c, hist_root) for c in coins]):
            cache.update(d)
    pd.to_pickle(cache, control_cache_path(hist_root))
    return cache


def run_bot(name, out_root, start_ms=None, end_ms=None, hist=None, warmup_d=45, progress=False):
    """Replay one bot. Writes trades/equity/signals under out_root/<name>/ like a live bot.
    Returns a summary dict."""
    os.environ["LAB_DATA_ROOT"] = out_root
    hist = hist or History()
    rp = Replay(hist)
    rp.install()
    from core import control
    cc = control_cache_path(hist.root)
    if os.path.exists(cc):
        control._cache.update(pd.read_pickle(cc))
    folder = os.path.join(LAB, "bots", name)
    bot = runner.Bot(folder)
    bot.ml.predict = lambda feats: (None, "REPLAY", None)
    cyc = STEP_S[bot.cfg["cycle"]]
    step = min(cyc, 3600) * 1000
    iv0 = "15m" if cyc < 3600 else "1h"
    first, last = hist.window(iv0)
    start = max(start_ms or 0, first + warmup_d * 86_400_000 if iv0 == "1h" else first + 7 * 86_400_000)
    end = min(end_ms or last, last)
    T = math.ceil(start / (cyc * 1000)) * cyc * 1000
    errors, cycles = [], 0
    ctx = None
    while T <= end:
        rp.set(T + LAG_S * 1000)
        ctx = runner.Ctx(bot)
        try:
            for b in bot.books:
                b.accrue_funding(ctx.now)
                b.check_exits(ctx.now)
            if hasattr(bot.mod, "manage"):
                bot.mod.manage(ctx)
            if T % (cyc * 1000) == 0:
                bot.mod.on_cycle(ctx)
                cycles += 1
                ctx.state["_last_cycle"] = T // (cyc * 1000)       # = runner's boundary index (b0 seeds on it)
                ctx.state["_last_cycle_time"] = paper.iso(ctx.now)
            for b in bot.books:
                b.log_equity(ctx.now)
        except Exception as e:
            if len(errors) < 20:
                errors.append(f"{paper.iso(ctx.now)} {type(e).__name__}: {e}")
                if len(errors) == 1:
                    bot.log.error("replay error\n%s", traceback.format_exc())
        if progress and cycles and cycles % 500 == 0 and T % (cyc * 1000) == 0:
            print(f"  {name}: {paper.iso(ctx.now)}", flush=True)
        T += step
    # close what is still open at the last price, so every replayed trade is graded
    if ctx is not None:
        for b in bot.books:
            for p in list(b.positions.values()):
                if p.id in b.positions:
                    b.close(p, ctx.now, "replay end")
            b.log_equity(ctx.now, every_min=0)
            b.save()
    flush_csv()
    return {"bot": name, "start": paper.iso(datetime.fromtimestamp(start / 1000, timezone.utc)),
            "end": paper.iso(ctx.now) if ctx else None, "cycles": cycles, "errors": errors}
