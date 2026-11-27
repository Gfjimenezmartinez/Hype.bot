"""Positioning census: who holds what on Hyperliquid, at what leverage, and where they get liquidated.

  Address book  every address seen in the trade stream (ws_recorder feeds it) plus the
                daily leaderboard. Each address remembers its last position notional.
  Polling       clearinghouseState(user), weight 2, one address per call. The scheduler
                always polls the most overdue addresses first; the target interval falls
                with position size (big books every few minutes, dust twice a day), so
                the polling budget goes where the open interest is.
  Snapshot      every 5 min, per coin, from each address's LATEST state (<= 6h old):
                tracked long/short notional, counts, notional-weighted leverage,
                coverage = tracked notional / exchange OI notional (both sides),
                liquidation notional by distance from mark (0.25% bins, +-20%), and the
                net notional of the 'smart' set (leaderboard: profitable all-time AND
                this month, account >= $250k).
Streams: census_positions (raw, one row per position per poll), census_coin (5-min
aggregate per coin), census_leaderboard (daily smart set). Paper/read-only.
"""
import json
import math
import os
import threading
import time

import requests

from collectors.store import Stream, collect_root
from core import hl

BIN = 0.0025                     # liquidation-map bin width (fraction of mark)
MAX_DIST = 0.20
STATE_MAX_AGE_S = 6 * 3600
LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
SMART_MIN_ACCOUNT = 250_000
MAX_BOOK = 60_000                # addresses kept; the least active are evicted beyond this


def target_interval(ntl, smart=False):
    s = 21600 if ntl < 1e4 else 3600 if ntl < 1e5 else 1200 if ntl < 1e6 else 480 if ntl < 5e6 else 180
    # smart accounts are refreshed faster only while they hold something: 1,546 smart
    # accounts at a flat 15-min floor would take the whole polling budget (smoke test 11-27)
    return min(s, 1200) if smart and ntl >= 1e4 else s


POS_COLS = ["ts", "address", "coin", "szi", "ntl", "entry_px", "liq_px", "lev", "lev_type",
            "account_value", "upnl", "smart"]
COIN_COLS = ["ts", "coin", "mark", "oi_ntl", "tracked_long", "tracked_short", "coverage", "n_long", "n_short",
             "lev_long", "lev_short", "liqL_1", "liqL_2", "liqL_5", "liqS_1", "liqS_2", "liqS_5",
             "smart_net", "smart_n", "state_age_med_s", "liq_bins"]
LB_COLS = ["ts", "address", "account_value", "pnl_all", "roi_all", "pnl_month", "roi_month", "pnl_week",
           "vlm_month"]


class Census:
    def __init__(self, budget_share=0.8):
        os.makedirs(collect_root(), exist_ok=True)
        self.path = os.path.join(collect_root(), "census_book.json")
        self.book = {}           # addr -> dict(ntl, seen, traded, last, smart, acct)
        self.states = {}         # addr -> (poll_ts, [positions])
        self.lock = threading.Lock()
        self.pos_stream = Stream("census_positions", POS_COLS)
        self.coin_stream = Stream("census_coin", COIN_COLS, flush_s=300)
        self.lb_stream = Stream("census_leaderboard", LB_COLS, flush_s=5)
        self.stats = {"polls": 0, "poll_errors": 0, "snapshots": 0, "leaderboard": None}
        self._load()

    # ---------------- address book ----------------
    def _load(self):
        if os.path.exists(self.path):
            try:
                self.book = json.load(open(self.path, encoding="utf-8"))
            except Exception:
                self.book = {}
        # Account states survive restarts too (found 2026-11-27: after a restart the book
        # still remembered each address's last poll, so nothing was re-polled for up to
        # 6h and the map read ~0% coverage). Stale states are dropped, and any address
        # without a usable state is made due at once.
        spath = self.path.replace("census_book", "census_states")
        now = time.time()
        if os.path.exists(spath):
            try:
                raw = json.load(open(spath, encoding="utf-8"))
                self.states = {a: (ts, pos) for a, (ts, pos) in raw.items() if now - ts <= STATE_MAX_AGE_S}
            except Exception:
                self.states = {}
        for a, b in self.book.items():
            if a not in self.states:
                b["last"] = 0.0

    def save(self):
        from core.paths import atomic_write
        with self.lock:
            text = json.dumps(self.book)
            states = json.dumps({a: [ts, pos] for a, (ts, pos) in self.states.items() if pos},
                                separators=(",", ":"))
        atomic_write(self.path, text)
        atomic_write(self.path.replace("census_book", "census_states"), states)

    def saw_trade(self, addr, ntl, ts):
        with self.lock:
            b = self.book.get(addr)
            if b is None:
                b = self.book[addr] = {"ntl": None, "seen": ts, "traded": 0.0, "last": 0.0, "smart": False}
            b["seen"] = ts
            b["traded"] = b.get("traded", 0.0) * 0.999 + ntl      # slowly decaying traded notional

    def _overdue(self, now):
        out = []
        for a, b in self.book.items():
            ntl = b["ntl"]
            if ntl is None:                       # never polled: by traded size
                ntl = b.get("traded", 0.0)
            iv = target_interval(ntl, b.get("smart"))
            score = (now - b.get("last", 0.0)) / iv
            if score >= 1.0:
                out.append((score * (1 + math.log10(1 + ntl)), a))
        out.sort(reverse=True)
        return [a for _, a in out]

    def _evict(self, now):
        if len(self.book) <= MAX_BOOK:
            return
        with self.lock:
            ranked = sorted(self.book, key=lambda a: (self.book[a]["ntl"] or 0) + self.book[a].get("traded", 0)
                            + (1e12 if self.book[a].get("smart") else 0))
            for a in ranked[: len(self.book) - MAX_BOOK]:
                self.book.pop(a, None)
                self.states.pop(a, None)

    # ---------------- polling ----------------
    def poll(self, addr):
        st = hl.info({"type": "clearinghouseState", "user": addr}, weight=2, attempts=3)
        now = time.time()
        acct = float(st.get("marginSummary", {}).get("accountValue") or 0)
        b = self.book.get(addr, {})
        smart = bool(b.get("smart"))
        positions = []
        for ap in st.get("assetPositions", []):
            p = ap.get("position", {})
            szi = float(p.get("szi") or 0)
            if szi == 0:
                continue
            ntl = float(p.get("positionValue") or 0)
            lev = p.get("leverage") or {}
            liq = p.get("liquidationPx")
            rec = {"coin": p.get("coin"), "szi": szi, "ntl": ntl, "entry_px": float(p.get("entryPx") or 0),
                   "liq_px": float(liq) if liq not in (None, "") else None, "lev": float(lev.get("value") or 0),
                   "lev_type": lev.get("type")}
            positions.append(rec)
            self.pos_stream.add({"ts": round(now, 1), "address": addr, **rec, "account_value": round(acct, 2),
                                 "upnl": p.get("unrealizedPnl"), "smart": int(smart)})
        with self.lock:
            if addr in self.book:
                self.book[addr].update(ntl=sum(p["ntl"] for p in positions), last=now, acct=acct)
            self.states[addr] = (now, positions)
        self.stats["polls"] += 1

    def poll_loop(self, stop):
        last_save = time.time()
        while not stop.is_set():
            now = time.time()
            with self.lock:
                due = self._overdue(now)[:120]          # ~1 min of budget; then re-rank
            if not due:
                stop.wait(5)
                continue
            for a in due:
                if stop.is_set():
                    break
                try:
                    self.poll(a)
                except Exception:
                    self.stats["poll_errors"] += 1
                    with self.lock:
                        if a in self.book:
                            self.book[a]["last"] = time.time()      # don't hammer a failing address
            if time.time() - last_save > 300:          # states + book; a hard kill loses <= 5 min
                self._evict(time.time())
                self.save()
                last_save = time.time()

    # ---------------- leaderboard / smart set ----------------
    def refresh_leaderboard(self):
        r = requests.get(LEADERBOARD_URL, timeout=180)
        r.raise_for_status()
        rows = r.json()["leaderboardRows"]
        now = time.time()
        smart = 0
        for row in rows:
            perf = {w: v for w, v in row.get("windowPerformances", [])}
            av = float(row.get("accountValue") or 0)
            pa, pm = float(perf.get("allTime", {}).get("pnl") or 0), float(perf.get("month", {}).get("pnl") or 0)
            is_smart = av >= SMART_MIN_ACCOUNT and pa > 0 and pm > 0
            addr = row["ethAddress"].lower()
            with self.lock:
                b = self.book.get(addr)
                if b is None and (is_smart or av >= 1e6):
                    b = self.book[addr] = {"ntl": None, "seen": now, "traded": 0.0, "last": 0.0, "smart": False}
                if b is not None:
                    b["smart"] = is_smart
            if is_smart:
                smart += 1
                self.lb_stream.add({"ts": round(now), "address": addr, "account_value": round(av, 2),
                                    "pnl_all": pa, "roi_all": perf.get("allTime", {}).get("roi"),
                                    "pnl_month": pm, "roi_month": perf.get("month", {}).get("roi"),
                                    "pnl_week": perf.get("week", {}).get("pnl"),
                                    "vlm_month": perf.get("month", {}).get("vlm")})
        self.lb_stream.flush()
        self.stats["leaderboard"] = {"rows": len(rows), "smart": smart, "at": round(now)}

    # ---------------- 5-min aggregate ----------------
    def snapshot(self):
        ctx = hl.perp_ctx(ttl_s=30)
        now = time.time()
        agg = {}
        with self.lock:
            items = [(a, s) for a, s in self.states.items() if now - s[0] <= STATE_MAX_AGE_S]
            smart_set = {a for a, b in self.book.items() if b.get("smart")}
        ages = []
        for addr, (ts, positions) in items:
            for p in positions:
                c = ctx.get(p["coin"])
                if not c or not c.get("mark"):
                    continue
                mark = c["mark"]
                g = agg.setdefault(p["coin"], {"L": 0.0, "S": 0.0, "nL": 0, "nS": 0, "levL": 0.0, "levS": 0.0,
                                               "bins": {}, "smart": 0.0, "smart_n": 0, "ages": []})
                ntl = abs(p["szi"]) * mark                      # mark-to-market, not the stale positionValue
                side = "L" if p["szi"] > 0 else "S"
                g[side] += ntl
                g["n" + side] += 1
                g["lev" + side] += ntl * p["lev"]
                g["ages"].append(now - ts)
                if addr in smart_set:
                    g["smart"] += math.copysign(ntl, p["szi"])
                    g["smart_n"] += 1
                if p["liq_px"] and p["liq_px"] > 0:
                    d = p["liq_px"] / mark - 1                  # longs liquidate below (d<0), shorts above
                    if abs(d) <= MAX_DIST:
                        # bin k = [k*BIN, (k+1)*BIN); round first so -0.5% isn't
                        # -2.0000000002 bins (float) and pushed one bin further out
                        k = f"{side}{int(math.floor(round(d / BIN, 9)))}"
                        g["bins"][k] = g["bins"].get(k, 0.0) + ntl
        latest = {}
        for coin, g in agg.items():
            c = ctx[coin]
            oi_ntl = (c.get("oi") or 0) * c["mark"]
            def liq_within(side, pct):
                lim = pct / 100 / BIN
                return round(sum(v for k, v in g["bins"].items() if k[0] == side and
                                 (-lim <= int(k[1:]) < 0 if side == "L" else 0 <= int(k[1:]) < lim)), 0)
            row = {
                "ts": round(now), "coin": coin, "mark": c["mark"], "oi_ntl": round(oi_ntl, 0),
                "tracked_long": round(g["L"], 0), "tracked_short": round(g["S"], 0),
                "coverage": round((g["L"] + g["S"]) / (2 * oi_ntl), 4) if oi_ntl > 0 else None,
                "n_long": g["nL"], "n_short": g["nS"],
                "lev_long": round(g["levL"] / g["L"], 2) if g["L"] else None,
                "lev_short": round(g["levS"] / g["S"], 2) if g["S"] else None,
                "liqL_1": liq_within("L", 1), "liqL_2": liq_within("L", 2), "liqL_5": liq_within("L", 5),
                "liqS_1": liq_within("S", 1), "liqS_2": liq_within("S", 2), "liqS_5": liq_within("S", 5),
                "smart_net": round(g["smart"], 0), "smart_n": g["smart_n"],
                "state_age_med_s": round(sorted(g["ages"])[len(g["ages"]) // 2]) if g["ages"] else None,
                "liq_bins": json.dumps({k: round(v) for k, v in g["bins"].items()}, separators=(",", ":"))}
            self.coin_stream.add(row)
            latest[coin] = dict(row, liq_bins={k: round(v) for k, v in g["bins"].items()})
        self.coin_stream.flush()
        # small "latest" file for bots (core/census_feed.py) -- no need to re-read the day's gzip
        from core.paths import atomic_write
        atomic_write(os.path.join(collect_root(), "census_latest.json"),
                     json.dumps({"ts": round(now), "bin": BIN, "coins": latest}, separators=(",", ":")))
        self.stats["snapshots"] += 1
        return agg

    def flush(self):
        self.pos_stream.flush()
        self.coin_stream.flush()
