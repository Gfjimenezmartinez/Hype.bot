"""Prediction-market paper bots (predbots/): Polymarket "Up or Down" + Hyperliquid HIP-4 outcomes.

Own process (the lab's run_all.py passes take ~60s; a 5-minute contract needs a book every
few seconds). Every bot is one strategy (core/predmkt/strategies.py) on ONE venue; each
strategy runs on both venues so the venues can be compared like for like.

One thread per venue: a Hyperliquid 429 backs off for up to minutes (found in the smoke test
2026-11-29, when the IP's 1200/min was briefly exceeded) and must not freeze the Polymarket
bots. Each venue loop (1s):
  every 60s   discover markets; check ended markets for their result
  per market  poll the book when due (every tau/40 s, 3s..300s; empty books every 300s);
              fair value from core/predmkt/pricing.py; give the snapshot to every bot of
              that venue (fills first, then new decisions); record it (collect/predmkt/)
  every 30s   save books + bot heartbeats;  every 5 min  equity rows
The main thread writes the runner heartbeat (data/predmkt_runner/heartbeat.json).
Data recorded for calibration / ML: collect/predmkt/ (snapshots: book top, model fair,
spot, vol, strike, time left) and collect/predmkt_settle/ (results).
Hyperliquid weight budget 100/min (lab 350 + collectors 250 + this 100, of 1200/IP).
PAPER ONLY: no keys, nothing here can place an order.
  python run_predmkt.py               (forever)
  python run_predmkt.py --minutes 5   (smoke test)
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from core import hl                                          # noqa: E402
from core.paths import atomic_write, data_root               # noqa: E402
from core.predmkt import feeds, hlout, polymarket, pricing   # noqa: E402
from core.predmkt.book import BinaryBook, mid_of             # noqa: E402
from core.predmkt.mathbots import ALLOW_BOTH, GROUP_STRATEGIES, MATH_STRATEGIES  # noqa: E402
from core.predmkt.ml import PredML  # noqa: E402
from core.predmkt.mathbots2 import MATH2_STRATEGIES  # noqa: E402
from core.predmkt.anti import anti as anti_strategy  # noqa: E402
from core.predmkt.mathbots3 import CROSS_STRATEGIES, MATH3_STRATEGIES  # noqa: E402
from core.predmkt.mathbots4 import GROUP4, MATH4_STRATEGIES, thompson  # noqa: E402
from core.predmkt.strategies import STRATEGIES as BASE_STRATEGIES  # noqa: E402
from collectors.store import Stream                          # noqa: E402

hl.WEIGHT_BUDGET_PER_MIN = 100
STRATEGIES = {**BASE_STRATEGIES, **MATH_STRATEGIES, **MATH2_STRATEGIES, **MATH3_STRATEGIES, **MATH4_STRATEGIES}
SHARED = {}          # every venue's latest snapshots, for cross-venue bots (venue "both")
SNAP_COLS = ["ts", "venue", "market", "coin", "kind", "K", "start", "end", "dur", "twap_s", "tau", "S", "s2", "fair",
             "yes_bid", "yes_bid_sz", "yes_ask", "yes_ask_sz", "no_bid", "no_bid_sz", "no_ask", "no_ask_sz",
             "fee_rate", "settle_fee"]
SETTLE_COLS = ["ts", "venue", "market", "coin", "kind", "K", "start", "end", "dur", "yes_fraction", "label"]
HL_BOOKS_PER_LOOP = 6
SETTLE_GIVE_UP_S = 12 * 3600
_NOLOCK = contextlib.nullcontext()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _empty(snap):
    """Only placeholder quotes (bid <= 1c and ask >= 99c, or none)."""
    y = snap["yes"]
    return (y["bid"] is None or y["bid"] <= 0.01) and (y["ask"] is None or y["ask"] >= 0.99)


def load_bots(root):
    out = []
    d = os.path.join(root, "predbots")
    for name in sorted(os.listdir(d)):
        path = os.path.join(d, name, "bot.py")
        if not os.path.exists(path):
            continue
        spec = importlib.util.spec_from_file_location(f"predbots.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cfg = dict(mod.CONFIG)
        if not cfg.get("enabled", True):
            continue
        is_anti = cfg["strategy"] in ("anti", "thompson")          # wired to other bots' books below
        out.append({"name": name, "cfg": cfg, "fn": None if is_anti else STRATEGIES[cfg["strategy"]],
                    "group": cfg["strategy"] in GROUP_STRATEGIES or cfg["strategy"] in CROSS_STRATEGIES
                    or cfg["strategy"] in GROUP4,
                    "lock": threading.Lock() if cfg["venue"] == "both" else None,
                    "book": BinaryBook(name, cfg.get("start_equity", 10_000),
                                       allow_both=is_anti or cfg["strategy"] in ALLOW_BOTH)})
    for b in out:                    # every predbot gets its own shadow ML (logs only, never trades)
        b["book"].ml = PredML(b["book"].dir)
    books = {b["name"]: b["book"] for b in out}
    for b in out:                    # anti-bots (core/predmkt/anti.py) watch their parent's book
        if b["cfg"]["strategy"] == "anti":
            parent = books.get(b["cfg"]["anti_of"])
            b["fn"] = (lambda m, s, fv, bk, cfg, parent=parent: anti_strategy(m, s, fv, bk, cfg, parent))
        elif b["cfg"]["strategy"] == "thompson":   # meta-bot: every same-venue strategy bot is a candidate
            cands = {o["name"]: o["book"] for o in out
                     if o["cfg"]["venue"] == b["cfg"]["venue"] and o is not b
                     and o["cfg"]["strategy"] not in ("anti", "thompson")}
            b["fn"] = (lambda m, s, fv, bk, cfg, cands=cands: thompson(m, s, fv, bk, cfg, cands))
    return out


class Runner:
    """Everything for ONE venue: its markets, its bots, its loop (run in its own thread)."""

    def __init__(self, venue, bots, snaps, settles):
        self.venue = venue
        self.bots = [b for b in bots if b["cfg"]["venue"] in (venue, "both")]   # "both": cross-venue bots
        self.markets, self.due, self.ended = {}, {}, {}
        self.strikes, self.last_rec = {}, {}
        self.latest = {}                     # key -> (market, snap, time, fv): group strategies (arb)
        self.snaps, self.settles = snaps, settles
        self.stats = {"polls": 0, "errors": {}, "settled": 0, "last_loop": time.time()}
        for b in self.bots:                  # positions from before a restart still need their result
            for k, p in b["book"].positions.items():
                if p.get("venue", venue) != venue:
                    continue
                mid = mid_of(k)
                self.ended.setdefault(f"{venue}|{mid}", {"venue": venue, "id": mid, "coin": p["coin"], "kind": p["kind"],
                                                         "K": None, "start": None, "end": p["end"], "dur": None,
                                                         "label": p["label"], "first_check": 0})

    def err(self, where, e):
        self.stats["errors"][where] = self.stats["errors"].get(where, 0) + 1
        log(f"{self.venue} {where}: {type(e).__name__}: {e}")

    # ------------------------------------------------------------ markets
    def discover(self):
        now = time.time()
        try:
            found = (polymarket.discover if self.venue == "polymarket" else hlout.discover)(now)
        except Exception as e:
            self.err("discover", e)
            found = []
        for m in found:
            key = f"{m['venue']}|{m['id']}"
            if key not in self.markets and key not in self.ended:
                self.markets[key] = m
                self.due[key] = 0.0
        for key, m in list(self.markets.items()):
            if now >= m["end"]:
                self.markets.pop(key)
                self.due.pop(key, None)
                self.latest.pop(key, None)
                SHARED.pop(key, None)
                for b in self.bots:
                    b["book"].expire(m["id"])
                self.ended[key] = dict(m, first_check=m["end"] + (30 if self.venue == "hyperliquid" else 60))

    def check_settlements(self):
        now = time.time()
        fn = polymarket.resolution if self.venue == "polymarket" else hlout.resolution
        for key, m in list(self.ended.items()):
            if now < m["first_check"]:
                continue
            try:
                f = fn(m["id"])
            except Exception as e:
                self.err("resolution", e)
                f = None
            if f is None:
                m["first_check"] = now + (3600 if now - m["end"] > SETTLE_GIVE_UP_S else 60)
                continue
            self.ended.pop(key)
            self.stats["settled"] += 1
            self.settles.add({"ts": now, "venue": self.venue, "market": m["id"], "coin": m["coin"], "kind": m["kind"],
                              "K": m.get("K") or self.strikes.get(key), "start": m.get("start"), "end": m["end"],
                              "dur": m.get("dur"), "yes_fraction": f, "label": m.get("label")})
            for b in self.bots:
                with b["lock"] or _NOLOCK:
                    row = b["book"].settle(m["id"], f)
                if row:
                    log(f"{b['name']}: SETTLED {row['label']} {row['side']} {row['how']} "
                        f"net {row['net']:+.2f} (R {row['R']:+.3f})")

    # ------------------------------------------------------------ pricing
    def strike(self, key, m, now):
        if m["K"] is not None:
            return m["K"]
        if key in self.strikes:
            return self.strikes[key]
        if now < m["start"] + 3:
            return None
        k = feeds.twap_binance(m["coin"], m["start"] - m["twap_s"], m["start"])
        if k:
            self.strikes[key] = k
        return k

    def fair(self, key, m, now):
        if m["K"] is None and now < m["start"]:
            return None                       # Polymarket: the strike is set when the window opens
        S = feeds.spot_pm(m["coin"]) if self.venue == "polymarket" else feeds.spot_hl(m["coin"])
        s2 = feeds.var_per_s(m["coin"])
        K = self.strike(key, m, now)
        tau = m["end"] - now
        if not (S and s2 and K):
            return None
        touched = False
        if m["kind"] == "touch":
            # Which side the price started on. Once it is on the other side the touch has
            # happened (YES is worth 1) even if the market has not settled yet; the distance
            # formula alone would price it as if still untouched (audit 2026-11-29).
            d = m.setdefault("touch_dir", 1 if K > S else -1)
            touched = (S >= K) if d > 0 else (S <= K)
            p = 1.0 if touched else pricing.prob_touch(S, K, s2, tau)
        else:
            p = pricing.prob_above(S, K, s2, tau, m["twap_s"])
        if p is None:
            return None
        return {"fair": p, "tau": tau, "S": S, "K": K, "s2": s2, "touched": touched,
                "elapsed": min(1.0, max(0.0, (now - m["start"]) / m["dur"]))}

    # ------------------------------------------------------------ one snapshot
    def handle(self, key, m, snap, now):
        fv = self.fair(key, m, now)
        self.latest[key] = SHARED[key] = (m, snap, now, fv)
        for b in self.bots:
            try:
                with b["lock"] or _NOLOCK:
                    b["book"].on_snapshot(m, snap)
                    if not b["group"]:
                        b["fn"](m, snap, fv, b["book"], b["cfg"])
            except Exception as e:
                self.err(f"bot_{b['name']}", e)
        if now - self.last_rec.get(key, 0) >= 5:
            self.last_rec[key] = now
            y, n = snap["yes"], snap["no"]
            self.snaps.add({"ts": round(now, 2), "venue": m["venue"], "market": m["id"], "coin": m["coin"],
                            "kind": m["kind"], "K": fv["K"] if fv else (m["K"] or self.strikes.get(key)),
                            "start": m["start"], "end": m["end"], "dur": m["dur"], "twap_s": m["twap_s"],
                            "tau": round(m["end"] - now, 1), "S": fv["S"] if fv else None,
                            "s2": fv["s2"] if fv else None, "fair": round(fv["fair"], 5) if fv else None,
                            "yes_bid": y["bid"], "yes_bid_sz": y["bid_sz"], "yes_ask": y["ask"], "yes_ask_sz": y["ask_sz"],
                            "no_bid": n["bid"], "no_bid_sz": n["bid_sz"], "no_ask": n["ask"], "no_ask_sz": n["ask_sz"],
                            "fee_rate": m["fee_rate"], "settle_fee": m["settle_fee"]})

    def interval(self, m, now, snap=None):
        if now < m["start"] - 60:
            return 120.0
        if snap is not None and _empty(snap):
            return 300.0                     # no real quotes (HL deployer markets often): look rarely
        return min(300.0, max(3.0, (m["end"] - now) / 40.0))

    def poll(self):
        now = time.time()
        due = sorted([(k, m) for k, m in self.markets.items() if self.due.get(k, 0) <= now and now < m["end"]],
                     key=lambda km: self.due.get(km[0], 0))
        if not due:
            return
        if self.venue == "polymarket":
            feeds.refresh_spot_pm(sorted({m["coin"] for _, m in due}))
            try:
                books = polymarket.books([m for _, m in due])
            except Exception as e:
                self.err("books", e)
                books = {}
            for k, m in due:
                snap = books.get(m["id"])
                self.due[k] = now + self.interval(m, now, snap)
                if snap:
                    self.stats["polls"] += 1
                    self.handle(k, m, snap, time.time())
            return
        for k, m in due[:HL_BOOKS_PER_LOOP]:
            try:
                snap = hlout.book(m)
            except Exception as e:
                self.err("book", e)
                self.due[k] = time.time() + 30
                continue
            self.due[k] = time.time() + self.interval(m, time.time(), snap)
            self.stats["polls"] += 1
            self.handle(k, m, snap, time.time())

    # ------------------------------------------------------------ loop
    def save(self, equity_row=False):
        for b in self.bots:
            if b["cfg"]["venue"] == "both" and self.venue != "polymarket":
                continue                              # one thread saves a cross-venue bot
            try:
                with b["lock"] or _NOLOCK:
                    b["book"].save()
                    b["book"].heartbeat(extra={
                        "venue": b["cfg"]["venue"], "strategy": b["cfg"]["strategy"],
                        "ml_status": b["book"].ml.report.get("status"),
                        "ml_labeled": b["book"].ml.report.get("n_labeled"), "ml_error": b["book"].ml.last_error})
                    if equity_row:
                        b["book"].log_equity()
            except OSError as e:
                self.err("save", e)

    def loop(self, t_end=None):
        last_disc = last_save = last_eq = 0.0
        while t_end is None or time.time() < t_end:
            now = time.time()
            self.stats["last_loop"] = now
            try:
                if now - last_disc >= 60:
                    last_disc = now
                    self.discover()
                    self.check_settlements()
                    log(f"{self.venue}: {self.stats['polls']} polls, {len(self.markets)} live, "
                        f"{len(self.ended)} awaiting result, {self.stats['settled']} settled")
                self.poll()
                for b in self.bots:
                    if b["group"]:
                        if b["cfg"]["venue"] == "both" and self.venue != "polymarket":
                            continue                  # cross-venue bots decide once per loop, in one thread
                        try:
                            with b["lock"] or _NOLOCK:
                                b["fn"](SHARED if b["cfg"]["venue"] == "both" else self.latest,
                                        b["book"], b["cfg"], time.time())
                        except Exception as e:
                            self.err(f"bot_{b['name']}", e)
                if now - last_save >= 30:
                    last_save = now
                    eq = now - last_eq >= 300
                    if eq:
                        last_eq = now
                    self.save(equity_row=eq)
            except Exception as e:
                self.err("loop", e)
                traceback.print_exc()
                time.sleep(5)
            time.sleep(1.0)
        self.save()

    def summary(self):
        return {"markets": len(self.markets), "awaiting_result": len(self.ended), "polls": self.stats["polls"],
                "settled": self.stats["settled"], "errors": dict(self.stats["errors"]),
                "loop_age_s": round(time.time() - self.stats["last_loop"], 1)}


def write_heartbeat(runners, snaps, settles, started):
    hb = {"time": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"),
          "uptime_min": round((time.time() - started) / 60, 1), "bots": sum(len(r.bots) for r in runners),
          "venues": {r.venue: r.summary() for r in runners},
          "markets": {r.venue: len(r.markets) for r in runners},
          "awaiting_result": sum(len(r.ended) for r in runners), "settled": sum(r.stats["settled"] for r in runners),
          "errors": {f"{r.venue}:{k}": v for r in runners for k, v in dict(r.stats["errors"]).items()},
          "rows": {"predmkt": snaps.written, "predmkt_settle": settles.written},
          "api": {"hl": dict(hl.stats), "pm": dict(polymarket.stats), "binance": dict(feeds.stats)}}
    d = os.path.join(data_root(), "predmkt_runner")
    os.makedirs(d, exist_ok=True)
    try:
        atomic_write(os.path.join(d, "heartbeat.json"), json.dumps(hb, indent=1))
    except OSError:
        pass


def retrain_one(bots):
    """Daily ML retrain, at most one bot per call. Runs in the main thread, never in a venue
    loop, and not in bgfit (its one worker belongs to the pricing models)."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    for b in bots:
        if b["book"].ml.maybe_retrain(now_iso):
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args()
    bots = load_bots(ROOT)
    log(f"predmkt: {len(bots)} bots: {', '.join(b['name'] for b in bots)}")
    snaps = Stream("predmkt", SNAP_COLS, flush_s=60)
    settles = Stream("predmkt_settle", SETTLE_COLS, flush_s=10)
    runners = [Runner(v, bots, snaps, settles) for v in ("polymarket", "hyperliquid")]
    t_end = time.time() + a.minutes * 60 if a.minutes else None
    started = time.time()
    threads = [threading.Thread(target=r.loop, args=(t_end,), name=r.venue, daemon=True) for r in runners]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        write_heartbeat(runners, snaps, settles, started)
        retrain_one(bots)
        for t in threads:
            t.join(timeout=15)
    snaps.flush()
    settles.flush()
    write_heartbeat(runners, snaps, settles, started)


if __name__ == "__main__":
    main()
