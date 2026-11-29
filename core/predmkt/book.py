"""Paper ledger for binary contracts (shares pay $1 or $0 at settlement). Paper only.

Fill model (kept deliberately pessimistic):
  take  decided on one book snapshot, executed on the NEXT snapshot of that market (a few
        seconds later, like a real round trip): fills at that snapshot's best ask if it is
        still <= the limit, size capped by the size shown at the best ask; else cancelled.
        Polymarket taker fee: shares * rate * p * (1 - p).
  make  a resting bid at px. Filled (at px, no fee) only when a LATER snapshot shows the
        side's best ask at or below px -- a seller came down to our price -- and strictly
        below px if we were not alone at the top of the book when we posted (queue).
        Up to the size shown at that ask. Unfilled bids are cancelled when the strategy
        stops re-quoting them or the market ends.
  settle shares * payout (YES: settleFraction, NO: 1 - settleFraction), minus the venue's
        settlement fee (Hyperliquid) on the payout.
R per trade = net PnL / cost (return on the money put in).
Data: ~/.cryptobotslab/data/<bot>/ state.json, trades.csv, equity.csv, heartbeat.json.
"""
import csv
import json
import os
import time
from datetime import datetime, timezone

from core.paths import atomic_write, bot_data_dir

TRADE_COLS = ["entry_time", "exit_time", "venue", "market", "coin", "kind", "label", "side", "how", "shares",
              "avg_px", "cost", "fee", "payout", "net", "R", "fair_at_entry", "edge_at_entry", "tau_at_entry", "meta"]


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def taker_fee(m, shares, p):
    return shares * m.get("fee_rate", 0.0) * p * (1 - p)


class BinaryBook:
    def __init__(self, name, start_equity=10_000.0, data_dir=None):
        self.name = name
        self.dir = data_dir or bot_data_dir(name)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "state.json")
        self.cash, self.start_equity = float(start_equity), float(start_equity)
        self.positions = {}          # market id -> position dict
        self.pending = []            # taker orders waiting for the next snapshot
        self.resting = {}            # "mid|side" -> maker bid
        self.n_trades, self.realized = 0, 0.0
        self.marks = {}              # market id -> {side: bid} for equity
        if os.path.exists(self.path):
            s = json.load(open(self.path))
            self.cash, self.start_equity = s["cash"], s["start_equity"]
            self.positions, self.resting = s.get("positions", {}), s.get("resting", {})
            self.n_trades, self.realized = s.get("n_trades", 0), s.get("realized", 0.0)
            self._reconcile()

    def _reconcile(self):
        """A position whose settlement is already in trades.csv was settled after the last
        state save (process killed in between): book that settlement instead of settling it
        again. Found 2026-11-29: a restart duplicated 5 b64 and 3 b70 trade rows."""
        path = os.path.join(self.dir, "trades.csv")
        if not self.positions or not os.path.exists(path):
            return
        with open(path, newline="", encoding="utf-8") as f:
            done = {(r["market"], r["entry_time"], r["side"]): r for r in csv.DictReader(f)}
        for mid, p in list(self.positions.items()):
            r = done.get((str(mid), _iso(p["t"]), p["side"]))
            if r:
                self.positions.pop(mid)
                self.cash += float(r["payout"])
                self.realized += float(r["net"])
                self.n_trades += 1

    # ---------------------------------------------------------------- orders
    def held(self, mid, side=None):
        p = self.positions.get(mid)
        return bool(p) and (side is None or p["side"] == side)

    def take(self, m, side, limit, usd, info):
        if any(o["mid"] == m["id"] for o in self.pending):
            return
        self.pending.append({"mid": m["id"], "side": side, "limit": float(limit), "usd": float(usd),
                             "t": time.time(), "info": info})

    def quote(self, m, side, px, usd, info, alone_at_top):
        """(Re)place this bot's resting bid on one side of one market."""
        key = f"{m['id']}|{side}"
        old = self.resting.get(key)
        if old and abs(old["px"] - px) < 1e-9:
            old["seen"] = time.time()
            return
        self.resting[key] = {"mid": m["id"], "side": side, "px": float(px), "usd": float(usd), "t": time.time(),
                             "seen": time.time(), "alone": bool(alone_at_top), "info": info}

    def cancel_stale(self, mid, keep_keys):
        for k in [k for k, o in self.resting.items() if o["mid"] == mid and k not in keep_keys]:
            del self.resting[k]

    # ---------------------------------------------------------------- fills
    def _fill(self, m, side, shares, px, fee, how, info):
        if shares <= 0 or px <= 0:
            return
        cost = shares * px
        if cost + fee > self.cash:
            scale = max(0.0, self.cash / (cost + fee))
            shares, cost, fee = shares * scale, cost * scale, fee * scale
            if shares < m.get("min_size", 1):
                return
        self.cash -= cost + fee
        p = self.positions.get(m["id"])
        if p:
            p["shares"] += shares
            p["cost"] += cost
            p["fee"] += fee
        else:
            self.positions[m["id"]] = {"side": side, "shares": shares, "cost": cost, "fee": fee, "how": how,
                                       "t": time.time(), "venue": m["venue"], "coin": m["coin"], "kind": m["kind"],
                                       "label": m["label"], "end": m["end"], "settle_fee": m.get("settle_fee", 0.0),
                                       "info": info}

    def on_snapshot(self, m, snap):
        """Execute pending takes and check resting bids against a fresh snapshot."""
        mid = m["id"]
        self.marks[mid] = {s: (snap[s]["bid"] or 0.0) for s in ("yes", "no")}
        keep = []
        for o in self.pending:
            if o["mid"] != mid:
                keep.append(o)
                continue
            if self.held(mid) and not self.held(mid, o["side"]):
                continue                                   # never hold both sides
            q = snap[o["side"]]
            if q["ask"] is not None and q["ask"] <= o["limit"] + 1e-12 and q["ask_sz"] > 0:
                shares = min(o["usd"] / q["ask"], q["ask_sz"])
                if shares >= m.get("min_size", 1):
                    self._fill(m, o["side"], shares, q["ask"], taker_fee(m, shares, q["ask"]), "take", o["info"])
        self.pending = keep
        for k, o in list(self.resting.items()):
            if o["mid"] != mid:
                continue
            q = snap[o["side"]]
            if self.held(mid) and not self.held(mid, o["side"]):
                del self.resting[k]
                continue
            hit = q["ask"] is not None and (q["ask"] <= o["px"] if o["alone"] else q["ask"] < o["px"] - 1e-12)
            if hit and q["ask_sz"] > 0:
                shares = min(o["usd"] / o["px"], q["ask_sz"])
                if shares >= m.get("min_size", 1):
                    self._fill(m, o["side"], shares, o["px"], 0.0, "make", o["info"])
                    del self.resting[k]

    def expire(self, mid):
        self.pending = [o for o in self.pending if o["mid"] != mid]
        self.cancel_stale(mid, set())

    # ---------------------------------------------------------------- settlement
    def settle(self, mid, yes_fraction):
        p = self.positions.pop(mid, None)
        self.marks.pop(mid, None)
        self.expire(mid)
        if not p:
            return None
        pay_per = yes_fraction if p["side"] == "yes" else 1.0 - yes_fraction
        gross = p["shares"] * pay_per
        sfee = gross * p.get("settle_fee", 0.0)
        payout = gross - sfee
        self.cash += payout
        fee = p["fee"] + sfee
        net = payout - p["cost"] - p["fee"]
        self.realized += net
        self.n_trades += 1
        info = p.get("info") or {}
        row = {"entry_time": _iso(p["t"]), "exit_time": _iso(time.time()), "venue": p["venue"], "market": mid,
               "coin": p["coin"], "kind": p["kind"], "label": p["label"], "side": p["side"], "how": p["how"],
               "shares": round(p["shares"], 4), "avg_px": round(p["cost"] / p["shares"], 5),
               "cost": round(p["cost"], 4), "fee": round(fee, 4), "payout": round(payout, 4), "net": round(net, 4),
               "R": round(net / p["cost"], 4) if p["cost"] else None,
               "fair_at_entry": info.get("fair"), "edge_at_entry": info.get("edge"), "tau_at_entry": info.get("tau"),
               "meta": json.dumps({k: v for k, v in info.items() if k not in ("fair", "edge", "tau")})}
        path = os.path.join(self.dir, "trades.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        self.save()                       # the trade row and the state change land together
        return row

    # ---------------------------------------------------------------- state
    def equity(self):
        val = 0.0
        for mid, p in self.positions.items():
            bid = (self.marks.get(mid) or {}).get(p["side"])
            val += p["shares"] * (bid if bid is not None else p["cost"] / p["shares"])
        return self.cash + val

    def save(self):
        atomic_write(self.path, json.dumps({"cash": self.cash, "start_equity": self.start_equity,
                                            "positions": self.positions, "resting": self.resting,
                                            "n_trades": self.n_trades, "realized": self.realized}, indent=1))

    def log_equity(self):
        path = os.path.join(self.dir, "equity.csv")
        new = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            if new:
                f.write("time,equity,cash,open\n")
            f.write(f"{_iso(time.time())},{self.equity():.2f},{self.cash:.2f},{len(self.positions)}\n")

    def heartbeat(self, status="ok", error=None, extra=None):
        hb = {"last_tick": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"),
              "status": status, "error": error, "equity": round(self.equity(), 2), "cash": round(self.cash, 2),
              "open_positions": len(self.positions), "resting": len(self.resting), "trades": self.n_trades,
              "realized": round(self.realized, 2)}
        hb.update(extra or {})
        atomic_write(os.path.join(self.dir, "heartbeat.json"), json.dumps(hb, indent=1))
