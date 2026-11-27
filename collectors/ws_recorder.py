"""WebSocket recorder (public market data only; nothing is ever sent but subscriptions and pings).

  HL trades (every live perp)  -> each trade's two addresses feed the census address book;
                                  1-second trade bars per coin: lo/hi px, size, notional,
                                  buy notional, count  (stream tradebars_1s). A limit
                                  order "fills" in the execution study only if a later bar
                                  trades THROUGH its price.
  HL bbo, Binance USD-M bookTicker, Coinbase ticker (LEAD coins)
                               -> one row per second with each venue's latest mid and
                                  HL's spread in bp (stream leadlag_1s).
Binance/Coinbase are DATA ONLY -- no account, no orders on any venue.
"""
import asyncio
import json
import threading
import time

import websockets

from collectors.store import Stream

HL_WS = "wss://api.hyperliquid.xyz/ws"
BN_WS = "wss://fstream.binance.com/stream?streams="
CB_WS = "wss://ws-feed.exchange.coinbase.com"
LEAD = ["BTC", "ETH", "SOL", "XRP", "DOGE", "AVAX", "LINK", "SUI", "LTC", "ADA", "BNB", "HYPE",
        # 2026-11-27: the alts where the 1m study's "catch-up" was largest, so the quote-based
        # 1s test covers them too (Binance only; Coinbase lists few of them)
        "ENA", "ZRO", "AAVE", "UNI", "INIT", "PUMP", "LIT", "NEAR", "ZEC", "PONS"]
LL_STREAM = "leadlag2_1s"      # leadlag_1s = the first 12 coins only; columns can't change inside a day file
COINBASE = {"BTC", "ETH", "SOL", "XRP", "DOGE", "AVAX", "LINK", "SUI", "LTC", "ADA"}
VENUES = ["hl", "bn", "cb"]
LL_COLS = ["ts"] + [f"{c}_{v}" for c in LEAD for v in VENUES] + [f"{c}_hl_spr" for c in LEAD]
TB_COLS = ["ts", "coin", "lo", "hi", "sz", "ntl", "buy_ntl", "n"]


class Recorder:
    def __init__(self, census=None, coins=None):
        self.census, self.coins = census, coins or []
        self.mid = {}                          # (coin, venue) -> mid
        self.spr = {}
        self.bars = {}                         # (coin, sec) -> [lo, hi, sz, ntl, buy_ntl, n]
        self.ll = Stream(LL_STREAM, LL_COLS, flush_s=60)
        self.tb = Stream("tradebars_1s", TB_COLS, flush_s=60)
        self.stats = {"hl_trades": 0, "hl_msgs": 0, "bn_msgs": 0, "cb_msgs": 0, "reconnects": 0}
        self.lock = threading.Lock()

    # ---------------- handlers ----------------
    def on_hl_trades(self, trades):
        now = time.time()
        for t in trades:
            px, sz = float(t["px"]), float(t["sz"])
            ntl = px * sz
            sec = int(t["time"] // 1000)
            with self.lock:
                b = self.bars.get((t["coin"], sec))
                if b is None:
                    self.bars[(t["coin"], sec)] = [px, px, sz, ntl, ntl if t["side"] == "B" else 0.0, 1]
                else:
                    b[0], b[1] = min(b[0], px), max(b[1], px)
                    b[2] += sz
                    b[3] += ntl
                    b[4] += ntl if t["side"] == "B" else 0.0
                    b[5] += 1
            if self.census is not None:
                for u in t.get("users") or []:
                    self.census.saw_trade(u.lower(), ntl, now)
            self.stats["hl_trades"] += 1

    def on_hl_bbo(self, d):
        bid, ask = (d.get("bbo") or [None, None])[:2]
        if bid and ask:
            b, a = float(bid["px"]), float(ask["px"])
            self.mid[(d["coin"], "hl")] = (a + b) / 2
            self.spr[d["coin"]] = (a - b) / ((a + b) / 2) * 1e4

    # ---------------- connections ----------------
    async def _hl(self, subs, tag):
        backoff = 1
        while True:
            try:
                async with websockets.connect(HL_WS, ping_interval=None, max_size=2 ** 23) as ws:
                    for s in subs:
                        await ws.send(json.dumps({"method": "subscribe", "subscription": s}))
                        await asyncio.sleep(0.02)
                    backoff, last_ping = 1, time.time()
                    while True:
                        if time.time() - last_ping > 30:
                            await ws.send(json.dumps({"method": "ping"}))
                            last_ping = time.time()
                        try:
                            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=40))
                        except asyncio.TimeoutError:
                            continue
                        self.stats["hl_msgs"] += 1
                        ch = msg.get("channel")
                        if ch == "trades":
                            self.on_hl_trades(msg["data"])
                        elif ch == "bbo":
                            self.on_hl_bbo(msg["data"])
            except Exception:
                self.stats["reconnects"] += 1
                await asyncio.sleep(backoff)
                backoff = min(60, backoff * 2)

    async def _binance(self):
        url = BN_WS + "/".join(f"{c.lower()}usdt@bookTicker" for c in LEAD)
        backoff = 1
        while True:
            try:
                async with websockets.connect(url, max_size=2 ** 22) as ws:
                    backoff = 1
                    async for raw in ws:
                        d = json.loads(raw).get("data", {})
                        s = d.get("s", "")
                        if s.endswith("USDT") and d.get("b") and d.get("a"):
                            self.mid[(s[:-4], "bn")] = (float(d["b"]) + float(d["a"])) / 2
                            self.stats["bn_msgs"] += 1
            except Exception:
                self.stats["reconnects"] += 1
                await asyncio.sleep(backoff)
                backoff = min(60, backoff * 2)

    async def _coinbase(self):
        prods = [f"{c}-USD" for c in LEAD if c in COINBASE]
        backoff = 1
        while True:
            try:
                async with websockets.connect(CB_WS, max_size=2 ** 22) as ws:
                    await ws.send(json.dumps({"type": "subscribe", "product_ids": prods, "channels": ["ticker"]}))
                    backoff = 1
                    async for raw in ws:
                        d = json.loads(raw)
                        if d.get("type") == "ticker" and d.get("best_bid") and d.get("best_ask"):
                            c = d["product_id"].split("-")[0]
                            self.mid[(c, "cb")] = (float(d["best_bid"]) + float(d["best_ask"])) / 2
                            self.stats["cb_msgs"] += 1
            except Exception:
                self.stats["reconnects"] += 1
                await asyncio.sleep(backoff)
                backoff = min(60, backoff * 2)

    async def _ticker(self, stop):
        """Every second: one lead-lag row; trade bars older than 3s are written out."""
        nxt = int(time.time()) + 1
        while not stop.is_set():
            await asyncio.sleep(max(0.0, nxt - time.time()))
            row = {"ts": nxt}
            for c in LEAD:
                for v in VENUES:
                    m = self.mid.get((c, v))
                    if m is not None:
                        row[f"{c}_{v}"] = f"{m:.8g}"
                s = self.spr.get(c)
                if s is not None:
                    row[f"{c}_hl_spr"] = round(s, 2)
            self.ll.add(row)
            cutoff = nxt - 3
            with self.lock:
                old = [k for k in self.bars if k[1] < cutoff]
                done = [(k, self.bars.pop(k)) for k in old]
            for (coin, sec), b in sorted(done, key=lambda x: x[0][1]):
                self.tb.add({"ts": sec, "coin": coin, "lo": b[0], "hi": b[1], "sz": round(b[2], 8),
                             "ntl": round(b[3], 2), "buy_ntl": round(b[4], 2), "n": b[5]})
            nxt += 1

    async def main(self, stop):
        trade_subs = [{"type": "trades", "coin": c} for c in self.coins]
        half = len(trade_subs) // 2
        tasks = [self._hl(trade_subs[:half], "trades_a"), self._hl(trade_subs[half:], "trades_b"),
                 self._hl([{"type": "bbo", "coin": c} for c in LEAD], "bbo"),
                 self._binance(), self._coinbase(), self._ticker(stop)]
        runners = [asyncio.create_task(t) for t in tasks]
        while not stop.is_set():
            await asyncio.sleep(1)
        for r in runners:
            r.cancel()

    def run(self, stop):
        asyncio.run(self.main(stop))

    def flush(self):
        self.ll.flush()
        self.tb.flush()
