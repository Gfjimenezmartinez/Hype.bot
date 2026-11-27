"""Market context: Hyperliquid asset contexts every minute, cross-venue predicted funding every 5 min.

  market_ctx    per live perp: funding (hourly), premium, OI, mark, oracle, mid, impact
                bid/ask, 24h notional volume. HL funding is the hour's average premium
                plus a clamped interest term, so the premium path predicts the next print.
  pred_funding  HL predictedFundings: HlPerp / BinPerp / BybitPerp predicted rates,
                normalised to HOURLY so venues with 1h/4h/8h intervals compare directly.
"""
import time

from collectors.store import Stream
from core import hl

CTX_COLS = ["ts", "coin", "funding", "premium", "oi", "mark", "oracle", "mid", "impact_bid", "impact_ask",
            "day_ntl_vlm"]
PF_COLS = ["ts", "coin", "hl", "bin", "bybit", "hl_next_ms", "bin_next_ms", "bybit_next_ms"]
VENUE_KEY = {"HlPerp": "hl", "BinPerp": "bin", "BybitPerp": "bybit"}


class Market:
    def __init__(self):
        self.ctx_stream = Stream("market_ctx", CTX_COLS, flush_s=120)
        self.pf_stream = Stream("pred_funding", PF_COLS, flush_s=300)
        self.stats = {"ctx": 0, "pf": 0, "errors": 0}

    def ctx_once(self):
        meta, ctxs = hl.info({"type": "metaAndAssetCtxs"}, weight=20, attempts=3)
        now = round(time.time(), 1)
        f = lambda c, k: c.get(k) if c.get(k) not in ("", None) else None
        for a, c in zip(meta["universe"], ctxs):
            if a.get("isDelisted"):
                continue
            imp = c.get("impactPxs") or [None, None]
            self.ctx_stream.add({"ts": now, "coin": a["name"], "funding": f(c, "funding"), "premium": f(c, "premium"),
                                 "oi": f(c, "openInterest"), "mark": f(c, "markPx"), "oracle": f(c, "oraclePx"),
                                 "mid": f(c, "midPx"), "impact_bid": imp[0], "impact_ask": imp[1],
                                 "day_ntl_vlm": f(c, "dayNtlVlm")})
        self.stats["ctx"] += 1

    def pred_funding_once(self):
        raw = hl.info({"type": "predictedFundings"}, weight=20, attempts=3)
        now = round(time.time(), 1)
        for coin, venues in raw:
            row = {"ts": now, "coin": coin}
            for vname, v in venues or []:
                k = VENUE_KEY.get(vname)
                if not k or not v:
                    continue
                hours = float(v.get("fundingIntervalHours") or 1) or 1
                row[k] = float(v["fundingRate"]) / hours
                row[f"{k}_next_ms"] = v.get("nextFundingTime")
            self.pf_stream.add(row)
        self.stats["pf"] += 1

    def loop(self, stop):
        last_pf = 0.0
        while not stop.is_set():
            t0 = time.time()
            try:
                self.ctx_once()
                if t0 - last_pf >= 300:
                    self.pred_funding_once()
                    last_pf = t0
            except Exception:
                self.stats["errors"] += 1
            stop.wait(max(1.0, 60 - (time.time() - t0)))

    def flush(self):
        self.ctx_stream.flush()
        self.pf_stream.flush()
