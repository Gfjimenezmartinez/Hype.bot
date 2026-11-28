"""Bot lifecycle shared by every bot.

A bot is a folder bots/<name>/ with bot.py defining:
    CONFIG = {"start_equity": 10000, "cycle": "1h", "cycle_offset_s": 60, ...}
    def on_cycle(ctx): ...      # decisions, once per closed `cycle` bar
    def manage(ctx): ...        # optional, every exit check (trailing stops etc.)

Two books per bot, $10,000 paper each:
    main    the bot's real paper record, subject to its own position caps;
    shadow  takes EVERY signal the rules produce, ignoring the caps (one
            position per coin), so the bot's edge and its ML get data faster.
            Bots with "shadow": False in CONFIG (portfolio bots b4, b6, which
            have no caps to bypass) only have a main book.
Bots open trades through ctx.emit(), which logs the signal's feature vector
and the bot's ML probability to data/signals.csv, then opens it in the
shadow book and (if the caller says the main book has room) the main book.

Each tick (run_all.py calls tick() about once a minute):
    1. book hourly funding on open perps (both books),
    2. every EXIT_CHECK_S: stops/targets/time stops against real 5m bars, then manage(),
    3. if a new `cycle` bar has closed: on_cycle(),
    4. once a day: retrain the bot's ML (shadow only, never gates trades),
    5. equity snapshot (every 15 min), state + heartbeat written.
One bot raising never affects another -- the error goes to its heartbeat and log.
"""
import csv
import importlib.util
import json
import logging
import os
import time
import traceback
import uuid
from datetime import timezone
from logging.handlers import RotatingFileHandler

from . import control, features, hl, indicators, portfolio, risk
from .ml import BotML
from .paper import Book, iso, utcnow
from .paths import atomic_write, bot_data_dir

EXIT_CHECK_S = 300
CYCLE_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
SIGNAL_COLS = ["time", "signal_id", "bot", "coin", "direction", "ref_px", "stop", "target", "tag",
               "main_trade_id", "shadow_trade_id", "ml_status", "ml_proba", "ml_trained", "features"]


class Ctx:
    def __init__(self, bot):
        self.bot, self.book, self.shadow, self.hl, self.ind = bot, bot.book, bot.shadow, hl, indicators
        self.cfg, self.state, self.now = bot.cfg, bot.book.strategy_state, utcnow()
        self.log = bot.log
        self.portfolio = portfolio
        self.fetch_errors = 0

    def candles(self, coin, interval, bars, **kw):
        """For EVENT bots: a coin whose data can't be fetched is skipped this cycle
        (empty frame; every bot length-checks) instead of failing the whole cycle.
        Portfolio bots call ctx.hl.candles directly: a failure there must abort
        the cycle (retried next tick), or a missing coin would read as target 0."""
        try:
            return hl.candles(coin, interval, bars, **kw)
        except Exception as e:
            self.fetch_errors += 1
            self.log.warning("skip %s %s: %s", coin, interval, e)
            import pandas as pd
            return pd.DataFrame(columns=["o", "h", "l", "c", "v"])

    def books(self):
        """[main] or [main, shadow] -- for logic that manages open positions."""
        return [b for b in (self.book, self.shadow) if b is not None]

    def equity(self, book=None):
        return (book or self.book).equity()

    def size_for_risk(self, entry, stop, risk_pct, max_notional_pct=0.5, book=None):
        """Qty so that hitting `stop` loses risk_pct of the book's equity, capped
        so one position's notional is at most max_notional_pct of equity."""
        eq = self.equity(book)
        dist = abs(entry - stop)
        if dist <= 0 or entry <= 0:
            return 0.0
        return min(eq * risk_pct / dist, eq * max_notional_pct / entry)

    def gross_exposure(self, book=None):
        m = hl.mids()
        return sum(p.qty * m.get(p.coin, p.entry_px) for p in (book or self.book).positions.values())

    def main_halted(self):
        """Circuit breaker (risk.BREAKER_DRAWDOWN): trips once, stays until cleared by hand."""
        b = self.book
        if b.halted:
            return True
        eq = b.equity()
        if eq < b.peak_equity * (1 - risk.BREAKER_DRAWDOWN):
            b.halted = f"{iso(self.now)} equity {eq:.2f} < {1 - risk.BREAKER_DRAWDOWN:.0%} of peak {b.peak_equity:.2f}"
            self.log.warning("CIRCUIT BREAKER: %s -- main book stops opening; shadow continues", b.halted)
            return True
        return False

    def emit(self, coin, side, px, stop, risk_pct, target=None, time_stop_h=None, tag="", meta=None,
             main=True, shadow=None, max_notional_pct=risk.MAX_NOTIONAL_PCT, fill_px=None, fee_rate=None):
        """Log one signal and open it. main: the caller's verdict on whether the
        main book has room. shadow: None = open unless the shadow book already
        holds the coin. The main book's risk is scaled by the optimal controller
        and limited by the gross cap and circuit breaker; the shadow book is
        flat-sized. fill_px/fee_rate: a maker (limit) fill, passed to Book.open.
        Returns (main_position, shadow_position)."""
        ctrl = control.evaluate(coin, side, self.now) if self.cfg.get("control", True) else {"ctrl_mult": 1.0}
        meta = dict(meta or {})
        meta.update(ctrl)
        feats = features.generic(coin, side, px, stop, target, self.now, meta)
        proba, status, trained = self.bot.ml.predict(feats)
        meta.update({"ml_proba": None if proba is None else round(proba, 4), "ml_status": status})
        if main and self.main_halted():
            main = False
        opened = []
        for book, ok in ((self.book, main),
                         (self.shadow, (not self.shadow.holds(coin)) if shadow is None else shadow)):
            if book is None or not ok:
                opened.append(None)
                continue
            mult = ctrl["ctrl_mult"] if book is self.book else 1.0
            qty = self.size_for_risk(px, stop, risk_pct * mult, max_notional_pct, book=book)
            if book is self.book:
                room = risk.MAX_GROSS_PCT * book.equity() - self.gross_exposure()
                qty = min(qty, max(0.0, room) / px)
                if qty * px < 10:            # Hyperliquid's $10 minimum order
                    opened.append(None)
                    continue
            opened.append(book.open(coin, side, qty, px, self.now, stop=stop, target=target,
                                    time_stop_h=time_stop_h, tag=tag, meta=dict(meta, size_mult=mult),
                                    fill_px=fill_px, fee_rate=fee_rate))
        main_p, shadow_p = opened
        if main_p is None and shadow_p is None:
            return None, None
        self.record_signal(coin, side, px, stop, target, tag, feats, main_p, shadow_p, proba, status, trained)
        return main_p, shadow_p

    def record_signal(self, coin, side, px, stop, target, tag, feats, main_p=None, shadow_p=None,
                      proba=None, status=None, trained=None):
        """Signal row for the ML. Portfolio bots that open positions themselves call
        this directly (with feats=None to compute them here)."""
        if feats is None:
            feats = features.generic(coin, side, px, stop, target, self.now, (main_p.meta if main_p else None))
            proba, status, trained = self.bot.ml.predict(feats)
        path = self.bot.ml.signals_path
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SIGNAL_COLS)
            if new:
                w.writeheader()
            w.writerow({"time": iso(self.now), "signal_id": uuid.uuid4().hex[:10], "bot": self.bot.name, "coin": coin,
                        "direction": "LONG" if side > 0 else "SHORT", "ref_px": px, "stop": stop or "",
                        "target": target or "", "tag": tag, "main_trade_id": main_p.id if main_p else "",
                        "shadow_trade_id": shadow_p.id if shadow_p else "", "ml_status": status,
                        "ml_proba": "" if proba is None else round(proba, 4), "ml_trained": trained or "",
                        "features": json.dumps(feats)})


class Bot:
    def __init__(self, folder):
        self.folder = folder
        self.name = os.path.basename(folder.rstrip("/\\"))
        spec = importlib.util.spec_from_file_location(f"bot_{self.name}", os.path.join(folder, "bot.py"))
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.cfg = dict(self.mod.CONFIG)
        self.data_dir = bot_data_dir(self.name)       # outside OneDrive -- see core/paths.py
        eq = self.cfg.get("start_equity", 10_000)
        self.book = Book(self.name, self.data_dir, eq)
        self.shadow = Book(f"{self.name}:shadow", os.path.join(self.data_dir, "shadow"), eq) \
            if self.cfg.get("shadow", True) else None
        self.ml = BotML(self.data_dir, [b.trades_path for b in (self.book, self.shadow) if b is not None])
        self.log = logging.getLogger(f"lab.{self.name}")
        if not self.log.handlers:
            os.makedirs(self.data_dir, exist_ok=True)
            h = RotatingFileHandler(os.path.join(self.data_dir, "bot.log"), maxBytes=2_000_000, backupCount=3,
                                    encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
            self.log.addHandler(h)
            self.log.setLevel(logging.INFO)
        for b in self.books:
            if b.reconciled:            # stale state.json vs trade log -- see Book._reconcile_closed
                self.log.warning("%s: dropped %d position(s) already closed in trades.csv: %s",
                                 b.bot, len(b.reconciled), b.reconciled)
                b.save()
        self.last_exit_check = 0.0
        self.last_error = None

    @property
    def enabled(self):
        return self.cfg.get("enabled", True)

    @property
    def books(self):
        return [b for b in (self.book, self.shadow) if b is not None]

    def _cycle_boundary(self, now):
        step = CYCLE_SECONDS[self.cfg["cycle"]]
        t = now.replace(tzinfo=timezone.utc).timestamp()   # `now` is naive UTC
        return int((t - self.cfg.get("cycle_offset_s", 60)) // step)

    def tick(self, force_cycle=False):
        ctx = Ctx(self)
        status = "ok"
        try:
            for b in self.books:
                b.accrue_funding(ctx.now)
            if time.time() - self.last_exit_check >= EXIT_CHECK_S or force_cycle:
                for b in self.books:
                    b.check_exits(ctx.now)
                if hasattr(self.mod, "manage"):
                    self.mod.manage(ctx)
                self.last_exit_check = time.time()
            bnd = self._cycle_boundary(ctx.now)
            if force_cycle or bnd > ctx.state.get("_last_cycle", -1):
                self.mod.on_cycle(ctx)
                ctx.state["_last_cycle"] = bnd
                ctx.state["_last_cycle_time"] = iso(ctx.now)
            for b in self.books:
                b.log_equity(ctx.now)
            self.last_error = None
        except Exception as e:
            status = "error"
            self.last_error = f"{type(e).__name__}: {e}"
            self.log.error("tick failed: %s\n%s", self.last_error, traceback.format_exc())
        finally:
            status = self._save_all(status)
        self._maybe_retrain(ctx)
        status = self._save_all(status)
        self._heartbeat(ctx, status)
        return status

    def _save_all(self, status):
        """A failed save is logged, never raised: the state stays in memory and
        the next tick saves it again."""
        for b in self.books:
            try:
                b.save()
            except OSError as e:
                self.last_error = f"save failed: {e}"
                self.log.error("state save failed (kept in memory, retried next tick): %s", e)
                status = "error"
        return status

    def _maybe_retrain(self, ctx):
        day = ctx.now.strftime("%Y-%m-%d")
        if ctx.state.get("_ml_day") == day:
            return
        try:
            rep = self.ml.retrain(iso(ctx.now))
            self.log.info("ML retrain: %s (n=%s, auc=%s, p=%s)", rep.get("status"), rep.get("n_labeled"),
                          rep.get("auc_test"), rep.get("perm_p"))
        except Exception as e:
            self.log.error("ML retrain failed: %s\n%s", e, traceback.format_exc())
        ctx.state["_ml_day"] = day

    def _heartbeat(self, ctx, status):
        def eq(b):
            try:
                return round(b.equity(), 2)
            except Exception:
                return None
        hb = {"bot": self.name, "last_tick": iso(utcnow()), "status": status, "error": self.last_error,
              "risk_profile": risk.PROFILE, "halted": self.book.halted,
              "last_cycle": ctx.state.get("_last_cycle_time"), "cycle": self.cfg["cycle"],
              "equity": eq(self.book), "open_positions": len(self.book.positions),
              "shadow_equity": eq(self.shadow) if self.shadow else None,
              "shadow_open": len(self.shadow.positions) if self.shadow else None,
              "ml_status": self.ml.report.get("status"), "ml_labeled": self.ml.report.get("n_labeled"),
              "api": dict(hl.stats), "fetch_skips": ctx.fetch_errors}
        try:
            atomic_write(os.path.join(self.data_dir, "heartbeat.json"), json.dumps(hb, indent=1))
        except OSError as e:
            self.log.error("heartbeat write failed: %s", e)


def discover(root):
    bots_dir = os.path.join(root, "bots")
    return [Bot(os.path.join(bots_dir, d)) for d in sorted(os.listdir(bots_dir))
            if os.path.exists(os.path.join(bots_dir, d, "bot.py"))]
