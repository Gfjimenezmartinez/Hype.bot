"""Bot lifecycle shared by every bot.

A bot is a folder bots/<name>/ with bot.py defining:
    CONFIG = {"start_equity": 10000, "cycle": "1h", "cycle_offset_s": 60, ...}
    def on_cycle(ctx): ...      # decisions, once per closed `cycle` bar
    def manage(ctx): ...        # optional, every exit check (trailing stops etc.)

Each tick (run_all.py calls tick() about once a minute):
    1. book hourly funding on open perps,
    2. every EXIT_CHECK_S: stops/targets/time stops against real 5m bars, then manage(),
    3. if a new `cycle` bar has closed: on_cycle(),
    4. equity snapshot (every 15 min), state + heartbeat written.
One bot raising never affects another -- the error goes to its heartbeat and log.
"""
import importlib.util
import json
import logging
import os
import time
import traceback
from datetime import timezone
from logging.handlers import RotatingFileHandler

from . import hl, indicators
from .paper import Book, iso, utcnow

EXIT_CHECK_S = 300
CYCLE_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}


class Ctx:
    def __init__(self, bot):
        self.bot, self.book, self.hl, self.ind = bot, bot.book, hl, indicators
        self.cfg, self.state, self.now = bot.cfg, bot.book.strategy_state, utcnow()
        self.log = bot.log

    def equity(self):
        return self.book.equity()

    def size_for_risk(self, entry, stop, risk_pct, max_notional_pct=0.5):
        """Qty so that hitting `stop` loses risk_pct of equity, capped so one
        position's notional is at most max_notional_pct of equity."""
        eq = self.equity()
        dist = abs(entry - stop)
        if dist <= 0 or entry <= 0:
            return 0.0
        return min(eq * risk_pct / dist, eq * max_notional_pct / entry)

    def gross_exposure(self):
        m = hl.mids()
        return sum(p.qty * m.get(p.coin, p.entry_px) for p in self.book.positions.values())


class Bot:
    def __init__(self, folder):
        self.folder = folder
        self.name = os.path.basename(folder.rstrip("/\\"))
        spec = importlib.util.spec_from_file_location(f"bot_{self.name}", os.path.join(folder, "bot.py"))
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.cfg = dict(self.mod.CONFIG)
        # LAB_DATA_ROOT redirects all state/logs (used for dry runs and tests).
        root = os.environ.get("LAB_DATA_ROOT")
        self.data_dir = os.path.join(root, self.name) if root else os.path.join(folder, "data")
        self.book = Book(self.name, self.data_dir, self.cfg.get("start_equity", 10_000))
        self.log = logging.getLogger(f"lab.{self.name}")
        if not self.log.handlers:
            os.makedirs(self.data_dir, exist_ok=True)
            h = RotatingFileHandler(os.path.join(self.data_dir, "bot.log"), maxBytes=2_000_000, backupCount=3,
                                    encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
            self.log.addHandler(h)
            self.log.setLevel(logging.INFO)
        self.last_exit_check = 0.0
        self.last_error = None

    @property
    def enabled(self):
        return self.cfg.get("enabled", True)

    def _cycle_boundary(self, now):
        step = CYCLE_SECONDS[self.cfg["cycle"]]
        t = now.replace(tzinfo=timezone.utc).timestamp()   # `now` is naive UTC
        return int((t - self.cfg.get("cycle_offset_s", 60)) // step)

    def tick(self, force_cycle=False):
        ctx = Ctx(self)
        status = "ok"
        try:
            self.book.accrue_funding(ctx.now)
            if time.time() - self.last_exit_check >= EXIT_CHECK_S or force_cycle:
                self.book.check_exits(ctx.now)
                if hasattr(self.mod, "manage"):
                    self.mod.manage(ctx)
                self.last_exit_check = time.time()
            b = self._cycle_boundary(ctx.now)
            if force_cycle or b > ctx.state.get("_last_cycle", -1):
                self.mod.on_cycle(ctx)
                ctx.state["_last_cycle"] = b
                ctx.state["_last_cycle_time"] = iso(ctx.now)
            self.book.log_equity(ctx.now)
            self.last_error = None
        except Exception as e:
            status = "error"
            self.last_error = f"{type(e).__name__}: {e}"
            self.log.error("tick failed: %s\n%s", self.last_error, traceback.format_exc())
        finally:
            self.book.save()
            self._heartbeat(ctx, status)
        return status

    def _heartbeat(self, ctx, status):
        try:
            eq = round(self.book.equity(), 2)
        except Exception:
            eq = None
        hb = {"bot": self.name, "last_tick": iso(utcnow()), "status": status, "error": self.last_error,
              "last_cycle": ctx.state.get("_last_cycle_time"), "cycle": self.cfg["cycle"], "equity": eq,
              "open_positions": len(self.book.positions)}
        tmp = os.path.join(self.data_dir, "heartbeat.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(hb, f, indent=1)
        os.replace(tmp, os.path.join(self.data_dir, "heartbeat.json"))


def discover(root):
    bots_dir = os.path.join(root, "bots")
    return [Bot(os.path.join(bots_dir, d)) for d in sorted(os.listdir(bots_dir))
            if os.path.exists(os.path.join(bots_dir, d, "bot.py"))]
