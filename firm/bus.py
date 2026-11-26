"""Target-position bus: one SQLite file (WAL), append-only.

A bot publishes its WHOLE book as one batch: {coin: signed $ notional at its own
$10k equity, plus the reference price and stop}. The newest batch per bot
replaces its previous one; a coin missing from the batch means "target 0".
Batches expire (ttl), so a bot that stops publishing goes flat at the firm
level instead of leaving stale exposure behind -- the outline's stale-
heartbeat rule.

NOT CONNECTED YET (user, 2026-11-25): no bot calls publish_targets(); the
bots keep running on their own to collect data. Only tests and
run_firm.py --demo write here.
"""
import json
import os
import sqlite3
import time
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS targets (
    batch_id TEXT, bot TEXT, coin TEXT, notional REAL, ref_px REAL, stop REAL,
    bot_equity REAL, ts REAL, expires REAL);
CREATE INDEX IF NOT EXISTS ix_targets_bot_ts ON targets (bot, ts);
CREATE TABLE IF NOT EXISTS batches (batch_id TEXT PRIMARY KEY, bot TEXT, ts REAL, expires REAL, n INTEGER);
CREATE TABLE IF NOT EXISTS fills (
    ts REAL, coin TEXT, qty REAL, px REAL, fee REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS vetoes (ts REAL, coin TEXT, rule TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS snapshots (ts REAL, equity REAL, gross REAL, net REAL, positions TEXT, attribution TEXT);
"""


class Bus:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def publish_targets(self, bot, targets, bot_equity, ttl_s=3 * 3600, ts=None):
        """targets: {coin: {"notional": signed $, "ref_px": float, "stop": float|None}}."""
        ts = ts or time.time()
        bid = uuid.uuid4().hex[:12]
        rows = [(bid, bot, c, float(t["notional"]), float(t["ref_px"]), t.get("stop"), float(bot_equity), ts, ts + ttl_s)
                for c, t in targets.items()]
        with self.db:
            self.db.executemany("INSERT INTO targets VALUES (?,?,?,?,?,?,?,?,?)", rows)
            self.db.execute("INSERT INTO batches VALUES (?,?,?,?,?)", (bid, bot, ts, ts + ttl_s, len(rows)))
        return bid

    def latest_targets(self, now=None):
        """{bot: {"equity": float, "ts": float, "targets": {coin: {...}}}} from each
        bot's newest UNEXPIRED batch. An expired bot is absent (= flat)."""
        now = now or time.time()
        out = {}
        for bid, bot, ts in self.db.execute(
                "SELECT b.batch_id, b.bot, b.ts FROM batches b JOIN (SELECT bot, MAX(ts) mts FROM batches GROUP BY bot) m "
                "ON b.bot = m.bot AND b.ts = m.mts WHERE b.expires > ?", (now,)):
            rows = self.db.execute("SELECT coin, notional, ref_px, stop, bot_equity FROM targets WHERE batch_id = ?",
                                   (bid,)).fetchall()
            out[bot] = {"ts": ts, "equity": rows[0][4] if rows else None,
                        "targets": {c: {"notional": n, "ref_px": px, "stop": st} for c, n, px, st, _ in rows}}
        return out

    def record_fill(self, coin, qty, px, fee, reason, ts=None):
        with self.db:
            self.db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?)", (ts or time.time(), coin, qty, px, fee, reason))

    def record_veto(self, coin, rule, detail, ts=None):
        with self.db:
            self.db.execute("INSERT INTO vetoes VALUES (?,?,?,?)", (ts or time.time(), coin, rule, detail))

    def snapshot(self, equity, gross, net, positions, attribution, ts=None):
        with self.db:
            self.db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?)",
                            (ts or time.time(), equity, gross, net, json.dumps(positions), json.dumps(attribution)))
