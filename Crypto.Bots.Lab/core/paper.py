"""Paper broker: one book per bot, persisted to the bot's data folder.

Fills are simulated, not placed:
  * market entries/exits fill at the current mid moved SLIPPAGE against us,
    plus taker fee (perp 0.045%, spot 0.07%) -- 0.065%/side on perps, the same
    cost the parent repo's studies used;
  * stops and targets are checked against real 5m highs/lows since the last
    check. A bar that opens through the level fills at its open (gap). A bar
    that touches both stop and target counts as the STOP (conservative);
  * perp funding is booked hourly from Hyperliquid's actual funding history
    (longs pay positive funding, shorts receive it);
  * legs that share a `group` are closed together when any one leg exits, so
    a two-leg package is never left half open.
"""
import csv
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from . import hl
from .paths import atomic_write

PERP_TAKER, SPOT_TAKER, SLIPPAGE = 0.00045, 0.0007, 0.0002
PERP_MAKER = 0.00015   # resting limit orders (b24+ maker-first bots only; see open()/close())
# How often a position is bar-checked, by distance from price to its nearest
# stop/target. Fills are always computed by replaying EVERY bar since the last
# check, so a longer interval only delays noticing a fill -- it never changes
# the fill price. (API budget: 52+ positions across 15 bots.)
CHECK_EVERY_S = ((0.03, 300), (0.08, 1800), (float("inf"), 3600))

TRADE_COLS = ["trade_id", "bot", "group", "coin", "kind", "direction", "qty", "entry_time", "entry_px",
              "exit_time", "exit_px", "exit_reason", "hours", "gross_pnl", "fees", "funding", "net_pnl",
              "risk_usd", "r_multiple", "mfe_r", "mae_r", "init_stop", "target", "tag", "meta"]
EQUITY_COLS = ["time", "equity", "cash", "unrealized", "open_positions", "gross_exposure"]


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class Position:
    id: str
    coin: str
    kind: str            # "perp" or "spot"
    side: int            # +1 long, -1 short
    qty: float
    entry_px: float
    entry_time: str
    stop: float = None
    target: float = None
    time_stop_h: float = None
    init_stop: float = None
    risk_usd: float = None
    group: str = None
    tag: str = ""
    meta: dict = field(default_factory=dict)
    fees: float = 0.0
    funding: float = 0.0
    best_px: float = None    # most favourable price seen
    worst_px: float = None   # most adverse price seen
    last_check_ms: int = 0
    last_funding_ms: int = 0
    checked: bool = False    # False until the first bar check (that one uses 1m bars)

    @property
    def direction(self):
        return "LONG" if self.side > 0 else "SHORT"

    def hours_open(self, now):
        return (now - datetime.fromisoformat(self.entry_time)).total_seconds() / 3600


class Book:
    def __init__(self, bot, data_dir, start_equity):
        self.bot, self.dir = bot, data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.state_path = os.path.join(data_dir, "state.json")
        self.trades_path = os.path.join(data_dir, "trades.csv")
        self.equity_path = os.path.join(data_dir, "equity.csv")
        self.cash, self.positions, self.strategy_state = float(start_equity), {}, {}
        self.start_equity, self.created = float(start_equity), iso(utcnow())
        self.last_equity_log = None
        self.last_exit = {}          # coin -> iso time of its last close (cooldowns)
        self.peak_equity, self.halted = float(start_equity), None   # risk.BREAKER_DRAWDOWN
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                s = json.load(f)
            self.cash, self.start_equity, self.created = s["cash"], s["start_equity"], s["created"]
            self.positions = {p["id"]: Position(**p) for p in s["positions"]}
            self.strategy_state = s.get("strategy_state", {})
            self.last_equity_log = s.get("last_equity_log")
            self.last_exit = s.get("last_exit", {})
            self.peak_equity, self.halted = s.get("peak_equity", self.start_equity), s.get("halted")
        self.reconciled = self._reconcile_closed()

    def _reconcile_closed(self):
        """Drop positions that state.json still holds open but trades.csv already shows closed.

        A close appends its trade row at once; state.json is saved after the tick. If that save
        fails (Windows "Access is denied" while another process has state.json open -- seen
        2026-11-28, 10+ s locks) and the lab then restarts, or the lab is killed between the two,
        the reloaded state is older than the trade log: the position would be closed AGAIN and
        its P&L counted twice (b7 shadow: 5 duplicate rows, +$295). The trade row is the truth:
        the position goes, and cash takes the close as the row booked it, so the audit invariant
        cash = start + sum(closed net) + sum(open funding - fees) holds."""
        if not self.positions or not os.path.exists(self.trades_path):
            return []
        try:
            with open(self.trades_path, newline="", encoding="utf-8") as f:
                closed = {r["trade_id"]: r for r in csv.DictReader(f)}
        except (OSError, csv.Error):
            return []
        fixed = []
        for pid in [i for i in self.positions if i in closed]:
            p = self.positions.pop(pid)
            self.cash += float(closed[pid]["net_pnl"]) - (p.funding - p.fees)
            self.last_exit[p.coin] = closed[pid]["exit_time"]
            fixed.append(pid)
        return fixed

    # ---- persistence -------------------------------------------------
    def save(self):
        atomic_write(self.state_path, json.dumps({"bot": self.bot, "cash": self.cash, "start_equity": self.start_equity, "created": self.created,
                       "positions": [asdict(p) for p in self.positions.values()],
                       "strategy_state": self.strategy_state, "last_equity_log": self.last_equity_log,
                       "last_exit": self.last_exit, "peak_equity": self.peak_equity,
                       "halted": self.halted},
                      indent=1, default=str))
        
    def _append(self, path, cols, row):
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerow(row)

    # ---- queries -----------------------------------------------------
    def open_positions(self, tag=None, coin=None):
        return [p for p in self.positions.values()
                if (tag is None or p.tag == tag) and (coin is None or p.coin == coin)]

    def holds(self, coin):
        return any(p.coin == coin for p in self.positions.values())

    def unrealized(self, prices):
        return sum(p.side * p.qty * (prices.get(p.coin, p.entry_px) - p.entry_px) for p in self.positions.values())

    def equity(self, prices=None):
        prices = prices if prices is not None else hl.mids()
        return self.cash + self.unrealized(prices)

    # ---- orders ------------------------------------------------------
    def open(self, coin, side, qty, ref_px, now, kind="perp", stop=None, target=None, time_stop_h=None,
             group=None, tag="", meta=None, fill_px=None, fee_rate=None):
        """Market entry at ref_px moved SLIPPAGE against us + taker fee. A maker
        (limit) fill passes fill_px (the limit price, no slippage) and fee_rate."""
        if qty <= 0 or ref_px <= 0:
            return None
        fill = fill_px if fill_px is not None else ref_px * (1 + side * SLIPPAGE)
        rate = fee_rate if fee_rate is not None else (PERP_TAKER if kind == "perp" else SPOT_TAKER)
        fee = qty * fill * rate
        ms = int(now.timestamp() * 1000) if now.tzinfo else int(now.replace(tzinfo=timezone.utc).timestamp() * 1000)
        p = Position(id=uuid.uuid4().hex[:10], coin=coin, kind=kind, side=side, qty=qty, entry_px=fill,
                     entry_time=iso(now), stop=stop, target=target, time_stop_h=time_stop_h, init_stop=stop,
                     risk_usd=qty * abs(fill - stop) if stop else None, group=group, tag=tag, meta=meta or {},
                     fees=fee, best_px=fill, worst_px=fill, last_check_ms=ms, last_funding_ms=ms)
        self.cash -= fee
        self.positions[p.id] = p
        return p

    def close(self, p, now, reason, ref_px=None, fill_px=None, fee_rate=None):
        """Close at fill_px exactly (already includes gap/slippage) or at
        ref_px moved SLIPPAGE against us. fee_rate overrides the taker fee."""
        if p.id not in self.positions:
            return None
        if fill_px is None:
            ref_px = ref_px if ref_px is not None else hl.mids().get(p.coin, p.entry_px)
            fill_px = ref_px * (1 - p.side * SLIPPAGE)
        rate = fee_rate if fee_rate is not None else (PERP_TAKER if p.kind == "perp" else SPOT_TAKER)
        fee = p.qty * fill_px * rate
        gross = p.side * p.qty * (fill_px - p.entry_px)
        self.cash += gross - fee
        fees = p.fees + fee
        net = gross - fees + p.funding
        r = lambda px: p.side * p.qty * (px - p.entry_px) / p.risk_usd if p.risk_usd else ""
        row = {"trade_id": p.id, "bot": self.bot, "group": p.group or "", "coin": p.coin, "kind": p.kind,
               "direction": p.direction, "qty": p.qty, "entry_time": p.entry_time, "entry_px": p.entry_px,
               "exit_time": iso(now), "exit_px": fill_px, "exit_reason": reason, "hours": round(p.hours_open(now), 2),
               "gross_pnl": round(gross, 4), "fees": round(fees, 4), "funding": round(p.funding, 4),
               "net_pnl": round(net, 4), "risk_usd": round(p.risk_usd, 4) if p.risk_usd else "",
               "r_multiple": round(net / p.risk_usd, 4) if p.risk_usd else "",
               "mfe_r": round(r(p.best_px), 3) if p.risk_usd else "", "mae_r": round(r(p.worst_px), 3) if p.risk_usd else "",
               "init_stop": p.init_stop or "", "target": p.target or "", "tag": p.tag, "meta": json.dumps(p.meta)}
        self._append(self.trades_path, TRADE_COLS, row)
        del self.positions[p.id]
        self.last_exit[p.coin] = iso(now)
        if p.group:
            for other in [q for q in self.positions.values() if q.group == p.group]:
                self.close(other, now, f"group leg closed ({reason})")
        return row

    def set_stop(self, p, new_stop, allow_loosen=False):
        if new_stop is None:
            return
        if p.stop is None or allow_loosen or (new_stop - p.stop) * p.side > 0:
            p.stop = new_stop

    # ---- per-tick maintenance ---------------------------------------
    def check_exits(self, now, interval="5m"):
        """Stops/targets against real bars since the last check, then time stops.
        The first check after an entry uses 1m bars, so prices from before the
        entry (earlier in the same 5m bar) can't trigger a false stop. A stop
        far from price is bar-checked less often (CHECK_EVERY_S); in between, the
        live mid updates its MFE/MAE, and the next check replays the whole gap."""
        now_ms = hl.now_ms()
        try:
            mids = hl.mids()
        except Exception:
            mids = {}
        for p in list(self.positions.values()):
            if p.id not in self.positions:      # closed as a group leg this pass
                continue
            if p.stop is not None or p.target is not None:
                px = mids.get(p.coin)
                levels = [x for x in (p.stop, p.target) if x is not None]
                dist = min(abs(px - x) / px for x in levels) if px else 0.0
                every = next(s for d, s in CHECK_EVERY_S if dist < d)
                if p.checked and now_ms - p.last_check_ms < every * 1000:
                    if (px - p.best_px) * p.side > 0:
                        p.best_px = px
                    if (px - p.worst_px) * p.side < 0:
                        p.worst_px = px
                else:
                    iv = "1m" if not p.checked and now_ms - p.last_check_ms < 4 * 3_600_000 else interval
                    try:
                        bars = hl.candles_since(p.coin, iv, p.last_check_ms)
                    except Exception:
                        bars = None
                    if bars is not None:
                        self._walk_bars(p, bars, now)
                        if p.id not in self.positions:
                            continue
                        p.last_check_ms, p.checked = now_ms, True
            if p.time_stop_h is not None and p.hours_open(now) >= p.time_stop_h:
                self.close(p, now, "time stop")

    def _walk_bars(self, p, bars, now):
        for _, b in bars.iterrows():
            o, h, l = b["o"], b["h"], b["l"]
            fav, adv = (h, l) if p.side > 0 else (l, h)
            hit_stop = p.stop is not None and (adv - p.stop) * p.side <= 0
            hit_tgt = p.target is not None and (fav - p.target) * p.side >= 0
            if hit_stop:
                gap = (o - p.stop) * p.side < 0
                px = (o if gap else p.stop) * (1 - p.side * SLIPPAGE)
                p.worst_px = p.stop if (p.stop - p.worst_px) * p.side < 0 else p.worst_px
                self.close(p, now, "stop gap" if gap else "stop", fill_px=px)
                return
            if (fav - p.best_px) * p.side > 0:
                p.best_px = fav
            if (adv - p.worst_px) * p.side < 0:
                p.worst_px = adv
            if hit_tgt and p.meta.get("maker_target"):
                # a RESTING limit at the target: fills only if price trades THROUGH it
                # (a touch may leave us in the queue), at the limit or a better open, maker fee
                if (fav - p.target) * p.side > 0:
                    px = o if (o - p.target) * p.side > 0 else p.target
                    self.close(p, now, "target", fill_px=px, fee_rate=PERP_MAKER)
                    return
            elif hit_tgt:
                px = o if (o - p.target) * p.side > 0 else p.target
                self.close(p, now, "target", fill_px=px * (1 - p.side * SLIPPAGE))
                return

    def accrue_funding(self, now):
        perps = {}
        for p in self.positions.values():
            if p.kind == "perp":
                perps.setdefault(p.coin, []).append(p)
        if not perps:
            return
        # Funding is paid on the hour: only look once an hour boundary has passed
        # since a position's last booked payment (+90s for the API to publish it).
        now_ms = hl.now_ms()
        perps = {c: ps for c, ps in perps.items()
                 if any(now_ms >= (p.last_funding_ms // 3_600_000 + 1) * 3_600_000 + 90_000 for p in ps)}
        if not perps:
            return
        prices = hl.mids()
        H = 3_600_000
        for coin, ps in perps.items():
            start = min(p.last_funding_ms for p in ps)
            # settlements due: every hour boundary after the oldest booked one (+90s publish lag)
            due = range(start // H + 1, (now_ms - 90_000) // H + 1)
            snap = [(h * H, hl.settled_funding(coin, h * H)) for h in due]
            if snap and all(r is not None for _, r in snap):
                hist = snap                       # one shared snapshot request, no per-coin call
            else:
                try:
                    hist = hl.funding_history(coin, start + 1)
                except Exception:
                    continue
            px = prices.get(coin)
            if px is None:
                continue
            for p in ps:
                for t, rate in hist:
                    # compare HOURS: fundingHistory stamps land 3-70ms after the hour, snapshots
                    # exactly on it -- by raw ms a mix of the two could book one hour twice
                    if t // H > p.last_funding_ms // H:
                        pay = -p.side * p.qty * px * rate
                        p.funding += pay
                        self.cash += pay
                        p.last_funding_ms = t

    def log_equity(self, now, every_min=15):
        if self.last_equity_log and (now - datetime.fromisoformat(self.last_equity_log)).total_seconds() < every_min * 60:
            return
        prices = hl.mids()
        unr = self.unrealized(prices)
        self.peak_equity = max(self.peak_equity, self.cash + unr)
        gross = sum(p.qty * prices.get(p.coin, p.entry_px) for p in self.positions.values())
        self._append(self.equity_path, EQUITY_COLS,
                     {"time": iso(now), "equity": round(self.cash + unr, 4), "cash": round(self.cash, 4),
                      "unrealized": round(unr, 4), "open_positions": len(self.positions), "gross_exposure": round(gross, 2)})
        self.last_equity_log = iso(now)
