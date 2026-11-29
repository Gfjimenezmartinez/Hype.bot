"""Feed the firm from the bots' own books, in paper (added 2026-11-29).

The bots don't publish to the bus and their rules are frozen, so the firm reads what each
bot HOLDS (its paper book's state.json) and publishes that as the bot's targets:

    target[coin] = side x qty x mark          (signed $ at the bot's own equity)
    target[BTC] += -beta x bot equity x gross_now / gross_avg
                  (the alpha book's hedge: its weights buy r - beta r_BTC. beta is a daily
                   AVERAGE over days with and without positions, so it is scaled by how
                   much the bot holds now vs its average gross -- a flat bot gets no hedge;
                   without the scaling a flat b21 put $1.2k of BTC on the firm, 2026-11-29)

The book read is the SHADOW book when the bot has one, else the main book -- the same
book firm/alpha_book.strategy_returns scores, so the firm trades what was allocated to.
Weights are the alpha book's current multiples (state.json); the firm's allocator scales
each bot's book by w x firm equity / bot equity, nets the coins, and risk-checks the net.

Paper only: it reads files and writes the firm's own ledger. No orders, no bot changes.
"""
import json
import os

from core.paths import bot_data_dir

ALPHA_STATE = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "alpha_book", "state.json")


def alpha_weights(path=ALPHA_STATE):
    """{bot: (multiple, beta)} for every bot the alpha book holds (w > 0)."""
    if not os.path.exists(path):
        return {}
    s = json.load(open(path))
    return {b: (float(w), float(be)) for b, w, be in zip(s["bots"], s["weights"], s["beta"]) if w > 0}


GROSS_DAYS = 365


def book_dir(bot):
    d = bot_data_dir(bot)
    return os.path.join(d, "shadow") if os.path.exists(os.path.join(d, "shadow", "state.json")) else d


def book_state(bot):
    p = os.path.join(book_dir(bot), "state.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


REPLAY_RUNS = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "replay_bn", "runs")


def _gross_series(d):
    import pandas as pd
    sub = os.path.join(d, "shadow") if os.path.exists(os.path.join(d, "shadow", "equity.csv")) else d
    p = os.path.join(sub, "equity.csv")
    if not os.path.exists(p):
        return None
    e = pd.read_csv(p, parse_dates=["time"], usecols=["time", "equity", "gross_exposure"])
    g = (e["gross_exposure"].astype(float).abs() / e["equity"].astype(float))
    g.index = e["time"]
    return g.resample("1D").mean().dropna()


def avg_gross(bot, days=GROSS_DAYS):
    """Mean daily gross exposure / equity over the same window the alpha book's beta comes
    from: the last `days` of the multi-year replay (the latest run holding the bot), with
    live days replacing replay days. nan if neither exists."""
    import glob
    import pandas as pd
    rep = None
    for run in sorted(glob.glob(os.path.join(REPLAY_RUNS, "2026-*"))):          # later runs win
        if os.path.isdir(os.path.join(run, bot)):
            rep = _gross_series(os.path.join(run, bot))
    live = _gross_series(bot_data_dir(bot))
    parts = [x for x in (rep, live) if x is not None and len(x)]
    if not parts:
        return float("nan")
    g = pd.concat(parts)
    g = g[~g.index.duplicated(keep="last")].sort_index().iloc[-days:]
    return float(g.mean())


def bot_targets(state, prices, beta=0.0, gross_avg=float("nan"), hedge_coin="BTC"):
    """(targets {coin: {notional, ref_px, stop}}, bot equity) from one paper book's state.
    No hedge when the average gross is unknown or zero."""
    targets, unreal = {}, 0.0
    for p in state.get("positions", []):
        coin = p["coin"]
        px = prices.get(coin) or p["entry_px"]
        unreal += p["side"] * p["qty"] * (px - p["entry_px"])
        t = targets.setdefault(coin, {"notional": 0.0, "ref_px": px, "stop": p.get("stop")})
        t["notional"] += p["side"] * p["qty"] * px
    equity = float(state["cash"]) + unreal
    gross_now = sum(abs(t["notional"]) for t in targets.values()) / equity if equity > 0 else 0.0
    if beta and gross_avg == gross_avg and gross_avg > 0 and gross_now > 0 and prices.get(hedge_coin):
        scale = min(gross_now / gross_avg, 3.0)
        t = targets.setdefault(hedge_coin, {"notional": 0.0, "ref_px": prices[hedge_coin], "stop": None})
        t["notional"] += -beta * equity * scale
    return {c: t for c, t in targets.items() if t["notional"] != 0}, equity


def publish_all(bus, prices, weights=None, now=None):
    """Publish every allocated bot's current book (an empty book is published too: flat)."""
    weights = alpha_weights() if weights is None else weights
    out = {}
    for bot, (w, beta) in weights.items():
        st = book_state(bot)
        if st is None:
            continue
        targets, eq = bot_targets(st, prices, beta, avg_gross(bot))
        if eq > 0:
            bus.publish_targets(bot, targets, eq, ts=now)
            out[bot] = len(targets)
    return out


def status(data=os.path.join(os.path.expanduser("~"), ".cryptobotslab", "firm_alpha")):
    """Text summary of the firm's alpha-book paper ledger (for daily_review.ps1)."""
    import sqlite3
    p = os.path.join(data, "last_pass.json")
    if not os.path.exists(p):
        return "firm (alpha book): no pass yet"
    s = json.load(open(p))
    db = sqlite3.connect(os.path.join(data, "bus.sqlite"))
    first = db.execute("SELECT MIN(ts), COUNT(*) FROM snapshots").fetchone()
    fills, fees = db.execute("SELECT COUNT(*), COALESCE(SUM(fee), 0) FROM fills").fetchone()
    lines = [f"firm (alpha book, paper): equity {s['equity']:.2f} at {s['time']} | {first[1]} passes, "
             f"{fills} fills, fees {fees:.2f} | implementation shortfall {s['shortfall']:+.2f}",
             "  net: " + ", ".join(f"{c} {v:+.0f}" for c, v in sorted(s["net"].items(), key=lambda kv: -abs(kv[1]))),
             "  bot P&L (virtual, no costs): " + ", ".join(f"{b} {v:+.2f}" for b, v in s["virtual_pnl"].items())]
    if s["vetoes"]:
        lines.append(f"  risk vetoes last pass: {s['vetoes']}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(status())
