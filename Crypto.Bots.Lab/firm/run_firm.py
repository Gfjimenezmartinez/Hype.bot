"""The firm's main loop (paper): bus -> allocator -> risk -> netted execution -> attribution.

    python -m firm.run_firm --demo --once     # synthetic targets end-to-end, writes firm/demo_data/
    python -m firm.run_firm                    # real bus (empty until bots are connected)
    python -m firm.run_firm --alpha-book --once   # the alpha book's bots, read from their books
                                                  # (firm/feed.py), into ~/.cryptobotslab/firm_alpha/

NOT CONNECTED (user, 2026-11-25): bots don't publish to the bus yet, so the
real loop has nothing to trade; it exists so the plumbing can be built and
tested while the bots collect a week of independent data. Paper only.
ALPHA-BOOK MODE (2026-11-29): firm/feed.py reads the books of the bots the alpha book
allocates to and publishes them, with each bot's BTC hedge, so the firm runs the alpha
book's weights through ONE netted paper ledger, hourly (Windows task CryptoBotsLab-FirmAlpha
-> firm/run_firm_alpha.ps1, at :20; registered 2026-11-29 at the user's request) and once per
daily_review.ps1. Still paper only.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import hl                                   # noqa: E402
from firm import allocator, executor, feed, riskman   # noqa: E402
from firm.bus import Bus                              # noqa: E402

FIRM_EQUITY = 10_000
PROMOTED = []          # bots that have passed the README promotion rules -- none yet


def run_pass(bus, state_path, weights, prices, now=None):
    now = now or time.time()
    day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    ledger = executor.NetLedger.from_dict(st["ledger"]) if "ledger" in st else executor.NetLedger(FIRM_EQUITY)
    attr = executor.Attribution.from_dict(st["attribution"]) if "attribution" in st else executor.Attribution()
    eq = ledger.equity(prices)
    rstate = riskman.RiskState.from_dict(st["risk"], eq) if "risk" in st else riskman.RiskState(eq)

    books = bus.latest_targets(now)
    net, contrib, _ = allocator.allocate(books, weights, eq)
    safe, vetoes = riskman.apply(net, ledger.notional(prices), eq, rstate, day)
    for coin, rule, detail in vetoes:
        bus.record_veto(coin, rule, detail, ts=now)
    fills = executor.rebalance(ledger, safe, prices,
                               on_fill=lambda c, q, px, fee: bus.record_fill(c, q, px, fee, "rebalance", ts=now))
    pnl = attr.update(contrib, prices)
    eq = ledger.equity(prices)
    notional = ledger.notional(prices)
    shortfall = (eq - ledger.start_equity) - sum(pnl.values())
    bus.snapshot(eq, sum(abs(v) for v in notional.values()), sum(notional.values()), notional,
                 {"virtual_pnl": pnl, "implementation_shortfall": shortfall}, ts=now)
    executor.save_state(state_path, ledger=ledger, attribution=attr, risk=rstate)
    return {"equity": eq, "fills": fills, "vetoes": vetoes, "virtual_pnl": pnl, "shortfall": shortfall,
            "net": notional, "bots": sorted(books)}


def demo_publish(bus, prices):
    """Three fake bots with overlapping coins, to exercise netting + risk."""
    e = 10_000
    t = lambda coin, usd: {"notional": usd, "ref_px": prices[coin], "stop": None}
    bus.publish_targets("demo_trend", {"BTC": t("BTC", 6000), "ETH": t("ETH", 4000)}, e)
    bus.publish_targets("demo_revert", {"ETH": t("ETH", -3000), "SOL": t("SOL", 2500)}, e)
    bus.publish_targets("demo_carry", {"BTC": t("BTC", -2000), "DOGE": t("DOGE", 1500)}, e)
    return ["demo_trend", "demo_revert", "demo_carry"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--alpha-book", action="store_true")
    a = ap.parse_args()
    if a.once:                                   # a scheduled pass must never hang its task
        import faulthandler
        faulthandler.dump_traceback_later(600, exit=True)
    from core.paths import data_root
    data = (os.path.join(os.path.expanduser("~"), ".cryptobotslab", "firm_alpha") if a.alpha_book
            else os.path.join(data_root(), "_firm_demo" if a.demo else "_firm"))
    os.makedirs(data, exist_ok=True)
    bus = Bus(os.path.join(data, "bus.sqlite"))
    state = os.path.join(data, "firm_state.json")
    while True:
        prices = hl.mids()
        if a.alpha_book:
            aw = feed.alpha_weights()
            feed.publish_all(bus, prices, aw)
            weights = {b: w for b, (w, _) in aw.items()}
        else:
            bots = demo_publish(bus, prices) if a.demo else PROMOTED
            weights = allocator.equal_weights(bots)
        r = run_pass(bus, state, weights, prices)
        print(f"{time.strftime('%H:%M:%S')} equity={r['equity']:.2f} bots={r['bots']} fills={len(r['fills'])} "
              f"vetoes={len(r['vetoes'])} net={ {k: round(v) for k, v in r['net'].items()} } "
              f"shortfall={r['shortfall']:.2f}", flush=True)
        if a.alpha_book:
            from core.paths import atomic_write
            atomic_write(os.path.join(data, "last_pass.json"), json.dumps(
                {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "equity": r["equity"],
                 "net": r["net"], "virtual_pnl": r["virtual_pnl"], "shortfall": r["shortfall"],
                 "vetoes": r["vetoes"], "weights": weights}, indent=1, default=str))
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
