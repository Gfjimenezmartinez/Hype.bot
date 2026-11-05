"""
Grades shadow_alt_strategies_log.csv (67_alt_strategy_router.py) against
what actually happened -- read-only, public Hyperliquid candles/funding.

Each signal is replayed from the first closed bar AFTER it was logged,
with the exits its own module defines, net of taker fees + slippage on
every fill. Returns are % of gross notional (both legs combined) so the
four strategies are comparable. Signals whose holding window hasn't ended
yet are reported as `open`. Same-bar SL/TP ambiguity resolves to the SL.

Usage: python alt_strategy_report.py
"""
import importlib
import json
import os

import numpy as np
import pandas as pd

import alt_strategy_data as data

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
FILL = 0.00045 + 0.0002            # perp taker + slippage, per fill
SPOT_FILL = 0.0007 + 0.0002
PAIRS_MAX_HOLD_H = 168


def _after(df, ts, hours):
    w = df[df.index > ts]
    return w.iloc[:hours]


def _funding_paid(coin, entry_bar, exit_bar):
    """Funding a $1 LONG paid while held (negative = received). Hourly
    payments are stamped on the hour, so a position entered during bar
    `entry_bar` and exited during `exit_bar` pays the ones in
    (entry_bar, exit_bar] -- the stamp at the entry bar's open is before the
    fill. A SHORT pays the negative of this."""
    try:
        f = data.funding_history(coin, hours=24 * 40)
        return float(f[(f.index > entry_bar) & (f.index <= exit_bar)].sum())
    except Exception:
        return 0.0


def grade_vol_breakout(sig, d):
    c = data.candles(sig["key"], "1h", 1000)
    w = _after(c, pd.Timestamp(sig["bar_time"]), d["entry_valid_h"] + d["hold_h"])
    hi, lo, mid = d["box_hi"], d["box_lo"], d["sl"]
    for j in range(min(d["entry_valid_h"], len(w))):
        up, dn = w.h.iloc[j] >= hi, w.l.iloc[j] <= lo
        if up and dn:
            return -abs(hi - mid) / hi * 100 - 2 * FILL * 100, "whipsaw"
        if not (up or dn):
            continue
        sign, entry = (1, max(hi, w.o.iloc[j])) if up else (-1, min(lo, w.o.iloc[j]))
        tp = d["tp_long"] if up else d["tp_short"]

        def _ret(px, k):
            fund = sign * _funding_paid(sig["key"], w.index[j], w.index[k])
            return (sign * (px / entry - 1) - fund) * 100 - 2 * FILL * 100

        for k in range(j, min(j + 1 + d["hold_h"], len(w))):
            if (w.l.iloc[k] <= mid) if sign > 0 else (w.h.iloc[k] >= mid):
                return _ret(mid, k), "SL"
            if k > j and ((w.h.iloc[k] >= tp) if sign > 0 else (w.l.iloc[k] <= tp)):
                return _ret(tp, k), "TP"
        if len(w) < j + 1 + d["hold_h"]:
            return None, "open"
        return _ret(w.c.iloc[j + d["hold_h"]], j + d["hold_h"]), "time"
    return (None, "open") if len(w) < d["entry_valid_h"] else (0.0, "never_triggered")


def _pair_closes(sig):
    a, b = sig["key"].split("/")
    both = data.candles(a, "1h", 1000)[["c"]].join(data.candles(b, "1h", 1000)[["c"]],
                                                     lsuffix="_a", rsuffix="_b").dropna()
    return np.log(both[both.index > pd.Timestamp(sig["bar_time"])])


def grade_pairs(sig, d):
    w = _pair_closes(sig)
    if w.empty:
        return None, "open"
    a, b = sig["key"].split("/")
    hour = pd.Timedelta(hours=1)

    def _fund(sign_a, wt_b, k):
        """Funding paid by sign_a x $1 of A and -sign_a x $wt_b of B, entered
        at bar 0's close and exited at bar k's close."""
        t0, t1 = w.index[0] + hour, w.index[k] + hour
        return sign_a * (_funding_paid(a, t0, t1) - wt_b * _funding_paid(b, t0, t1))

    if d.get("signal_type") == "relative_move" or sig.get("signal_type") == "relative_move":
        hold = d["hold_h"]
        gap = (w.c_a - w.c_b) - (w.c_a.iloc[0] - w.c_b.iloc[0])
        sign = -np.sign(sig["entry"])
        widen = abs(d["sl"] - sig["entry"])
        ret = lambda k: (sign * gap.iloc[k] - _fund(sign, 1.0, k)) / 2 * 100 - 4 * FILL * 100
        for k in range(min(hold, len(w))):
            if -sign * gap.iloc[k] >= widen:
                return ret(k), "SL"
        if len(w) < hold:
            return None, "open"
        return ret(hold - 1), "time"
    beta = d["beta"]
    s = w.c_a - beta * w.c_b
    sign = 1 if sig["direction"] == "LONG_SPREAD" else -1
    tp, sl = d["tp"], sig["sl"]
    s0 = s.iloc[0]          # enter at the next bar's close
    ret = lambda k: (sign * (s.iloc[k] - s0) - _fund(sign, beta, k)) / (1 + beta) * 100 - 4 * FILL * 100
    for k in range(min(PAIRS_MAX_HOLD_H, len(s))):
        v = s.iloc[k]
        if (v <= sl) if sign > 0 else (v >= sl):
            return ret(k), "SL"
        if (v >= tp) if sign > 0 else (v <= tp):
            return ret(k), "TP"
    if len(s) < PAIRS_MAX_HOLD_H:
        return None, "open"
    return ret(PAIRS_MAX_HOLD_H - 1), "time"


def grade_funding_carry(sig, d, hold_h=168):   # matches 63's 1-week payback horizon
    coin, spot_id = sig["key"], d["legs"][0]["market"]
    ts = pd.Timestamp(sig["bar_time"]) if sig.get("bar_time") else pd.Timestamp(sig["timestamp"])
    perp = _after(data.candles(coin, "1h", 1000), ts, hold_h)
    spot = _after(data.candles(spot_id, "1h", 1000), ts, hold_h)
    if len(perp) < hold_h or len(spot) < hold_h:
        return None, "open"
    # held from the first bar's open to the last bar's close
    funding = _funding_paid(coin, perp.index[0], perp.index[-1] + pd.Timedelta(hours=1))
    # long spot, short perp, $1 each: price legs net to the basis change
    price = (spot.c.iloc[-1] / spot.o.iloc[0] - 1) - (perp.c.iloc[-1] / perp.o.iloc[0] - 1)
    cost = 2 * (FILL + SPOT_FILL)
    return (funding + price - cost) / 2 * 100, "time"


def grade_lst_arb(sig, d):
    ts = pd.Timestamp(sig["bar_time"])
    lst = _after(data.candles(d["legs"][0]["market"], "1h", 1000), ts, d["hold_h"])
    hype = _after(data.candles("HYPE", "1h", 1000), ts, d["hold_h"])
    if len(lst) < d["hold_h"] or len(hype) < d["hold_h"]:
        return None, "open"
    rel = (lst.c.iloc[-1] / lst.o.iloc[0] - 1) - (hype.c.iloc[-1] / hype.o.iloc[0] - 1)
    funding = _funding_paid("HYPE", hype.index[0], hype.index[-1] + pd.Timedelta(hours=1))   # short leg receives it
    return (rel + funding - 2 * (FILL + SPOT_FILL)) / 2 * 100, "time"


def grade_short_squeeze(sig, d):
    """Long-only buy-stop at box_hi (68_short_squeeze), funding accrued while
    held (crowded shorts PAY the long, which is part of the thesis)."""
    c = data.candles(sig["key"], "1h", 1000)
    w = _after(c, pd.Timestamp(sig["bar_time"]), d["entry_valid_h"] + d["hold_h"])
    hi, mid, tp = d["box_hi"], d["sl"], d["tp_long"]
    for j in range(min(d["entry_valid_h"], len(w))):
        if w.h.iloc[j] < hi:
            continue
        entry = max(hi, w.o.iloc[j])
        end, ret, outcome = None, None, None
        for k in range(j, min(j + 1 + d["hold_h"], len(w))):
            if w.l.iloc[k] <= mid:
                end, ret, outcome = k, mid / entry - 1, "SL"
                break
            if k > j and w.h.iloc[k] >= tp:
                end, ret, outcome = k, tp / entry - 1, "TP"
                break
        if end is None:
            if len(w) < j + 1 + d["hold_h"]:
                return None, "open"
            end = j + d["hold_h"]
            ret, outcome = w.c.iloc[end] / entry - 1, "time"
        ret -= _funding_paid(sig["key"], w.index[j], w.index[end])
        return ret * 100 - 2 * FILL * 100, outcome
    return (None, "open") if len(w) < d["entry_valid_h"] else (0.0, "never_triggered")


def grade_peer_pairs(sig, d):
    """69's own exits (z back through 0 / beyond 4 / 72h) on the same z
    series the scanner used, beta fixed at entry, net of 4 fills + funding."""
    peer = importlib.import_module("69_peer_pairs")
    a, b = sig["key"].split("/")
    zs = peer.zscores(data.candles(a, "1h", 1000).c, data.candles(b, "1h", 1000).c)
    sign, beta = (1 if sig["direction"] == "LONG_SPREAD" else -1), d["beta"]
    gross, outcome, held = peer.replay(zs, sig["bar_time"], sign, beta)
    if gross is None:
        return None, outcome
    t0 = pd.Timestamp(sig["bar_time"]) + pd.Timedelta(hours=1)    # entered at that bar's close
    t1 = t0 + pd.Timedelta(hours=held)
    fund = sign * (_funding_paid(a, t0, t1) - beta * _funding_paid(b, t0, t1)) / (1 + beta)
    return (gross - fund) * 100 - 4 * FILL * 100, outcome


GRADERS = {"vol_breakout": grade_vol_breakout, "pairs": grade_pairs,
           "funding_carry": grade_funding_carry, "lst_arb": grade_lst_arb,
           "short_squeeze": grade_short_squeeze, "peer_pairs": grade_peer_pairs}


def grade(log):
    out = []
    for _, r in log.iterrows():
        sig = r.to_dict()
        d = json.loads(r["details"]) if isinstance(r["details"], str) else {}
        # The router stores sl/entry/bar_time/etc. as their own columns, not
        # inside `details` -- merge them back so graders see one flat signal.
        d.update({k: v for k, v in sig.items() if k != "details" and pd.notna(v)})
        try:
            ret, outcome = GRADERS[sig["strategy"]](sig, d)
        except Exception as e:
            ret, outcome = None, f"error: {e}"
        out.append({**{k: sig[k] for k in ("timestamp", "strategy", "signal_type", "key", "direction")},
                    "ret_pct": ret, "outcome": outcome})
    return pd.DataFrame(out)


def main():
    path = importlib.import_module("67_alt_strategy_router").LOG_PATH
    if not os.path.exists(path):
        print("No shadow signals logged yet.")
        return
    g = grade(pd.read_csv(path))
    pd.set_option("display.width", 200)
    print(g.to_string(index=False))
    done = g[g.ret_pct.notna()]
    if not done.empty:
        print("\nClosed signals, % of gross notional, net of fees:")
        print(done.groupby(["strategy", "signal_type"], dropna=False).ret_pct
              .agg(n="count", mean="mean", total="sum", win=lambda s: (s > 0).mean()).round(3).to_string())
    print(f"\n{(g.outcome == 'open').sum()} still open.")


if __name__ == "__main__":
    main()
