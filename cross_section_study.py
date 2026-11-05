"""
Cross-sectional / calendar study (2026-10-29) -- read-only research, public
Hyperliquid info API, no orders.

Question (user): add RSI rotation momentum, close-to-open / time-of-day,
intraday gap continuation, and z-score mean reversion to the bot. Pairs and
vol-compression breakout were already tested negative on 10/20, so they are
not rerun. Crypto has no session close, so "gap" and "close-to-open" are
mapped onto the closest real crypto analogues below.

Pre-declared design (fixed before looking at results, to avoid forking):
  Data: 1h bars, ~208 days (API limit), every perp with >= $3M 24h volume
    now (the bot's own entry floor). Survivorship caveat: today's liquid set.
    Cost 0.065% per side (taker + slippage). Prices are bar closes; a signal
    on bar t's close trades at that close (24/7 market, next open ~= close;
    the slippage term covers the difference).

  A. Rotation (daily, 00:00 UTC rebalance, market-neutral): long the top
     K=5, short the bottom K=5 by the signal, equal weight, next-day return
     per 1x gross, net of turnover cost.
       rot_ret7       signal = 7-day return               (momentum)
       rot_rsi14      signal = 14-day Wilder RSI, daily    (RSI rotation)
       *_buf          same, but a held name is kept until it leaves the top
                      (bottom) 2K -- the turnover buffer
     Null: 500 permutations shuffling the signal across coins each day; p =
     share of permutations with mean net >= actual. CI: day bootstrap.

  B. Session drift ("close-to-open"): equal-weight universe return in
     sessions 00-08 / 08-16 / 16-24 UTC. Sign picked on the first half,
     traded (one round trip per session per day) on the second half only.

  C. US-open continuation ("intraday gap"): per coin per day, the 14:00 ->
     16:00 UTC move (covers the 13:30/14:30 US cash open). If its |z| >= 1.5
     vs that coin's trailing 30 days of the same window, follow its sign
     from 16:00 to 24:00 UTC.

  D. Weekend gap (the CME-gap analogue -- the CME gap IS the weekend spot
     move): Fri 21:00 -> Sun 22:00 UTC move. If |move| >= 1%, fade it at Sun
     22:00, take profit at the Friday 21:00 price (gap filled), else exit Mon
     21:00 (23h). D1 = BTC+ETH (the CME-listed coins), D2 = the rest.

  E. Cross-sectional z fade: residual = coin 24h log return minus the
     universe median 24h log return; z = residual / its trailing 30-day std.
     On a fresh cross of |z| >= 2.5, fade it; hold 24h. One open trade per
     coin at a time.

  C, D, E baseline: for every event, 5 random entries on the same coin, same
  direction, same hold rule -- C's baselines also at 16:00 UTC, D's at Sun
  22:00 -- so time-of-day / weekday drift is netted out. Edge = event return
  minus the mean of its own baselines. Day-clustered bootstrap CI.

  Hypotheses: 4 rotation + 3 sessions + C + D1 + D2 + E = 11 -> Bonferroni,
  an edge counts only if its CI clears zero at 0.05/11 AND both halves agree
  in sign. A, B report returns in % per day; C, D, E in % per trade.

Usage: python cross_section_study.py [--cache-dir DIR]
"""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd

from chart_pattern_study import MIN_DAY_VLM, boot, load, universe

COST = 0.00045 + 0.0002
K = 5
N_PERM, N_BASELINE = 500, 5
HYPOTHESES = 11
ALPHA_B = 0.05 / HYPOTHESES
CME = {"BTC", "ETH"}


def panel(coins, cache_dir):
    closes = {}
    for coin in coins:
        try:
            df = load(coin, cache_dir)
        except Exception as e:
            print(f"  {coin}: skipped ({e})")
            continue
        if len(df) >= 1000:
            closes[coin] = df.c
    c = pd.DataFrame(closes).sort_index()
    return c.asfreq("1h")


def rsi(daily, n=14):
    d = daily.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def rotation_weights(sig, buffer):
    w = pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
    held_l, held_s = set(), set()
    for d, row in sig.iterrows():
        row = row.dropna()
        if len(row) < 4 * K:
            held_l, held_s = set(), set()
            continue
        order = row.sort_values(ascending=False).index
        top, bot = list(order[:K]), list(order[-K:])
        if buffer:
            keep_l = [x for x in held_l if x in set(order[:2 * K])]
            keep_s = [x for x in held_s if x in set(order[-2 * K:])]
            top = (keep_l + [x for x in top if x not in keep_l])[:K]
            bot = (keep_s + [x for x in bot if x not in keep_s])[:K]
        held_l, held_s = set(top), set(bot)
        w.loc[d, top] = 0.5 / K          # 0.5 long + 0.5 short = 1x gross
        w.loc[d, bot] = -0.5 / K
    return w


def rotation_net(w, fwd):
    gross = (w * fwd).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = gross - turnover * COST
    active = w.abs().sum(axis=1) > 0
    return net[active & fwd.notna().any(axis=1)], turnover[active].mean()


def study_rotation(c):
    daily = c.resample("1D").last()
    fwd = daily.pct_change(fill_method=None).shift(-1)
    sigs = {"rot_ret7": daily.pct_change(7, fill_method=None), "rot_rsi14": rsi(daily)}
    rows, rng = [], np.random.default_rng(1)
    for name, sig in sigs.items():
        for buf in (False, True):
            net, to = rotation_net(rotation_weights(sig, buf), fwd)
            net = net.dropna()
            perm = []
            for _ in range(N_PERM):
                shuf = sig.apply(lambda r: pd.Series(rng.permutation(r.values), index=r.index), axis=1)
                perm.append(rotation_net(rotation_weights(shuf, buf), fwd)[0].mean())
            df = pd.DataFrame({"t": net.index, "x": net.values})
            mid = len(df) // 2
            rows.append({"name": name + ("_buf" if buf else ""), "n": len(df), "mean": 100 * net.mean(),
                         "ci": tuple(100 * v for v in boot(df, "x")),
                         "bci": tuple(100 * v for v in boot(df, "x", alpha=ALPHA_B)),
                         "h1": 100 * df.x[:mid].mean(), "h2": 100 * df.x[mid:].mean(),
                         "p_perm": float(np.mean(np.array(perm) >= net.mean())), "turnover": to})
    return rows


def study_sessions(c):
    r = np.log(c).diff()
    u = r.mean(axis=1)
    rows = []
    for lo, hi in ((0, 8), (8, 16), (16, 24)):
        s = u[(u.index.hour >= lo) & (u.index.hour < hi)]
        day = s.groupby(s.index.floor("D")).sum()
        day = np.expm1(day)
        mid = len(day) // 2
        sign = np.sign(day[:mid].mean()) or 1.0
        oos = sign * day[mid:] - 2 * COST
        df = pd.DataFrame({"t": oos.index, "x": oos.values})
        rows.append({"name": f"session_{lo:02d}-{hi:02d}", "gross_all": 100 * day.mean(), "sign": sign,
                     "n": len(oos), "mean": 100 * oos.mean(), "ci": tuple(100 * v for v in boot(df, "x")),
                     "bci": tuple(100 * v for v in boot(df, "x", alpha=ALPHA_B)),
                     "h1": 100 * (day[:mid].mean() * sign), "h2": 100 * (sign * day[mid:]).mean()})
    return rows


def _events_with_baseline(events, rand_entries, simulate, rng):
    rows = []
    for ev in events:
        pool = rand_entries(ev)
        if len(pool) == 0:
            continue
        base = [simulate(ev["coin"], int(i), ev["side"], ev) for i in rng.choice(pool, min(N_BASELINE, len(pool)), replace=False)]
        base = [b for b in base if b is not None]
        if base:
            rows.append({**ev, "base": float(np.mean(base))})
    return pd.DataFrame(rows)


def study_events(c):
    rng = np.random.default_rng(2)
    idx = c.index
    hours = idx.hour.values
    pos = {coin: c[coin].values for coin in c.columns}

    def ret(coin, i, side, hold):
        p = pos[coin]
        if i + hold >= len(p) or np.isnan(p[i]) or np.isnan(p[i + hold]):
            return None
        return side * (p[i + hold] / p[i] - 1) - 2 * COST

    out = {}

    # C. US-open continuation
    ev = []
    for coin in c.columns:
        p = pos[coin]
        at16 = np.flatnonzero(hours == 16)
        moves = pd.Series([p[i] / p[i - 2] - 1 if i >= 2 else np.nan for i in at16], index=at16)
        sd = moves.rolling(30, min_periods=15).std().shift(1)
        for i, m in moves.items():
            if np.isnan(m) or np.isnan(sd[i]) or sd[i] == 0 or abs(m / sd[i]) < 1.5:
                continue
            r = ret(coin, i, np.sign(m), 8)
            if r is not None:
                ev.append({"coin": coin, "i": i, "t": idx[i], "side": np.sign(m), "x": r})
    simC = lambda coin, i, side, e: ret(coin, i, side, 8)
    out["C_usopen_continue"] = _events_with_baseline(
        ev, lambda e: np.flatnonzero(hours == 16)[:-1], simC, rng)

    # D. Weekend gap fade
    dow = idx.dayofweek.values
    fri21 = np.flatnonzero((dow == 4) & (hours == 21))
    for label, members in (("D1_weekend_fade_cme", [x for x in c.columns if x in CME]),
                           ("D2_weekend_fade_alts", [x for x in c.columns if x not in CME])):
        ev = []

        def simD(coin, i, side, e):
            p = pos[coin]
            tgt = e["target_ratio"]                 # baseline: same proportional target
            if i + 23 >= len(p) or np.isnan(p[i]):
                return None
            tp = p[i] * tgt
            for j in range(i + 1, i + 24):
                if np.isnan(p[j]):
                    return None
                if (side > 0 and p[j] >= tp) or (side < 0 and p[j] <= tp):
                    return side * (tp / p[i] - 1) - 2 * COST
            return side * (p[i + 23] / p[i] - 1) - 2 * COST

        for coin in members:
            p = pos[coin]
            for f in fri21:
                s = f + 49                               # Sun 22:00
                if s + 23 >= len(p) or np.isnan(p[f]) or np.isnan(p[s]):
                    continue
                move = p[s] / p[f] - 1
                if abs(move) < 0.01:
                    continue
                e = {"coin": coin, "i": s, "t": idx[s], "side": -np.sign(move), "target_ratio": p[f] / p[s]}
                r = simD(coin, s, e["side"], e)
                if r is not None:
                    ev.append({**e, "x": r})
        sun22 = np.flatnonzero((dow == 6) & (hours == 22))
        out[label] = _events_with_baseline(ev, lambda e: sun22[sun22 != e["i"]], simD, rng)

    # E. Cross-sectional z fade
    lr = np.log(c).diff(24)
    resid = lr.sub(lr.median(axis=1), axis=0)
    z = resid / resid.rolling(720, min_periods=240).std().shift(1)
    ev = []
    for coin in c.columns:
        zz = z[coin].values
        busy = -1
        for i in range(1, len(zz)):
            if i <= busy or np.isnan(zz[i]) or np.isnan(zz[i - 1]):
                continue
            if abs(zz[i]) >= 2.5 and abs(zz[i - 1]) < 2.5:
                r = ret(coin, i, -np.sign(zz[i]), 24)
                if r is not None:
                    ev.append({"coin": coin, "i": i, "t": idx[i], "side": -np.sign(zz[i]), "x": r})
                    busy = i + 24
    valid = {coin: np.flatnonzero(~np.isnan(z[coin].values))[:-25] for coin in c.columns}
    out["E_xs_zfade"] = _events_with_baseline(ev, lambda e: valid[e["coin"]],
                                              lambda coin, i, side, e: ret(coin, i, side, 24), rng)
    return out


def _fmt(ci):
    return f"[{ci[0]:+.3f},{ci[1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.join(tempfile.gettempdir(), "pattern_study_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    coins = universe()
    print(f"universe: {len(coins)} perps with >= ${MIN_DAY_VLM / 1e6:.0f}M/day")
    c = panel(coins, args.cache_dir)
    print(f"panel: {c.shape[1]} coins, {c.index.min():%Y-%m-%d} -> {c.index.max():%Y-%m-%d}\n")

    print("A. ROTATION (market-neutral, % per day per 1x gross, net)")
    print(f"{'name':16s} {'n':>4s} {'mean':>7s} {'95% CI':>17s} {'Bonf CI':>17s} {'1st':>7s} {'2nd':>7s} {'p_perm':>6s} {'turn':>5s}")
    for r in study_rotation(c):
        print(f"{r['name']:16s} {r['n']:4d} {r['mean']:+7.3f} {_fmt(r['ci']):>17s} {_fmt(r['bci']):>17s} "
              f"{r['h1']:+7.3f} {r['h2']:+7.3f} {r['p_perm']:6.3f} {r['turnover']:5.2f}")

    print("\nB. SESSION DRIFT (sign fit on 1st half; mean/CI = 2nd half only, % per day, net)")
    for r in study_sessions(c):
        print(f"{r['name']:16s} gross_all {r['gross_all']:+.3f}  sign {r['sign']:+.0f}  n {r['n']:3d}  "
              f"oos {r['mean']:+.3f} {_fmt(r['ci'])} Bonf {_fmt(r['bci'])}")

    print("\nC/D/E. EVENTS (% per trade, net; edge = event minus same-coin/same-direction/same-clock random entries)")
    print(f"{'name':22s} {'n':>5s} {'mean':>7s} {'win%':>5s} {'base':>7s} {'edge':>7s} {'95% CI':>17s} {'Bonf CI':>17s} {'1st':>7s} {'2nd':>7s}")
    for name, ev in study_events(c).items():
        if ev.empty:
            print(f"{name:22s} no events"); continue
        ev["x"], ev["base"] = 100 * ev.x, 100 * ev.base
        ev["edge"] = ev.x - ev.base
        mid = ev.t.sort_values().iloc[len(ev) // 2]
        print(f"{name:22s} {len(ev):5d} {ev.x.mean():+7.3f} {100 * (ev.x > 0).mean():5.0f} {ev.base.mean():+7.3f} "
              f"{ev.edge.mean():+7.3f} {_fmt(boot(ev, 'edge')):>17s} {_fmt(boot(ev, 'edge', alpha=ALPHA_B)):>17s} "
              f"{ev[ev.t < mid].edge.mean():+7.3f} {ev[ev.t >= mid].edge.mean():+7.3f}")
        ev.to_csv(os.path.join(args.cache_dir, f"xs_{name}.csv"), index=False)


if __name__ == "__main__":
    main()
