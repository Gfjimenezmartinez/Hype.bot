"""Alpha book: a paper allocator that puts capital on the bots' ALPHA, not their BTC beta.

Built 2026-11-28 with research/alpha/bot_allocator.py (walk-forward on the 2022 -> now
replay). Paper only: it places no orders and changes no bot.

Each run (twice a day, from daily_review.ps1; safe to rerun):
  1. scenarios  daily returns of every bot's strategy (its shadow book, else its main book
                cut at any circuit-breaker halt -- see strategy_returns): the multi-year replay
                (~/.cryptobotslab/replay_bn/runs) as the prior, live days
                (~/.cryptobotslab/data) on top -- a live day replaces the replay day.
                Bots with no replay enter after MIN_LIVE_DAYS live days.
  2. monthly    on the first run of a month (or --rebalance): over the last LOOKBACK
     weights    days, hedge each bot (r - beta r_BTC), shrink its mean toward zero
                (n/(n+K)), and solve the Rockafellar-Uryasev linear program
                  max mu'w  s.t.  CVaR_95(w) <= CVAR_CAP, 0 <= w <= W_BOT_MAX, sum w <= W_SUM_MAX
                (w = multiples of each bot as it runs; the rest is cash). The CVaR
                constraint's dual is the price of risk: alpha per unit of tail budget.
  3. daily P&L  every completed UTC day not yet booked, with the live bot returns:
                alpha book = sum w (r - beta r_BTC); also the unhedged and
                equal-weight versions for comparison.

Files in ~/.cryptobotslab/alpha_book/: state.json (current weights, betas, duals),
weights.csv (every rebalance), equity.csv (daily), report.md.

    python firm/alpha_book.py [--rebalance]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HOME = os.path.expanduser("~")
LIVE = os.path.join(HOME, ".cryptobotslab", "data")
REPLAY_RUNS = os.path.join(HOME, ".cryptobotslab", "replay_bn", "runs")
BN_HIST = os.path.join(HOME, ".cryptobotslab", "replay_bn", "hist")
OUT = os.path.join(HOME, ".cryptobotslab", "alpha_book")
LOOKBACK, K, ALPHA = 365, 60, 0.95
CVAR_CAP = 0.011        # daily CVaR_95 budget: ~ a 10%/yr-vol book (0.52%/day x 2.06)
W_BOT_MAX = 3.0         # at most 3x a bot's own risk (3% per trade)
W_SUM_MAX = 12.0        # total bot multiples
MIN_LIVE_DAYS, MIN_ACTIVE = 90, 30
START_EQUITY = 10_000.0
SKIP = {"b0_random_baseline"}
# Out-of-venue check (added 2026-11-28): the 2022+ prior is a BINANCE replay; we trade on
# Hyperliquid. A bot whose hedged alpha is negative on the Hyperliquid replay gets no capital
# until its live days say otherwise. b18 was the replay allocator's biggest holding on
# Binance-2025 evidence alone and lost -138%/yr (t -1.67) on the Hyperliquid replay.
HL_REPLAY = os.path.join(HOME, ".cryptobotslab", "replay", "runs", "2026-11-27_2012")
HL_MIN_T = 0.0


def cvar_lp(H, mu, cvar_cap=None, alpha=ALPHA, w_bot=None, w_sum=None):
    """Most alpha for a fixed tail-risk budget (Rockafellar-Uryasev, a linear program):

        max  mu'w   s.t.  z + sum(u)/((1-alpha) S) <= cvar_cap      (CVaR_alpha of H w)
                          u_s >= -H_s w - z,  u_s >= 0
                          0 <= w_i <= w_bot,  sum w <= w_sum

    w_i is a multiple of bot i as it runs (1.0 = its own 1% risk per trade); what is not
    allocated is cash. A bot with mu <= 0 is held only if it lowers the book's tail risk
    enough to fund more alpha elsewhere. Returns (w, risk shadow price, cap duals): the
    shadow price is the extra daily alpha one more unit of daily CVaR budget would buy."""
    import cvxpy as cp
    cvar_cap = CVAR_CAP if cvar_cap is None else cvar_cap
    w_bot = W_BOT_MAX if w_bot is None else w_bot
    w_sum = W_SUM_MAX if w_sum is None else w_sum
    S, n = H.shape
    w, z, u = cp.Variable(n), cp.Variable(), cp.Variable(S)
    cons = [z + cp.sum(u) / ((1 - alpha) * S) <= cvar_cap, u >= -H @ w - z, u >= 0,
            w >= 0, w <= w_bot, cp.sum(w) <= w_sum]
    cp.Problem(cp.Maximize(mu @ w), cons).solve(solver="CLARABEL")
    if w.value is None:
        return np.zeros(n), float("nan"), np.zeros(n)
    x = np.clip(w.value, 0, None)
    x[x < 1e-4] = 0.0
    return x, float(cons[0].dual_value), np.asarray(cons[4].dual_value).ravel()


def daily_returns(equity_csv):
    e = pd.read_csv(equity_csv, parse_dates=["time"]).set_index("time")["equity"].astype(float)
    d = e.resample("1D").last().dropna()
    d.index = d.index + pd.Timedelta("1D")           # last equity of day D -> stamped D+1 00:00
    return d.pct_change().dropna()


def strategy_returns(bot_dir):
    """The strategy's own return stream: the SHADOW book when the bot has one (every signal,
    flat size, never halted), else the main book with any circuit-breaker halt cut off --
    a halted main book is flat for good, and those zeros would read as a riskless strategy.
    Found 2026-11-28: in the 2022+ replay b1's main book halted in Dec 2022, b14's in Aug
    2024, b8's in Nov 2025."""
    sh = os.path.join(bot_dir, "shadow", "equity.csv")
    if os.path.exists(sh):
        return daily_returns(sh)
    p = os.path.join(bot_dir, "equity.csv")
    if not os.path.exists(p):
        return None
    r = daily_returns(p)
    try:
        halted = json.load(open(os.path.join(bot_dir, "state.json"))).get("halted")
    except Exception:
        halted = None
    if halted:
        when = pd.Timestamp(str(halted).split(" ")[0])
        r = r[r.index <= when + pd.Timedelta("1D")]
    return r


def replay_returns():
    r = {}
    for run in sorted(glob.glob(os.path.join(REPLAY_RUNS, "2026-*"))):     # later runs win
        for d in glob.glob(os.path.join(run, "b*")):
            if os.path.basename(d) in SKIP:
                continue
            x = strategy_returns(d)
            if x is not None:
                r[os.path.basename(d)] = x
    return pd.DataFrame(r)


def live_returns(today):
    r = {}
    for d in glob.glob(os.path.join(LIVE, "b*")):
        if os.path.basename(d) in SKIP:
            continue
        x = strategy_returns(d)
        if x is not None:
            r[os.path.basename(d)] = x[x.index <= today]            # completed days only
    return pd.DataFrame(r)


def btc_returns():
    hist = pd.read_pickle(os.path.join(BN_HIST, "BTC_1d.pkl"))["c"]
    try:
        from core import hl
        live = hl.candles("BTC", "1d", 120)["c"]
        hist = pd.concat([hist[hist.index < live.index[0]], live])
    except Exception:
        pass                                                   # replay history alone
    hist.index = hist.index + pd.Timedelta("1D")
    return hist.sort_index().pct_change().dropna()


def scenarios(today):
    rep, liv = replay_returns(), live_returns(today)
    S = rep.combine_first(pd.DataFrame(index=rep.index))
    S = liv.combine_first(S) if not liv.empty else S              # live days replace replay days
    S = S[S.index <= today].sort_index()
    live_days = liv.notna().sum() if not liv.empty else pd.Series(dtype=int)
    eligible = [c for c in S.columns if c in rep.columns or live_days.get(c, 0) >= MIN_LIVE_DAYS]
    return S[eligible], live_days


def venue_check(bots):
    """{bot: hedged-alpha t on the Hyperliquid replay} for bots that have one."""
    import statsmodels.api as sm
    out = {}
    p = os.path.join(os.path.dirname(os.path.dirname(HL_REPLAY)), "hist", "BTC_1d.pkl")
    if not os.path.exists(p):
        return out
    b = pd.read_pickle(p)["c"]
    b.index = b.index + pd.Timedelta("1D")
    b = b.pct_change()
    for bot in bots:
        d = os.path.join(HL_REPLAY, bot)
        r = strategy_returns(d) if os.path.isdir(d) else None
        if r is None:
            continue
        j = pd.concat([r.rename("y"), b.rename("b")], axis=1, join="inner").dropna()
        if len(j) < 60 or j.y.std() == 0:
            continue
        m = sm.OLS(j.y, sm.add_constant(j.b)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out[bot] = round(float(m.tvalues["const"]), 2)
    return out


def rebalance(today):
    S, live_days = scenarios(today)
    venue = venue_check(list(S.columns))
    vetoed = [b for b, t in venue.items() if t < HL_MIN_T and live_days.get(b, 0) < MIN_LIVE_DAYS]
    S = S.drop(columns=vetoed)
    win = S[S.index > today - pd.Timedelta(days=LOOKBACK)]
    btc = btc_returns().reindex(win.index).fillna(0.0)
    win = win.fillna(0.0)
    active = (win != 0).sum()
    bots = [c for c in win.columns if active[c] >= MIN_ACTIVE]
    X = win[bots].values
    beta = np.array([np.polyfit(btc.values, X[:, i], 1)[0] for i in range(len(bots))])
    H = X - np.outer(btc.values, beta)
    act = active[bots].values
    mu = act / (act + K) * H.mean(axis=0)
    w, d_budget, d_cap = cvar_lp(H, mu)
    vol = float((H @ w).std() * np.sqrt(365)) if w.sum() > 0 else 0.0
    scale = 1.0
    return {"month": today.strftime("%Y-%m"), "computed": today.isoformat(), "bots": bots,
            "weights": [round(float(x), 6) for x in w], "beta": [round(float(b), 4) for b in beta],
            "bot_multiples": round(float(w.sum()), 3), "mu_bp_day": [round(1e4 * float(m), 3) for m in mu], "scale": round(scale, 3),
            "insample_vol": round(vol, 4), "risk_price": round(d_budget, 4),
            "insample_alpha_ann": round(float(365 * mu @ w), 4),
            "capped": [b for b, x in zip(bots, w) if x >= W_BOT_MAX - 1e-3],
            "live_days": {b: int(live_days.get(b, 0)) for b in bots}, "scenario_days": int(len(win)),
            "hl_alpha_t": venue, "vetoed_out_of_venue": vetoed}


def book_days(state, today):
    """Book every completed day after the last booked one, with live bot returns."""
    eq_path = os.path.join(OUT, "equity.csv")
    eq = pd.read_csv(eq_path, parse_dates=["day"]) if os.path.exists(eq_path) else pd.DataFrame(
        columns=["day", "alpha_book", "unhedged", "equal_weight", "alpha_ret", "btc_ret", "bots_live"])
    last = eq["day"].max() if len(eq) else pd.Timestamp(state["computed"]).normalize()
    liv, btc = live_returns(today), btc_returns()
    w = pd.Series(state["weights"], state["bots"])
    beta = pd.Series(state["beta"], state["bots"])
    rows = []
    prev = eq.iloc[-1] if len(eq) else {"alpha_book": START_EQUITY, "unhedged": START_EQUITY, "equal_weight": START_EQUITY}
    a, u, e = float(prev["alpha_book"]), float(prev["unhedged"]), float(prev["equal_weight"])
    for day in [d for d in liv.index if d > last and d <= today]:
        r = liv.loc[day].reindex(state["bots"]).fillna(0.0)
        b = float(btc.get(day, 0.0))
        ra = state["scale"] * float((w * (r - beta * b)).sum())
        ru = state["scale"] * float((w * r).sum())
        have = liv.loc[day].dropna()
        re_ = float(have.mean()) if len(have) else 0.0
        a, u, e = a * (1 + ra), u * (1 + ru), e * (1 + re_)
        rows.append({"day": day, "alpha_book": round(a, 2), "unhedged": round(u, 2), "equal_weight": round(e, 2),
                     "alpha_ret": round(ra, 6), "btc_ret": round(b, 6), "bots_live": int(r.ne(0).sum())})
    if rows:
        eq = pd.concat([eq, pd.DataFrame(rows)], ignore_index=True)
        eq.to_csv(eq_path, index=False)
    return eq


def report(state, eq):
    lines = [f"# Alpha book ({pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC)", "",
             f"Weights from {state['computed'][:10]} ({state['scenario_days']} scenario days, "
             f"{state['bot_multiples']} bot multiples, in-sample hedged vol {state['insample_vol']:.1%}/yr, "
             f"alpha {state['insample_alpha_ann']:.1%}/yr, price of risk {state['risk_price']}). Paper only.", "",
             "| bot | multiple | beta to BTC | shrunk alpha (bp/day) | live days |", "|---|---|---|---|---|"]
    for b, w, be, m in sorted(zip(state["bots"], state["weights"], state["beta"], state["mu_bp_day"]), key=lambda z: -z[1]):
        if w > 0:
            lines.append(f"| {b} | {w:.2f}x | {be:+.3f} | {m:+.2f} | {state['live_days'].get(b, 0)} |")
    if state.get("vetoed_out_of_venue"):
        lines += ["", "No capital (hedged alpha negative on the Hyperliquid replay): " + ", ".join(state["vetoed_out_of_venue"])]
    if len(eq):
        last = eq.iloc[-1]
        lines += ["", f"Equity ({len(eq)} live days booked): alpha book ${last['alpha_book']:,.2f}, "
                      f"unhedged ${last['unhedged']:,.2f}, equal weight ${last['equal_weight']:,.2f} (each from $10,000)."]
    else:
        lines += ["", "No completed live day booked yet."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebalance", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()     # days stamped <= today are complete
    sp = os.path.join(OUT, "state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else None
    if a.rebalance or state is None or state["month"] != today.strftime("%Y-%m"):
        state = rebalance(today)
        json.dump(state, open(sp, "w"), indent=1)
        row = pd.DataFrame([dict(zip(state["bots"], state["weights"]), computed=state["computed"], scale=state["scale"])])
        wp = os.path.join(OUT, "weights.csv")
        row.to_csv(wp, mode="a", header=not os.path.exists(wp), index=False)
    eq = book_days(state, today)
    print(report(state, eq))


if __name__ == "__main__":
    main()
