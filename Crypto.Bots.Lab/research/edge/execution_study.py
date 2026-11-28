"""Study #2 (docs/EDGE_RESEARCH_PLAN.md): would maker-first entries beat the lab's taker fills?

For every lab signal (all bots, perps only) at time t0 with reference mid P and side s:
  TAKER        fill at P*(1 + s*SLIP), fee TAKER                      (what the lab books now)
  MAKER(off,W) limit at P*(1 - s*off). Filled only if a 1m bar that OPENS after t0, within
               W minutes, trades strictly THROUGH the limit (low < L for a buy, high > L for a
               sell) -- conservative: a touch isn't a fill, because our place in the queue is
               unknown. Fill at L, fee MAKER, no slippage.
     chase     not filled by W -> taker at the close of minute W (+SLIP, TAKER fee)
     skip      not filled by W -> no trade
Saving (bp of notional, + = better than taker) on entry, per signal. For 'skip' the
trade's own outcome is lost: the trade's net return from the taker entry is subtracted. If
missed trades are mostly winners (they ran away from our limit), that's adverse selection.
Exit side: trades that closed at a TARGET could have rested a limit there (maker); stops stay
taker. That saving is counted separately.
Pure 1m-candle replay (HL keeps ~3.5 days of 1m bars, so run this regularly; the
tradebars_1s collector stream allows a stricter re-test later).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAB)
from core import hl                                       # noqa: E402
from core.paths import data_root                          # noqa: E402
from core.validation import cluster_t, benjamini_hochberg, two_sided_p   # noqa: E402

TAKER, MAKER, SLIP = 0.00045, 0.00015, 0.0002
OFFSETS_BP = [0, 2, 5, 10]
WINDOWS_MIN = [1, 5, 15]
OUT = os.path.join(HERE, "out")


def load_signals():
    rows = []
    root = data_root()
    for bot in sorted(os.listdir(root)):
        p = os.path.join(root, bot, "signals.csv")
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p)
        if s.empty:
            continue
        trades = []
        for tp in (os.path.join(root, bot, "shadow", "trades.csv"), os.path.join(root, bot, "trades.csv")):
            if os.path.exists(tp):
                trades.append(pd.read_csv(tp))
        t = pd.concat(trades, ignore_index=True).set_index("trade_id") if trades else pd.DataFrame()
        for _, r in s.iterrows():
            if str(r["coin"]).startswith("@") or r["direction"] not in ("LONG", "SHORT"):
                continue
            tid = r["shadow_trade_id"] if isinstance(r.get("shadow_trade_id"), str) else r.get("main_trade_id")
            tr = t.loc[tid] if isinstance(tid, str) and len(t) and tid in t.index else None
            if isinstance(tr, pd.DataFrame):
                tr = tr.iloc[0]
            closed = tr is not None and isinstance(tr.get("exit_time"), str)
            side = 1 if r["direction"] == "LONG" else -1
            net_ret = None
            if closed and tr["entry_px"] and tr["qty"]:
                net_ret = float(tr["net_pnl"]) / (float(tr["entry_px"]) * float(tr["qty"]))
            rows.append({"bot": bot, "coin": r["coin"], "t0": pd.Timestamp(r["time"]), "side": side,
                         "P": float(r["ref_px"]), "closed": closed, "net_ret": net_ret,
                         "exit_reason": tr.get("exit_reason") if closed else None})
    return pd.DataFrame(rows)


def minute_bars(coin, start, end):
    since = int(start.value // 1_000_000) - 60_000
    df = hl._fetch_candles(coin, "1m", since, int(end.value // 1_000_000) + 60_000)
    return df


def simulate(sig, bars):
    """Per signal: dict of results per (off, W)."""
    out = {}
    t0 = sig["t0"]
    after = bars[bars.index >= t0.ceil("min")]            # bars that OPEN after the signal
    taker_px = sig["P"] * (1 + sig["side"] * SLIP)
    taker_cost = sig["side"] * (taker_px / sig["P"] - 1) + TAKER      # fraction of notional
    for off in OFFSETS_BP:
        L = sig["P"] * (1 - sig["side"] * off / 1e4)
        for W in WINDOWS_MIN:
            win = after.iloc[:W]
            if len(win) < W:
                out[(off, W)] = None                       # not enough bars yet
                continue
            hit = (win["l"] < L) if sig["side"] > 0 else (win["h"] > L)
            if hit.any():
                cost = sig["side"] * (L / sig["P"] - 1) + MAKER
                out[(off, W)] = {"filled": True, "chase": taker_cost - cost, "skip": taker_cost - cost}
            else:
                cpx = win["c"].iloc[-1] * (1 + sig["side"] * SLIP)
                chase_cost = sig["side"] * (cpx / sig["P"] - 1) + TAKER
                lost = sig["net_ret"] if sig["net_ret"] is not None else np.nan
                out[(off, W)] = {"filled": False, "chase": taker_cost - chase_cost, "skip": -lost}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    hl.WEIGHT_BUDGET_PER_MIN = 120          # shares the IP with the lab (350), collectors (250), parent bot
    sigs = load_signals()
    horizon = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(minutes=4990)
    sigs = sigs[sigs["t0"] >= horizon].reset_index(drop=True)
    print(f"{len(sigs)} perp signals within HL's 1m history, {sigs.bot.nunique()} bots, {sigs.coin.nunique()} coins",
          flush=True)
    recs = []
    for coin, g in sigs.groupby("coin"):
        try:
            bars = minute_bars(coin, g["t0"].min(), g["t0"].max() + pd.Timedelta(minutes=max(WINDOWS_MIN) + 2))
        except Exception as e:
            print("skip", coin, e)
            continue
        for _, s in g.iterrows():
            res = simulate(s, bars)
            for (off, W), r in res.items():
                if r is not None:
                    recs.append({"bot": s["bot"], "coin": coin, "t0": s["t0"], "off_bp": off, "W": W,
                                 "closed": s["closed"], "net_ret": s["net_ret"], **r})
    df = pd.DataFrame(recs)
    # HL keeps only ~3.5 days of 1m bars, so results accumulate across runs: a signal's fill
    # simulation never changes once done; its outcome (net_ret) is refreshed when it closes.
    cum_path = os.path.join(OUT, "execution_signals.csv")
    if os.path.exists(cum_path):
        old = pd.read_csv(cum_path, parse_dates=["t0"])
        key = ["bot", "coin", "t0", "off_bp", "W"]
        df = pd.concat([old, df]).drop_duplicates(key, keep="last")
    df.to_csv(cum_path, index=False)
    # Many signals fire together (portfolio rebalances, b7's scans): one cluster per HOUR,
    # so a batch counts once. Days would leave too few clusters for a t-stat early on.
    df["date"] = pd.to_datetime(df["t0"]).dt.floor("h")
    print(f"cumulative: {df[['bot', 'coin', 't0']].drop_duplicates().shape[0]} signals over "
          f"{df['date'].nunique()} signal-hours", flush=True)

    rows = []
    for (off, W), g in df.groupby(["off_bp", "W"]):
        m_c, t_c, n_d = cluster_t(g["chase"] * 1e4, g["date"])
        gs = g[g["closed"] | g["filled"]]                     # skip policy needs the trade outcome
        m_s, t_s, _ = cluster_t(gs["skip"] * 1e4, gs["date"])
        fill = g[g["filled"]]
        miss = g[~g["filled"] & g["closed"]]
        rows.append({"off_bp": off, "W_min": W, "n": len(g), "fill_rate": round(g["filled"].mean(), 3),
                     "chase_saving_bp": round(m_c, 2), "chase_t": round(t_c, 2),
                     "skip_saving_bp": round(m_s, 2), "skip_t": round(t_s, 2), "n_skip_graded": len(gs),
                     "filled_trades_ret_bp": round(fill["net_ret"].dropna().mean() * 1e4, 1) if fill["net_ret"].notna().any() else None,
                     "missed_trades_ret_bp": round(miss["net_ret"].mean() * 1e4, 1) if len(miss) else None,
                     "p_chase": two_sided_p(t_c, n_d - 1)})
    res = pd.DataFrame(rows)
    res["bh_chase"] = benjamini_hochberg(res["p_chase"].fillna(1).values, q=0.10)
    print("\n== Entry: maker-first vs taker (bp of notional saved per trade; + = maker better) ==")
    print(res.drop(columns=["p_chase"]).to_string(index=False))

    tr = sigs[sigs["closed"]]
    tgt = (tr["exit_reason"] == "target").sum()
    print(f"\n== Exit: {tgt} of {len(tr)} closed trades exited at a TARGET -> resting the target as a "
          f"maker limit saves {(TAKER - MAKER + SLIP) * 1e4:.1f} bp on each "
          f"({(TAKER - MAKER + SLIP) * 1e4 * tgt / max(1, len(tr)):.2f} bp per closed trade on average)")
    best = res.sort_values("chase_saving_bp", ascending=False).iloc[0]
    print(f"\nbest chase policy: limit {best.off_bp:g} bp better than mid, wait {best.W_min:g} min -> "
          f"{best.chase_saving_bp:+.2f} bp/trade (t={best.chase_t}), fill rate {best.fill_rate:.0%}")
    by_bot = df[(df.off_bp == best.off_bp) & (df.W == best.W_min)].groupby("bot").agg(
        n=("chase", "size"), fill=("filled", "mean"), saving_bp=("chase", lambda x: x.mean() * 1e4)).round(2)
    print("\nby bot at that policy:\n" + by_bot.to_string())
    res.to_csv(os.path.join(OUT, "execution_summary.csv"), index=False)


if __name__ == "__main__":
    main()
