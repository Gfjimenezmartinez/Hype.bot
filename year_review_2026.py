"""
2026 year-in-review numbers for the 7 traded assets (BTC ETH SOL XRP HYPE ZEC PAXG),
with gold and the Nasdaq for comparison. Read-only, public prices.

  - year-to-date performance: return, high/low (dates), max drawdown, volatility,
    correlation and beta to BTC, best/worst month, monthly returns Jan..Nov
  - technology-event windows: each coin's return vs BTC from 7 days before to 7 days
    after its main 2026 technology events (dates from public reporting; see the report)
  - the bot's own trades in these 7 coins since data_epochs.CLEAN_DATA_START

Usage: python year_review_2026.py [--fig-dir DIR]
Outputs: year_review_2026_*.csv, year_review_2026.json, figures in --fig-dir.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import part5_research_pack as p5

SUITE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SUITE, "year_review_2026")
ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG"]
YEAR_START = pd.Timestamp("2025-12-31")
EVENTS = [  # (asset, date, label) -- dates as reported publicly; see report sources
    ("SOL", "2026-10-21", "Alpenglow consensus live on mainnet (epoch 1064)"),
    ("ZEC", "2026-08-25", "Grayscale spot ZEC product (ZCSH) starts trading"),
    ("ZEC", "2026-09-14", "NU7 holder vote closes (approved)"),
    ("ZEC", "2026-09-23", "Ledger Wallet adds shielded ZEC"),
    ("ZEC", "2026-11-05", "NU7 targeted mainnet activation"),
    ("HYPE", "2026-05-02", "HIP-4 prediction markets live on mainnet"),
    ("XRP", "2026-06-24", "RLUSD launches in Japan (SBI VC Trade)"),
    ("XRP", "2026-09-30", "Lending protocol (XLS-66) goes to validator vote"),
    ("BTC", "2026-04-15", "BIP-361 (phase out quantum-vulnerable coins) proposed"),
    ("BTC", "2026-10-15", "Coinbase calls for a multiyear post-quantum plan (mid-Oct)"),
    ("ETH", "2026-10-27", "Glamsterdam scheduled on Hoodi testnet"),
]


def load():
    px = {a: p5.crypto_daily(a) for a in ASSETS}
    px["GOLD"] = p5.yahoo("GOLD")
    px["NASDAQ"] = p5.yahoo("NASDAQ")
    return px


def at(s, d):
    i = s.index.searchsorted(pd.Timestamp(d), side="right") - 1
    return float(s.iloc[i]), s.index[i]


def perf(px):
    rows, monthly = [], {}
    btc = px["BTC"]
    for a, s in px.items():
        y = s[s.index > YEAR_START]
        p0, _ = at(s, YEAR_START)
        p_25s, _ = at(s, "2024-12-31") if s.index[0] <= pd.Timestamp("2024-12-31") else (np.nan, None)
        cm = np.maximum.accumulate(np.r_[p0, y.values])[1:]
        dd = y.values / cm - 1
        r = np.log(y).diff().dropna()
        ann = 252 if a in ("GOLD", "NASDAQ") else 365
        jb = pd.concat([np.log(s).diff(), np.log(btc).diff()], axis=1, keys=["a", "b"]).dropna()
        jb = jb[jb.index > YEAR_START]
        m = s.resample("ME").last()
        mr = (m / m.shift(1) - 1)[lambda x: x.index > YEAR_START]
        monthly[a] = mr
        rows.append(dict(asset=a, start_2026=p0, last=float(s.iloc[-1]), last_date=str(s.index[-1].date()),
                         ytd=float(s.iloc[-1] / p0 - 1), ret_2025=(p0 / p_25s - 1) if np.isfinite(p_25s) else np.nan,
                         high=float(y.max()), high_date=str(y.idxmax().date()),
                         low=float(y.min()), low_date=str(y.idxmin().date()),
                         max_dd=float(dd.min()), from_high=float(s.iloc[-1] / y.max() - 1),
                         vol_ann=float(r.std() * np.sqrt(ann)),
                         corr_btc=float(jb.a.corr(jb.b)) if a != "BTC" else 1.0,
                         beta_btc=float(np.cov(jb.a, jb.b)[0, 1] / jb.b.var()) if a != "BTC" else 1.0,
                         best_month=mr.idxmax().strftime("%b"), best_month_ret=float(mr.max()),
                         worst_month=mr.idxmin().strftime("%b"), worst_month_ret=float(mr.min()),
                         up_months=int((mr > 0).sum()), months=int(mr.notna().sum())))
    perf = pd.DataFrame(rows)
    mt = pd.DataFrame(monthly)
    mt.index = mt.index.strftime("%b")
    return perf, mt


def events(px):
    btc = px["BTC"]
    rows = []
    for a, d, lab in EVENTS:
        s = px[a]
        d = pd.Timestamp(d)
        d0, d1 = d - pd.Timedelta(days=7), d + pd.Timedelta(days=7)
        if d1 > s.index[-1]:
            d1 = s.index[-1]
        own = at(s, d1)[0] / at(s, d0)[0] - 1
        b = at(btc, d1)[0] / at(btc, d0)[0] - 1
        pre = at(s, d)[0] / at(s, d0)[0] - 1
        post = at(s, d1)[0] / at(s, d)[0] - 1
        rows.append(dict(asset=a, date=str(d.date()), event=lab, ret_pre7=pre, ret_post7=post, ret_window=own,
                         btc_window=b, vs_btc=own - b))
    return pd.DataFrame(rows)


def bot_trades():
    t = p5.load_trades()
    t = t[t.key.isin(ASSETS)]
    g = t.groupby("key").agg(trades=("pnl", "size"), pnl=("pnl", "sum"), win=("pnl", lambda x: (x > 0).mean()),
                             longs=("sgn", lambda x: int((x > 0).sum())), shorts=("sgn", lambda x: int((x < 0).sum())))
    return g.reset_index().rename(columns={"key": "asset"})


def figures(px, mt, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    INK, MUTED, GRIDC = "#1b2330", "#6b7280", "#d9dee6"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK})
    COL = {"BTC": "#f2a900", "ETH": "#627eea", "SOL": "#14b88a", "XRP": "#23292f", "HYPE": "#2fb9b0",
           "ZEC": "#c0392b", "PAXG": "#b08d3c", "GOLD": "#8c8c8c", "NASDAQ": "#2a78d6"}
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for a in ASSETS + ["NASDAQ"]:
        s = px[a][px[a].index >= YEAR_START]
        ax.plot(s.index, 100 * s / s.iloc[0], color=COL[a], lw=2.0 if a in ("BTC", "ZEC") else 1.2,
                ls="--" if a == "NASDAQ" else "-", label=a)
    ax.axhline(100, color=INK, lw=0.6)
    ax.set_yscale("log")
    ax.set_yticks([30, 50, 70, 100, 150, 200, 300])
    ax.set_yticklabels(["30", "50", "70", "100", "150", "200", "300"])
    ax.set_title("2026 so far: each asset rebased to 100 on Dec 31, 2025 (log scale)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "yr_paths.png"), dpi=190)
    plt.close(fig)
    # monthly heatmap
    m = mt[ASSETS + ["GOLD", "NASDAQ"]].T * 100
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    lim = np.nanpercentile(np.abs(m.values), 95)
    im = ax.imshow(m.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns)
    ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(m.index)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_title("Monthly returns in 2026 (%); November is month-to-date", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "yr_monthly.png"), dpi=190)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig-dir", default=os.path.join(SUITE, ".cache", "year_review_figs"))
    a = ap.parse_args()
    px = load()
    pf, mt = perf(px)
    ev = events(px)
    bt = bot_trades()
    pf.to_csv(f"{OUT}_performance.csv", index=False)
    mt.to_csv(f"{OUT}_monthly.csv")
    ev.to_csv(f"{OUT}_tech_events.csv", index=False)
    bt.to_csv(f"{OUT}_bot_trades.csv", index=False)
    figures(px, mt, a.fig_dir)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(pf.round(4).to_string(index=False))
    print((mt * 100).round(1).to_string())
    print(ev.round(4).to_string(index=False))
    print(bt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
