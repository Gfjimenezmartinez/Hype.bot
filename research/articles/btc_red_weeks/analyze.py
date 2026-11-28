"""Every BTC run of consecutive red weekly candles since 2011, and what came after.
Weekly candle = Monday 00:00 UTC to Sunday close (the TradingView/Binance convention)."""
import os, pandas as pd, numpy as np
d = pd.read_pickle(os.path.join(os.path.expanduser("~"), ".cryptobotslab", "articles", "btc_1d_bitstamp.pkl"))
w = d.resample("W-MON", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
last_complete = w.index[-1] + pd.Timedelta(days=7) <= d.index[-1] + pd.Timedelta(days=1)
cur = w.iloc[-1] if not last_complete else None
w = w if last_complete else w.iloc[:-1]
red = (w["close"] < w["open"]).values
run = np.zeros(len(w), int)
for i in range(len(w)):
    run[i] = run[i - 1] + 1 if red[i] and i else int(red[i])
print("last complete week starts", w.index[-1].date(), "close", w["close"].iloc[-1], "streak", run[-1])
if cur is not None:
    print(f"current week (from {w.index[-1].date() + pd.Timedelta(days=7)}): open {cur['open']:.0f} now {cur['close']:.0f} -> {'RED' if cur['close'] < cur['open'] else 'green'} so far")
# streaks
streaks, i = [], 0
while i < len(w):
    if run[i] and (i + 1 == len(w) or run[i + 1] == 0):
        n = run[i]; s = i - n + 1
        streaks.append((w.index[s], w.index[i], n, w["open"].iloc[s], w["close"].iloc[i]))
    i += 1
st = pd.DataFrame(streaks, columns=["start", "end", "weeks", "open", "close"])
st["drop_pct"] = (st["close"] / st["open"] - 1) * 100
print("\nAll red streaks >= 5 weeks:"); print(st[st.weeks >= 5].round(1).to_string(index=False))
H = {"4w": 4, "13w": 13, "26w": 26, "52w": 52}
def fwd(N):
    out = []
    for i in np.where(run == N)[0]:
        c = w["close"].iloc[i]; row = {"week_end": (w.index[i] + pd.Timedelta(days=6)).date(), "close": round(c)}
        for k, h in H.items():
            row[k] = round((w["close"].iloc[i + h] / c - 1) * 100, 1) if i + h < len(w) else np.nan
        seg = w.iloc[i + 1:i + 53]
        row["max_dd_52w"] = round((seg["low"].min() / c - 1) * 100, 1) if len(seg) else np.nan
        row["weeks_to_low"] = int(np.argmin(seg["low"].values)) + 1 if len(seg) else np.nan
        row["streak_total"] = int(st[(st.start <= w.index[i]) & (st.end >= w.index[i])]["weeks"].iloc[0])
        out.append(row)
    return pd.DataFrame(out)
for N in (5, 6, 7, 8):
    f = fwd(N); print(f"\nAfter the {N}th straight red week closes:"); print(f.to_string(index=False))
# unconditional base rates
c = w["close"]
print("\nBase rate, any week since 2011 (median %, % positive):")
for k, h in H.items():
    r = (c.shift(-h) / c - 1).dropna() * 100
    print(f"  {k}: median {r.median():+.1f}%, positive {(r > 0).mean():.0%}")
# collapse events
ev = {"Mt. Gox halts withdrawals": "2014-02-07", "Terra/LUNA depeg": "2022-05-09", "Celsius freezes": "2022-06-13",
      "FTX/FTT collapse": "2022-11-08", "WLFI -50% (Sun fraud claim)": "2026-11-28"}
print("\nBTC after major token/platform collapses (from that day's close):")
for n, t in ev.items():
    t = pd.Timestamp(t); c0 = d["close"].asof(t); row = [n, t.date(), round(c0)]
    for h in (30, 90, 180, 365):
        t2 = t + pd.Timedelta(days=h)
        row.append(round((d["close"].asof(t2) / c0 - 1) * 100, 1) if t2 <= d.index[-1] else None)
    seg = d[(d.index > t) & (d.index <= t + pd.Timedelta(days=365))]
    row.append(round((seg["low"].min() / c0 - 1) * 100, 1) if len(seg) else None)
    print("  ", row)
