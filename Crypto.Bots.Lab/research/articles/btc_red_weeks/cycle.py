import os, pandas as pd
d = pd.read_pickle(os.path.join(os.path.expanduser("~"), ".cryptobotslab", "articles", "btc_1d_bitstamp.pkl"))["close"]
def at(t):
    t = pd.Timestamp(t); s = d[:t]; ath = s.max()
    return s.idxmax().date(), round(ath), round((s.iloc[-1] / ath - 1) * 100, 1), (t - s.idxmax()).days
for name, t, end in [("2014 streak", "2014-10-05", "2015-12-31"), ("2022 streak", "2022-05-22", "2023-06-30"), ("Feb 2026 streak", "2026-03-01", None), ("now", "2026-11-28", None)]:
    a = at(t); line = f"{name:16} ATH {a[0]} ${a[1]:,}  drawdown {a[2]}%  days since ATH {a[3]}"
    if end:
        seg = d[t:end]; line += f" | cycle low {seg.idxmin().date()} ${seg.min():,.0f} ({(seg.min()/a[1]-1)*100:.0f}% from ATH, {(seg.idxmin()-pd.Timestamp(a[0])).days} days after ATH)"
    print(line)
for y in (2013, 2017, 2021, 2025):
    s = d[str(y)]; print(y, "top", s.idxmax().date(), round(s.max()))
