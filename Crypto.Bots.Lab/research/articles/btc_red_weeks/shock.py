import os, pandas as pd
d = pd.read_pickle(os.path.join(os.path.expanduser("~"), ".cryptobotslab", "articles", "btc_1d_bitstamp.pkl"))
for n, t0 in [("LUNA", "2022-05-07"), ("FTX", "2022-11-06"), ("WLFI", "2026-11-26")]:
    c0 = d["close"][t0]; seg = d[pd.Timestamp(t0) + pd.Timedelta(days=1):pd.Timestamp(t0) + pd.Timedelta(days=7)]
    print(f"{n}: BTC close {t0} ${c0:,.0f}; worst low next 7 days {(seg['low'].min()/c0-1)*100:+.1f}% (data to {seg.index[-1].date()})")
