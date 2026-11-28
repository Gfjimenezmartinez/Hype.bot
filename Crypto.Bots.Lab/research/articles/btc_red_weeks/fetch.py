"""BTC/USD daily bars since 2011 from Bitstamp's public OHLC API (no account)."""
import os, time, requests, pandas as pd
OUT = os.path.join(os.path.expanduser("~"), ".cryptobotslab", "articles", "btc_1d_bitstamp.pkl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rows, t = [], int(pd.Timestamp("2011-08-01").timestamp())
while True:
    r = requests.get("https://www.bitstamp.net/api/v2/ohlc/btcusd/",
                     params={"step": 86400, "limit": 1000, "start": t}, timeout=30).json()
    d = r["data"]["ohlc"]
    if not d: break
    rows += d
    nt = int(d[-1]["timestamp"]) + 86400
    if nt <= t or nt > time.time(): break
    t = nt; time.sleep(0.5)
df = pd.DataFrame(rows).astype(float).drop_duplicates("timestamp")
df.index = pd.to_datetime(df["timestamp"], unit="s")
df = df[["open", "high", "low", "close", "volume"]]
df.to_pickle(OUT); print(len(df), df.index[0], df.index[-1], df["close"].iloc[-1])
