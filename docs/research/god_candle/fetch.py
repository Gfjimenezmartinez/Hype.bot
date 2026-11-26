"""Download Hyperliquid candles (15m/1h/4h/1d) + hourly funding for the 8 report assets.
Read-only public endpoints; cached to scratchpad/god/data."""
import os, time, requests, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
URL = "https://api.hyperliquid.xyz/info"
ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG", "PENGU"]
TF = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def post(body):
    for a in range(8):
        try:
            r = requests.post(URL, json=body, timeout=30)
        except requests.RequestException:
            time.sleep(5); continue
        if r.status_code == 200:
            return r.json()
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"{body} -> {r.status_code}")


now = int(time.time() * 1000)
for coin in ASSETS:
    for tf, ms in TF.items():
        p = os.path.join(OUT, f"{coin}_{tf}.csv")
        if os.path.exists(p):
            continue
        d = pd.DataFrame(post({"type": "candleSnapshot", "req": {"coin": coin, "interval": tf, "startTime": now - 5000 * ms, "endTime": now}}))
        d = d[["t", "o", "h", "l", "c", "v"]].astype(float)
        d.to_csv(p, index=False); time.sleep(0.6)
        print(coin, tf, len(d))
    p = os.path.join(OUT, f"{coin}_funding.csv")
    if os.path.exists(p):
        continue
    rows, start = [], now - 215 * 86_400_000
    while start < now:
        js = post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": now})
        if not js:
            break
        rows += js
        start = int(js[-1]["time"]) + 1
        time.sleep(0.6)
        if len(js) < 500:
            break
    f = pd.DataFrame(rows)[["time", "fundingRate"]].astype(float)
    f.to_csv(p, index=False)
    print(coin, "funding", len(f))

