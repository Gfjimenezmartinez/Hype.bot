"""Count big single candles (1h / 4h / 1d) for the 8 report assets on Hyperliquid. Read-only."""
import time, requests, pandas as pd

ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE", "ZEC", "PAXG", "PENGU"]
TF = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
URL = "https://api.hyperliquid.xyz/info"


def candles(coin, tf):
    end = int(time.time() * 1000)
    start = end - 5000 * TF[tf]
    for a in range(5):
        r = requests.post(URL, json={"type": "candleSnapshot", "req": {"coin": coin, "interval": tf, "startTime": start, "endTime": end}}, timeout=30)
        if r.status_code == 200:
            d = pd.DataFrame(r.json())
            for c in "ohlc":
                d[c] = d[c].astype(float)
            d["t"] = pd.to_datetime(d["t"], unit="ms")
            return d
        time.sleep(2 * (a + 1))
    raise RuntimeError(f"{coin} {tf} {r.status_code}")


rows, events = [], []
for coin in ASSETS:
    for tf in TF:
        d = candles(coin, tf)
        time.sleep(0.5)
        body = d.c / d.o - 1          # open -> close
        up = d.h / d.o - 1            # best intrabar pump
        dn = d.l / d.o - 1            # worst intrabar dump
        days = (d.t.iloc[-1] - d.t.iloc[0]).days + 1
        row = {"coin": coin, "tf": tf, "bars": len(d), "from": d.t.iloc[0].date(), "days": days}
        for th in (0.10, 0.20, 0.30):
            row[f"up{int(th*100)}"] = int((up >= th).sum())
            row[f"dn{int(th*100)}"] = int((dn <= -th).sum())
        row["max_up%"] = round(up.max() * 100, 1)
        row["max_dn%"] = round(dn.min() * 100, 1)
        rows.append(row)
        for i in d.index[(up >= 0.20) | (dn <= -0.20)]:
            events.append({"coin": coin, "tf": tf, "t": d.t[i], "up%": round(up[i]*100, 1), "dn%": round(dn[i]*100, 1), "body%": round(body[i]*100, 1)})

pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
ev = pd.DataFrame(events)
print("\nEvents with an intrabar move >= 20%:")
print(ev.sort_values(["tf", "t"]).to_string(index=False) if len(ev) else "none")
