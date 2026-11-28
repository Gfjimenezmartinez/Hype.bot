import time, requests, pandas as pd, numpy as np, json
URL="https://api.hyperliquid.xyz/info"; S=requests.Session()
def info(body):
    for i in range(6):
        try:
            r=S.post(URL,json=body,timeout=90)
        except requests.RequestException:
            time.sleep(10*(i+1)); continue
        if r.status_code==429: time.sleep(20*(i+1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError("429s")
d=pd.read_csv("pass1.csv")
f=d[(d.days>=180)&(d.n_30d>=6)&(d.av_now>=100_000)&(d.pos_30d>=0.6)&(d.best_step_share<=0.55)&(d.maxdd_vs_peakAV<=0.8)]
print(len(f), flush=True)
now=int(time.time()*1000); out=[]
for addr,kind,name in zip(f.addr,f.kind,f.name):
  try:
      fills=info({"type":"userFillsByTime","user":addr,"startTime":int(now-7*86_400_000),"aggregateByTime":True}); time.sleep(12)
      st=info({"type":"clearinghouseState","user":addr}); time.sleep(3)
      F=pd.DataFrame(fills)
      av=float(st["marginSummary"]["accountValue"]); pos=[a["position"] for a in st["assetPositions"]]
      gross=sum(abs(float(p["positionValue"])) for p in pos)
      rec={"addr":addr,"kind":kind,"name":name,"av":av,"n_pos":len(pos),"gross_lev":gross/av if av else None,
           "coins_now":",".join(sorted(p["coin"] for p in pos))[:80]}
      if not F.empty:
          F["ntl"]=F.px.astype(float)*F.sz.astype(float)
          perp=~F.coin.str.startswith("@")
          rec.update(fills_7d=len(F), fills_per_day=len(F)/7, maker_share=(~F.crossed.astype(bool)).mean(),
                     spot_share=1-perp.mean(), med_fill_usd=F.ntl.median(), vlm_7d_x_av=F.ntl.sum()/av if av else None,
                     n_coins=F.coin.nunique(), top_coins=",".join(F.groupby("coin").ntl.sum().nlargest(5).index),
                     hip3_share=F.coin.str.contains(":").mean(), opens=F.dir.astype(str).str.startswith("Open").sum())
      else:
          rec.update(fills_7d=0)
      out.append(rec); print(addr[:10], rec.get("fills_7d"), flush=True)
  except Exception as e:
    out.append({'addr':addr,'kind':kind,'name':name,'err':str(e)[:100]}); print(addr[:10],'ERR',e,flush=True)
  pd.DataFrame(out).to_csv('pass2.csv',index=False)
pd.DataFrame(out).to_csv("pass2.csv",index=False)
