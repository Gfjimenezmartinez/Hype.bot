import json, time, requests, pandas as pd, numpy as np
URL="https://api.hyperliquid.xyz/info"; S=requests.Session()
def info(body):
    for i in range(6):
        r=S.post(URL,json=body,timeout=30)
        if r.status_code==429: time.sleep(20*(i+1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError("429s")
lb=pd.read_csv("lb_candidates.csv").head(40); vc=pd.read_csv("vault_candidates.csv")
cands=[(a,"acct",n if isinstance(n,str) else "") for a,n in zip(lb.addr,lb.name)]+[(a,"vault",n) for a,n in zip(vc.addr,vc.name)]
out=[]
for k,(addr,kind,name) in enumerate(cands):
    t0=time.time()
    try:
        p=dict(info({"type":"portfolio","user":addr}))
        h=p["perpAllTime"] if p["perpAllTime"]["pnlHistory"] else p["allTime"]
        pnl=pd.Series({t:float(v) for t,v in h["pnlHistory"]}); av=pd.Series({t:float(v) for t,v in h["accountValueHistory"]})
        pnl.index=pd.to_datetime(pnl.index,unit="ms"); av.index=pd.to_datetime(av.index,unit="ms")
        dp=pnl.diff().dropna(); base=av.shift(1).reindex(dp.index)
        ret=(dp/base.where(base>1000)).dropna().clip(-1,5)
        peak=pnl.cummax(); dd=((peak-pnl)/av.cummax().clip(lower=1)).max()
        days=(pnl.index[-1]-pnl.index[0]).days
        half=len(ret)//2
        m=pnl.resample("30D").last().diff().dropna()
        out.append({"addr":addr,"kind":kind,"name":name,"days":days,"steps":len(ret),"pos_steps":(ret>0).mean(),
            "mean_step":ret.mean(),"sharpe_step":ret.mean()/ret.std() if ret.std()>0 else np.nan,
            "ret_1st_half":(1+ret.iloc[:half]).prod()-1,"ret_2nd_half":(1+ret.iloc[half:]).prod()-1,
            "pos_30d":(m>0).mean(),"n_30d":len(m),"maxdd_vs_peakAV":dd,"pnl_all":pnl.iloc[-1],"av_now":av.iloc[-1],
            "best_step_share":dp.max()/max(pnl.iloc[-1],1)})
    except Exception as e:
        out.append({"addr":addr,"kind":kind,"name":name,"err":str(e)[:80]})
    print(k+1,len(cands),addr[:10],flush=True)
    time.sleep(max(0,10.5-(time.time()-t0)))   # ~20 weight / 10s = 120/min
pd.DataFrame(out).to_csv("pass1.csv",index=False)
