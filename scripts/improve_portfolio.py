import numpy as np, pandas as pd, sys
sys.path.insert(0,"src")
from xau import improve as I, trend_rules as T
def multi(b, idx, side, atr, k=3.0, rr=2.0, hold=30, maxpos=2, gap=0):
    pos=b.index.get_indexer(idx); hi,lo,c=b.high.values,b.low.values,b.close.values; ends=[]; out=[]; last=-10**9
    for j,i in enumerate(pos):
        s=side[j]
        if s==0 or i<0 or i+1>=len(c) or not np.isfinite(atr[j]): continue
        ends=[e for e in ends if e>i]
        if len(ends)>=maxpos or i-last<gap: continue
        r=k*atr[j]; e=c[i]; stop,take=e-s*r,e+s*rr*r; res=None; te=min(i+hold,len(c)-1)
        for t in range(i+1,te+1):
            if (lo[t]<=stop) if s>0 else (hi[t]>=stop): res=-1.0; te=t; break
            if (hi[t]>=take) if s>0 else (lo[t]<=take): res=rr; te=t; break
        if res is None: res=s*(c[te]-e)/r
        out.append((idx[j],s,res-0.35/r,res==rr)); ends.append(te); last=i
    return pd.DataFrame(out,columns=["time","side","R","win"]).set_index("time")
def pst(t,name):
    r=[]
    for lab,m in (("IS",t.index.year<=2017),("OOS",t.index.year>=2018)):
        x=t[m].sort_index(); eq=x.R.cumsum(); dd=(eq.cummax()-eq).max(); yrs=x.R.groupby(x.index.year).sum()
        r+= [len(x), round(x.R.mean(),3), round(x.R.sum(),1), round(dd,1), round(x.R.sum()/max(dd,1e-9)/ (len(yrs) or 1),2), f"{(yrs>0).sum()}/{len(yrs)}"]
    print(f"{name:42s} IS n{r[0]:4d} avg{r[1]:7.3f} sum{r[2]:6.1f} dd{r[3]:5.1f} | OOS n{r[6]:4d} avg{r[7]:6.3f} sum{r[8]:6.1f} dd{r[9]:5.1f} R/yr/dd{r[10]:5.2f} yrs+{r[11]}")
T_={}
for tf in ("H2","H4","D1"):
    d,b,tr,s,pct=I.load_tf(tf); q=np.where(pct.fillna(1).values>=0.2,s,0)
    T_[tf]=I.sim(b,d.index,q,d.atr.values,hold=T.HOLD[tf])
    if tf=="H4":
        for mp,g in ((2,0),(2,6),(3,6)):
            pst(multi(b,d.index,q,d.atr.values,maxpos=mp,gap=g),f"H4 tối đa {mp} lệnh, cách ≥{g} nến")
for tf in T_: pst(T_[tf],tf)
pst(pd.concat([T_["H4"],T_["D1"]]),"H4 + D1")
pst(pd.concat([T_["H4"],T_["D1"],T_["H2"]]),"H4 + D1 + H2")
x=T_["D1"].copy(); x["R"]*=0.5
pst(pd.concat([T_["H4"],x]),"H4 + D1 (D1 rủi ro nửa)")
