"""Verify the chosen and runner-up grid cells and trace a moderate reversal on real stock inventory."""

import sys
from pathlib import Path
from runpy import run_path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GRID = HERE.parent / "20261125_cn_random100_grid"
sys.path.insert(0,str(GRID))
from cases import equity, stock, OUT, UNIT, N
resample_weights = run_path(str(GRID / "score.py"))["resample_weights"]


def main():
    monthly, accounts = [], []
    for f in sorted(OUT.glob("??????.npz")):
        with np.load(f) as v:
            p14, p15 = [v["money"][:,k-1,1,0,:4] / UNIT for k in (14,15)]
            assert not v["money"][:,14,1,0,4:].any() and not v["etf_cost"][:,14,1,0].any()
            accounts.append(p15)
            monthly.append((int(f.stem),(p15-p14).sum(axis=1).mean()))
    months, gaps = np.asarray(monthly).T
    lo,hi=np.quantile(resample_weights(months.astype(int)) @ gaps,[.025,.975])
    a=np.concatenate(accounts)
    assert len(a)==77000
    t=a[np.argsort(a.sum(axis=1))[:3850]].mean(axis=0)
    print("15 minus 14: mean, months ahead, 12-month block interval",gaps.mean(),(gaps>0).sum(),lo,hi)
    print("Paired bottom 5%: stock, funding, linear saved, impact saved",t)

    z=stock.cohorts.prepare(stock.load_panel(),201910)
    b=178
    names=z.books["r100"][b]
    lim=z.tape("limit")
    daily=equity(z,1,False,lim)
    rule=equity(z,15,True,lim)
    picks=[]
    for i in names:
        ix=np.flatnonzero(np.isfinite(z.close[i]))
        for prev,t,nxt in zip(ix,ix[1:],ix[2:]):
            if t>=z.fix[i] or not np.isfinite(z.mid[i,t]) or rule.flags[i,t]!=0:
                continue
            ret=z.close[i,nxt]/z.close[i,t]-1
            gap=rule.q[i,t]-daily.q[i,t]
            dd=daily.q[i,t]-daily.q[i,t-1]
            if not (-.05<ret<=-.02 and gap<0 and dd>0 and z.mid[i,t]>z.close[i,prev]):
                continue
            pnl=gap*(z.close[i,nxt]-z.close[i,t])*N
            u=z.units[i,t]
            picks.append(dict(month=z.m,book=b+1,code=z.p.codes[z.valid[i]],date=z.p.dates[z.ii[t]].date(),
                next_date=z.p.dates[z.ii[nxt]].date(),pre_signal_change=z.mid[i,t]/z.close[i,prev]-1,
                delta=z.delta[i,t],daily_order_shares=dd*u,rule_order_shares=(rule.q[i,t]-rule.q[i,t-1])*u,
                shares_vs_daily=gap*u,next_return=ret,pnl_cny=pnl,pnl_bp=pnl/UNIT))
    # Show the largest gain in this book among ordinary 2–5% falls after a daily buy.
    best=max(picks,key=lambda v:v["pnl_cny"])
    pd.DataFrame([best]).to_csv(HERE/"reversal_case.csv",index=False,float_format="%.9f",lineterminator="\n")
    print(best)


if __name__=="__main__":
    main()
