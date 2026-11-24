"""Financed ex-post execution sensitivity on the same US orders and daily book."""
from argparse import ArgumentParser
from copy import copy

import numpy as np
import pandas as pd

from split_policy import HERE
from us_bands.us_guard_study import allocations
from us_portfolios.us_industry_study import PAIRS, instruments, raw
from us_joint_hedge import BP
from us_joint_run import Account, replay
from us_market_data.us_style_pool import starts

ETAS=(0.,.2,.5)


def past_volatility(z):
    daily=pd.concat([z.stock_returns,z.etf_returns],axis=1)
    returns=pd.concat([z.history_returns,daily.iloc[1:]])
    return returns.rolling(20,min_periods=20).std().reindex(z.dates).shift().to_numpy()


def execution(m,z,clock,fallback,methods):
    w,_,trace=replay(m,clock,debug=True,fallback=fallback,method_budgets=dict.fromkeys(methods,0))
    return price_orders(m,z,w,{(k,key):q for k,key,q in trace})


def price_orders(m,z,w,orders):
    """Replay observed fills, keeping the policy frozen as impact and financing change."""
    original=w.set_index("method")
    methods=original.index
    vol=past_volatility(z)
    rows=[]
    for eta in ETAS:
        accounts={key:Account(m) for key in methods}
        missing=dict.fromkeys(methods,0)
        for account in accounts.values():
            account.cost["impact"]=0.
        for k in range(1,len(m.dates)):
            for key,account in accounts.items():
                account.held*=m.splits[k]
                q=orders[k,key]
                account.record(m,k,q)
                v=np.abs(q)*m.tradeable[k]*m.mid[k]
                active=v>0
                observed=np.isfinite(vol[k]) & (m.adv[k-1]>0)
                missing[key]+=int(np.count_nonzero(active & ~observed))
                use=active & observed
                charge=eta*np.sum(v[use]*vol[k,use]*np.sqrt(v[use]/m.adv[k-1,use]))
                account.cost["impact"]+=charge
                account.cash-=charge
                account.pnl-=charge
                np.testing.assert_allclose(account.pnl,account.gross-sum(account.cost.values()),atol=1e-7)
        base=accounts["daily"]
        scale=BP/m.net_notional
        for method,account in accounts.items():
            verified=eta==0 or max(missing.values())==0
            gain=(account.pnl-base.pnl)*scale
            row=dict(method=method,eta=eta,verified=verified,missing_asset_trades=missing[method],
                net_gain_bp=gain,daily_pnl_bp=base.pnl*scale,alt_pnl_bp=account.pnl*scale,
                charge_bp=account.cost["impact"]*scale,daily_charge_bp=base.cost["impact"]*scale,
                impact_saved_bp=(base.cost["impact"]-account.cost["impact"])*scale,
                funding_saved_bp=(base.cost["funding"]-account.cost["funding"])*scale)
            extra_funding=row["funding_saved_bp"]-original.at[method,"funding_saved_bp"]
            if verified:
                np.testing.assert_allclose(gain,original.at[method,"net_gain_bp"]+row["impact_saved_bp"]+extra_funding,atol=1e-7)
            else:
                for col in ("net_gain_bp","daily_pnl_bp","alt_pnl_bp","charge_bp","daily_charge_bp","impact_saved_bp","funding_saved_bp"):
                    row[col]=np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main(clock):
    rows=[]
    for start in starts():
        _,sector,control,*_=raw(start)
        for book,ids in [("concentrated",sector),("matched",control)]:
            panels=[instruments(start,ids[:50],p,clock) for p in PAIRS]
            if any(z.market_status!="complete" for z in panels):
                continue
            if clock=="preclose" and any(not z.preclose_ready for z in panels):
                raise RuntimeError(f"Missing late-day tape {start}")
            fallback=not all(z.history_complete for z in panels)
            for z in panels:
                z.block_unknown_capacity=fallback
            for j,z in enumerate(panels):
                for size,m in allocations(z):
                    if size=="per_name":
                        continue
                    methods=["daily","joint","stocks"] if j==0 else ["daily","joint"]
                    w=execution(m,z,clock,fallback,methods)
                    if j==1:
                        w=w[w.method.eq("joint")]
                    w=w.replace({"method":{"joint":"spy_igv" if j else "spy_qqq"}})
                    if j==0:
                        spy=copy(m)
                        spy.adv=m.adv.copy()
                        spy.adv[:,-1]=0
                        extra=execution(spy,z,clock,fallback,["daily","joint"])
                        extra=extra[extra.method.eq("joint")].assign(method="spy_only")
                        w=pd.concat([w,extra],ignore_index=True)
                    rows.append(w.assign(start=start,book=book,clock=clock,size_rule=size,names=50))
    result=pd.concat(rows,ignore_index=True)
    keys=["start","names","book","size_rule","method"]
    assert not result.duplicated(keys+["eta"]).any()
    original="us_industry" if clock=="prior" else "us_industry_preclose"
    base=pd.read_csv(HERE/f"{original}_windows.csv.gz")
    check=result[result.eta.eq(0)].merge(base,on=keys,suffixes=("_r","_o"),validate="one_to_one")
    assert len(check)==len(base)==len(result[result.eta.eq(0)])
    np.testing.assert_allclose(check.net_gain_bp_r,check.net_gain_bp_o,atol=1e-7)
    result.to_csv(HERE/f"{original}_impact.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("Reproduced",len(check),"original paths;",result.groupby("eta").verified.sum().to_dict())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--clock",choices=["prior","preclose"],default="prior")
    main(parser.parse_args().clock)
