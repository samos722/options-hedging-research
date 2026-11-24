"""Mark an existing short-call book or close all its assets with actual final stock orders."""
from argparse import ArgumentParser
from copy import copy

import numpy as np
import pandas as pd

from split_policy import HERE
from us_bands.us_guard_optimizer import RULES
from us_bands.us_guard_study import METHODS,allocations,registered
from us_portfolios.us_industry_study import PAIRS,instruments,raw
from us_joint_hedge import BP
from us_joint_run import Account,replay
from us_market_data.us_style_pool import starts


def restate(m,clock,fallback,methods,additional=None):
    w,_,trace=replay(m,clock,debug=True,fallback=fallback,method_budgets=methods,additional=additional)
    orders={(k,method):q for k,method,q in trace}
    result=[]
    last=len(m.dates)-1
    scale=BP/m.net_notional
    start_wealth=Account(m).pnl
    exit_option_cost=100*m.contracts[last]@(m.option_ask[last]-m.option_mid[last])+1.65*m.contracts[last].sum()
    for method in methods:
        b=Account(m)
        for k in range(1,last):
            b.held*=m.splits[k]
            b.record(m,k,orders[k,method])
        b.held*=m.splits[last]
        original=copy(b)
        # Isolate mutable accounting state for the two terminal branches.
        original.held=b.held.copy()
        original.debt=b.debt.copy()
        original.cost=b.cost.copy()
        original.payments=b.payments.copy()
        original.record(m,last,orders[last,method])
        registered_pnl=w.set_index("method").at[method,"alt_pnl_bp"]
        np.testing.assert_allclose(original.pnl*scale,registered_pnl,atol=1e-7)
        marked=(original.pnl+exit_option_cost-start_wealth)*scale
        mark_cost=(sum(original.cost.values())+start_wealth-exit_option_cost)*scale
        for boundary,pnl,cost in [("registered",registered_pnl,sum(original.cost.values())*scale),
                                  ("existing_mark",marked,mark_cost)]:
            result.append(dict(method=method,boundary=boundary,pnl_bp=pnl,all_cost_bp=cost,tickets=original.tickets,
                stock_end_notional_bp=original.held@m.mid[last]*scale,dividend_receivable_bp=original.receivable*scale))
        limit=m.context(last,clock)[2]
        liquidation=-np.minimum(b.held,limit)
        b.record(m,last,liquidation)
        result.append(dict(method=method,boundary="existing_close",pnl_bp=(b.pnl-start_wealth)*scale,
            all_cost_bp=(sum(b.cost.values())+start_wealth)*scale,tickets=b.tickets,
            stock_end_notional_bp=b.held@m.mid[last]*scale,dividend_receivable_bp=b.receivable*scale))
    out=pd.DataFrame(result)
    base=out[out.method.eq("daily")].set_index("boundary")
    out["net_gain_bp"]=out.pnl_bp-out.boundary.map(base.pnl_bp)
    out["cost_saved_bp"]=out.boundary.map(base.all_cost_bp)-out.all_cost_bp
    out["gross_gain_bp"]=out.net_gain_bp-out.cost_saved_bp
    out["daily_pnl_bp"]=out.boundary.map(base.pnl_bp)
    invariant=out.pivot(index="method",columns="boundary",values="net_gain_bp")
    np.testing.assert_allclose(invariant.registered,invariant.existing_mark,atol=1e-7)
    return out


def main(dataset):
    rows=[]
    if dataset=="industry":
        for start in starts():
            _,sector,control,*_=raw(start)
            for book,ids in [("concentrated",sector),("matched",control)]:
                panels=[instruments(start,ids[:50],p,"prior") for p in PAIRS]
                if any(z.market_status!="complete" for z in panels):
                    continue
                fallback=not all(z.history_complete for z in panels)
                for j,z in enumerate(panels):
                    z.block_unknown_capacity=fallback
                    for size,m in allocations(z):
                        if size=="per_name":
                            continue
                        methods=dict.fromkeys(["daily","joint","stocks"] if j==0 else ["daily","joint"],0)
                        q=restate(m,"prior",fallback,methods)
                        if j==1:
                            q=q[q.method.eq("joint")]
                        q=q.replace({"method":{"joint":"spy_igv" if j else "spy_qqq"}})
                        if j==0:
                            spy=copy(m);spy.adv=m.adv.copy();spy.adv[:,-1]=0
                            single=restate(spy,"prior",fallback,dict.fromkeys(["daily","joint"],0))
                            q=pd.concat([q,single[single.method.eq("joint")].assign(method="spy_only")])
                        rows.append(q.assign(start=start,names=50,book=book,size_rule=size,fallback=fallback))
    else:
        for start,_,_,n,z in registered(2024):
            if z is None:
                continue
            fallback=not z.history_complete
            z.block_unknown_capacity=fallback or getattr(z,"block_unknown_capacity",False)
            for size,m in allocations(z):
                q=restate(m,"preclose",fallback,METHODS,RULES)
                rows.append(q.assign(start=start,names=n,book="mixed",size_rule=size,fallback=fallback))
    out=pd.concat(rows,ignore_index=True)
    source="us_industry_windows.csv.gz" if dataset=="industry" else "us_guard_2024_windows.csv.gz"
    original=pd.read_csv(HERE/source)
    if dataset!="industry":
        original["book"]="mixed"
    keys=["start","names","book","size_rule","method"]
    check=out[out.boundary.eq("registered")].merge(original,on=keys,suffixes=("_new","_old"),validate="one_to_one")
    assert len(check)==len(original)
    np.testing.assert_allclose(check.net_gain_bp_old,check.net_gain_bp_new,atol=1e-7)
    out.to_csv(HERE/f"us_boundary_{dataset}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("Reproduced",len(check),"registered paths; windows with residual stock in close-all:",
        out.query("boundary=='existing_close' and stock_end_notional_bp>0.000001").start.nunique(),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("dataset",choices=["industry","2024"])
    main(parser.parse_args().dataset)
