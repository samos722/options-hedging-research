"""Controlled industry-ETF substitution on dated, fixed US listed-call portfolios."""
from argparse import ArgumentParser
from copy import copy
from functools import lru_cache

import numpy as np
import pandas as pd

from split_policy import HERE
from us_guard_study import allocations, risks
from us_industry_pool import CACHE, fixed, industry
from us_joint_data import asset_records, panel
from us_joint_data_taq import collect, read_snapshot
from us_joint_run import replay
from us_option_pilot import cached
from us_style_data import EARLY
from us_style_pool import dates_for, market_days, starts

SECTOR="computer_services"
PAIRS=(("SPY","QQQ"),("SPY","IGV"))
TAPE=CACHE/"software_taq"


@lru_cache(maxsize=2)
def raw(start):
    dates,hist=dates_for(start)
    p,identities=industry(start)
    sector,controls,_=fixed(start,SECTOR)
    assert len(sector)>=50 and len(controls)>=50
    n=100 if len(sector)>=100 else 50
    selected=p.loc[np.r_[sector[:n],controls[:n]]]
    assert selected.index.is_unique
    root=CACHE/start/"software_market"
    opt=cached("options","""SELECT secid,optionid,date,exdate,cp_flag,ss_flag,strike_price,contract_size,
        best_bid,best_offer,delta,gamma,impl_volatility,volume,open_interest FROM optionm_all.opprcd2022
        WHERE optionid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,optionid""",
        (selected.optionid.astype(int).tolist(),start,dates[-1]),root)
    om=cached("om_stock","""SELECT secid,date,close,cfadj,volume FROM optionm_all.secprd2022
        WHERE secid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,secid""",
        (selected.secid.astype(int).tolist(),start,dates[-1]),root)
    tickers=["SPY","QQQ","IGV"]
    funds,market,ex=asset_records(start,dates,hist,selected,root,fund_names=tickers)
    assert funds.set_index("ticker").permno.to_dict()==identities[identities.ticker.isin(tickers)].set_index("ticker").permno.to_dict()
    assert not opt.duplicated(["optionid","date"]).any() and not om.duplicated(["secid","date"]).any()
    return p,sector[:n],controls[:n],opt,om,funds,market,ex


def instruments(start,issuers,universe,clock):
    p,_,_,opt,om,funds,market,ex=raw(start)
    book=p.loc[issuers]
    dates,hist=dates_for(start)
    funds=funds[funds.ticker.isin(universe)]
    selected=book.permno.tolist()+funds.permno.tolist()
    return panel(start,len(book),dates,hist,p,book,opt[opt.optionid.isin(book.optionid)],
                 om[om.secid.isin(book.secid)],funds,market[market.permno.isin(selected)],ex,
                 market_days(),EARLY,(lambda d:read_snapshot(d,TAPE)) if clock=="preclose" else (lambda _:None),
                 fund_names=universe)


def evaluate(m,fallback,methods,clock):
    w,j,trace=replay(m,clock,debug=True,fallback=fallback,method_budgets=dict.fromkeys(methods,0))
    for j_fund,name in enumerate(m.assets[m.n:]):
        counts={method:0 for method in methods}
        for k,method,order in trace:
            if m.tradeable[k,m.n+j_fund]:
                counts[method]+=int(order[m.n+j_fund]!=0)
        w[name.lower()+"_tickets"]=w.method.map(counts)
    return w.merge(risks(m,j,trace),on="method",validate="one_to_one")


def run(clock):
    prefix="us_industry" if clock=="prior" else "us_industry_preclose"
    windows,coverage=[],[]
    for start in starts():
        _,sector,control,*_=raw(start)
        for label,members in [("concentrated",sector),("matched",control)]:
            for n in (50,100):
                meta=dict(start=start,sector=SECTOR,book=label,names=n,clock=clock)
                if len(members)<n:
                    coverage.append(dict(**meta,status="insufficient_issuers"))
                    continue
                panels=[instruments(start,members[:n],pair,clock) for pair in PAIRS]
                coverage.append(dict(**meta,status="|".join(sorted({d.market_status for d in panels})),
                                     full_history=all(d.history_complete for d in panels)))
                if any(z.market_status!="complete" for z in panels):
                    continue
                if clock=="preclose" and not all(z.preclose_ready and z.etf_preclose_ready for z in panels):
                    raise RuntimeError(f"TAQ batch pending for {start}")
                fallback=not all(z.history_complete for z in panels)
                for z in panels:
                    z.block_unknown_capacity=fallback
                for (rule,broad),(rule2,targeted) in zip(*(allocations(z) for z in panels)):
                    assert rule==rule2 and broad.net_notional==targeted.net_notional
                    if rule=="per_name": # At n=50, identical to the registered fixed-total sizing.
                        continue
                    common=["daily","joint","stocks"]
                    w=evaluate(broad,fallback,common,clock)
                    other=evaluate(targeted,fallback,common,clock)
                    # Full and stocks-only books are invariant to substitution of an unused ETF.
                    for method in ("daily","stocks"):
                        for col in ("net_gain_bp","alt_pnl_bp","cost_saved_bp","tickets"):
                            a=w.set_index("method").at[method,col]
                            b=other.set_index("method").at[method,col]
                            np.testing.assert_allclose(a,b,atol=1e-7)
                    spy=copy(broad)
                    spy.adv=broad.adv.copy()
                    spy.adv[:,-1]=0.
                    single=evaluate(spy,fallback,["daily","joint"],clock)
                    w=w.replace({"method":{"joint":"spy_qqq"}})
                    additions=[df[df.method.eq("joint")].assign(method=key)
                               for df,key in [(single,"spy_only"),(other,"spy_igv")]]
                    windows.append(pd.concat([w,*additions],ignore_index=True).assign(
                        **meta,size_rule=rule,fallback=fallback))
        print(start,"closed",flush=True)
    pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    if windows:
        w=pd.concat(windows,ignore_index=True)
        assert not w.duplicated(["start","book","names","size_rule","method"]).any()
        w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        summarize(w,prefix)


def summarize(w,prefix):
    rows=[]
    for (size,n),sample in w.groupby(["size_rule","names"]):
        sets=sample.groupby("book").start.unique().to_list()
        paired=set.intersection(*(set(v) for v in sets)) if len(sets)==2 else set()
        for scope,sub in [("all",sample),("common_dates",sample[sample.start.isin(paired)])]:
            for (label,method),g in sub.groupby(["book","method"]):
                joint=sub[(sub.book==label)&(sub.method=="spy_qqq")].set_index("start").loc[g.start]
                gain=g.net_gain_bp.to_numpy()-joint.net_gain_bp.to_numpy()
                rows.append(dict(size_rule=size,names=n,sample=scope,book=label,method=method,windows=len(g),
                    fallback=int(g.fallback.sum()),net_gain_bp=g.net_gain_bp.mean(),cost_saved_bp=g.cost_saved_bp.mean(),
                    gross_bp=g.gross_holding_gain_bp.mean(),tickets=g.tickets.mean(),daily_tickets=g.daily_tickets.mean(),
                    absolute_worst_loss_bp=-g.alt_pnl_bp.min(),worst_daily_loss_bp=-g.daily_pnl_bp.min(),
                    down_stress_loss_bp=g.market_down_iv_up.max(),max_common_shortfall_bp=g.common_relative.max(),
                    positive=int(g.net_gain_bp.gt(1e-7).sum()),gain_vs_broad_bp=gain.mean(),
                    better_than_broad=int((gain>1e-7).sum()),worst_vs_broad_bp=gain.min()))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    view=out.query("sample=='common_dates' and size_rule=='fixed_total'")
    if not view.empty:
        print(view.round(2).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--fetch-taq",action="store_true")
    parser.add_argument("--clock",choices=["prior","preclose"],default="prior")
    args=parser.parse_args()
    if args.fetch_taq:
        for start in starts():
            if read_snapshot(start,TAPE) is not None:
                continue
            p,sector,controls,_,_,funds,market,_=raw(start)
            collect(start,dates_for(start)[0],p.loc[np.r_[sector,controls]],funds,market,TAPE,EARLY)
    elif args.fetch:
        for start in starts():
            raw(start)
            print(start,"fetched",flush=True)
    else:
        run(args.clock)
