"""Size fixed positions against lagged open interest; replay the same sector experiment."""
from argparse import ArgumentParser
from copy import copy

import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_industry_pool import CACHE
from us_portfolios.us_industry_study import PAIRS,evaluate,instruments,raw,summarize
from us_joint_hedge import Market
from us_option_pilot import cached
from us_market_data.us_style_pool import market_days,starts

TOTAL=5e6
LIMITS=(.10,1.)


def lots_for(unit,oi,fraction):
    unit=np.asarray(unit,float)
    oi=np.asarray(oi,float)
    assert np.all(np.isfinite(unit)&(unit>0))
    if not np.all(np.isfinite(oi)):
        return None,"missing_prior_open_interest"
    high=np.floor(fraction*oi)
    if high.min()<1:
        return None,"less_than_one_contract_at_named_issuer"
    if unit@high<TOTAL or unit.sum()>TOTAL:
        return None,"total_outside_capacity"
    left,right=0.,np.max(unit*high)
    for _ in range(70):
        level=(left+right)/2
        if np.clip(level,unit,unit*high).sum()<TOTAL:
            left=level
        else:
            right=level
    value=np.clip((left+right)/2,unit,unit*high)
    np.testing.assert_allclose(value.sum(),TOTAL,rtol=1e-12)
    lots=np.floor(value/unit+.5)
    assert np.all((lots>=1)&(lots<=high))
    assert abs(unit@lots-TOTAL)<=unit.sum()*.5+1e-7
    return lots,"formed"


def prior_interest(start,selected):
    previous=market_days()[market_days().index(start)-1]
    year=pd.Timestamp(previous).year
    data=cached("prior_option_capacity",f"""SELECT date,secid,optionid,exdate,cp_flag,contract_size,open_interest
        FROM optionm_all.opprcd{year} WHERE date=%s AND optionid=ANY(%s) ORDER BY optionid""",
        (previous,selected.optionid.astype(int).tolist()),CACHE/start/"software_market")
    assert data.optionid.is_unique
    q=data.set_index("optionid").reindex(selected.optionid)
    known=q.date.notna()
    assert q.loc[known,"date"].eq(previous).all()
    np.testing.assert_array_equal(q.secid[known],selected.secid.to_numpy()[known])
    np.testing.assert_array_equal(q.exdate[known],selected.exdate.to_numpy()[known])
    assert q.cp_flag[known].eq("C").all() and q.contract_size[known].eq(100).all()
    return pd.Series(q.open_interest.to_numpy(),index=selected.index)


def main(clock):
    rows,coverage=[],[]
    for start in starts():
        p,sector,controls,_,_,_,stocks,_=raw(start)
        prior=prior_interest(start,p.loc[np.r_[sector,controls]])
        for label,ids in [("concentrated",sector),("matched",controls)]:
            panels=[instruments(start,ids[:50],pair,clock) for pair in PAIRS]
            stock=stocks[stocks.date.eq(start)].set_index("permno").loc[ids]
            assert stock.dlyask.ge(stock.dlybid).all() and stock.dlybid.gt(0).all()
            unit=50*(stock.dlyask+stock.dlybid).to_numpy()
            for fraction in LIMITS:
                lots,status=lots_for(unit,prior.loc[ids],fraction)
                meta=dict(start=start,sector="computer_services",book=label,names=len(ids),clock=clock,
                          size_rule="oi_"+str(int(100*fraction))+"pct")
                row=dict(**meta,formed=status=="formed",capacity_status=status,market_status=panels[0].market_status)
                coverage.append(row)
                if lots is None:
                    continue
                row.update(nominal_usd=unit@lots,option_contracts=int(lots.sum()),
                    capped_names=int((lots==np.floor(prior.loc[ids].to_numpy()*fraction)).sum()),
                    over_same_day_oi=int((lots>p.loc[ids].open_interest.to_numpy()).sum()))
                if any(z.market_status!="complete" for z in panels):
                    continue
                if clock=="preclose" and any(not z.preclose_ready for z in panels):
                    raise RuntimeError(f"Missing late-day tape {start}")
                fallback=not all(z.history_complete for z in panels)
                for j,z in enumerate(panels):
                    z.block_unknown_capacity=fallback
                    m=Market(z,initial_lots=lots)
                    np.testing.assert_allclose(m.net_notional,row["nominal_usd"])
                    methods=["daily","joint","stocks"] if j==0 else ["daily","joint"]
                    result=evaluate(m,fallback,methods,clock)
                    if j==1:
                        result=result[result.method.eq("joint")]
                    result=result.replace({"method":{"joint":"spy_igv" if j else "spy_qqq"}})
                    if j==0:
                        spy=copy(m);spy.adv=m.adv.copy();spy.adv[:,-1]=0.
                        single=evaluate(spy,fallback,["daily","joint"],clock)
                        result=pd.concat([result,single[single.method.eq("joint")].assign(method="spy_only")])
                    rows.append(result.assign(**meta,fallback=fallback))
    prefix="us_industry_capacity_"+clock
    pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    if rows:
        w=pd.concat(rows,ignore_index=True)
        assert not w.duplicated(["start","book","size_rule","method"]).any()
        w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        summarize(w,prefix)
    print(pd.DataFrame(coverage).groupby(["book","size_rule","capacity_status"]).size().to_string())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--clock",choices=["prior","preclose"],default="prior")
    main(parser.parse_args().clock)
