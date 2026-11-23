"""Forward US fixed-call books with prior-OI sizing and interval-consistent wealth accounting."""
from argparse import ArgumentParser
from functools import lru_cache
from time import sleep

import numpy as np
import pandas as pd
import psycopg2

from conditional_tail_policy import top_mean
from order_walkforward import resamples
from split_policy import HERE
from us_capacity_sizing import lots_for
from us_guard_study import risks
from us_joint_data import asset_records,panel
from us_joint_hedge import Market
from us_joint_run import replay
from us_long_pool import CACHE,YEARS,calendar,dates_for,draws,opening,source_limits,starts
from us_option_pilot import cached

EARLY_2025={"2025-07-03","2025-11-28","2025-12-24"}
METHODS={"daily":0,"joint":0,"stocks":0,"joint_plus5":5,"joint_plus10":10,"joint_plus25":25}


@lru_cache(maxsize=2)
def raw(start):
    p,_=opening(start)
    d=draws(start,p)
    ids=d[100] if d[100] is not None else d[50]
    if ids is None:
        return None
    dates,hist=dates_for(start)
    y=int(start[:4])
    book=p.loc[ids]
    root=CACHE/str(y)/start/"market"
    option=cached("options",f"""SELECT secid,optionid,date,exdate,cp_flag,ss_flag,strike_price,
        contract_size,best_bid,best_offer,delta,gamma,impl_volatility,volume,open_interest
        FROM optionm_all.opprcd{y} WHERE optionid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,optionid""",
        (book.optionid.astype(int).tolist(),start,dates[-1]),root)
    stocks=cached("om_stock",f"""SELECT secid,date,close,cfadj,volume FROM optionm_all.secprd{y}
        WHERE secid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,secid""",
        (book.secid.astype(int).tolist(),start,dates[-1]),root)
    assert not option.duplicated(["optionid","date"]).any() and not stocks.duplicated(["secid","date"]).any()
    funds,assets,events=asset_records(start,dates,hist,book,root)
    return p,d,option,stocks,funds,assets,events


def load(start,n):
    for attempt in range(4):
        try:
            original=raw(start)
            break
        except psycopg2.OperationalError:
            if attempt==3:
                raise
            sleep(2**attempt)
    if original is None:
        return None,None
    p,d,options,om,funds,assets,events=original
    ids=d[n]
    if ids is None:
        return None,None
    dates,hist=dates_for(start)
    y=int(start[:4])
    book=p.loc[ids]
    z=panel(start,n,dates,hist,p,book,options,om,funds,assets,events,calendar(y),
            EARLY_2025 if y==2025 else set(),lambda _:None)
    return z,book


def sized(z,b):
    unit=100*z.stock_mid.iloc[0].to_numpy()
    for name,fraction in [("one_contract",None),("oi_10pct",.1),("oi_100pct",1.)]:
        lots,status=(np.ones(len(unit)),"formed") if fraction is None else lots_for(unit,b.prior_oi,fraction)
        yield name,lots,status


def main(year):
    first,last=source_limits(year)
    coverage,rows=[],[]
    for s in starts(year):
        end=dates_for(s)[0][-1]
        for n in (50,100):
            info=dict(start=s,terminal=end,names=n,year=year)
            if s<first or end>last:
                coverage.append(dict(**info,status="source_ends_inside_window" if s<=last else "outside_source_dates"))
                continue
            z,b=load(s,n)
            if z is None:
                coverage.append(dict(**info,status="insufficient_issuers"))
                continue
            matched=(z.stock_close-z.om_stock_close).abs()
            source_count=matched.count().sum()
            above_cent=matched.gt(.01000001).sum().sum()
            status=z.market_status
            if source_count<n*len(z.dates) or above_cent:
                status=(status+"|" if status!="complete" else "")+"underlying_close_not_verified"
            cov=dict(**info,status=status,paired_stock_days=source_count,stock_close_over_cent=above_cent,
                     full_history=z.history_complete)
            coverage.append(cov)
            if status!="complete":
                continue
            fallback=not z.history_complete
            z.block_unknown_capacity=fallback
            for size,counts,size_status in sized(z,b):
                cov[size]=size_status
                if counts is None:
                    continue
                allocations=dict(size_rule=size,fallback=fallback,actual_contracts=int(counts.sum()))
                for keep in (True,False):
                    m=Market(z,initial_lots=counts,existing_mark=keep)
                    w,j,trace=replay(m,"prior",debug=True,fallback=fallback,method_budgets=METHODS)
                    w=w.merge(risks(m,j,trace),on="method",validate="one_to_one")
                    rows.append(w.assign(**info,**allocations,boundary="existing_mark" if keep else "buyback",clock="prior"))
        print("Processed",s,flush=True)
    prefix=f"us_long_{year}_prior"
    pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    if not rows:
        print("No complete ledgers")
        return
    w=pd.concat(rows,ignore_index=True)
    assert not w.duplicated(["start","names","size_rule","boundary","method"]).any()
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summary=summarize(w)
    summary.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    print(summary.query("method=='joint' and size_rule=='oi_10pct'")[["names","boundary","windows","net_gain_bp","es_change_bp"]].round(2).to_string(index=False))


def summarize(w,intervals=False):
    keys=["names","size_rule","boundary","method"]
    rows=[]
    for key,g in w.groupby(keys):
        g=g.sort_values("start")
        daily=g.daily_pnl_bp.to_numpy()
        alt=g.alt_pnl_bp.to_numpy()
        gain=g.net_gain_bp.to_numpy()
        np.testing.assert_allclose(gain,alt-daily,atol=1e-7)
        es=top_mean(-np.stack([daily,alt]))
        rows.append(dict(zip(keys,key)) | dict(windows=len(g),fallback=int(g.fallback.sum()),
           tail_mass=.05*len(g),net_gain_bp=gain.mean(),cost_saved_bp=g.cost_saved_bp.mean(),
           gross_gain_bp=g.gross_holding_gain_bp.mean(),positive=int((gain>1e-7).sum()),
           negative=int((gain< -1e-7).sum()),daily_es95_bp=es[0],alt_es95_bp=es[1],es_change_bp=es[1]-es[0],
           daily_worst_loss_bp=-daily.min(),alt_worst_loss_bp=-alt.min(),worst_relative_bp=gain.min(),
           daily_tickets=g.daily_tickets.mean(),tickets=g.tickets.mean(),nominal_usd=g.nominal_usd.mean(),
           market_down_iv_up_worst_bp=g.market_down_iv_up.max(),
           common_shortfall_worst_bp=g.common_relative.max()))
        if intervals:
            indices=resamples(len(g))
            gain_interval=np.quantile(gain[indices].mean(axis=1),[.025,.975])
            es_interval=np.quantile(top_mean(-alt[indices])-top_mean(-daily[indices]),[.025,.975])
            rows[-1].update(gain_lo=gain_interval[0],gain_hi=gain_interval[1],
                            es_lo=es_interval[0],es_hi=es_interval[1])
    return pd.DataFrame(rows)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("years",nargs="+",type=int,choices=YEARS)
    parser.add_argument("--pool-history",action="store_true")
    args=parser.parse_args()
    if args.pool_history:
        if args.years!=list(range(2016,2022)):
            parser.error("Pooling is registered for 2016–2021 only")
        source=pd.concat([pd.read_csv(HERE/f"us_long_{y}_prior_windows.csv.gz") for y in args.years])
        assert not source.duplicated(["start","names","size_rule","boundary","method"]).any()
        summarize(source,intervals=True).to_csv(HERE/"us_long_history_prior_summary.csv",index=False)
    else:
        for y in args.years:
            main(y)
