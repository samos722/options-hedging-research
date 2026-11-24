"""Forward US fixed-call books with prior-OI sizing and interval-consistent wealth accounting."""
from argparse import ArgumentParser
from functools import lru_cache, partial
import json
from time import sleep

import numpy as np
import pandas as pd
import psycopg2

from conditional_tail_policy import top_mean
from order_walkforward import resamples
from split_policy import HERE
from us_portfolios.us_capacity_sizing import lots_for
from us_bands.us_guard_study import risks
from us_bands.us_guard_incremental import diagnose
from us_portfolios.us_joint_data import asset_records,panel
from us_joint_hedge import Market
from us_joint_run import replay
from us_market_data.us_long_pool import CACHE,YEARS,calendar,dates_for,draws,opening,source_limits,starts
from us_option_pilot import cached

EARLY_2025={"2025-07-03","2025-11-28","2025-12-24"}
EARLY_BY_YEAR={2013:{"2013-07-03","2013-11-29","2013-12-24"},2014:{"2014-07-03","2014-11-28","2014-12-24"},2015:{"2015-11-27","2015-12-24"},2019:{"2019-07-03","2019-11-29","2019-12-24"},
               2020:{"2020-11-27","2020-12-24"},2021:{"2021-11-26"},
               2023:{"2023-07-03","2023-11-24"},2025:EARLY_2025}
METHODS={"daily":0,"joint":0,"stocks":0,"joint_plus5":5,"joint_plus10":10,"joint_plus25":25}


@lru_cache(maxsize=2)
def raw(start):
    p,_=opening(start)
    d=draws(start,p)
    if int(start[:4]) in (2013,2014,2015):
        # The three-year validation registers only a 50-name source panel per registered early year.
        d[100]=None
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


def load(start,n,clock="prior"):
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
    reader=lambda _:None
    if clock=="preclose":
        if y not in EARLY_BY_YEAR:
            raise ValueError("Historical early-close calendars must be verified first")
        from us_portfolios.us_joint_data_taq import read_snapshot
        reader=partial(read_snapshot,base=CACHE/str(y))
    z=panel(start,n,dates,hist,p,book,options,om,funds,assets,events,calendar(y),
            EARLY_BY_YEAR.get(y,set()) if clock=="preclose" else (EARLY_2025 if y==2025 else set()),reader)
    return z,book


def sized(z,b):
    unit=100*z.stock_mid.iloc[0].to_numpy()
    for name,fraction in [("one_contract",None),("oi_10pct",.1),("oi_100pct",1.)]:
        lots,status=(np.ones(len(unit)),"formed") if fraction is None else lots_for(unit,b.prior_oi,fraction)
        yield name,lots,status


def main(year,clock="prior",wait_for_tape=False):
    first,last=source_limits(year)
    policies={}
    if clock=="preclose":
        policies={name:partial(diagnose,reference=ref) for name,ref in (
            ("quantity_es","es_only"),("quantity_guard","global"),("quantity_local_guard","local"))}
        from paired_orders import us_policy
        policies["paired_orders"]=us_policy
    budgets=METHODS | dict.fromkeys(policies,0)
    coverage,rows=[],[]
    for s in starts(year):
        end=dates_for(s)[0][-1]
        if clock=="preclose" and first<=s and end<=last and raw(s) is not None:
            root=CACHE/str(year)/s
            snapshot=root/"preclose.json"
            proof=root/"preclose_checked.json"
            if wait_for_tape and not proof.exists():
                print("Awaiting 15:45 source records for",s,flush=True)
            while wait_for_tape and not proof.exists():
                sleep(10)
            source=json.loads(snapshot.read_text())
            if not proof.exists() or json.loads(proof.read_text())["source_sha256"]!=source["sha256"]:
                from us_market_data.us_long_preclose import obtain
                obtain(s)
            record=json.loads(proof.read_text())
            assert record["source_sha256"]==source["sha256"] and record["validated_rows"]==source["rows"]
        for n in (50,100):
            info=dict(start=s,terminal=end,names=n,year=year)
            if s<first or end>last:
                coverage.append(dict(**info,status="source_ends_inside_window" if s<=last else "outside_source_dates"))
                continue
            z,b=load(s,n,clock)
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
            if clock=="preclose":
                if not (z.preclose_ready and z.etf_preclose_ready):
                    raise ValueError(f"Missing the 15:45 source for {s}")
                reg=z.regular_session.iloc[1:]
                days=reg.index[reg]
                cov.update(regular_sessions=len(days),short_sessions=len(reg)-len(days),
                           stock_quotes=int(z.stock_preclose_mid.loc[days].count().sum()),
                           stock_updates=int(z.preclose_used.loc[days].sum().sum()),
                           fund_quotes=int(z.etf_preclose_mid.loc[days].count().sum()))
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
                    w,j,trace=replay(m,clock,debug=True,fallback=fallback,additional=policies,method_budgets=budgets)
                    w=w.merge(risks(m,j,trace),on="method",validate="one_to_one")
                    if clock=="preclose":
                        for col in ("pairs","available_pairs"):
                            count=j.groupby("method")[col].sum() if col in j else pd.Series(dtype=float)
                            w[col]=w.method.map(count).fillna(0.)
                    rows.append(w.assign(**info,**allocations,boundary="existing_mark" if keep else "buyback",clock=clock))
        print("Processed",s,flush=True)
    prefix=f"us_long_{year}_{clock}"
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
    parser.add_argument("--clock",choices=["prior","preclose"],default="prior")
    parser.add_argument("--wait-for-tape",action="store_true")
    args=parser.parse_args()
    if args.clock=="preclose" and (args.pool_history or any(y not in EARLY_BY_YEAR for y in args.years)):
        parser.error("Preclose runs require a verified early-close calendar and a single-year reporting mode")
    if args.pool_history:
        if args.years!=list(range(2016,2022)):
            parser.error("Pooling is registered for 2016–2021 only")
        source=pd.concat([pd.read_csv(HERE/f"us_long_{y}_prior_windows.csv.gz") for y in args.years])
        assert not source.duplicated(["start","names","size_rule","boundary","method"]).any()
        summarize(source,intervals=True).to_csv(HERE/"us_long_history_prior_summary.csv",index=False)
    else:
        for y in args.years:
            main(y,args.clock,args.wait_for_tape)
