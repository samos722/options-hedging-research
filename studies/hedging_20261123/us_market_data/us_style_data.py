"""2022 fixed, matched-US-style books. This module computes no strategy results."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from filelock import FileLock
import time

import pandas as pd
import psycopg2

from split_policy import HERE
from us_portfolios.us_joint_data import asset_records, panel
from us_portfolios.us_joint_data_taq import collect, read_snapshot
from us_option_pilot import cached
from us_market_data.us_style_pool import CACHE, GROUPS, dates_for, groups, market_days, opening, starts

# NYSE's one early close of 2022 fell outside every prespecified first-11-session window.
EARLY = {"2022-11-25"}


@lru_cache(maxsize=12)
def raw(start):
    dates,hist=dates_for(start)
    pool=opening(start)
    fixed=groups(start)
    ids=sorted({int(i) for names in fixed.values() if names is not None for i in names})
    book=pool.loc[ids].reset_index(drop=True)
    root=CACHE/start/"market"
    option=cached("options","""SELECT secid,optionid,date,exdate,cp_flag,ss_flag,strike_price,contract_size,
        best_bid,best_offer,delta,gamma,impl_volatility,volume,open_interest FROM optionm_all.opprcd2022
        WHERE optionid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,optionid""",
        (book.optionid.astype(int).tolist(),start,dates[-1]),root)
    om=cached("om_stock","""SELECT secid,date,close,cfadj,volume FROM optionm_all.secprd2022
        WHERE secid=ANY(%s) AND date BETWEEN %s AND %s ORDER BY date,secid""",
        (book.secid.astype(int).tolist(),start,dates[-1]),root)
    funds,data,ex=asset_records(start,dates,hist,book,root)
    assert not option.duplicated(["optionid","date"]).any() and not om.duplicated(["secid","date"]).any()
    return pool,fixed,option,om,funds,data,ex


TAPE = CACHE/"all_style_taq"


def load(start,n,adv_band="high",cap_band="large"):
    """Same units, timing, fields and status codes as us_joint_data.load()."""
    start=pd.Timestamp(start).strftime("%Y-%m-%d")
    if (adv_band,cap_band) not in GROUPS or n not in (50,100):
        raise ValueError("Use a registered ADV, capitalization and 50/100 group")
    dates,hist=dates_for(start)
    pool,draws,option,om,funds,dc,ex=raw(start)
    ids=draws[adv_band,cap_band,n]
    book=pool.loc[ids if ids is not None else []]
    chosen=book.permno.to_list()+funds.permno.to_list()
    dc=dc.loc[dc.permno.isin(chosen)]
    option=option.loc[option.optionid.isin(book.optionid)]
    om=om.loc[om.secid.isin(book.secid)]
    z=panel(start,n,dates,hist,pool,book,option,om,funds,dc,ex,market_days(),EARLY,
            lambda date:read_snapshot(date,TAPE))
    z.adv_band,z.cap_band=adv_band,cap_band
    if ids is None:
        z.status="insufficient_matched_sleeve"
        return z
    z.opening_adv_usd=book.adv
    z.opening_security_cap_usd=book.dlycap*1000
    z.opening_open_interest=book.open_interest
    z.opening_contract_volume=book.volume
    return z


def load_reconciled(start,n,adv_band="high",cap_band="large"):
    from us_market_data.us_style_actions import load_reconciled as reconcile
    return reconcile(start,n,adv_band,cap_band)


def acquire(start):
    # All four disjoint books share the same TAQ daily partition and timestamp.
    # One bounded scan gets the target, all controls, and both ETFs together.
    target=TAPE/start
    target.mkdir(parents=True,exist_ok=True)
    with FileLock(str(target/"snapshot.lock")):
        if read_snapshot(start,TAPE) is not None:
            return
        pool,draws,_,_,funds,dc,_=raw(start)
        ids=sorted({int(i) for names in draws.values() if names is not None for i in names})
        if ids:
            collect(start,dates_for(start)[0],pool.loc[ids],funds,dc,TAPE,EARLY,complete_grid=True)


def coverage():
    rows=[]
    for start in starts():
        tape=read_snapshot(start,TAPE)
        for adv,cap in GROUPS:
            for n in (50,100):
                z=load(start,n,adv,cap)
                r=dict(start=start,adv_band=adv,cap_band=cap,names=n,formed=len(z.names)==n,status=z.status,
                       preclose_ready=z.preclose_ready)
                if r["formed"]:
                    r.update(market_status=z.market_status,min_history=z.history_counts.min(),
                        short_history_names=len(z.history_short_names),full_history=z.history_complete,
                        eligible_stock_days=int(z.regular_session.iloc[1:].sum())*n,
                        stock_1545=z.stock_preclose_mid.iloc[1:].count().sum(),
                        etf_1545=z.etf_preclose_mid.iloc[1:].count().sum(),
                        proxy_updates=z.preclose_used.iloc[1:].sum().sum(),
                        valid_initial_iv=z.iv.iloc[0].gt(0).sum())
                    if tape is not None:
                        for label,ids in (("stock",z.names),("etf",z.etf_permno.to_list())):
                            observed=tape.loc[tape.permno.isin(ids)]
                            ages=observed.loc[observed.mid.notna(),"age_sec"]
                            r[label+"_verified_identity_days"]=int(observed.verified_map.sum())
                            r[label+"_strict_link_days"]=int(observed.strict_map.sum())
                            r[label+"_max_1545_age_sec"]=ages.max()
                            r[label+"_median_1545_age_sec"]=ages.median()
                    r.update({"invalid_"+k:v for k,v in z.issue_counts.items()})
                rows.append(r)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"us_style_coverage.csv",index=False)
    return df


def run(start,stage):
    for attempt in range(4):
        try:
            if stage=="market":
                _,b,options,*_=raw(start)
                print("market",start,len(options),flush=True)
            else:
                acquire(start)
            return
        except psycopg2.OperationalError:
            if attempt==3:
                raise
            time.sleep(2+attempt)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=["market","taq","coverage"])
    parser.add_argument("--start")
    parser.add_argument("--workers",type=int,choices=[1,2,3],default=3)
    args=parser.parse_args()
    if args.stage=="coverage":
        print(coverage().groupby(["adv_band","cap_band","names"]).formed.sum())
    else:
        selected=[args.start] if args.start else starts()
        with ThreadPoolExecutor(args.workers) as t:
            list(t.map(lambda start:run(start,args.stage),selected))
