"""First-stage, pre-P&L eligibility and sizing for nonoverlapping US ten-session windows."""
from argparse import ArgumentParser
from functools import lru_cache
from time import sleep

import numpy as np
import pandas as pd
import psycopg2

from provider_audit import OUT
from size_execution import matched_groups
from split_policy import HERE
from us_portfolios.us_capacity_sizing import lots_for
from us_option_pilot import cached
from us_market_data.us_style_pool import ELIGIBLE

CACHE=OUT/"us_long_tail"
YEARS=(2013,2014,2015,2016,2017,2018,2019,2020,2021,2023,2025)


@lru_cache
def calendar(year):
    if year not in YEARS:
        raise ValueError(year)
    root=CACHE/str(year)
    span=(f"{year-1}-05-01",f"{year}-12-31")
    q=cached("ciz_calendar","""SELECT DISTINCT caldt AS date FROM crsp.metaexchangecalendar
        WHERE caldt BETWEEN %s AND %s AND tradingflg='Y' ORDER BY date""",span,root)
    spy=cached("spy_calendar","""SELECT dlycaldt AS date FROM crsp.dsf_v2 WHERE permno=84398
        AND dlycaldt BETWEEN %s AND %s AND ticker='SPY' AND dlyvol>0 ORDER BY date""",span,root)
    assert q.date.is_unique and q.date.is_monotonic_increasing and q.date.tolist()==spy.date.tolist()
    assert q.date.str.startswith(str(year)).sum()>=245
    return list(q.date)


def starts(year):
    days=[d for d in calendar(year) if d.startswith(str(year))]
    return days[:len(days)-10:10]


def dates_for(start):
    year=int(start[:4])
    days=calendar(year)
    if start not in starts(year):
        raise ValueError(start)
    j=days.index(start)
    return days[j:j+11],days[j-119:j+1]


@lru_cache
def source_limits(year):
    if year not in YEARS:
        raise ValueError(year)
    meta=cached("option_date_range",f"""SELECT 'option' AS source,min(date) AS first,max(date) AS last
        FROM optionm_all.opprcd{year} UNION ALL SELECT 'underlying',min(date),max(date)
        FROM optionm_all.secprd{year} ORDER BY source""",(),CACHE/str(year))
    assert set(meta.source)=={"option","underlying"} and meta.source.is_unique
    return meta["first"].max(),meta["last"].min()


@lru_cache(maxsize=2)
def opening(start):
    dates,hist=dates_for(start)
    year=int(start[:4]); prev=hist[-2]; prior_year=int(prev[:4])
    root=CACHE/str(year)/start
    p=cached("eligible",ELIGIBLE.replace("opprcd2022",f"opprcd{year}"),(start,start,start),root)
    p=p.sort_values("permno").set_index("permno",drop=False)
    assert all(p[k].is_unique for k in ("permco","permno","secid","optionid"))
    if p.empty:
        return p,dict(raw_eligible=0,prior_matching_oi=0,eligible_adv_and_oi=0)
    previous=cached("prior_oi",f"""SELECT optionid,secid,date,exdate,strike_price,cp_flag,ss_flag,
        contract_size,open_interest FROM optionm_all.opprcd{prior_year}
        WHERE date=%s AND optionid=ANY(%s) ORDER BY optionid""",
        (prev,p.optionid.astype(int).tolist()),root)
    assert previous.optionid.is_unique
    q=previous.set_index("optionid").reindex(p.optionid)
    q.index=p.index
    valid=(q.date.eq(prev)&q.secid.eq(p.secid)&q.exdate.eq(p.exdate)&q.strike_price.eq(p.strike_price)&
           q.cp_flag.eq("C")&q.ss_flag.isin([0,"0"])&q.contract_size.eq(100)&q.open_interest.ge(10))
    available=p.loc[valid].copy()
    available["prior_oi"]=q.open_interest[valid]
    if available.empty:
        return available,dict(raw_eligible=len(p),prior_matching_oi=0,eligible_adv_and_oi=0)
    adv=cached("adv20","""SELECT permno,count(*) AS observed,avg(dlyprcvol) AS adv
        FROM crsp.dsf_v2 WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s AND dlyprcvol>0
        GROUP BY permno ORDER BY permno""",
        (available.permno.astype(int).tolist(),hist[-20],start),root).set_index("permno")
    assert adv.index.is_unique
    available["adv"]=adv.adv.where(adv.observed.eq(20))
    available=available.dropna(subset=["adv"])
    return available,dict(raw_eligible=len(p),prior_matching_oi=int(valid.sum()),eligible_adv_and_oi=len(available))


def draws(start,p):
    if p.empty:
        return {50:None,100:None}
    return {n:ids for a,c,n,ids in matched_groups(p.adv,p.dlycap,pd.Timestamp(start)) if (a,c)==("high","large")}


def capacities(start):
    p,counts=opening(start)
    first,last=source_limits(int(start[:4]))
    end=dates_for(start)[0][-1]
    out=[]
    for n,ids in draws(start,p).items():
        for policy,fraction in [("one_contract",None),("oi_10pct",.1),("oi_100pct",1.)]:
            row=dict(year=int(start[:4]),start=start,terminal=end,names=n,size_rule=policy,source_first=first,source_last=last,
                     horizon_within_source=first<=start<=end<=last,**counts)
            if ids is None:
                out.append(row|dict(status="outside_source_dates" if start<first or start>last else "insufficient_issuers"))
                continue
            b=p.loc[ids]
            unit=50*(b.dlybid+b.dlyask).to_numpy()
            lots,status=(np.ones(n),"formed") if fraction is None else lots_for(unit,b.prior_oi,fraction)
            row["status"]=status
            if lots is not None:
                assert len(np.unique(ids))==n and np.all(lots<=b.prior_oi)
                row.update(nominal_usd=unit@lots,contracts=int(lots.sum()),max_share_prior_oi=(lots/b.prior_oi).max(),
                    exceeds_same_day_oi=int((lots>b.open_interest).sum()),exceeds_same_day_volume=int((lots>b.volume).sum()),
                    effective_names=1/np.sum((unit*lots/(unit@lots))**2))
            out.append(row)
    return out


def main(year):
    rows=[]
    for s in starts(year):
        for attempt in range(3):
            try:
                rows.extend(capacities(s))
                break
            except psycopg2.OperationalError:
                if attempt==2:
                    raise
                sleep(2**attempt)
        print(year,s,rows[-1]["status"],flush=True)
    result=pd.DataFrame(rows)
    assert len(result)==len(starts(year))*6
    for _,r in result.groupby(["names","size_rule"]):
        assert (r.start.values[1:]==r.terminal.values[:-1]).all()
    dest=HERE/f"us_long_{year}_capacity.csv"
    staged=dest.with_suffix(".tmp")
    result.to_csv(staged,index=False)
    staged.replace(dest)
    print(result.groupby(["size_rule","names","status"]).size().to_string(),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("years",nargs="+",type=int,choices=YEARS)
    for value in parser.parse_args().years:
        main(value)
