"""Dated US issuer pools, China-matched sleeves and opening capacity diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from provider_audit import OUT
from size_execution import matched_groups
from split_policy import HERE
from us_portfolios.us_joint_data import raw as old_raw, starts as old_starts
from us_option_pilot import cached

CACHE = OUT/"us_style_2022"
GROUPS = (("high","large"),("high","small"),("low","large"),("low","small"))


@lru_cache
def market_days():
    frame = cached("calendar","SELECT date FROM crsp.dsi WHERE date BETWEEN %s AND %s ORDER BY date",
                   ("2021-05-01","2022-12-31"),CACHE)
    return list(frame.date)


def starts():
    return [next(d for d in market_days() if d.startswith(f"2022-{m:02d}")) for m in range(1,13)]


def dates_for(start):
    days = market_days()
    if start not in starts():
        raise ValueError("Not a registered 2022 monthly start")
    j = days.index(start)
    return days[j:j+11],days[j-119:j+1]


ELIGIBLE = """WITH names AS (
    SELECT DISTINCT ON (secid) secid,cusip FROM optionm_all.secnmd
    WHERE effect_date<=%s ORDER BY secid,effect_date DESC),
linked AS (SELECT cusip,min(secid) secid FROM names WHERE cusip<>'' GROUP BY cusip HAVING count(*)=1),
underlying AS (SELECT s.permno,s.permco,s.dlycap,l.secid,s.ticker,s.dlyclose,s.dlybid,s.dlyask,s.dlyvol
    FROM crsp.dsf_v2 s JOIN linked l ON l.cusip=s.cusip
    WHERE s.dlycaldt=%s AND s.sharetype='NS' AND s.securitytype='EQTY'
    AND s.securitysubtype='COM' AND s.usincflg='Y' AND s.issuertype IN ('CORP','ACOR')
    AND s.primaryexch IN ('N','A','Q') AND s.conditionaltype='RW' AND s.tradingstatusflg='A'
    AND s.dlyclose BETWEEN 3 AND 2000 AND s.dlycap>0 AND s.dlybid>0 AND s.dlyask>=s.dlybid AND s.dlyvol>0),
calls AS (SELECT DISTINCT ON (u.permno) u.*,o.optionid,o.exdate,o.strike_price,o.delta,o.gamma,
    o.best_bid,o.best_offer,o.open_interest,o.volume,o.impl_volatility,
    (o.best_offer-o.best_bid)/(.5*(o.best_offer+o.best_bid)) rel_spread
    FROM underlying u JOIN optionm_all.opprcd2022 o USING(secid)
    WHERE o.date=%s AND o.exdate-o.date BETWEEN 30 AND 60 AND o.cp_flag='C'
    AND o.contract_size=100 AND o.ss_flag='0' AND o.open_interest>=10 AND o.delta BETWEEN .30 AND .70
    AND o.gamma>0 AND o.impl_volatility>0 AND o.best_bid>0 AND o.best_offer>=o.best_bid
    AND (o.best_offer-o.best_bid)<=.60*.5*(o.best_offer+o.best_bid)
    ORDER BY u.permno,abs(o.delta-.5),abs((o.exdate-o.date)-45),
    (o.best_offer-o.best_bid)/(.5*(o.best_offer+o.best_bid)),o.optionid)
SELECT DISTINCT ON (permco) * FROM calls ORDER BY permco,dlycap DESC,permno"""


@lru_cache(maxsize=24)
def opening(start):
    if start.startswith("2024"):
        from us_portfolios.us_joint_data import dates_for as old_dates
        pool = old_raw(start)[0].copy()
        hist=old_dates(start)[1]
    else:
        pool=cached("eligible",ELIGIBLE,(start,start,start),CACHE/start)
        hist=dates_for(start)[1]
    pool=pool.sort_values("permno").reset_index(drop=True)
    for col in ("permco","permno","secid","optionid"):
        assert pool[col].is_unique
    adv=cached("adv20","""SELECT permno,count(*) AS observed,avg(dlyprcvol) AS adv
        FROM crsp.dsf_v2 WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s AND dlyprcvol>0
        GROUP BY permno ORDER BY permno""",(pool.permno.astype(int).tolist(),hist[-20],start),CACHE/start)
    pool=pool.merge(adv,on="permno",how="left",validate="one_to_one").set_index("permno",drop=False)
    pool["adv"]=pool.adv.where(pool.observed.eq(20))
    return pool


def groups(start):
    pool=opening(start)
    return {(a,c,n):idx for a,c,n,idx in matched_groups(pool.adv,pool.dlycap,pd.Timestamp(start))}


def capacity(start):
    pool=opening(start)
    valid=pool.dropna(subset=["adv","dlycap"]).sort_values("adv",kind="stable")
    bins=np.array_split(np.arange(len(valid)),10)
    rows=[]
    for (adv,cap,n), names in groups(start).items():
        offset=5 if adv=="high" else 0
        counts=[len(bins[j])//2 for j in range(offset,offset+5)]
        row=dict(start=start,adv_band=adv,cap_band=cap,names=n,original_issuers=len(pool),
                 adv_cap_complete=len(valid),sleeve_capacity="|".join(map(str,counts)),
                 min_sleeve=min(counts),required_each=n//5,formed=names is not None)
        if names is not None:
            assert len(names)==n and len(np.unique(names))==n
            p=pool.loc[names]
            row.update(median_adv_usd_mm=p.adv.median()/1e6,min_adv_usd_mm=p.adv.min()/1e6,
                       median_security_cap_usd_bn=p.dlycap.median()/1e6,median_option_relative_spread=p.rel_spread.median())
            if "open_interest" in p:
                row.update(median_stock_relative_spread=((p.dlyask-p.dlybid)/((p.dlyask+p.dlybid)/2)).median(),
                    median_open_interest=p.open_interest.median(),max_one_lot_fraction_of_open_interest=1/p.open_interest.min(),
                    max_100_share_fraction_of_ADV=(100*p.dlyclose/p.adv).max(),median_opening_option_volume=p.volume.median(),
                    zero_opening_option_volume=int(p.volume.eq(0).sum()),min_DTE=(pd.to_datetime(p.exdate)-pd.Timestamp(start)).dt.days.min(),
                    max_DTE=(pd.to_datetime(p.exdate)-pd.Timestamp(start)).dt.days.max())
        rows.append(row)
    print("pool",start,len(pool),len(valid),[len(b)//2 for b in bins],flush=True)
    return rows


if __name__=="__main__":
    from us_portfolios.us_joint_data import market_days as old_calendar
    old_calendar()
    market_days()
    with ThreadPoolExecutor(3) as thread:
        records=[r for rows in thread.map(capacity,starts()+old_starts()) for r in rows]
    pd.DataFrame(records).to_csv(HERE/"us_style_capacity.csv",index=False)
