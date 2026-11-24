"""Construct dated 15:45 stock/ETF NBBO observations without computing portfolio outcomes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

import numpy as np
import pandas as pd
import psycopg2

from us_portfolios.us_joint_data import CACHE, FUNDS, EARLY, dates_for, starts, raw
from us_option_pilot import cached
from us_market_data.us_preclose import LINK, ROOT as PREVIOUS


def read_snapshot(start, base=CACHE):
    path = base/start/"preclose.csv"
    meta = path.with_suffix(".json")
    if not meta.exists():
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(meta.read_text())["sha256"]:
        raise ValueError("Invalid TAQ data cache")
    return pd.read_csv(path)


def latest(date, mapping, root):
    tag = pd.Timestamp(date).strftime("%Y%m%d")
    roots = sorted(mapping.loc[mapping.verified_map,"symbol_15"].dropna().unique())
    sql = f"""WITH recent AS (
      SELECT sym_root,time_m,time_m_nano,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
        trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
        dense_rank() OVER (PARTITION BY sym_root ORDER BY time_m DESC,time_m_nano DESC NULLS FIRST) AS r
      FROM taqm_{tag[:4]}.complete_nbbo_{tag}
      WHERE sym_root=ANY(%s) AND sym_suffix IS NULL AND time_m >= '15:44:00' AND
        (time_m < '15:45:00' OR (time_m='15:45:00' AND time_m_nano=0)))
      SELECT sym_root,max(time_m) time_m,max(time_m_nano) time_m_nano,min(best_bid) bid,min(best_ask) ask,
        min(best_bidsizeshares) bid_size,min(best_asksizeshares) ask_size,min(qu_cond) qu_cond,
        min(nbbo_qu_cond) nbbo_qu_cond,min(qu_source) qu_source,min(natbbo_ind) natbbo_ind,
        count(*) records,count(distinct row(best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
          qu_cond,nbbo_qu_cond,qu_source,natbbo_ind)) states
      FROM recent WHERE r=1 GROUP BY sym_root ORDER BY sym_root"""
    # The April 2025 stress sample exceeds two minutes even for a one-minute slice.
    timeout=600 if tag.startswith("2025") else (240 if tag.startswith("2022") else 120)
    return cached("nbbo_"+tag,sql,(roots,),root,timeout_seconds=timeout)


def obtain(start):
    if read_snapshot(start) is not None:
        return
    dates,_ = dates_for(start)
    _,book,_,_,funds,dc,_ = raw(start)
    collect(start,dates,book,funds,dc,CACHE,EARLY)


def collect(start,dates,book,funds,dc,base,early,complete_grid=False,quote_reader=latest):
    """Get at most one terminal quote-state per symbol per regular decision day."""
    root = base/start/"taq"
    ids = book.permno.astype(int).tolist()+funds.permno.astype(int).tolist()
    links = cached("link",LINK,(dates[1],dates[-1],ids),root)
    links["ambiguous"] = links.duplicated(["permno","date"],keep=False)
    links = links.drop_duplicates(["permno","date"])
    result=[]
    for dt in dates[1:]:
        if dt in early:
            continue
        tag=dt.replace("-","")
        idsday = dc.loc[dc.date.eq(dt)&dc.permno.isin(ids),["permno","date","ticker","cusip"]].copy()
        master = cached("master_"+tag,f"""SELECT date,symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag
            FROM taqm_{tag[:4]}.mastm_{tag} WHERE left(cusip,8)=ANY(%s) ORDER BY symbol_15""",
            (idsday.cusip.dropna().tolist(),),root)
        master["cusip8"] = master.cusip.str[:8]
        master["unique_master"] = ~(master.cusip8.duplicated(keep=False)|master.symbol_15.duplicated(keep=False))
        day = idsday.merge(master.drop_duplicates("cusip8"),left_on=["date","cusip"],right_on=["date","cusip8"],
                           how="left",suffixes=["","_taq"],validate="many_to_one")
        day = day.merge(links,how="left",on=["date","permno"],suffixes=["","_link"],validate="one_to_one")
        has = day.sym_root.notna()
        types = np.where(day.permno.isin(funds.permno),"ETF","A")
        master_ok = (day.unique_master.eq(True)&day.ticker.eq(day.symbol_15)&day.ticker.eq(day.cta_symbol)&
            day.ticker.str.fullmatch("[A-Z]+") & day.sec_type.eq(types)&day.test_symbol_flag.eq("N")&
            day.cusip_taq.str.len().eq(9)&~day.cusip.duplicated(keep=False))
        linked = (has & day.ambiguous.eq(False)&day.sym_root.eq(day.symbol_15)&day.sym_suffix.fillna("").eq("")&
                  day.cusip.eq(day.ncusip)&day.ticker.eq(day.ticker_link))
        day["strict_map"]=master_ok & linked
        day["verified_map"]=master_ok & (linked|~has)
        qt=quote_reader(dt,day,root)
        if start=="2024-06-03":
            old=pd.read_csv(PREVIOUS/f"nbbo_{tag}.csv").set_index("sym_root").sort_index()
            assert old.index.isin(qt.sym_root).all()
            same=qt.set_index("sym_root").loc[old.index]
            pd.testing.assert_frame_equal(old,same[old.columns],check_dtype=False)
        day=day.merge(qt,how="left",left_on="symbol_15",right_on="sym_root",suffixes=["_link",""])
        day["age_sec"]=(pd.Timedelta(hours=15,minutes=45)-pd.to_timedelta(day.time_m)).dt.total_seconds()-day.time_m_nano*1e-9
        mid=(day.bid+day.ask)/2
        valid=(day.verified_map & day.states.eq(1)&day.age_sec.between(0,60)&
               day.qu_cond.fillna("").eq("R")&day.nbbo_qu_cond.fillna("").isin(["","R","RR"])&
               day.bid.gt(0)&day.ask.ge(day.bid)&day.bid_size.gt(0)&day.ask_size.gt(0)&
               (day.ask-day.bid).div(mid).le(.02))
        day["mid"] = mid.where(valid)
        result.append(day[["date","permno","strict_map","verified_map","age_sec","mid"]])
    out = pd.concat(result,ignore_index=True)
    assert not out.duplicated(["date","permno"]).any()
    if complete_grid:
        # Missing CRSP identity or delisting leaves an explicit ineligible asset-day.
        grid=pd.MultiIndex.from_product(([d for d in dates[1:] if d not in early],ids),names=["date","permno"])
        out=out.set_index(["date","permno"]).reindex(grid).reset_index()
        for col in ("strict_map","verified_map"):
            out[col]=out[col].eq(True)
    path=base/start/"preclose.csv"
    out.to_csv(path,index=False)
    meta=path.with_suffix(".json")
    stage=meta.with_suffix(".tmp")
    stage.write_text(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     rows=len(out),regular_days=len(result)),indent=2))
    stage.replace(meta)
    print("TAQ",start,len(out),out.mid.notna().sum(),flush=True)


def retry(start):
    for attempt in range(4):
        try:
            obtain(start)
            return
        except psycopg2.OperationalError:
            if attempt==3:
                raise
            time.sleep(1+attempt)


if __name__=="__main__":
    order=starts()
    with ThreadPoolExecutor(3) as e:
        for _ in e.map(retry,[order[5]]+order[:5]+order[6:]):
            pass
