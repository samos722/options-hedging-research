"""Four prespecified crossed CRSP closes. Return independent 16:00 TAQ NBBO observations."""
import numpy as np
import pandas as pd

from us_portfolios.us_joint_data import CACHE, raw
from us_option_pilot import cached
from us_market_data.us_preclose import LINK
from split_policy import HERE

TARGETS=[("2024-05-01","2024-05-15","SPGI"),("2024-10-01","2024-10-15","CPNG"),
         ("2024-12-02","2024-12-02","GEV"),("2024-12-02","2024-12-10","CHWY")]
ROOT=CACHE/"closing_checks"


def close_quotes():
    out=[]
    for start,d,ticker in TARGETS:
        _,book,_,_,_,market,_=raw(start)
        selected=book.loc[book.ticker.eq(ticker)]
        assert len(selected)==1
        pid=int(selected.permno.iloc[0])
        spot=market.loc[market.date.eq(d)&market.permno.eq(pid)]
        assert len(spot)==1
        cr=spot.iloc[0]
        out.append(cross_evidence(d,ticker,pid,cr,ROOT))
    return pd.DataFrame(out)


def cross_evidence(d,ticker,pid,cr,root,security_type="A"):
    """Verify a single dated crossed CRSP quote against the final regular NBBO."""
    crossed=cr.dlyask<cr.dlybid
    assert crossed and cr.ticker==ticker
    tag=d.replace("-","")
    master=cached(f"master_{tag}_{ticker}",f"""SELECT symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag
        FROM taqm_{tag[:4]}.mastm_{tag} WHERE left(cusip,8)=%s OR symbol_15=%s ORDER BY symbol_15""",
        (cr.cusip,ticker),root)
    safe=(len(master)==1 and master.cusip.astype(str).str[:8].eq(str(cr.cusip)).all() and
          master.symbol_15.eq(ticker).all() and master.cta_symbol.eq(ticker).all() and
          master.sec_type.eq(security_type).all() and master.test_symbol_flag.eq("N").all())
    link=cached(f"link_{tag}_{ticker}",LINK,(d,d,[pid]),root)
    link_ok=(len(link)==1 and link.ticker.eq(ticker).all() and link.sym_root.eq(ticker).all() and
             link.sym_suffix.isna().all() and link.ncusip.astype(str).eq(str(cr.cusip)).all())
    safe=bool(safe and (link_ok or link.empty))
    row=dict(date=pd.Timestamp(d),permno=pid,ticker=ticker,crsp_crossed=bool(crossed),
             mapping="master_and_link" if link_ok else "unique_master" if link.empty else "conflict",
             mapping_valid=safe,usable=False,bid=np.nan,ask=np.nan,quote_time_et=None,age_sec=np.nan,
             taq_crossed=False,taq_matches_crsp_both_sides=False,regular_quote=False,positive_sizes=False,
             records=0,states=0,qu_cond=None,nbbo_qu_cond=None,status="identity_unverified")
    if safe:
        sql=f"""WITH recent AS (
          SELECT time_m,time_m_nano,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
            trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
            dense_rank() over (order by time_m desc,time_m_nano desc nulls first) AS r
          FROM taqm_{tag[:4]}.complete_nbbo_{tag} WHERE sym_root=%s AND sym_suffix IS NULL AND
            time_m>='15:59:00' AND (time_m<'16:00:00' OR (time_m='16:00:00' AND time_m_nano=0)))
          SELECT max(time_m) time_m,max(time_m_nano) time_m_nano,min(best_bid) bid,min(best_ask) ask,
            min(best_bidsizeshares) bid_size,min(best_asksizeshares) ask_size,min(qu_cond) qu_cond,
            min(nbbo_qu_cond) nbbo_qu_cond,count(*) records,count(distinct row(best_bid,best_ask,
            best_bidsizeshares,best_asksizeshares,qu_cond,nbbo_qu_cond,qu_source,natbbo_ind)) states
          FROM recent WHERE r=1"""
        rr=cached(f"nbbo_{tag}_{ticker}",sql,(ticker,),root).iloc[0]
        row.update(status="no_quote",records=int(rr.records),states=int(rr.states))
        if rr.records and pd.notna(rr.time_m_nano):
            stamp=pd.Timestamp(d+" "+str(rr.time_m))+pd.Timedelta(int(rr.time_m_nano),unit="ns")
            age=(pd.Timestamp(d+" 16:00:00").value-stamp.value)/1e9
            nbbo="" if pd.isna(rr.nbbo_qu_cond) else str(rr.nbbo_qu_cond).strip()
            sc=str(rr.qu_cond).strip()
            eligible=(rr.states==1 and 0<=age<=60 and sc=="R" and nbbo in ["","R","RR"] and
                      rr.bid>0 and rr.ask>=rr.bid and rr.bid_size>0 and rr.ask_size>0 and
                      (rr.ask-rr.bid)/((rr.ask+rr.bid)/2)<=.02)
            row.update(quote_time_et=stamp.isoformat(timespec="nanoseconds").split("T")[1],
                       age_sec=age,qu_cond=sc,nbbo_qu_cond=nbbo,usable=bool(eligible),
                       taq_crossed=bool(rr.ask<rr.bid),
                       taq_matches_crsp_both_sides=bool(np.isclose(rr.bid,cr.dlybid,rtol=0,atol=1e-8) and
                                                        np.isclose(rr.ask,cr.dlyask,rtol=0,atol=1e-8)),
                       regular_quote=bool(sc=="R" and nbbo in ["","R","RR"]),
                       positive_sizes=bool(rr.bid_size>0 and rr.ask_size>0),
                       status="qualified" if eligible else "latest_nbbo_crossed" if rr.ask<rr.bid else "last_event_failed_checks")
            if eligible:
                row.update(bid=rr.bid,ask=rr.ask)
    return row


if __name__=="__main__":
    rows=close_quotes()
    rows.drop(columns=["bid","ask"]).to_csv(HERE/"us_joint_data_close.csv",index=False)
    print(rows[["date","ticker","quote_time_et","age_sec","usable","status"]].to_string(index=False))
