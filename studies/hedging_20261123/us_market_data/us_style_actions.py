"""Independently verified input exceptions for the frozen 2022 style books."""
from functools import lru_cache

import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_joint_data_close import cross_evidence
from us_option_pilot import cached
from us_market_data.us_style_pool import CACHE, GROUPS, starts
from us_market_data.us_style_data import dates_for, load, raw

# Data owner notices. Each reduction is USD per share and leaves 100 common shares deliverable.
ACTIONS={
    ("2022-02-01","SIRI"):("2022-02-10","2022-02-25",.25,"50019"),
    ("2022-02-01","APAM"):("2022-02-11","2022-02-28",.72,"50011"),
    ("2022-05-02","SIGA"):("2022-05-16","2022-06-02",.45,"50376"),
    ("2022-07-01","DK"):("2022-07-11","2022-07-20",.20,"50645"),
    ("2022-11-01","CVI"):("2022-11-10","2022-11-21",1.,"51281"),
    ("2022-12-01","AMR"):("2022-12-14","2023-01-03",5.,"51351"),
    ("2022-09-01","EOG"):("2022-09-14","2022-09-29",1.50,"50835"),
}


@lru_cache
def spy_close():
    start,d,ticker="2022-02-01","2022-02-03","SPY"
    _,_,_,_,funds,market,_=raw(start)
    pid=int(funds.set_index("ticker").loc[ticker,"permno"])
    cr=market.loc[market.date.eq(d)&market.permno.eq(pid)].iloc[0]
    root=CACHE/"crossed"
    result=cross_evidence(d,ticker,pid,cr,root,"ETF")
    # Independent OptionMetrics underlying close for the dated ETF CUSIP.
    quote=cached("spy_mark","""WITH names AS (
        SELECT DISTINCT ON (secid) secid,cusip FROM optionm_all.secnmd
        WHERE effect_date<=%s ORDER BY secid,effect_date DESC)
        SELECT n.secid,n.cusip,p.date,p.close FROM names n JOIN optionm_all.secprd2022 p USING(secid)
        WHERE n.cusip=%s AND p.date=%s ORDER BY n.secid""",(d,str(cr.cusip),d),root)
    marked=(len(quote)==1 and quote.close.iloc[0]>0 and cr.dlyclose>0 and
            np.isclose(quote.close.iloc[0],cr.dlyclose,atol=.01,rtol=0))
    result["same_independent_mark"]=bool(marked)
    result["cross_mark"]=float(cr.dlyclose) if marked else np.nan
    return result


def strike_path(z,opening,options,om,stock):
    """Compare every contract term and every date against the OCC and CRSP cash trail."""
    days=z.dates.strftime("%Y-%m-%d")
    b=opening.loc[z.names]
    def daily(field):
        q=options.pivot(index="date",columns="optionid",values=field).reindex(index=days,columns=b.optionid)
        q.columns=z.names
        q.index=z.dates
        return q
    expected=pd.DataFrame(np.tile(z.strike.to_numpy(),(len(days),1)),index=z.dates,columns=z.names)
    notes=[]
    for member in b.itertuples():
        key=(z.start,member.ticker)
        if key not in ACTIONS:
            continue
        ex,pay,amount,notice=ACTIONS[key]
        p=int(member.permno)
        cash=z.distributions.loc[z.distributions.asset.eq(p)&z.distributions.distype.eq("SD")]
        assert len(cash)==1 and cash.iloc[0].pay_date==pd.Timestamp(pay) and cash.iloc[0].ex_date==pd.Timestamp(ex)
        assert cash.iloc[0].dispaymenttype=="USD" and np.isclose(cash.iloc[0].amount,amount)
        factor=stock.loc[stock.permno.eq(p)&stock.date.isin(days),"dlycumfacpr"]
        om_factor=om.loc[om.secid.eq(member.secid)&om.date.isin(days),"cfadj"]
        assert len(factor)==len(om_factor)==11 and factor.nunique()==om_factor.nunique()==1
        expected.loc[ex:,p]-=amount
        notes.append("OCC_"+notice)
    actual=daily("strike_price").div(1000)
    fixed=(daily("secid").eq(b.secid) & actual.sub(expected).abs().lt(1e-8) &
           daily("exdate").eq(b.exdate) & daily("contract_size").eq(100) & daily("cp_flag").eq("C") &
           daily("ss_flag").isin([0,"0"]))
    return actual,notes,bool(np.asarray(fixed).all())


def load_reconciled(start,n,adv_band="high",cap_band="large"):
    """Primary load() is unchanged. Read reconciled_ready, fallback_daily and status on return."""
    z=load(start,n,adv_band,cap_band)
    z.primary_status=z.status
    z.reconciled_ready=False
    z.reconciled_notes=[]
    z.fallback_daily=not z.history_complete
    if len(z.names)!=n:
        return z
    pool,_,options,om,funds,stock,_=raw(z.start)
    pids=z.names+z.etf_permno.to_list()
    assets=z.names+z.funds
    bid=pd.concat([z.stock_bid,z.etf_bid],axis=1)
    ask=pd.concat([z.stock_ask,z.etf_ask],axis=1)
    z.tradeable=bid.gt(0)&ask.ge(bid)
    z.crossed_marks=pd.DataFrame(0.,index=z.dates,columns=assets)
    q=stock[stock.permno.isin(pids)]
    past=[q.pivot(index="date",columns="permno",values=field).reindex(columns=pids) for field in ("dlybid","dlyask")]
    qb,qa=past
    previous=((qa-qb)/(qa+qb)).where(qb.gt(0)&qa.ge(qb)).ffill()
    z.half_forecast=previous.loc[z.dates.strftime("%Y-%m-%d")].set_axis(z.dates).set_axis(assets,axis=1)
    z.block_unknown_capacity=True
    z.strike_path,notes,all_terms=strike_path(z,pool,options,om,stock)
    issues={s for s in z.market_status.split("|") if s!="complete"}
    if all_terms and "contract_or_row" in issues:
        assert notes
        issues.remove("contract_or_row")
        z.reconciled_notes+=notes
    if "etf_quote_activity" in issues and z.start=="2022-02-01":
        d=pd.Timestamp("2022-02-03")
        broken=~z.tradeable[z.funds]
        assert broken.sum().sum()==1 and broken.loc[d,"SPY"]
        etf=q.loc[q.permno.isin(z.etf_permno.to_list())&q.date.isin(z.dates.strftime("%Y-%m-%d"))]
        proof=spy_close()
        if (len(etf)==22 and etf.tradingstatusflg.eq("A").all() and etf.dlyvol.gt(0).all() and
            proof["taq_matches_crsp_both_sides"] and proof["status"]=="latest_nbbo_crossed" and
            proof["states"]==1 and proof["regular_quote"] and proof["positive_sizes"] and
            0<=proof["age_sec"]<=60 and proof["same_independent_mark"]):
            z.crossed_marks.loc[d,"SPY"]=proof["cross_mark"]
            z.etf_mid.loc[d,"SPY"]=proof["cross_mark"]
            issues.remove("etf_quote_activity")
            z.reconciled_notes.append("SPY_rejected_order_independent_close_mark")
    if not issues and all_terms:
        assert (z.tradeable|z.crossed_marks.gt(0)).all().all()
        assert np.isfinite(z.half_forecast).all().all() and z.half_forecast.ge(0).all().all()
        z.reconciled_ready=True
        if z.fallback_daily:
            z.reconciled_notes.append("history_incomplete_daily_fallback")
    z.status="|".join(sorted(issues)) if issues else "complete"
    return z


def audit():
    records=[]
    for start in starts():
        for adv,cap in GROUPS:
            for n in (50,100):
                z=load_reconciled(start,n,adv,cap)
                records.append(dict(start=start,adv_band=adv,cap_band=cap,names=n,primary_status=z.primary_status,
                    reconciled_status=z.status,reconciled_ready=z.reconciled_ready,
                    fallback_daily=z.reconciled_ready and z.fallback_daily,notes="|".join(z.reconciled_notes)))
    pd.DataFrame(records).to_csv(HERE/"us_style_reconciled_coverage.csv",index=False)


if __name__=="__main__":
    audit()
