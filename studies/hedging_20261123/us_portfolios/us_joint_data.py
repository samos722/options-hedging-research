"""WRDS data and strictly dated signals only. No strategy outcomes are computed."""
from argparse import ArgumentParser
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from provider_audit import OUT
from split_policy import HERE
from us_option_pilot import cached, fetch_book, ROOT as JUNE
from us_market_data.us_preclose import build_signals

CACHE = OUT/"us_joint_data_2024"
FUNDS = ["SPY","QQQ"]
EARLY = {"2024-07-03","2024-11-29","2024-12-24"}


@lru_cache
def market_days():
    frame = cached("calendar","SELECT date FROM crsp.dsi WHERE date BETWEEN %s AND %s ORDER BY date",
                   ("2023-05-01","2024-12-31"),CACHE)
    return list(frame.date)


def starts():
    return [next(d for d in market_days() if d.startswith(f"2024-{m:02d}")) for m in range(1,13)]


def dates_for(start):
    days = market_days()
    assert start in starts()
    j = days.index(start)
    return days[j:j+11],days[j-119:j+1]


@lru_cache(maxsize=12)
def raw(start):
    dates,hist = dates_for(start)
    root = CACHE/start
    pool,book,opt,original,om = fetch_book(start,dates[-1],JUNE if start=="2024-06-03" else root)
    funds,data,ex = asset_records(start,dates,hist,book,root,original)
    return pool,book,opt,om,funds,data,ex


def asset_records(start,dates,hist,book,root,original=None,fund_names=None):
    fund_names = FUNDS if fund_names is None else list(fund_names)
    funds = cached("fund_identity","""SELECT ticker,permno,cusip,securitytype,securitysubtype FROM crsp.dsf_v2
        WHERE dlycaldt=%s AND ticker=ANY(%s) ORDER BY ticker""",(start,fund_names),root)
    assert sorted(funds.ticker)==sorted(fund_names) and funds.permno.is_unique
    fundids = [int(funds.set_index("ticker").loc[t,"permno"]) for t in fund_names]
    assert not set(fundids).intersection(book.permno)
    ids = book.permno.astype(int).tolist()+fundids
    data = cached("asset_quotes_history","""SELECT dlycaldt AS date,permno,ticker,cusip,dlybid,dlyask,
        dlyclose,dlyprc,dlyvol,dlyprcvol,dlyret,dlyretx,dlyprevdt,dlyretdurflg,dlyorddivamt,
        dlynonorddivamt,dlycumfacpr,tradingstatusflg FROM crsp.dsf_v2
        WHERE permno=ANY(%s) AND dlycaldt BETWEEN %s AND %s ORDER BY dlycaldt,permno""",
        (ids,hist[0],dates[-1]),root)
    ex = cached("distributions","""SELECT disexdt AS ex_date,dispaydt AS pay_date,permno,disseqnbr,
        disdivamt AS amount,dispaymenttype,distype FROM crsp.stkdistributions
        WHERE permno=ANY(%s) AND disexdt BETWEEN %s AND %s AND disdivamt IS NOT NULL
        ORDER BY disexdt,permno,disseqnbr""",(ids,start,dates[-1]),root)
    assert not data.duplicated(["permno","date"]).any()
    if original is not None:
        old = original.set_index(["date","permno"]).sort_index()
        dup = data.loc[data.date.isin(dates)&data.permno.isin(book.permno)].set_index(["date","permno"]).sort_index()
        common = [c for c in old if c in dup]
        pd.testing.assert_frame_equal(old[common],dup[common],check_dtype=False)
    return funds,data,ex


def fetch_only(start):
    _,b,*_=raw(start)
    print("fetched",start,len(b),flush=True)


def load(start,n):
    """Return labeled stock columns in original draw order, then ETFs SPY, QQQ.

    Dates[k] is the execution date for signal_lag and signal_preclose. On k=0 both
    hold the common initial inventory delta. For k>0 no closing Greeks at k are used.
    Dollar volume is USD of CRSP price times reported shares, not tick turnover.
    """
    from us_portfolios.us_joint_data_taq import read_snapshot
    start = pd.Timestamp(start).strftime("%Y-%m-%d")
    if n not in (50,100):
        raise ValueError("Use a registered book size of 50 or 100")
    days, hist = dates_for(start)
    pool,book,opt,om,etfs,market,ex = raw(start)
    return panel(start,n,days,hist,pool,book,opt,om,etfs,market,ex,market_days(),EARLY,read_snapshot)


def panel(start,n,days,hist,pool,book,opt,om,etfs,market,ex,prior_days,early,read_snapshot,fund_names=None):
    """Build a labeled book from fixed names in caller-supplied order."""
    fund_names = list(FUNDS if fund_names is None else fund_names)
    idx = pd.DatetimeIndex(days)
    hidx = pd.DatetimeIndex(hist)
    b = book.iloc[:n]
    names=b.permno.astype(int).tolist()
    z=SimpleNamespace(start=start,dates=idx,names=names,funds=fund_names.copy(),issuer_pool=len(pool),requested=n,
                      development=(start=="2024-06-03"),regular_session=pd.Series([d not in early for d in days],index=idx),
                      status="insufficient_eligible_issuers",history_complete=False,preclose_ready=False)
    if len(names)<n:
        return z
    fundids=etfs.set_index("ticker").loc[fund_names].permno.astype(int).tolist()
    fmap=dict(zip(fundids,fund_names))
    assert etfs.securitysubtype.eq("ETF").all() and len(fundids)==len(set(fundids))==2
    if fund_names == FUNDS:
        assert fundids == [84398,86755]
    z.etf_permno=pd.Series(fundids,index=fund_names)
    z.optionid=pd.Series(b.optionid.astype(int).to_numpy(),index=names)
    z.strike=pd.Series(b.strike_price.to_numpy()/1000,index=names)
    z.expiry=pd.Series(pd.to_datetime(b.exdate).to_numpy(),index=names)
    z.tickers=pd.Series(b.ticker.to_numpy(),index=names)

    def asset(field,window=days):
        p=market.pivot(index="date",columns="permno",values=field).reindex(index=window,columns=names+fundids)
        p.index=pd.DatetimeIndex(p.index)
        return p.rename(columns=fmap)

    def option(field):
        p=opt.pivot(index="date",columns="optionid",values=field).reindex(index=days,columns=z.optionid.to_list())
        p.columns=names
        p.index=idx
        return p

    for field,suffix in [("dlybid","bid"),("dlyask","ask"),("dlyclose","close"),("dlyvol","volume"),
                         ("dlyprcvol","dollar_volume"),("dlyret","returns")]:
        panel=asset(field)
        setattr(z,"stock_"+suffix,panel[names])
        setattr(z,"etf_"+suffix,panel[fund_names])
    z.option_bid,z.option_ask,z.delta,z.gamma,z.iv = [option(f) for f in
        ["best_bid","best_offer","delta","gamma","impl_volatility"]]
    z.stock_mid=(z.stock_bid+z.stock_ask)/2
    z.etf_mid=(z.etf_bid+z.etf_ask)/2
    z.history_returns=asset("dlyret",hist)
    first=prior_days.index(hist[0])
    expected_previous=pd.Series(prior_days[first-1:first+119],index=hidx)
    one_session=asset("dlyprevdt",hist).eq(expected_previous,axis=0)
    z.history_returns=z.history_returns.where(one_session & np.isfinite(z.history_returns))
    z.history_dollar_volume=asset("dlyprcvol",hist)
    z.history_counts=z.history_returns.count()
    z.history_complete=bool(z.history_counts.eq(120).all())
    z.history_short_names=z.history_counts.loc[z.history_counts.lt(120)].to_dict()

    z.signal_lag=z.delta.where(z.delta.ge(0)&z.delta.le(1)).ffill().shift()
    z.signal_lag.iloc[0]=z.delta.iloc[0]
    z.signal_preclose=z.signal_lag.copy()
    z.stock_preclose_mid=pd.DataFrame(np.nan,index=idx,columns=names)
    z.etf_preclose_mid=pd.DataFrame(np.nan,index=idx,columns=fund_names)
    z.preclose_used=pd.DataFrame(False,index=idx,columns=names)
    stock_taq = read_snapshot(start)
    z.etf_preclose_ready = stock_taq is not None
    z.preclose_source = "joint_taq" if stock_taq is not None else "pending"
    if stock_taq is None and start=="2024-06-03":
        from us_market_data.us_preclose import identities, last_nbbo
        original_map = identities(book)
        records = []
        for d,mapping in original_map.groupby("date"):
            observations = last_nbbo(d,mapping)
            observations["mid"] = observations.mid.where(observations.eligible_quote)
            records.append(observations[["date","permno","mid"]])
        stock_taq = pd.concat(records,ignore_index=True)
        z.preclose_source = "previously_verified_june_stocks"
    if stock_taq is not None:
        z.preclose_ready=True
        pm=stock_taq.pivot(index="date",columns="permno",values="mid").reindex(index=days,columns=names+fundids)
        pm.index=idx
        z.stock_preclose_mid=pm[names]
        z.etf_preclose_mid=pm[fundids].rename(columns=fmap)
        _,z.signal_preclose,z.preclose_used,_=build_signals(z.delta,z.gamma,z.stock_close,z.stock_preclose_mid,
                                                            z.stock_preclose_mid.notna())
        z.signal_preclose.iloc[0]=z.delta.iloc[0]

    reasons=[]
    z.issue_counts={}
    def check(label,valid):
        mask=np.asarray(valid,dtype=bool)
        z.issue_counts[label]=int((~mask).sum())
        if not mask.all():
            reasons.append(label)
    compare_section=option("secid").eq(pd.Series(b.secid.to_numpy(),index=names)) & option("contract_size").eq(100)
    cp=option("cp_flag").eq("C") & option("ss_flag").isin([0,"0"])
    fixed=option("strike_price").eq(pd.Series(b.strike_price.to_numpy(),index=names))&option("exdate").eq(pd.Series(b.exdate.to_numpy(),index=names))
    check("contract_or_row",compare_section&cp&fixed)
    check("option_quote",np.isfinite(z.option_bid)&np.isfinite(z.option_ask)&z.option_bid.ge(0)&
          z.option_ask.gt(0)&z.option_ask.ge(z.option_bid))
    check("initial_delta",z.delta.iloc[0].between(0,1))
    for cols,label in [(names,"stock"),(fund_names,"etf")]:
        bid,ask=asset("dlybid")[cols],asset("dlyask")[cols]
        check(label+"_quote_activity",np.isfinite(bid)&np.isfinite(ask)&bid.gt(0)&ask.ge(bid)&
              asset("dlyvol")[cols].gt(0)&asset("tradingstatusflg")[cols].eq("A"))
        fac=asset("dlycumfacpr")[cols]
        check(label+"_factor_missing",np.isfinite(fac)&fac.gt(0))
        check(label+"_factor_change",fac.diff().iloc[1:].eq(0))
    daily_div=(asset("dlyorddivamt").fillna(0)+asset("dlynonorddivamt").fillna(0)).where(asset("dlyclose").notna())
    z.stock_div=daily_div[names]
    z.etf_div=daily_div[fund_names]
    implied=(asset("dlyret")-asset("dlyretx"))*asset("dlyclose").shift()
    err=(implied-daily_div).abs().iloc[1:]
    check("stock_distribution_check",err[names].lt(.001))
    # Returns are reported to finite precision; allow price-scaled rounding for
    # expensive ETF shares, while checking their actual cash entries separately.
    check("etf_distribution_check",err[fund_names].lt(.001))
    e=ex.loc[ex.permno.isin(names+fundids)&ex.amount.ne(0)].copy()
    e["asset"]=[fmap.get(p,int(p)) for p in e.permno]
    e[["ex_date","pay_date"]]=e[["ex_date","pay_date"]].apply(pd.to_datetime)
    z.distributions=e[["asset","ex_date","pay_date","amount","distype","dispaymenttype"]].reset_index(drop=True)
    check("unverified_payment",e.pay_date.notna()&e.pay_date.ge(e.ex_date)&e.dispaymenttype.eq("USD"))
    summ=e.groupby(["ex_date","asset"]).amount.sum().unstack() if len(e) else pd.DataFrame()
    totals=summ.reindex(index=idx,columns=names+fund_names).fillna(0)
    check("cash_distribution_mismatch",np.isclose(totals.iloc[1:],daily_div.iloc[1:],atol=1e-7,rtol=0))
    z.market_status="|".join(reasons) if reasons else "complete"
    if not z.history_complete:
        reasons.append("history_incomplete")
    z.status="|".join(reasons) if reasons else "complete"
    z.om_stock_close=om.pivot(index="date",columns="secid",values="close").reindex(index=days,columns=b.secid)
    z.om_stock_close.index=idx
    z.om_stock_close.columns=names
    return z


def audit():
    coverage=[]
    short=[]
    for start in starts():
        for n in [50,100]:
            z=load(start,n)
            row=dict(start=start,names=n,development=z.development,issuer_pool=z.issuer_pool,status=z.status)
            if len(z.names)!=n:
                coverage.append(row)
                continue
            days=z.dates[1:][z.regular_session.iloc[1:].to_numpy()]
            mid=z.stock_preclose_mid.loc[days]
            ef=z.etf_preclose_mid.loc[days]
            cross=(z.om_stock_close-z.stock_close).abs().stack()
            pricevol=z.stock_close*z.stock_volume
            eqdiff=(pricevol-z.stock_dollar_volume).abs().stack()
            row.update(market_status=z.market_status,history_complete=z.history_complete,
                history_short_stock_count=int((z.history_counts[z.names]<120).sum()),
                min_stock_history=int(z.history_counts[z.names].min()),min_etf_history=int(z.history_counts[FUNDS].min()),
                option_quotes=int((z.option_bid.ge(0)&z.option_ask.gt(0)&z.option_ask.ge(z.option_bid)).sum().sum()),
                initial_iv_missing=int((~z.iv.iloc[0].gt(0)).sum()),etf_close_bid_ask_pairs=int((z.etf_bid.gt(0)&z.etf_ask.ge(z.etf_bid)).sum().sum()),
                stock_close_crosscheck_pairs=len(cross),stock_close_crosscheck_over_cent=int((cross>.010001).sum()),
                stock_close_crosscheck_max_usd=cross.max() if len(cross) else np.nan,
                close_times_volume_vs_price_volume_max_usd=eqdiff.max(),distribution_components=len(z.distributions),
                preclose_ready=z.preclose_ready,etf_preclose_ready=z.etf_preclose_ready,preclose_source=z.preclose_source,
                regular_trade_days=len(days),early_close_days=10-len(days),stock_preclose_expected=len(days)*n,
                stock_preclose_bidask=mid.count().sum(),preclose_proxy_updates=z.preclose_used.loc[days].sum().sum(),
                etf_preclose_expected=len(days)*2,etf_preclose_bidask=ef.count().sum())
            from us_portfolios.us_joint_data_taq import read_snapshot
            tape=read_snapshot(start)
            if tape is not None:
                for label,ids in [("stock",z.names),("etf",z.etf_permno.tolist())]:
                    obs=tape.loc[tape.permno.isin(ids)]
                    age=obs.loc[obs.mid.notna(),"age_sec"]
                    row.update({label+"_primary_map":int(obs.strict_map.sum()),
                                label+"_verified_map":int(obs.verified_map.sum()),
                                label+"_nbbo_age_median_sec":age.median(),
                                label+"_nbbo_age_max_sec":age.max()})
                    assert age.between(0,60).all()
            row.update({"invalid_"+key:value for key,value in z.issue_counts.items()})
            coverage.append(row)
            for permno,count in z.history_short_names.items():
                short.append(dict(start=start,names=n,permno=int(permno),ticker=z.tickers.loc[permno],valid_days=count))
    if short:
        h=pd.DataFrame(short)
        ids=sorted(h.permno.unique().astype(int).tolist())
        born=cached("short_history_first_date","""SELECT permno,min(dlycaldt) AS first_crsp_date FROM crsp.dsf_v2
            WHERE permno=ANY(%s) GROUP BY permno ORDER BY permno""",(ids,),CACHE)
        h=h.merge(born,on="permno",validate="many_to_one")
        h["reason"]=["first_crsp_date_within_120_day_window" if born>=dates_for(start)[1][0]
                     else "missing_or_multisession_return" for start,born in zip(h.start,h.first_crsp_date)]
        h.to_csv(CACHE/"history_shortfalls.csv",index=False)
    pd.DataFrame(coverage).to_csv(HERE/"us_joint_data_coverage.csv",index=False)
    return pd.DataFrame(coverage)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if args.audit:
        print(audit()[["start","names","status","stock_preclose_bidask","etf_preclose_bidask"]].to_string(index=False))
    else:
        for s in starts():
            fetch_only(s)
