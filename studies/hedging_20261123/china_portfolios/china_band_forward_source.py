"""Extend only the fixed 5 Jan book by ten verified market sessions."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from china_market_data.china_forward_source import CACHE
from china_forward_source_external import BASE, PATHS, fetch
from china_market_data.china_forward_source_notices import filings
from china_forward_source_panel import load as original, tables
from china_market_data.china_forward_source_tape import frozen
from size_execution import FUNDS, MarketPath

START=pd.Timestamp("2026-01-05")
BREAK=pd.Timestamp("2026-01-19")
END=pd.Timestamp("2026-02-02")
NOTICE="https://static.cninfo.com.cn/finalpage/2026-01-15/1224933931.PDF"


@lru_cache(None)
def extended_etf(code):
    # All raw downloads use private cache keys distinct from the ten-day source.
    market="sh" if code=="510500" else "sz"
    symbol=market+code
    filename="etf_full_"+code
    manifest=json.loads((CACHE/(filename+".json")).read_text())
    full=pd.read_parquet(fetch(filename,manifest["url"]))
    full=full.loc[full.timestamp.between("2026-01-19","2026-02-03",inclusive="left")]
    dates=full.timestamp.dt.normalize()
    kl=full.groupby(dates).agg(close=("close","last"),high=("high","max"),low=("low","min"),
                               vol=("volume","sum"),amount=("turnover","sum"))
    url=f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,2026-01-19,2026-02-02,80,"
    rows=json.loads(fetch("china_band_forward_tencent_"+code,url,".raw").read_bytes())["data"][symbol]["day"]
    tx=pd.DataFrame([r[:6] for r in rows],columns="date open close high low vol".split()).set_index("date").astype(float)
    tx.index=pd.to_datetime(tx.index)
    np.testing.assert_array_equal(kl.index,tx.index)
    np.testing.assert_allclose(kl[["close","high","low"]],tx[["close","high","low"]],rtol=0,atol=.000001)
    url=f"https://q.stock.sohu.com/hisHq?code=cn_{code}&start=20260119&end=20260202&stat=0&order=A&period=d&rt=json"
    rows=json.loads(fetch("china_band_forward_sohu_"+code,url,".raw").read_bytes().decode("gb18030"))[0]["hq"]
    so=pd.DataFrame(rows,columns="date open close change pct low high vol amount_wan turnover".split()).set_index("date")
    so.index=pd.to_datetime(so.index)
    np.testing.assert_array_equal(kl.index,so.index)
    np.testing.assert_allclose(kl.close,so.close.astype(float),rtol=0,atol=.00001)
    np.testing.assert_allclose(kl.amount,so.amount_wan.astype(float)*10000,rtol=.00005)
    if code=="510500":
        url=("https://yunhq.sse.com.cn:32042/v1/sh1/dayk/510500?begin=3112&end=3145&period=day"
             "&select=date%2Copen%2Chigh%2Clow%2Cclose%2Cvolume%2Camount")
        values=json.loads(fetch("china_band_forward_sse_510500",url,".raw").read_bytes())["kline"]
        official=pd.DataFrame(values,columns="date open high low close vol amount".split())
        official.index=pd.to_datetime(official.date.astype(str))
        np.testing.assert_allclose(kl[["close","vol","amount"]],official.loc[kl.index,["close","vol","amount"]],rtol=1e-6)
    kl["pre_close"]=(kl.close-so.change.astype(float)).round(3)
    kl["symbol"]=code
    kl["date"]=kl.index
    return kl.iloc[1:].reset_index(drop=True)


@lru_cache(None)
def inputs():
    names=sorted({c for a in ("low","high") for h in ("small","large") for c in frozen(a,h,100)})
    def data(key):
        return pd.read_parquet(fetch(key,BASE+PATHS[key]))
    eq=data("quotes26")
    eq=eq.loc[eq.trade_date.between("20260120","20260202")&eq.ts_code.str.endswith(".SZ")].copy()
    dates=pd.DatetimeIndex(pd.to_datetime(sorted(eq.trade_date.unique())))
    assert len(dates)==10 and dates[-1]==END
    eq=eq.loc[eq.ts_code.str[:6].isin(names)].copy()
    eq["date"]=pd.to_datetime(eq.trade_date);eq["symbol"]=eq.ts_code.str[:6]
    eq["amount"]*=1000
    assert len(eq)==10*len(names) and not eq.duplicated(["date","symbol"]).any()
    assert eq[["close","pre_close","vol","amount"]].gt(0).all().all()
    q=pd.concat([eq,*[extended_etf(c) for c in FUNDS]],ignore_index=True)
    assert not q.duplicated(["date","symbol"]).any() and len(q)==len(dates)*(len(names)+len(FUNDS))
    halts=data("susp26")
    hz=halts[halts.trade_date.between("20260120","20260202")&halts.ts_code.str[:6].isin(names)]
    assert len(hz)==1 and hz.iloc[0].ts_code=="000821.SZ" and hz.iloc[0].suspend_type=="R" and hz.iloc[0].trade_date=="20260120"
    st=data("st26")
    st=st[st.trade_date.between("20260120","20260202")&st.ts_code.str[:6].isin(names)]
    status=set(zip(pd.to_datetime(st.trade_date),st.ts_code.str[:6]))
    ev=data("actions")
    ev=ev[ev.ex_date.between("20260120","20260202")&ev.ts_code.str[:6].isin(names)]
    assert len(ev)==1
    d=ev.iloc[0]
    assert (d.ts_code,d.imp_ann_date,d.record_date,d.ex_date,d.pay_date)==("002975.SZ","20260115","20260121","20260122","20260122")
    assert d.stk_div==0 and abs(d.cash_div_tax-.0940663)<1e-6
    side=data("tdx_events")
    side=side[side.code.isin(names+FUNDS)&side.date_raw.between(20260120,20260202)&side.category_name.eq("除权除息")]
    assert len(side)==1 and side.iloc[0].code=="002975" and side.iloc[0].date_raw==20260122
    assert abs(side.iloc[0].cash_per_10_shares-.940663)<1e-6
    docs=[r for r in filings("002975") if r["url"]==NOTICE]
    assert len(docs)==1 and docs[0]["announcement"]=="2026-01-15"
    text=docs[0]["doc"]
    assert all(s in text for s in ["0.940663","0.0935730","2026年1月21日","2026年1月22日","直接划入其资金账户"])
    new_event=dict(symbol="002975",announcement=pd.Timestamp(d.imp_ann_date),record=pd.Timestamp(d.record_date),
                   ex=pd.Timestamp(d.ex_date),pay=pd.Timestamp(d.pay_date),cash=.0940663)
    return q, dates, status, new_event


def load(adv,cap,n):
    e,cov,base,src=original(adv,cap,n,carry_halts=True)
    names=base.members; assets=names+FUNDS
    q,new,st,event=inputs()
    q=q.loc[q.symbol.isin(assets)]
    def panel(field):
        return q.pivot(index="date",columns="symbol",values=field).reindex(index=new,columns=assets)
    close=panel("close")
    prior=pd.concat([src["valuation_close"].tail(1),close]).shift().loc[new]
    ent=pd.DataFrame(0.,index=new,columns=assets)
    expected_ref=prior.copy()
    ev=src["events"]
    if event["symbol"] in names:
        ent.loc[event["ex"],event["symbol"]]=event["cash"]
        expected_ref.loc[event["ex"],event["symbol"]]-=.0935730
        ev=pd.concat([ev,pd.DataFrame([event])],ignore_index=True)
    ticks=np.r_[np.full(n,.01),.001,.001]
    ref=panel("pre_close")
    err=abs(expected_ref-ref)
    assert (err.le(ticks/2+1e-8)).all().all(),err.max().nlargest()
    main=np.array([not c.startswith("30") for c in names])
    limits=np.tile([.2 if c.startswith("30") or c=="159915" else .1 for c in assets],(len(new),1))
    for k,day in enumerate(new):
        flagged=np.array([(day,code) in st for code in names])
        limits[k,:n]=np.where(flagged&main,.05,limits[k,:n])
    up=np.floor(ref*(1+limits)/ticks+.5+1e-8)*ticks
    low=np.floor(ref*(1-limits)/ticks+.5+1e-8)*ticks
    assert not ((close>up+ticks/2)|(close<low-ticks/2)).any().any()
    live=panel("vol").gt(0)
    new_buy=live&(close<up-ticks/2)
    new_sell=live&(close>low+ticks/2)
    dates=base.dates.append(new)
    raw=pd.concat([src["valuation_close"],close])
    old,histdates,*_=tables()
    hist=old[old.stkcd.isin(assets)&old.trddt.isin(histdates[-19:])]
    old_amount=hist.pivot(index="trddt",columns="stkcd",values="dnvaltrd").reindex(columns=assets)
    turnover=pd.concat([src["turnover"],panel("amount")])
    trailing=pd.concat([old_amount,turnover]).rolling(20,min_periods=20).mean().loc[dates]
    np.testing.assert_allclose(trailing.iloc[:11],base.adv,rtol=1e-13,atol=1e-5)
    buy=pd.concat([src["buy"],new_buy]);sell=pd.concat([src["sell"],new_sell])
    p=MarketPath(raw.to_numpy()/raw.iloc[0].to_numpy(),trailing.to_numpy(),buy.to_numpy(),sell.to_numpy(),
        np.diff(dates).astype("timedelta64[D]").astype(int),base.sigma.copy(),base.history_returns.copy())
    p.members=names;p.dates=dates;p.raw_prices=raw.to_numpy();p.cash_dividends=np.vstack([base.cash_dividends,ent.to_numpy()/p.raw_prices[0]])
    new_source=src|dict(panels={6:pd.concat([src["panels"][6],close])},raw_close=pd.concat([src["raw_close"],close]),valuation_close=raw,
                        known_halts=pd.concat([src["known_halts"],close.isna()]),events=ev,buy=buy,sell=sell,adv=trailing,turnover=turnover,
                        dates=dates,limit_up=pd.concat([src["limit_up"],up]),limit_down=pd.concat([src["limit_down"],low]),
                        reference=pd.concat([src["reference"],ref]),new_reference_error=err.to_numpy().max())
    return e,cov,p,new_source


if __name__=="__main__":
    q,days,st,event=inputs()
    print("new sessions",len(days),"new stock and fund dates",len(q),"new distribution",event,flush=True)
