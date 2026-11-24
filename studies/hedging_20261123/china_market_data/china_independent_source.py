"""Offline 2026 Shenzhen source for the registered 12 ten-session windows."""
from functools import lru_cache
from hashlib import sha256
import json
import subprocess

import numpy as np
import pandas as pd

from china_market_data.china_forward_source import CACHE as BASE
from china_market_data.china_independent_source_docs import CACHE, NAMES, distributions, fetch
from china_industry_source import classifications, extract
from china_preclose_data import VERSIONS
from etf_source_check import fetch as old_etf
from provider_audit import OUT
from size_execution import FUNDS, MarketPath
from split_policy import HERE

STARTS="02-03 02-25 03-11 03-25 04-09 04-23 05-12 05-26 06-09 06-24 07-08 07-22".split()
CALENDAR=pd.DatetimeIndex(pd.to_datetime(["2026-"+s for s in STARTS]+["2026-08-05"]))
ASSETS=NAMES+FUNDS
TICK=pd.Series([.01]*len(NAMES)+[.001]*len(FUNDS),index=ASSETS)
HOLDINGS_START=pd.Timestamp("2026-01-05")
OFFICIAL="https://dataclouds.cninfo.com.cn/sjother2/regulatory/2025/20251222/50b258f0d89b4076b459eb746a7e100d.pdf"


def verified(p,key="sha256"):
    p=p.resolve()
    meta=json.loads(p.with_suffix(".json").read_text())
    assert sha256(p.read_bytes()).hexdigest()==meta[key],p
    return p


@lru_cache(None)
def raw(name):
    return pd.read_parquet(verified(BASE/(name+".parquet")))


@lru_cache(None)
def reader(code,last_trade=False):
    k="etf" if code in FUNDS else "stock"
    p=BASE/"minutes"/VERSIONS[k]/("recent" if last_trade else "")/(code+".parquet")
    if last_trade and not p.exists():
        canonical=reader(code)[1]
        clock=canonical.set_index("timestamp").at_time("14:30")
        t=tables()
        days=t["legal"].loc[CALENDAR[0]:CALENDAR[-1]].index
        closed=t["halts"].loc[days,code]
        positive=clock.volume.reindex(days+pd.Timedelta(minutes=870)).gt(0).to_numpy()
        if (closed.to_numpy()|positive).all():
            return code,canonical.iloc[:0].copy()
    df=pd.read_parquet(verified(p,"extracted_sha256"))
    assert df.timestamp.is_unique
    return code,df


@lru_cache(None)
def sector(day):
    if day<=pd.Timestamp("2026-04-03"):
        lookup=classifications("2025H1"); v="2025H1"
    else:
        v="2025H2"; mappings=[]
        for mode in ("code","industry"):
            path=CACHE/("capco25h2_"+mode+".pdf")
            check=json.loads(path.with_suffix(".pdf.json").read_text())
            assert sha256(path.read_bytes()).hexdigest()==check["sha256"]
            mappings.append(extract(subprocess.check_output(["pdftotext","-layout",str(path),"-"]).decode(),mode))
        assert mappings[0]==mappings[1] and len(mappings[0])==5463
        lookup=mappings[0]
    return v,pd.Series({s:lookup.get(s,np.nan) for s in NAMES})


def fund_rows(code):
    full=raw("etf_full_"+code)
    full=full.loc[full.timestamp.between("2025-12-31","2026-08-07",inclusive="left")]
    kl=full.groupby(full.timestamp.dt.normalize()).agg(close=("close","last"),low=("low","min"),high=("high","max"),
        vol=("volume","sum"),amount=("turnover","sum"))
    market="sh" if code=="510500" else "sz"
    symbol=market+code
    # No adjusted field/flag requested.
    url=f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,2025-12-31,2026-08-06,230,"
    rows=json.loads(fetch("tencent_"+code+".raw",url).read_bytes())["data"][symbol]["day"]
    tx=pd.DataFrame([r[:6] for r in rows],columns="date open close high low vol".split()).set_index("date").astype(float)
    tx.index=pd.to_datetime(tx.index)
    np.testing.assert_array_equal(kl.index,tx.index)
    np.testing.assert_allclose(kl[["close","high","low"]],tx[["close","high","low"]],rtol=0,atol=.00001)
    url=f"https://q.stock.sohu.com/hisHq?code=cn_{code}&start=20251231&end=20260806&stat=0&order=A&period=d&rt=json"
    rows=json.loads(fetch("sohu_"+code+".raw",url).read_bytes().decode("gb18030"))[0]["hq"]
    so=pd.DataFrame([r[:10] for r in rows],columns="date open close change pct low high vol amount_wan turnover".split()).set_index("date")
    so.index=pd.to_datetime(so.index)
    np.testing.assert_array_equal(kl.index,so.index)
    np.testing.assert_allclose(kl.close,so.close.astype(float),rtol=0,atol=.00001)
    np.testing.assert_allclose(kl.amount,so.amount_wan.astype(float)*10000,rtol=.0001)
    kl["pre_close"]=(kl.close-so.change.astype(float)).round(3)
    kl["date"]=kl.index;kl["symbol"]=code
    return kl.iloc[1:].reset_index(drop=True)


def bound_days():
    dates=pd.bdate_range("2026-01-05","2026-08-06")
    for a,b in [("2026-02-15","2026-02-23"),("2026-04-04","2026-04-06"),("2026-05-01","2026-05-05"),("2026-06-19","2026-06-21")]:
        dates=dates[~((dates>=pd.Timestamp(a))&(dates<=pd.Timestamp(b)))]
    return dates


@lru_cache(None)
def tables():
    old=pd.read_csv(verified(OUT/"china_historical_universe"/"shenzhen_a_2025.csv"),dtype={"stkcd":str},parse_dates=["trddt"])
    old=old[old.stkcd.isin(NAMES)&old.trddt.ge("2025-06-01")].copy()
    market_days=old.loc[old.filling.eq(0)&old.dnshrtrd.gt(0),"trddt"].unique()
    old=old[old.trddt.isin(market_days)]
    funds=old_etf()
    funds=funds[funds.symbol.isin(FUNDS)&funds.tradingdate.isin(market_days)]
    funds=funds.rename(columns={"symbol":"stkcd","tradingdate":"trddt","closeprice":"clsprc","comparableprice":"adjprcwd","amount":"dnvaltrd"})
    old=pd.concat([old,funds],ignore_index=True)
    pivot=lambda f:old.pivot(index="trddt",columns="stkcd",values=f).reindex(columns=ASSETS)
    hist=pivot("clsprc");histret=pivot("adjprcwd").pct_change(fill_method=None);histamt=pivot("dnvaltrd")
    q=raw("quotes26");q=q[q.ts_code.str[:6].isin(NAMES)&q.trade_date.le("20260806")].copy()
    q["date"]=pd.to_datetime(q.trade_date);q["symbol"]=q.ts_code.str[:6];q["amount"]*=1000;q["vol"]*=100
    q=pd.concat([q,*[fund_rows(c) for c in FUNDS]],ignore_index=True)
    at=lambda field:q.pivot(index="date",columns="symbol",values=field).reindex(columns=ASSETS)
    close,vol,turn,ref=[at(c) for c in ("close","vol","amount","pre_close")]
    np.testing.assert_array_equal(close.index,bound_days())
    np.testing.assert_array_equal(close.index[close.index>=CALENDAR[0]][::10],CALENDAR)
    h=raw("susp26");h=h[h.ts_code.str[:6].isin(NAMES)&h.suspend_type.eq("S")&h.suspend_timing.isna()]
    halts={(pd.Timestamp(r.trade_date),r.ts_code[:6]) for r in h.itertuples() if r.trade_date<="20260806"}
    missing={(day,c) for c in ASSETS for day in close.index[close[c].isna()]}
    assert missing==halts and len(missing)==7
    legal=pd.concat([hist.tail(1),close]).ffill().iloc[1:]
    prior=pd.concat([hist.tail(1),legal]).shift().loc[legal.index]
    f=raw("factors26");f=f[f.ts_code.str[:6].isin(NAMES)&f.trade_date.le("20260806")].copy()
    f["date"]=pd.to_datetime(f.trade_date);f["symbol"]=f.ts_code.str[:6]
    fac=f.pivot(index="date",columns="symbol",values="adj_factor").reindex(index=legal.index,columns=NAMES).ffill()
    ret=(legal[NAMES]*fac).pct_change(fill_method=None)
    # The fixed 50 had no January 5 adjustment; first ratio is independently checked against 12/31 marks.
    np.testing.assert_allclose(ref.iloc[0][NAMES],hist.iloc[-1][NAMES],atol=.005,rtol=0)
    ret.iloc[0]=legal.iloc[0][NAMES]/hist.iloc[-1][NAMES]-1
    for c in FUNDS:
        cash=pd.Series(0.,index=legal.index)
        if c=="510500":
            cash.loc["2026-01-16"]=.062;cash.loc["2026-07-15"]=.149
        ret[c]=(legal[c]+cash)/prior[c]-1
    totalret=pd.concat([histret,ret])
    amt=pd.concat([histamt,turn.fillna(0.)])
    hist_raw=pd.concat([hist,close])
    # On ChiNext the same 20% band applies during the observed risk designation.
    st=raw("st26")
    flagged=st[st.ts_code.str[:6].isin(NAMES)&st.trade_date.between("20260203","20260805")]
    assert set(flagged.ts_code)=={"300212.SZ"}
    rate=pd.Series([.20 if s.startswith("30") or s=="159915" else .10 for s in ASSETS],index=ASSETS)
    up=np.floor(ref*(1+rate)/TICK+.5+1e-8)*TICK
    down=np.floor(ref*(1-rate)/TICK+.5+1e-8)*TICK
    assert not ((close>up+TICK/2)|(close<down-TICK/2)).any().any()
    active=vol.gt(0)&close.notna()
    return dict(raw=hist_raw,legal=legal,returns=totalret,turn=amt,vol=vol,reference=ref,up=up,down=down,
                buy=active&(close<up-TICK/2),sell=active&(close>down+TICK/2),halts=close.isna())


def events(dates):
    docs=pd.read_parquet(CACHE/"notices.parquet")
    assert len(docs)==43 and docs[["matched_dates","matched_cash","published_matches_vendor"]].all().all()
    dx=distributions()
    df=docs.rename(columns={"published":"announcement"}).copy()
    for c in ["announcement","record","ex","pay"]:
        df[c]=pd.to_datetime(df[c])
    fund=dict(symbol="510500",announcement=pd.Timestamp("2026-07-08"),record=pd.Timestamp("2026-07-14"),
              ex=pd.Timestamp("2026-07-15"),pay=pd.Timestamp("2026-07-20"),cash=.149,bonus=0.)
    df=pd.concat([df,pd.DataFrame([fund])],ignore_index=True)
    t=raw("tdx_events")
    t=t[t.category_raw.eq(1)&t.code.isin(ASSETS)&t.date_raw.between(20260203,20260805)]
    k=df.assign(code=df.symbol,date_raw=df.ex.dt.strftime("%Y%m%d").astype(int)).merge(t,how="outer",on=["code","date_raw"],validate="one_to_one")
    np.testing.assert_allclose(k.cash*10,k.cash_per_10_shares,atol=.00002,rtol=0)
    np.testing.assert_allclose(k.bonus*10,k.bonus_shares_per_10,atol=.00001,rtol=0)
    assert df.announcement.lt(df.record).all() and df.record.lt(df.ex).all() and df.ex.le(df.pay).all()
    # Positions at a new inception are established after its own ex-date.
    return df[df.ex.gt(dates[0])&df.ex.le(dates[-1])].copy()


def load(start, *, share_delivery_ledger=False):
    """Return a raw path for share events only when the caller supplies a delivery ledger."""
    start=pd.Timestamp(start)
    if start not in CALENDAR[:-1]:raise ValueError(f"unregistered {start}")
    t=tables();end=CALENDAR[CALENDAR.get_loc(start)+1]
    dates=t["legal"].loc[start:end].index
    assert len(dates)==11
    history=t["returns"].loc[:start,ASSETS].tail(120)
    assert history.shape==(120,52) and np.isfinite(history).all().all()
    ev=events(dates);core=["symbol","announcement","record","ex","pay","cash"]
    rawclose=t["raw"].loc[dates,ASSETS];valuation=t["legal"].loc[dates,ASSETS]
    adv=t["turn"].rolling(20,min_periods=20).mean().loc[dates,ASSETS]
    cash=pd.DataFrame(0.,index=dates,columns=ASSETS)
    for r in ev.itertuples():cash.loc[r.ex,r.symbol]=r.cash
    v,ind=sector(start)
    src=dict(panels={6:t["raw"].loc[:end,ASSETS]},known_halts=t["halts"].loc[dates],valuation_close=valuation,
             raw_close=rawclose,events=ev[core],actions=ev,dates=dates,history_returns=history,minute_reader=reader,
             turnover=t["turn"].loc[dates],volume=t["vol"].loc[dates].fillna(0.),adv=adv,buy=t["buy"].loc[dates],
             sell=t["sell"].loc[dates],reference=t["reference"].loc[dates],limit_up=t["up"].loc[dates],limit_down=t["down"].loc[dates],
             industry=ind,industry_vintage=v)
    has_split=ev.bonus.gt(0).any()
    entry=dict(signal=str(start.date()),adv_band="high",cap_band="large",names=50,eligible=2853,roster_asof="2026-01-05",
               terminal=str(end.date()),status="share_delivery_ledger_required" if has_split else "verified",sector_vintage=v)
    cov=history.cov().to_numpy()
    p=MarketPath(valuation.to_numpy()/valuation.iloc[0].to_numpy(),adv.to_numpy(),src["buy"].to_numpy(),src["sell"].to_numpy(),
                 np.diff(dates).astype("timedelta64[D]").astype(int),np.sqrt(cov.diagonal()),history.to_numpy())
    p.dates=dates;p.members=NAMES.copy();p.raw_prices=valuation.to_numpy();p.cash_dividends=cash.to_numpy()/p.raw_prices[0]
    return entry,cov,None if has_split and not share_delivery_ledger else p,src
