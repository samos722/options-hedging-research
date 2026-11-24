"""No strategy outcomes. One post-October window with signed China cash-market sources."""
from functools import lru_cache
import json
from hashlib import sha256
import subprocess

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from china_market_data.china_independent_source import ASSETS,CACHE,FUNDS,NAMES,TICK,MarketPath,fetch,raw,reader as archive_reader
from china_market_data.china_independent_source_docs import clean,day_list,prose
from china_market_data.china_independent_source_nov_fetch import ALL,DATES,DAYS,END,HISTORY,ROOT,START,checked
from china_industry_source import extract
from split_policy import HERE

NOV_EVENTS=[("002241","2026-10-27","2026-11-03","2026-11-04","2026-11-04",.15,
             "https://static.cninfo.com.cn/finalpage/2026-10-27/1225626226.PDF"),
            ("000686","2026-11-03","2026-11-09","2026-11-10","2026-11-10",.10,
             "https://static.cninfo.com.cn/finalpage/2026-11-03/1225654325.PDF")]


@lru_cache(None)
def sectors():
    url="https://www.capco.org.cn/dataFile/zsxfb/hyfl/hyfljg/2e1b516684544cc7be7eab6f93f7dddc.js"
    info=json.loads(fetch("capco26h1.js",url).read_text().split("=",1)[1].strip().rstrip(";"),strict=False)
    assert info["date"]=="2026-09-30" and info["title"]=="2026年上半年上市公司行业分类结果"
    maps=[]
    for mode,label in [("code","按股票代码排序"),("industry","按行业排序")]:
        links=[x["href"].strip() for x in BeautifulSoup(info["text"],"html.parser").select("a[href]") if label in x.get_text(strip=True)]
        assert len(links)==1 and links[0].startswith("https://sp.capco.org.cn:")
        p=fetch("capco26h1_"+mode+".pdf",links[0])
        maps.append(extract(subprocess.check_output(["pdftotext","-layout",str(p),"-"]).decode(),mode))
    assert maps[0]==maps[1] and set(NAMES)<=maps[0].keys()
    return pd.Series({c:maps[0][c] for c in NAMES})


@lru_cache(None)
def dividends():
    ev=pd.DataFrame(NOV_EVENTS,columns=["symbol","announcement","record","ex","pay","cash","url"])
    independent=raw("tdx_events")
    x=independent[independent.code.isin(ASSETS)&independent.category_raw.eq(1)&independent.date_raw.between(20261102,20261116)]
    assert set(zip(x.code,pd.to_datetime(x.date_raw.astype(str))))==set(zip(ev.symbol,pd.to_datetime(ev.ex)))
    for r in ev.itertuples():
        doc=prose(r.url)
        assert {r.record,r.ex,r.pay}<=set(day_list(doc)) and "直接划入其资金账户" in doc
        assert ("每10股派发现金红利1.50元" if r.symbol=="002241" else "每10股派发现金股利1.00元") in doc
        cross=x[x.code.eq(r.symbol)].iloc[0]
        assert abs(cross.cash_per_10_shares/10-r.cash)<1e-7 and cross.bonus_shares_per_10==0 and cross.rights_shares_per_10==0
    for c in ["announcement","record","ex","pay"]:ev[c]=pd.to_datetime(ev[c])
    return ev


def tdx_file(c,date):
    p=ROOT/"tdx"/date.strftime("%Y%m%d")/(c+".parquet")
    assert checked(p,{"date":date.strftime("%Y%m%d"),"symbol":c})
    return pd.read_parquet(p)


@lru_cache(None)
def bao(c):
    p=ROOT/"baostock"/(c+".parquet")
    assert checked(p,{"symbol":("sh." if c=="510500" else "sz.")+c,"frequency":"30","adjustflag":"3"})
    bars=pd.read_parquet(p)
    bars.index=pd.to_datetime(bars.time.str[:12],format="%Y%m%d%H%M")
    assert bars.index.is_unique and bars.index.is_monotonic_increasing
    return bars[["close","volume","amount"]].astype(float)


@lru_cache(None)
def minutes(c,last_trade=False):
    previous=archive_reader(c,last_trade)[1] if not last_trade else None
    history_older=HISTORY[HISTORY<=pd.Timestamp("2026-08-06")]
    if previous is None:
        older=pd.DataFrame(columns=["timestamp","close","volume"])
    else:older=previous[previous.timestamp.dt.normalize().isin(history_older)]
    parts=[older]
    scale=.1 if c in FUNDS else 1.
    for day in DAYS.difference(history_older):
        f=tdx_file(c,day)
        if not len(f):continue
        if last_trade:
            candidates=f.iloc[179:210]  # 14:00 up to and including 14:30
            positive=candidates[candidates.vol.gt(0)&candidates.price.gt(0)]
            positions=[positive.index[-1]] if len(positive) else []
        else:positions=[209,239]  # 09:31..11:30, 13:01..15:00, verified vs native time-labelled bars
        if positions:
            part=f.loc[positions,["price","vol"]].rename(columns={"price":"close","vol":"volume"})
            part["close"]=(part.close*scale).round(3)
            part["timestamp"]=day+pd.to_timedelta(13*60+(np.array(positions)-119),unit="m")
            parts.append(part)
    ready=pd.concat([f for f in parts if len(f)],ignore_index=True)
    return c,ready[["timestamp","close","volume"]]


def side_fund(c,dates):
    ticker=("sh" if c=="510500" else "sz")+c
    a=dates[0].date();b=dates[-1].date()
    u=f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={ticker},day,{a},{b},250,"
    t=json.loads(fetch("nov_tencent_"+c+".raw",u).read_bytes())["data"][ticker]["day"]
    x=pd.DataFrame([r[:6] for r in t],columns=["date","open","close","high","low","vol"])
    x.index=pd.to_datetime(x.date)
    u=f"https://q.stock.sohu.com/hisHq?code=cn_{c}&start={a.strftime('%Y%m%d')}&end={b.strftime('%Y%m%d')}&stat=0&order=A&period=d&rt=json"
    h=json.loads(fetch("nov_sohu_"+c+".raw",u).read_bytes().decode("gb18030"))[0]["hq"]
    y=pd.DataFrame([r[:10] for r in h],columns="date open close change pct low high vol amount_wan turn".split())
    y.index=pd.to_datetime(y.date)
    np.testing.assert_array_equal(x.index,dates)
    np.testing.assert_array_equal(y.index,dates)
    np.testing.assert_allclose(y.close.astype(float),x.close.astype(float),atol=.00001,rtol=0)
    return y


@lru_cache(None)
def tables():
    eq=raw("quotes26")
    eq=eq[eq.ts_code.str[:6].isin(NAMES)&eq.trade_date.le("20261116")].copy()
    eq["date"]=pd.to_datetime(eq.trade_date);eq["symbol"]=eq.ts_code.str[:6]
    at=lambda field:eq.pivot(index="date",columns="symbol",values=field).reindex(index=ALL,columns=NAMES)
    real=at("close");turn=at("amount")*1000;vol=at("vol")*100;ref=at("pre_close")
    f=raw("factors26")
    f=f[f.ts_code.str[:6].isin(NAMES)]
    f=f.assign(date=pd.to_datetime(f.trade_date),symbol=f.ts_code.str[:6])
    factor=f.pivot(index="date",columns="symbol",values="adj_factor").reindex_like(real).ffill()
    returns=(real.ffill()*factor).pct_change(fill_method=None)
    first=pd.Timestamp(bao(FUNDS[0]).index[0].date())
    days=ALL[ALL>=first]
    # The official July distribution is the only ex-right event for these two funds in this horizon.
    sub=raw("tdx_events")
    sub=sub[sub.code.isin(FUNDS)&sub.category_raw.eq(1)&sub.date_raw.between(int(first.strftime("%Y%m%d")),20261116)]
    assert list(zip(sub.code,sub.date_raw))==[("510500",20260715)]
    for c in FUNDS:
        side=side_fund(c,days)
        b=bao(c);group=b.groupby(b.index.normalize())
        prices=group.close.last()
        if c=="510500":
            url=("https://yunhq.sse.com.cn:32042/v1/sh1/dayk/510500?begin=3100&end=3370&period=day"
                 "&select=date%2Copen%2Chigh%2Clow%2Cclose%2Cvolume%2Camount")
            rows=json.loads(fetch("nov_sse_full_510500.raw",url).read_bytes())["kline"]
            official=pd.DataFrame(rows,columns="date open high low close volume amount".split())
            official.index=pd.to_datetime(official.date.astype(str))
            official=official.loc[days]
            np.testing.assert_allclose(official.close,side.close.astype(float),atol=.00001,rtol=0)
            np.testing.assert_allclose(official.amount,side.amount_wan.astype(float)*10000,rtol=.0001)
            vol[c]=official.volume;turn[c]=official.amount
        else:
            np.testing.assert_allclose(prices.loc[days],side.close.astype(float),atol=.00001,rtol=0)
            np.testing.assert_allclose(group.amount.sum().loc[days],side.amount_wan.astype(float)*10000,rtol=.0001)
            turn[c]=side.amount_wan.astype(float)*10000;vol[c]=group.volume.sum()
        real[c]=side.close.astype(float);ref[c]=(side.close.astype(float)-side.change.astype(float)).round(3)
        economic=real[c].copy()
        if c=="510500":economic.loc["2026-07-15"]+=.149
        returns[c]=economic/real[c].shift()-1
    status=raw("st26");s=status[status.trade_date.between("20260508","20261116")&status.ts_code.str[:6].isin(NAMES)]
    assert not s.loc[~s.ts_code.str.startswith("30")].shape[0]
    halt=raw("susp26")
    assert halt[halt.trade_date.between("20261102","20261116")&halt.ts_code.str[:6].isin(NAMES)].empty
    assert real.loc[DAYS].notna().all().all() and vol.loc[DAYS].gt(0).all().all()
    rate=pd.Series([.20 if s.startswith("30") or s=="159915" else .10 for s in ASSETS],index=ASSETS)
    up=np.floor(ref*(1+rate)/TICK+.5+1e-8)*TICK
    down=np.floor(ref*(1-rate)/TICK+.5+1e-8)*TICK
    assert not ((real.loc[DAYS]>up.loc[DAYS]+TICK/2)|(real.loc[DAYS]<down.loc[DAYS]-TICK/2)).any().any()
    k=(real.shift()-ref).abs().loc[DATES]
    shifts={(c,d) for c in ASSETS for d in DATES[k[c]>=TICK[c]/2]}
    assert shifts==set(zip(dividends().symbol,dividends().ex)),shifts
    rolling=turn.fillna(0).rolling(20,min_periods=20).mean()
    adv=rolling.loc[DATES,ASSETS]
    buy=vol.gt(0)&real.lt(up-TICK/2)
    sell=vol.gt(0)&real.gt(down+TICK/2)
    pre={};active={};last={}
    for c in ASSETS:
        m=minutes(c)[1].set_index("timestamp")
        idx=HISTORY+pd.Timedelta(minutes=870)
        pre[c]=m.close.reindex(idx).to_numpy()
        active[c]=m.volume.reindex(idx).gt(0).to_numpy()
        last[c]=m.close.reindex(HISTORY+pd.Timedelta(minutes=900)).to_numpy()
    pre=pd.DataFrame(pre,index=HISTORY);active=pd.DataFrame(active,index=HISTORY);last=pd.DataFrame(last,index=HISTORY)
    assert pre.gt(0).all().all() and (last-real.loc[HISTORY,ASSETS]).abs().lt(TICK/2).all().all()
    assert rolling.loc[HISTORY,ASSETS].gt(0).all().all()
    history=returns.loc[HISTORY,ASSETS]
    assert history.shape==(120,52) and np.isfinite(history).all().all()
    return dict(panels={6:real[ASSETS].loc[:END]},known_halts=real.loc[DATES,ASSETS].isna(),valuation_close=real.loc[DATES,ASSETS],
                dates=DATES,raw_close=real.loc[DATES,ASSETS],events=dividends(),industry=sectors(),history_returns=history,
                volume=vol.loc[DATES,ASSETS],turnover=turn.loc[DATES,ASSETS],reference=ref.loc[DATES,ASSETS],
                adv=adv,limit_up=up.loc[DATES,ASSETS],limit_down=down.loc[DATES,ASSETS],
                buy=buy.loc[DATES,ASSETS],sell=sell.loc[DATES,ASSETS],
                history_close=real.loc[HISTORY,ASSETS],history_preclose=pre,history_minute_close=last,
                history_preclose_tradable=active,history_buy=buy.loc[HISTORY,ASSETS],history_sell=sell.loc[HISTORY,ASSETS],
                history_adv=rolling.loc[HISTORY,ASSETS],history_turnover=turn.loc[HISTORY,ASSETS])


def load(start=START):
    if pd.Timestamp(start)!=DATES[0]:raise ValueError("Only the November 2 inception is registered")
    src=tables()|dict(minute_reader=minutes)
    history=src["history_returns"];cov=history.cov().to_numpy()
    px=src["valuation_close"].to_numpy();ds=DATES
    path=MarketPath(px/px[0],src["adv"].to_numpy(),src["buy"].to_numpy(),src["sell"].to_numpy(),
            np.diff(ds).astype("timedelta64[D]").astype(int),np.sqrt(cov.diagonal()),history.to_numpy())
    path.members=NAMES.copy();path.dates=ds;path.raw_prices=px
    cash=pd.DataFrame(0.,index=ds,columns=ASSETS)
    for r in dividends().itertuples():cash.loc[r.ex,r.symbol]=r.cash
    path.cash_dividends=cash.to_numpy()/px[0]
    entry=dict(signal=START,terminal=END,names=len(NAMES),adv_band="high",cap_band="large",eligible=2853,roster_asof="2026-01-05",
               status="verified_tdx_minute",sector_vintage="2026H1")
    return entry,cov,path,src
