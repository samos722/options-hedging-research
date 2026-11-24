"""Cash, raw marks, closing capacity and 14:30 data for the 2026-01-05 holdout."""
import json
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests
from china_market_data.china_forward_source import CACHE
from china_forward_source_external import fetch, START
from china_market_data.china_forward_source_tape import frozen, marks
from etf_source_check import fetch as old_funds
from provider_audit import OUT
from size_execution import FUNDS,MarketPath
from split_policy import HERE


def price_api(code):
    from china_preclose_data import VERSIONS
    from china_forward_source_external import fetch
    pref='sh' if code=='510500' else 'sz'
    symbol=pref+code
    u=f"https://huggingface.co/datasets/neigezhu/china-etf-1min-ohlcv/resolve/{VERSIONS['etf']}/data/etf_1m/{pref.upper()}/{code}.parquet?download=true"
    full=pd.read_parquet(fetch('etf_full_'+code,u))
    full=full[full.timestamp.between('2025-06-01','2026-01-20')]
    kl=full.groupby(full.timestamp.dt.normalize()).agg(open=('open','first'),high=('high','max'),low=('low','min'),
        close=('close','last'),vol=('volume','sum'),amount=('turnover','sum'))
    older=old_funds().query('symbol==@code').set_index('tradingdate').join(kl,how='inner',rsuffix='_min')
    assert len(older)==146
    np.testing.assert_allclose(older.volume,older.vol,rtol=1e-6)
    np.testing.assert_allclose(older.amount,older.amount_min,rtol=3e-6)
    kl=kl.loc['2025-12-31':].copy()
    url='https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param='+symbol+',day,2025-12-31,2026-01-19,80,'
    tx=json.loads(fetch('tencent_'+code,url,'.raw').read_bytes())['data'][symbol]['day']
    side=pd.DataFrame([r[:6] for r in tx],columns='date open close high low vol'.split()).set_index('date').astype(float)
    side.index=pd.to_datetime(side.index)
    np.testing.assert_array_equal(kl.index,side.index)
    np.testing.assert_allclose(kl[['close','high','low']],side[['close','high','low']],atol=.000001)
    url=f'https://q.stock.sohu.com/hisHq?code=cn_{code}&start=20251231&end=20260119&stat=0&order=A&period=d&rt=json'
    hr=json.loads(fetch('sohu_'+code,url,'.raw').read_bytes().decode('gb18030'))[0]['hq']
    so=pd.DataFrame(hr,columns='date open close delta pct low high vol amt_wan turn'.split()).set_index('date')
    so.index=pd.to_datetime(so.index)
    np.testing.assert_array_equal(kl.index,so.index)
    np.testing.assert_allclose(so.close.astype(float),kl.close,atol=.00001)
    np.testing.assert_allclose(so.amt_wan.astype(float)*10000,kl.amount,rtol=.00005)
    kl['diff']=so.delta.astype(float)
    if code=='510500':
        url='https://yunhq.sse.com.cn:32042/v1/sh1/dayk/510500?begin=3095&end=3130&period=day&select=date%2Copen%2Chigh%2Clow%2Cclose%2Cvolume%2Camount'
        rr=json.loads(fetch('sse_510500',url,'.raw').read_bytes())['kline']
        df=pd.DataFrame(rr,columns='date open high low close vol amount'.split())
        df.index=pd.to_datetime(df.date.astype(str))
        df=df.loc[kl.index]
        np.testing.assert_allclose(df[['close','vol','amount']],kl[['close','vol','amount']],rtol=1e-6)
    return kl


def events(names):
    div=pd.read_parquet(CACHE/'actions.parquet')
    div=div[div.ts_code.str[:6].isin(names)&div.ex_date.between('20260105','20260119')].copy()
    if '000691' in names:
        special=div[div.ts_code.eq('000691.SZ')]
        assert len(special)==1 and special.iloc[0].ex_date=='20260105' and pd.isna(special.iloc[0].cash_div_tax)
        # These new shares went exclusively to creditors / plan investors. The
        # economy of an old share is its two unadjusted closes across the cutoff.
        div=div[~div.ts_code.eq('000691.SZ')].copy()
    assert div.stk_div.fillna(0).eq(0).all() and not div.duplicated(['ts_code','ex_date']).any()
    rows=pd.DataFrame(dict(symbol=div.ts_code.str[:6],announcement=pd.to_datetime(div.imp_ann_date),
        record=pd.to_datetime(div.record_date),ex=pd.to_datetime(div.ex_date),pay=pd.to_datetime(div.pay_date),
        cash=div.cash_div_tax.astype(float)))
    fund=dict(symbol='510500',announcement=pd.Timestamp('2026-01-09'),record=pd.Timestamp('2026-01-15'),
            ex=pd.Timestamp('2026-01-16'),pay=pd.Timestamp('2026-01-21'),cash=.062)
    rows=pd.concat([rows,pd.DataFrame([fund])],ignore_index=True)
    tdx=pd.read_parquet(CACHE/'tdx_events.parquet')
    tdx=tdx[tdx.code.isin(names+FUNDS)&tdx.date_raw.between(20260105,20260119)&tdx.category_name.eq('除权除息')]
    assert set(zip(tdx.code,tdx.date_raw.astype(str)))==set(zip(rows.symbol,rows.ex.dt.strftime('%Y%m%d')))
    return rows


@lru_cache(maxsize=1)
def tables():
    p=OUT/'china_historical_universe/shenzhen_a_2025.csv'
    old=pd.read_csv(p,dtype={'stkcd':str},parse_dates=['trddt'])
    old=old[old.trddt>='2025-06-01'].copy()
    histdays=pd.DatetimeIndex(sorted(old.loc[old.filling.eq(0)&old.dnshrtrd.gt(0),'trddt'].unique())[-120:])
    fs=old_funds()
    fs=fs[(fs.tradingdate>='2025-06-01')&fs.symbol.isin(FUNDS)].rename(columns=dict(tradingdate='trddt',symbol='stkcd',
        closeprice='clsprc',amount='dnvaltrd',comparableprice='adjprcwd'))
    old=pd.concat([old,fs],ignore_index=True)
    q=pd.read_parquet(CACHE/'quotes26.parquet')
    q=q[q.trade_date.between('20260105','20260119')&q.ts_code.str.endswith('.SZ')].copy()
    q['date']=pd.to_datetime(q.trade_date);q['symbol']=q.ts_code.str[:6]
    q['amount']*=1000
    dates=pd.DatetimeIndex(sorted(q.date.unique()))
    assert len(dates)==11 and dates[0]==START and dates[-1]==pd.Timestamp('2026-01-19')
    st=pd.read_parquet(CACHE/'st26.parquet')
    st=st[st.trade_date.isin(q.trade_date.unique())]
    st_set=set(zip(pd.to_datetime(st.trade_date),st.ts_code.str[:6]))
    for code in FUNDS:
        new=price_api(code)
        csmar=fs[(fs.stkcd==code)&(fs.trddt==histdays[-1])].iloc[0]
        assert abs(new.close.iloc[0]-csmar.clsprc)<.0005
        cross=new.iloc[1:].copy()
        np.testing.assert_array_equal(cross.index,dates)
        cross['symbol']=code;cross['date']=cross.index
        cross['pre_close']=(cross.close-cross['diff']).round(3)
        q=pd.concat([q,cross.reset_index(drop=True)],ignore_index=True)
    return old,histdays,q,dates,st_set


def load(adv_band,cap_band,n,*,carry_halts=False):
    names=frozen(adv_band,cap_band,n); assets=names+FUNDS
    eligible=pd.read_parquet(CACHE/'eligible.parquet').set_index('symbol')
    old,histdays,rawq,dates,st=tables()
    hist=old[old.stkcd.isin(assets)&old.trddt.isin(histdays)]
    prices=hist.pivot(index='trddt',columns='stkcd',values='clsprc').reindex(index=histdays,columns=assets)
    adjusted=hist.pivot(index='trddt',columns='stkcd',values='adjprcwd').reindex_like(prices)
    turnover=hist.pivot(index='trddt',columns='stkcd',values='dnvaltrd').reindex_like(prices)
    rows=rawq[rawq.symbol.isin(assets)].copy()
    def panel(field):
        return rows.pivot(index='date',columns='symbol',values=field).reindex(index=dates,columns=assets)
    close=panel('close')
    cash=events(names)
    ent=pd.DataFrame(0.,index=dates,columns=assets)
    for e in cash.itertuples():ent.loc[e.ex,e.symbol]=e.cash
    assert cash.announcement.lt(cash.record).all() and cash.record.lt(cash.ex).all() and cash.ex.le(cash.pay).all()
    missing=close.isna().stack();absent=missing[missing].index.tolist()
    # An officially suspended share has no executable price or minute fill. Its
    # last close can value the position if a separate hold-mark policy is chosen.
    halts=pd.read_parquet(CACHE/'susp26.parquet')
    allowed=set(zip(pd.to_datetime(halts.loc[halts.suspend_type=='S','trade_date']),halts.loc[halts.suspend_type=='S','ts_code'].str[:6]))
    assert set(absent)<=allowed
    carry=close.ffill()
    assert carry.notna().all().all()
    source_raw=pd.concat([prices,close]); dailyamt=pd.concat([turnover,panel('amount').fillna(0)])
    entry=dict(signal=str(START.date()),adv_band=adv_band,cap_band=cap_band,names=n,eligible=len(eligible),
               status='halt_without_close' if absent else 'evaluated',adv_median_cny=eligible.loc[names,'adv20'].median(),
               cap_median_source_units=eligible.loc[names,'cap_csmar_units'].median())
    # Exchange tick rounding to nearest tick (half up), using the ex-date reference
    # and the January 2026 board / daily ST flag. These are reconstructed bounds.
    flag=pd.DataFrame([[((day,s) in st) for s in assets] for day in dates],index=dates,columns=assets)
    rate=pd.DataFrame(np.broadcast_to([.2 if s.startswith('30') or s=='159915' else .1 for s in assets],close.shape).copy(),index=dates,columns=assets)
    rate.loc[:,names]=rate[names].mask(flag[names]&rate[names].eq(.1),.05)
    tick=pd.Series([.01]*n+[.001,.001],index=assets)
    ref=panel('pre_close')
    up=np.floor(ref*(1+rate)/tick+.5+1e-8)*tick
    down=np.floor(ref*(1-rate)/tick+.5+1e-8)*tick
    assert not ((close>up+tick/2)|(close<down-tick/2)).any().any()
    active=panel('vol').gt(0)&close.notna()
    buy=active&(close<up-tick/2);sell=active&(close>down+tick/2)
    adv=dailyamt.rolling(20,min_periods=20).mean().loc[dates]
    np.testing.assert_allclose(adv.loc[START,names],eligible.loc[names,'adv20'],rtol=1e-12)
    previous=pd.concat([prices.tail(1),carry]).shift().loc[dates]
    ret=(carry+ent)/previous-1
    # A change in published ex-date reference is checked against the economically
    # recognized per-share cash, retaining the independently retrieved close.
    err=((previous-ent)-ref).abs()
    audit=err[close.notna()]
    confirmed={(pd.Timestamp('2026-01-19'),'000821')}|{(pd.Timestamp(d),'000608') for d in ['2026-01-08','2026-01-09','2026-01-12','2026-01-13','2026-01-14']}
    assert set(absent)=={(d,a) for d,a in confirmed if a in names}
    known=close.isna()
    source=dict(panels={6:source_raw},known_halts=known,valuation_close=carry,events=cash,dates=dates,raw_close=close,turnover=dailyamt.loc[dates],adv=adv,
        buy=buy,sell=sell,limit_up=up,limit_down=down,reference=ref,halted=absent,published_ref_max_error=audit.max().max())
    total_hist=pd.concat([adjusted.pct_change(fill_method=None).iloc[1:],ret.iloc[[0]]])
    assert len(total_hist)==120 and np.isfinite(total_hist).all().all()
    cov=total_hist.cov().to_numpy()
    source['history_returns']=total_hist
    if absent and not carry_halts:
        return entry,cov,None,source
    if absent:
        entry['status']='documented_halt_carry_for_valuation_only'
    trajectory=(1+ret.iloc[1:]).cumprod()
    total=pd.concat([pd.DataFrame(1.,index=[START],columns=assets),trajectory])
    p=MarketPath(total.to_numpy(),adv.to_numpy(),buy.to_numpy(),sell.to_numpy(),np.diff(dates).astype('timedelta64[D]').astype(int),
        np.sqrt(cov.diagonal()),total_hist.to_numpy())
    p.raw_prices=carry.to_numpy();p.members=names;p.dates=dates
    p.reported_total=ret[names].to_numpy();p.reported_price=(carry/previous-1)[names].to_numpy()
    p.no_equity_div=ent[names].eq(0).to_numpy()
    # Ex-date economic entitlement. Cash ledger must use the separate payment date.
    p.cash_dividends=ent.to_numpy()/p.raw_prices[0]
    return entry,cov,p,source


def intraday(entry,cov,path,source,evaluator):
    """Use the previously frozen minute scenario builder, without editing its cache."""
    import china_preclose_data as tape
    from china_preclose_pilot import intraday_window
    assets=path.members+FUNDS
    marks(assets)
    with patch.object(tape,'CACHE',CACHE/'minutes'):
        return intraday_window(entry,cov,path,source,last_trade=True,evaluator=evaluator)
