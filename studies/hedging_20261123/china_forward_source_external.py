"""Pin public snapshots and audit the first 2026 book. Raw rows remain local."""
import hashlib
import json
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from china_market_data.china_forward_source import CACHE
from split_policy import HERE

DAT = 'zzlmgg/Quant_DataLake'
REV = '18256032931a7189f113019cea967ed07c68b604'
BASE = f'https://huggingface.co/datasets/{DAT}/resolve/{REV}/'
TUSHARE = '00_Source_Data/tushare/stock/'
PATHS = {
    'quotes26': TUSHARE+'quotes/daily/year=2026/daily_2026.parquet',
    'factors26': TUSHARE+'quotes/adj_factor/year=2026/adj_factor_2026.parquet',
    'susp26': TUSHARE+'quotes/suspend/year=2026/suspend_2026.parquet',
    'st26': TUSHARE+'basic_info/stock_st/year=2026/stock_st_2026.parquet',
    'actions': TUSHARE+'financials/dividend/dividend.parquet',
    'roster': TUSHARE+'basic_info/stock_list.parquet',
    'tdx_events': '00_Source_Data/tdx/stock/company_events/company_events.parquet',
    'bronze26':'01_Raw_Data/stock_data/daily_quotes/2026.parquet',
}
def fetch(key, url, ext='.parquet'):
    dest=CACHE/(key+ext)
    meta=CACHE/(key+'.json')
    if dest.exists() and meta.exists():
        saved=json.loads(meta.read_text())
        assert saved['url']==url and saved['sha256']==hashlib.sha256(dest.read_bytes()).hexdigest()
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.part')
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.4,status_forcelist=[429,500,502,503,504])))
    referer='https://www.szse.cn/market/overview/index.html' if 'www.szse.cn/' in url else 'https://finance.sina.com.cn/'
    session.headers.update({'User-Agent':'Mozilla/5.0','Referer':referer})
    with session, session.get(url,stream=True,timeout=(10,60)) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for b in r.iter_content(1024*1024): f.write(b)
    tmp.replace(dest)
    meta.write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        retrieved_utc=datetime.now(timezone.utc).isoformat()),indent=2))
    return dest

def pull(k):
    p=fetch(k,BASE+PATHS[k])
    print(k,pq.ParquetFile(p).schema_arrow.names,flush=True)
    return p


CAP_API='https://datacenter-web.eastmoney.com/api/data/v1/get'
START=pd.Timestamp('2026-01-05')
def caps(day):
    pages=[]
    for page in range(1,25):
        params=dict(reportName='RPT_VALUEANALYSIS_DET',columns='SECURITY_CODE,SECUCODE,TRADE_DATE,TOTAL_MARKET_CAP,TOTAL_SHARES,CLOSE_PRICE',
                    filter=f"(TRADE_DATE='{day}')",pageSize=500,pageNumber=page,
                    sortColumns='SECUCODE',sortTypes=1)
        url=requests.Request('GET',CAP_API,params=params).prepare().url
        got=json.loads(fetch(f'caps_{day}_{page}',url,'.raw').read_bytes())['result']
        pages.extend(got['data'])
        if page==got['pages']:break
    assert len(pages)==got['count']
    f=pd.DataFrame(pages)
    assert f.SECUCODE.is_unique and f.TRADE_DATE.str.startswith(day).all()
    f=f[f.SECUCODE.str.match(r'^(00|30)\d{4}\.SZ$')].set_index('SECURITY_CODE').sort_index()
    return f

def book():
    from provider_audit import OUT
    from size_execution import matched_groups
    oldp=OUT/'china_historical_universe/shenzhen_a_2025.csv'
    assert hashlib.sha256(oldp.read_bytes()).hexdigest()==json.loads(oldp.with_suffix('.json').read_text())['sha256']
    old=pd.read_csv(oldp,dtype={'stkcd':str})
    old=old[old.trddt>='2025-06-01']
    days=sorted(old.loc[old.filling.eq(0)&old.dnshrtrd.gt(0),'trddt'].unique())[-120:]
    last=old[old.trddt==days[-1]].set_index('stkcd')
    p=caps(days[-1]);oldchk=last.join(p,how='inner')
    x=oldchk.dropna(subset=['dsmvtll','clsprc','TOTAL_SHARES'])
    print('old checks count',len(x),'rawclose',np.isclose(x.clsprc,x.CLOSE_PRICE,atol=.005,rtol=0).sum())
    for val in [x.TOTAL_MARKET_CAP,x.TOTAL_SHARES*x.CLOSE_PRICE]:
        for scale in [1e3]:
            err=abs(val/scale/x.dsmvtll-1);print('cap check',err.quantile([0,.5,.95,.99,1]).to_dict(),(err < .00001).sum())
    q=pd.read_parquet(CACHE/'quotes26.parquet')
    q=q[(q.trade_date=='20260105')&q.ts_code.str.match(r'^(00|30)\d{4}\.SZ$')].assign(stkcd=lambda a:a.ts_code.str[:6]).set_index('stkcd')
    p=caps(str(START.date()))
    r=pd.read_parquet(CACHE/'roster.parquet')
    r=r[(r.exchange=='SZSE')&r.symbol.str.match(r'^(00|30)\d{4}$')&r.list_date.le('20260105')
        & (r.delist_date.isna()|r.delist_date.ge('20260105'))].set_index('symbol')
    assert r.index.is_unique and not len(q.index.difference(r.index))
    assert q.index.is_unique
    # Reconcile each board to the exchange's historical daily market summary.
    from html import unescape
    ul='https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate=2026-01-05'
    report=json.loads(fetch('official_20260105',ul,'.raw').read_bytes())[0]['data']
    overview={unescape(x['lbmc']).strip():x for x in report}
    for prefix,label in [('00','主板A股'),('30','创业板A股')]:
        assert r.index.str.startswith(prefix).sum()==int(overview[label]['zqsl'])
    halted=pd.read_parquet(CACHE/'susp26.parquet')
    halted=halted[halted.trade_date.eq('20260105')&halted.suspend_type.eq('S')]
    assert set(r.index.difference(q.index))<=set(halted.ts_code.str[:6])
    past=old[old.trddt.isin(days)].copy();raw=past.pivot(index='trddt',columns='stkcd',values='adjprcwd')
    active=past.assign(active=lambda z:z.filling.eq(0)&z.dnshrtrd.gt(0)).pivot(index='trddt',columns='stkcd',values='active').eq(True)
    adv=past.pivot(index='trddt',columns='stkcd',values='dnvaltrd').tail(19).copy()
    # TuShare daily amount in thousands of CNY. A positive adjusted price at t
    # suffices for history eligibility; 119 genuinely variable prior returns already
    # prove positive volatility for these names regardless of the last observed return.
    std=raw.pct_change(fill_method=None).iloc[1:].std()
    eligible=(raw.gt(0).all()&active.iloc[1:].sum().ge(107)&std.gt(1e-7)&adv.notna().all())
    ids=eligible[eligible].index.intersection(q[q.vol.gt(0)&q.close.gt(0)&q.amount.gt(0)].index)
    # missing rates before intersections are evidence; never silently drop a live candidate.
    print('start listings, traded, prev_history+traded, missing cap',len(r),len(q),len(ids),len(ids.difference(p.index)))
    assert ids.isin(last.index).all()
    reported=p.reindex(ids)
    traded_count=len(q)
    start_halted=r.index.difference(q.index).tolist()
    q=q.loc[ids]
    mask=reported.CLOSE_PRICE.notna()
    assert np.allclose(reported.CLOSE_PRICE[mask],q.close[mask],atol=.005,rtol=0)
    A=(adv[ids].sum()+q.amount*1000)/20.
    # CSMAR 12/31 tradable A-line cap includes restricted A shares but excludes
    # B/H lines. Revalue that last known A share count at the fresh A close.
    shares=(last.dsmvtll*1000/last.clsprc).reindex(ids)
    assert shares.gt(0).all()
    fields='SECUCODE,SECURITY_CODE,END_DATE,NOTICE_DATE,TOTAL_A_SHARES,TOTAL_SHARES,TOTAL_SHARES_CHANGE,CHANGE_REASON,INFO_CODE'
    params=dict(reportName='RPT_F10_EH_EQUITY',columns=fields,pageSize=500,pageNumber=1,
                filter="(END_DATE>'2025-12-31')(END_DATE<='2026-01-05')")
    url=requests.Request('GET',CAP_API,params=params).prepare().url
    response=json.loads(fetch('capital_events',url,'.raw').read_bytes())['result']
    assert response['pages']==1 and len(response['data'])==response['count']
    events=pd.DataFrame(response['data'])
    events=events[events.SECURITY_CODE.isin(ids)].copy()
    events=events[events.TOTAL_A_SHARES.sub(events.SECURITY_CODE.map(shares)).abs().gt(2)]
    assert not events.SECURITY_CODE.duplicated().any()
    # Same calendar date without a known time is unavailable.
    usable=events[events.NOTICE_DATE.str[:10]<str(START.date())].set_index('SECURITY_CODE')
    shares.loc[usable.index]=usable.TOTAL_A_SHARES
    def select(v):
        return {(side,cap,n):list(w) for side,cap,n,w in matched_groups(A,v*q.close/1000,START)}
    choices=select(shares)
    later=events[~events.SECURITY_CODE.isin(usable.index)].set_index('SECURITY_CODE')
    revised=shares.copy()
    revised.loc[later.index]=later.TOTAL_A_SHARES
    late_choices=select(revised)
    checks=[]
    for key,names in choices.items():
        band,half,n=key
        checks.append(dict(adv_band=band,cap_band=half,names=n,changed_if_late_share_notices=len(set(names)^set(late_choices[key])),
            order_identical=names==late_choices[key]))
    pd.DataFrame(checks).to_csv(HERE/'china_forward_source_membership.csv',index=False)
    out={n:choices['low','small',n] for n in [50,100]}
    assert set(out[50])<set(out[100])
    m=pd.DataFrame(dict(symbol=out[100],also_50=[i in out[50] for i in out[100]]))
    m.to_csv(CACHE/'fixed.csv',index=False)
    pd.DataFrame(dict(symbol=A.index,adv20=A,known_a_shares=shares,cap_csmar_units=shares*q.close/1000)).to_parquet(CACHE/'eligible.parquet',index=False)
    (CACHE/'books.json').write_text(json.dumps({'_'.join(map(str,k)):v for k,v in choices.items()}))
    source=dict(listed=len(r),daily=traded_count,
       eligible=len(ids),missing_cap_provider=ids.difference(p.index).tolist(),prior_cap_price_overlap=len(x),prior_cap_same_close=int(np.isclose(x.clsprc,x.CLOSE_PRICE,atol=.005,rtol=0).sum()),
       prior_cap_diff_count=int(((x.TOTAL_SHARES*x.CLOSE_PRICE/1000/x.dsmvtll-1).abs()>1e-5).sum()),
       board_listed={k:int(overview[k]['zqsl']) for k in ('主板A股','创业板A股')},
       halted_on_start=start_halted,capital_change_records=len(response['data']),eligible_prior_notice=usable.index.tolist(),eligible_later_notice=later.index.tolist())
    (CACHE/'membership.json').write_text(json.dumps(source,indent=2))
    print(source,checks,flush=True)
    return m

if __name__=='__main__':
    with ThreadPoolExecutor(3) as executor:
        list(executor.map(pull,PATHS))
    book()
