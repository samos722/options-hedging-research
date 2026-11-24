"""Verify ordinary cash and share events for 21 frozen large/large 50-name gaps."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import subprocess
import time
import numpy as np
import pandas as pd
from china_market_data.china_split_universe_sources import request,PUBLIC,clean,day_list,contextual_date,ratio_hits
from provider_audit import OUT
from split_policy import HERE

ROOT=OUT/'china_locked_actions'
YEARS=range(2019,2024)
def target():
    d=pd.concat([pd.read_csv(HERE/f'china_locked_eras_{y}.csv.gz') for y in YEARS])
    return d[d.adv_band.eq('high')&d.cap_band.eq('large')&d.names.eq(50)&d.status.isin(
        ['share_rights_or_payment_timing','daily_returns_unreconciled'])].sort_values('signal')

def evidence():
    root=OUT/'china_action_audit/derived'
    x=pd.concat([pd.read_pickle(root/f'china_universe_{y}_evidence.pkl') for y in YEARS])
    t=target()
    return x[x.adv_band.eq('high')&x.cap_band.eq('large')&x.names.eq(50)&x.signal.isin(t.signal)&x.method.isna()].copy()

def get(doc,dest):
    if not dest.exists():
        pdf=request('https://static.cninfo.com.cn/'+doc['adjunctUrl']).content
        assert pdf.startswith(b'%PDF')
        dest.write_bytes(pdf)
    txt=dest.with_suffix('.txt')
    if not txt.exists():subprocess.run(['pdftotext','-layout',str(dest),str(txt)],check=True)
    return clean(txt.read_text())

def sources():
    rows=evidence()
    stock=pd.read_csv(OUT/'china_action_audit/2018-12-01/stock_actions.csv',dtype={'stkcd':str})
    stock['ann']=pd.to_datetime(stock.annodt.astype('Int64').astype(str),format='%Y%m%d',errors='coerce')
    joined=rows.merge(stock[['stkcd','exdistdt','ann']].groupby(['stkcd','exdistdt']).ann.min().reset_index(),
                      left_on=['asset','day'],right_on=['stkcd','exdistdt'],how='left',validate='many_to_one')
    master=json.loads((OUT/'china_split_universe/szse_stock.json').read_text())['stockList']
    org={x['code']:x['orgId'] for x in master}
    def one(r):
        f=ROOT/(r.asset+'_'+r.day)
        f.mkdir(parents=True,exist_ok=True)
        out=dict(signal=r.signal,asset=r.asset,day=r.day,events=r.events,stock_ratio=r.shares,rights=r.rights,cash=r.ex_cash,
                 source_pay=r.pay_dates,record=None,listed=None,issuer_cash=None,issuer_ratio=None,notice=None,url=None,sha256=None,verified=False)
        if r.asset=='510500':return out
        try:
            day=pd.Timestamp(r.day);ann=r.ann if pd.notna(r.ann) else day-pd.Timedelta(days=12)
            cached=f/'inventory.json'
            if not cached.exists():
                v=dict(pageNum=1,pageSize=80,column='szse',tabName='fulltext',plate='',
                    seDate=str((min(ann,day)-pd.Timedelta(days=5)).date())+'~'+str((day+pd.Timedelta(days=1)).date()))
                if r.asset in org:v['stock']=r.asset+','+org[r.asset]
                else:v.update(stock='',searchkey=r.asset)
                result=request(PUBLIC+'/new/hisAnnouncement/query',v).json()
                if result.get('hasMore'):raise ValueError('issuer search paginated')
                cached.write_text(json.dumps([x for x in (result.get('announcements') or []) if x['secCode']==r.asset],ensure_ascii=False))
            candidates=[]
            for x in json.loads(cached.read_text()):
                name=re.sub('<[^>]*>','',x['announcementTitle'])
                if not re.search('权益分[派配].{0,8}实施|(?:利润分配|分红派息|派息).{0,5}实施|配股发行公告|配股说明书|权益分派方案调整',name):continue
                if '实施后调整' in name:continue
                txt=get(x,f/x['adjunctUrl'].split('/')[-1])
                txt=re.sub(r'年(\d{1,2})\s*([月])',r'年\1\2',txt)
                if r.asset=='300151':txt=txt.replace('2023年51月26日','2023年5月26日')
                record=contextual_date(txt,'(?:股权|权益)登记日(?:为|是)?',length=30)
                ex=contextual_date(txt,r'除权除息日|除息日|除权日|除权\(息\)日|除权除息日期',length=32)
                dates=day_list(txt)
                if r.day not in dates:continue
                pref=pd.Timestamp(x['announcementTime'],unit='ms',tz='Asia/Shanghai').date().isoformat()
                candidates.append((x,txt,record,ex,pref))
            if not candidates:return out|dict(reason='no matching issuer text')
            x,txt,record,ex,pref=sorted(candidates,key=lambda t:t[4])[-1]
            url='https://static.cninfo.com.cn/'+x['adjunctUrl'];fpath=f/x['adjunctUrl'].split('/')[-1]
            exact_record=[d for d in record if d<r.day]
            ds=sorted(date for date in day_list(txt) if date<r.day)
            confirmed_cash=r.ex_cash==0
            cash_amounts=[float(v)/10 for v in re.findall(r'每10股.{0,12}?(?:派(?:发)?|分派)(?:[现金红利人民币股息税前含税:()￥ ]{0,22})([0-9]+(?:\.[0-9]+)?)元',txt)]
            cash_amounts.extend(float(x)/10 for x in re.findall(r'派(?:发|送)?(?:现金(?:股利|红利)?|人民币|红利|息|现|送)?(?:人民币)?([0-9.]+)元',txt))
            cash_amounts.extend(float(x)/10 for x in re.findall(r'每10股.{0,22}?(?:分配|现金红利)(?:人民币)?([0-9.]+)元',txt))
            cash_amounts.extend(float(x)/10 for x in re.findall(r'每10股派发现金股利人民币([0-9.]+)\(含税',txt))
            near=[v for v in cash_amounts if abs(v-r.ex_cash)<max(1e-5,abs(r.ex_cash)*1e-5)]
            confirmed_cash|=bool(near)
            listed=contextual_date(txt,'(?:无限售条件流通股|无限售条件流通股份|送转股|新增股份|转增股份|转增股)[^。]{0,18}?上市(?:交易)?日',length=25)
            listed |= contextual_date(txt,'起始交易日|上市流通日|新增可流通股份上市日|转增股份上市日')
            credit=contextual_date(txt,'直接记入|直接计入',backward=True)
            if r.asset=='002839' and '代派的A股股东现金红利及转增股份' in txt:credit|=contextual_date(txt,'直接划入',backward=True,length=70)
            rats=ratio_hits(txt)
            near_ratio=sorted((a for a in rats if abs(a-r.shares)<1e-6),key=lambda a:abs(a-r.shares))
            out.update(record=exact_record[0] if len(exact_record)==1 else (max(exact_record) if exact_record else None),listed=r.day if r.day in listed else None,
                issuer_cash=near[0] if near else (0. if r.ex_cash==0 else None),issuer_ratio=near_ratio[0] if near_ratio else None,credit=r.day if r.day in credit else None,
                notice=pref,url=url,sha256=hashlib.sha256(fpath.read_bytes()).hexdigest(),
                text_cash=','.join(map(str,sorted(set(cash_amounts)))),text_ratios=','.join(map(str,sorted(rats))),
                text_record=','.join(sorted(record)),text_listing=','.join(sorted(listed)))
            if r.asset=='002460':
                div=pd.read_parquet(OUT/'china_forward_source/actions.parquet').query("ts_code=='002460.SZ' and ex_date=='20220704'")
                assert len(div)==1 and div.iloc[0].div_listdate=='20220704' and div.iloc[0].stk_div==.4
                out.update(listed=r.day,credit=r.day,secondary_listing='TuShare div_listdate; issuer confirmed issue but gave no A share credit time')
            out['verified']=bool(out['record'] and (r.day in ex) and confirmed_cash and
                (r.shares==0 or (out['listed'] and out['credit'] and out['issuer_ratio'] is not None)) and not r.rights)
            return out
        except Exception as e:
            return out|dict(reason=str(e))
    with ThreadPoolExecutor(3) as pool:res=list(pool.map(one,joined.itertuples()))
    pd.DataFrame(res).to_csv(HERE/'china_locked_actions_sources.csv',index=False)
    print('events and verified',len(res),sum(r['verified'] for r in res),flush=True)


def settlement_audit():
    """Independently match dated source fields and inspect exceptional notices."""
    from china_forward_source_external import DAT,REV
    import requests
    frame=pd.read_csv(HERE/'china_locked_actions_sources.csv',dtype={'asset':str})
    raw=OUT/'china_forward_source/actions.parquet'
    if not raw.exists():
        from china_forward_source_external import BASE,PATHS
        raw=ROOT/'independent_stock_dividend.parquet'
        if not raw.exists():raw.write_bytes(request(BASE+PATHS['actions']).content)
    external=pd.read_parquet(raw)
    known=external[external.ts_code.str.endswith('.SZ') & external.div_proc.eq('实施')].copy()
    known['asset']=known.ts_code.str[:6]
    known['day']=pd.to_datetime(known.ex_date).dt.strftime('%Y-%m-%d')
    paired=frame[frame.verified].merge(known,on=['asset','day'],how='left')
    assert len(paired)==frame.verified.sum()==140 and not paired.duplicated(['asset','day']).any()
    def date(field):return pd.to_datetime(paired[field]).dt.strftime('%Y-%m-%d')
    assert (paired.record==date('record_date')).all()
    cash=paired.cash.gt(0);shares=paired.stock_ratio.gt(0)
    assert paired.loc[cash,'source_pay'].str[:10].eq(date('pay_date')[cash]).all()
    assert (paired.loc[cash,'issuer_cash']-paired.loc[cash,'cash_div_tax']).abs().max()<1.1e-6
    assert date('div_listdate')[shares].eq(paired.day[shares]).all()
    assert np.allclose(paired.issuer_ratio[shares],paired.stk_div[shares],rtol=0,atol=1.1e-6)
    items=[('000088','rights','https://static.cninfo.com.cn/finalpage/2020-08-19/1208196218.PDF'),
           ('000088','annual','https://static.cninfo.com.cn/finalpage/2021-04-17/1209710587.PDF'),
           ('510500','arrangement','https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-08-23/510500_20220823_1_aMMa3ZNB.pdf'),
           ('510500','final','https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf')]
    proof=[]
    for code,key,url in items:
        p=ROOT/f'{code}_{key}.pdf';pt=p.with_suffix('.txt')
        if not p.exists():p.write_bytes(requests.get(url,timeout=25).content)
        assert p.read_bytes().startswith(b'%PDF')
        subprocess.run(['pdftotext','-layout',str(p),str(pt)],check=True)
        text=clean(pt.read_text()).replace(',','')
        if key=='rights':assert '306961747' in text and '3.86' in text and '1.6' in text
        if key=='annual':assert '306961747' in text and '2020-09-03' in day_list(text)
        if key=='final':assert '1.14539' in text and ('进位' in text or '进一' in text)
        proof.append(dict(asset=code,kind=key,url=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(proof).to_csv(HERE/'china_locked_actions_exception_docs.csv',index=False)
    return dict(ordinary_asset_days=len(paired),cash_pay_dates=int(cash.sum()),stock_listing_dates=int(shares.sum()),
        cash_ex_equals_pay=bool(date('pay_date')[cash].eq(paired.day[cash]).all()),independent_snapshot=f'{DAT}@{REV}')


if __name__=='__main__':
    sources()
    print(settlement_audit())
