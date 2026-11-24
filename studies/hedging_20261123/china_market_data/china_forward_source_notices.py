"""Verify the January cash events and documented suspensions against issuer filings."""
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from china_market_data.china_forward_source import CACHE
from china_forward_source_external import fetch
from china_market_data.china_split_universe_sources import request, PUBLIC, clean, day_list
from provider_audit import OUT
from split_policy import HERE

FUND_URL='https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-01-09/510500_20260109_5K7U.pdf'
def filings(code):
    root=CACHE/'notices';root.mkdir(exist_ok=True)
    path=root/(code+'.json')
    if not path.exists():
        known=json.loads((OUT/'china_split_universe/szse_stock.json').read_text())['stockList']
        org=next(x['orgId'] for x in known if x['code']==code)
        payload=dict(pageNum=1,pageSize=75,column='szse',tabName='fulltext',plate='',stock=code+','+org,seDate='2025-12-26~2026-01-20')
        data=request(PUBLIC+'/new/hisAnnouncement/query',payload).json()
        assert not data['hasMore']
        path.write_text(json.dumps(data['announcements'],ensure_ascii=False))
    rows=json.loads(path.read_text());out=[]
    for r in rows:
        title=re.sub('<[^>]*>','',r['announcementTitle'])
        if not re.search('停牌|复牌|权益分派实施|权益分配实施|利润分配实施|分红派息实施|^关于撤销因重整',title):continue
        url='https://static.cninfo.com.cn/'+r['adjunctUrl']
        p=fetch('notice_'+r['adjunctUrl'].split('/')[-1].split('.')[0],url,'.pdf')
        t=p.with_suffix('.txt')
        subprocess.run(['pdftotext','-layout',str(p),str(t)],check=True)
        txt=clean(t.read_text())
        print(code,title,url,flush=True)
        out.append(dict(symbol=code,title=title,announcement=str(pd.Timestamp(r['announcementTime'],unit='ms',tz='Asia/Shanghai').date()),
            url=url,sha256=json.loads(p.with_suffix('.json').read_text())['sha256'],text=t,doc=txt))
    return out

def verify():
    codes=['000608','000821','301555','002357','002946','000157','300990','002911','002140']
    with ThreadPoolExecutor(3) as pool: rows=[r for part in pool.map(filings,codes) for r in part]
    p=fetch('510500_distribution',FUND_URL,'.pdf')
    t=p.with_suffix('.txt');subprocess.run(['pdftotext','-layout',str(p),str(t)],check=True)
    tx=clean(t.read_text());ds=set(day_list(tx))
    assert {'2026-01-15','2026-01-16','2026-01-21'}<=ds and '0.6200' in tx
    import china_forward_source_panel as panel
    ev=panel.events(codes[2:])
    published=[]
    for x in ev.itertuples():
        if x.symbol=='510500':
            published.append(dict(symbol=x.symbol,announcement=str(x.announcement.date()),kind='cash',url=FUND_URL,
                sha256=json.loads(p.with_suffix('.json').read_text())['sha256']))
            continue
        rs=[r for r in rows if r['symbol']==x.symbol and ('分派实施' in r['title'] or '分配实施' in r['title'] or '派息实施' in r['title'])]
        assert len(rs)==1,(x,rs)
        r=rs[0];assert {str(x.record.date()),str(x.ex.date()),str(x.pay.date())}<=set(day_list(r['doc']))
        assert str(x.announcement.date())==r['announcement']
        matches=re.findall(r'(?:每10股[^。]{0,45}?派(?:发)?(?:人民币)?(?:现金(?:红利)?)?(?:人民币)?)([0-9.]+)元',r['doc'])
        assert any(abs(float(c)/10-x.cash)<1e-7 for c in matches),(x.symbol,matches)
        published.append(dict(symbol=x.symbol,announcement=r['announcement'],kind='cash',url=r['url'],sha256=r['sha256']))
    if not {'2026-01-08','2026-01-12','2026-01-15'}<=set(day_list(''.join(r['doc'] for r in rows if r['symbol']=='000608'))):
        raise ValueError('000608 missing initial, extension, or opening reference')
    if not {'2026-01-19','2026-01-20'}<=set(day_list(''.join(r['doc'] for r in rows if r['symbol']=='000821'))):
        raise ValueError('000821 missing halt or reopening reference')
    for code in codes[:2]:
        selected=[r for r in rows if r['symbol']==code]
        for r in selected:
            published.append(dict(symbol=code,announcement=r['announcement'],kind=r['title'],url=r['url'],sha256=r['sha256']))
    pd.DataFrame(published).to_csv(HERE/'china_forward_source_notices.csv',index=False)

if __name__=='__main__':verify()
