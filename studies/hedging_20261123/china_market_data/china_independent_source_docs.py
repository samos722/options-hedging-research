"""Implementation notices and cash resets for the 50 fixed issuers. No strategy inputs from later disclosures."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import re
import subprocess

import pandas as pd
import requests

from china_market_data.china_forward_source import CACHE as PREVIOUS
from china_market_data.china_forward_source_tape import frozen
from china_market_data.china_split_universe_sources import PUBLIC, clean, day_list, request
from provider_audit import OUT

CACHE=OUT/"china_independent_source"
CACHE.mkdir(exist_ok=True)
NAMES=frozen("high","large",50)
FUNDS=["510500","159915"]


def fetch(name,url,payload=None):
    p=CACHE/name
    m=p.with_suffix(p.suffix+".json")
    sig=dict(url=url,payload=payload)
    if not p.exists():
        r=request(url,payload)
        p.write_bytes(r.content)
        m.write_text(json.dumps(sig|{"sha256":sha256(r.content).hexdigest()},ensure_ascii=False))
    meta=json.loads(m.read_text())
    assert all(meta[k]==v for k,v in sig.items()) and sha256(p.read_bytes()).hexdigest()==meta["sha256"],p
    return p


def prose(url):
    p=fetch(url.split("/")[-1],url)
    assert p.read_bytes()[:4]==b"%PDF"
    return clean(subprocess.check_output(["pdftotext","-layout",str(p),"-"]).decode())


@lru_cache(None)
def constituents():
    return {r["code"]:r["orgId"] for r in json.loads((OUT/"china_split_universe/szse_stock.json").read_text())["stockList"]}


def announcements(code,start,end):
    form=dict(pageNum=1,pageSize=60,column="szse",tabName="fulltext",plate="",stock=code+","+constituents()[code],seDate=start+"~"+end)
    p=fetch(f"notice_{code}_{start}_{end}.raw",PUBLIC+"/new/hisAnnouncement/query",form)
    d=json.loads(p.read_bytes())
    assert not d["hasMore"]
    return [(re.sub("<[^>]*>","",r["announcementTitle"]),"https://static.cninfo.com.cn/"+r["adjunctUrl"],
             pd.Timestamp(r["announcementTime"],unit="ms",tz="Asia/Shanghai").strftime("%Y%m%d"))
            for r in d["announcements"] or [] if code in r["secCode"]]


def distributions():
    d=pd.read_parquet(PREVIOUS/"actions.parquet")
    return d[d.ts_code.str[:6].isin(NAMES)&d.ex_date.between("20260203","20260805")].copy()


def check(r):
    code=r.ts_code[:6]
    ann=pd.Timestamp(r.imp_ann_date)
    parts=announcements(code,str((ann-pd.Timedelta(days=2)).date()),str((ann+pd.Timedelta(days=2)).date()))
    matches=[(title,url,date) for title,url,date in parts if re.search("权益分派实施|分红派息实施|权益分配实施|利润分配实施|分红派息公告",title)]
    results=[]
    for title,url,date in matches:
        text=prose(url)
        dates=set(day_list(text))
        cash10=float(r.cash_div_tax)*10
        amounts=[float(v) for v in re.findall(r"(?:每(?:十|10)(?:股|份)[^。；]{0,65}?)(?:派(?:发|送)?(?:现金红利|现金股利|现金|股息|红利|息)?(?:人民币)?)([0-9.]+)",text) if v.strip(".")]
        datematch=all(str(pd.Timestamp(getattr(r,x)).date()) in dates for x in ("record_date","ex_date","pay_date"))
        cashmatch=any(abs(v-cash10)<.000015 for v in amounts)
        results.append(dict(symbol=code,ex=r.ex_date,published=date,record=r.record_date,pay=r.pay_date,cash=float(r.cash_div_tax),
                            bonus=float(r.stk_div or 0),url=url,matched_dates=datematch,matched_cash=cashmatch,title=title,
                            published_matches_vendor=date==r.imp_ann_date))
    return results


def collect():
    with ThreadPoolExecutor(3) as pool:
        result=[x for parts in pool.map(check,distributions().itertuples()) for x in parts]
    data=pd.DataFrame(result);data.to_parquet(CACHE/"notices.parquet",index=False)
    print("rows, dates, cash",len(data),data.matched_dates.sum(),data.matched_cash.sum())




def capco():
    from bs4 import BeautifulSoup
    url="https://www.capco.org.cn/dataFile/zsxfb/hyfl/hyfljg/d9221cd5eb1448e5956f0e9d84ecba89.js"
    p=fetch("capco25h2.js",url)
    article=json.loads(p.read_bytes().decode().split("=",1)[1].strip().rstrip(";"),strict=False)
    assert (article["date"],article["title"])==("2026-04-03","2025年下半年上市公司行业分类结果")
    for mode,label in [("code","按股票代码排序"),("industry","按行业排序")]:
        links=[x["href"].strip() for x in BeautifulSoup(article["text"],"html.parser").select("a[href]") if label in x.get_text(strip=True)]
        assert len(links)==1 and links[0].startswith("https://sp.capco.org.cn:")
        fetch("capco25h2_"+mode+".pdf",links[0])


if __name__=="__main__":
    capco()
    collect()
