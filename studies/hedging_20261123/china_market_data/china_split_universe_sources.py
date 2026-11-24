"""Retrieve and inventory issuer notices on the exact 56 audited positive-share events."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import subprocess
import time

import pandas as pd
import requests

from provider_audit import OUT

CACHE = OUT / "china_split_universe"
PUBLIC = "https://www.cninfo.com.cn"
HEADERS = {"User-Agent":"Mozilla/5.0","Referer":PUBLIC+"/new/commonUrl/pageOfSearch",
           "X-Requested-With":"XMLHttpRequest"}


def events():
    derived = OUT/"china_action_audit"/"derived"
    all_rows = pd.concat([pd.read_pickle(f) for f in sorted(derived.glob("china_universe_*_evidence.pkl"))])
    use = all_rows.query("adv_band=='low' and cap_band=='small' and names==100 and shares>0").copy()
    assert len(use)==56 and use.signal.nunique()==31 and not use.duplicated(["asset","day"]).any()
    src = pd.read_csv(OUT/"china_action_audit"/"2018-12-01"/"stock_actions.csv",dtype={"stkcd":str})
    result = use.merge(src[src.disttyp.eq("SD")],left_on=["asset","day"],right_on=["stkcd","exdistdt"],validate="one_to_one")
    assert len(result)==56
    return result.sort_values(["day","asset"])


def request(url, payload=None):
    for retry in range(3):
        try:
            if payload is None:
                reply=requests.get(url,headers=HEADERS,timeout=20)
            else:
                reply=requests.post(url,data=payload,headers=HEADERS,timeout=20)
            reply.raise_for_status()
            return reply
        except requests.RequestException:
            if retry==2:
                raise
            time.sleep(1+retry)


def inventory():
    CACHE.mkdir(parents=True,exist_ok=True)
    stock_file=CACHE/"szse_stock.json"
    if not stock_file.exists():
        stock_file.write_bytes(request(PUBLIC+"/new/data/szse_stock.json").content)
    stock=pd.DataFrame(json.loads(stock_file.read_text())["stockList"]).set_index("code")
    def obtain(r):
        folder=CACHE/(r.day+"_"+r.asset)
        folder.mkdir(exist_ok=True)
        raw=folder/"notices_to_listing.json"
        if not raw.exists():
            day=pd.to_datetime(str(r.annodt))
            values=dict(pageNum=1,pageSize=80,column="szse",tabName="fulltext",plate="",
                        seDate=str((day-pd.Timedelta(days=5)).date())+"~"+str((pd.Timestamp(r.day)+pd.Timedelta(days=2)).date()))
            if r.asset in stock.index:
                values["stock"]=r.asset+","+stock.loc[r.asset,"orgId"]
            else:
                values.update(stock="",searchkey=r.asset)
            result=request(PUBLIC+"/new/hisAnnouncement/query",values).json()
            rows=[row for row in result.get("announcements") or [] if row["secCode"]==r.asset]
            raw.write_text(json.dumps(rows,ensure_ascii=False))
        rows=json.loads(raw.read_text())
        good=[]
        for x in rows:
            title=re.sub("<.*?>","",x["announcementTitle"])
            if ("实施" in title and ("权益分派" in title or "权益分配" in title or "股本" in title or "利润分配" in title)) or ("转增" in title and ("重整" in title or "除权" in title or "每股转增股数" in title)):
                good.append(x)
        files=[]
        for x in good:
            path=x["adjunctUrl"]
            f=folder/path.split("/")[-1]
            t=f.with_suffix(".txt")
            if not f.exists():
                b=request("https://static.cninfo.com.cn/"+path).content
                assert b.startswith(b"%PDF")
                f.write_bytes(b)
            if not t.exists():
                subprocess.run(["pdftotext","-layout",str(f),str(t)],check=True)
            files.append(dict(title=re.sub("<.*?>","",x["announcementTitle"]),path=path,
                              sha256=hashlib.sha256(f.read_bytes()).hexdigest(),text=t.name))
        (folder/"manifest.json").write_text(json.dumps(files,ensure_ascii=False,indent=2))
        return r.asset,r.day,len(files),[re.sub("<.*?>","",x["announcementTitle"]) for x in rows] if not files else []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for code,date,n,names in pool.map(obtain,events().itertuples()):
            print(code,date,n,names,flush=True)


if __name__=="__main__":
    inventory()

def clean(text):
    import unicodedata
    return re.sub(r"\s+","",unicodedata.normalize("NFKC",text)).replace("〇","0")


def day_list(text):
    return [f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for y,m,d in
            re.findall(r"(20\d\d)年(\d{1,2})月(\d{1,2})日",text)]


def contextual_date(text, keyword, backward=False, length=45):
    values=set()
    for match in re.finditer(keyword,text):
        part=text[max(0,match.start()-length):match.start()] if backward else text[match.end():match.end()+length]
        found=day_list(part)
        if found:
            values.add(found[-1] if backward else found[0])
    return values


def ratio_hits(text):
    # Quote only local numeric snippets for verification, with separate label for transfer vs cash.
    return {float(num)/10 for num in re.findall(r"(?:每10股.{0,14}?(?:转增|送红股|送转|送股)|(?:转增|送红股|送转)(?:股份)?(?:每10股)?)[为:]?([\d.]+)股",text)
            if num.rstrip(".").replace(".","",1).isdigit()}


def snapshot_terms(r):
    folder=CACHE/(r.day+"_"+r.asset)
    manifest=json.loads((folder/"manifest.json").read_text())
    if r.asset=="300010":
        primary=[a for a in manifest if "事项实施的提示" in a["title"]][0]
    else:
        primary=[a for a in manifest if re.search("权益分[配派]实施的?公告|利润分配实施公告|转增股本的?实施公告",a["title"])][0]
    for report in manifest:
        assert hashlib.sha256((folder/report["text"]).with_suffix(".PDF").read_bytes()).hexdigest()==report["sha256"]
    before=clean((folder/primary["text"]).read_text())
    latest=primary
    if r.asset=="003001":
        latest=[a for a in manifest if "每股转增股数" in a["title"]][0]
    after=clean((folder/latest["text"]).read_text())
    fields=dict(signal=r.signal,asset=r.asset,day=r.day,ratio=float(r.shares),physical_ratio=float(r.shares),
                prior_ratio=float(r.shares),cash=float(r.ex_cash),known_on=primary["path"].split("/")[1],
                final_on=latest["path"].split("/")[1],original_url="https://static.cninfo.com.cn/"+primary["path"],
                original_sha256=primary["sha256"],final_url="https://static.cninfo.com.cn/"+latest["path"],
                final_sha256=latest["sha256"])
    if r.asset=="300010":
        assert "不向原股东分配" in before and "全部用于" in before
        assert r.ex_cash == 0
        fields.update(physical_ratio=0.,prior_ratio=0.,scope="reorganization_no_old_holder_award",
                      record="2023-12-26",credit=r.day,listed=r.day,remaining_fraction="none")
        assert all(d in day_list(before) for d in (fields["record"],r.day))
        return fields
    ratio=ratio_hits(after)
    expected=float(r.shares)
    if r.asset in ("002208","300453"):
        bonus=re.search(r"每10股送红股([0-9.]+)股",after)
        transfer=re.search(r"每10股转增([0-9.]+)股",after)
        ratio={(float(bonus.group(1))+float(transfer.group(1)))/10}

    if r.asset=="003001":
        assert "0.3992772股" in after and "0.3994521股" in after
        fields["prior_ratio"]=.3994521
        ratio.add(.3992772)
    # Verify the gross public distribution, avoiding after-tax rates lower in the same paragraph.
    if r.ex_cash:
        hits=[float(x)/10 for x in re.findall(r"(?:每10股.{0,22}?)?派(?:发)?(?:现金(?:股利|红利)?|人民币|红利|息|现|送)?(?:人民币)?([0-9.]+)元",after)]
        closest=min(hits,key=lambda x:abs(x-r.ex_cash))
        assert abs(closest-r.ex_cash)<1e-6, (r.asset,"gross cash",r.ex_cash,hits)
        fields["cash"]=closest
    record=contextual_date(after,"股权登记日为?[:]?")
    ex=contextual_date(after,r"除权除息日为?[:]?|除权日\(除息日\)")
    credit=contextual_date(before,"直接记入|直接计入",backward=True)
    listed=contextual_date(before,"起始交易日|上市流通日|新增可流通股份上市日|转增股份上市日")
    fraction=bool(re.search(r"不足[1一]股",before)) and ("尾数" in before or "小数点" in before)
    fields.update(scope="ordinary_award",record="|".join(sorted(v for v in record if v<r.day)[-1:]),
                  credit=r.day if r.day in credit else "",listed=r.day if r.day in listed else "",
                  remaining_fraction="registry_tail_rank" if fraction else "unverified")
    assert any(abs(v-expected)<1e-8 for v in ratio), (r.asset,expected,ratio)
    assert r.day in ex and fields["credit"] and fields["listed"] and fields["record"], (r.asset,ex,credit,listed)
    return fields
