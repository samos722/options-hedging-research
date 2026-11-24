"""Exchange-listed A-share warrant source audit. Fetch once, then verify offline."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.special import ndtr
from math import exp, log, sqrt

from provider_audit import OUT, connect

HERE = Path(__file__).resolve().parents[1]
CACHE = OUT / "china_warrant_audit" / "signed"
DAYS = ("2006-07-03", "2006-07-04")
SOURCES = {
    "paper03.html": "https://finance.sina.com.cn/stock/t/20060704/0000778194.shtml",
    "paper04.html": "https://finance.sina.com.cn/stock/t/20060705/0000780841.shtml",
    "contracts.pdf": "https://www.anderson.ucla.edu/documents/areas/fac/finance/warrant_main.pdf",
    "baosteel_ex.pdf": "https://static.cninfo.com.cn/finalpage/2006-05-19/17123502.PDF",
    "baosteel_terms.pdf": "https://static.cninfo.com.cn/finalpage/2006-08-22/18086298.PDF",
    "wuhan_ex.html": "https://finance.sina.com.cn/stock/t/20060609/0000736031.shtml",
    "wuhan_issuer_terms.pdf": "https://static.cninfo.com.cn/finalpage/2006-11-15/18856053.PDF",
    "changhong_issue.pdf": "https://static.cninfo.com.cn/finalpage/2009-08-17/55982710.PDF",
    "changhong_shares.pdf": "https://static.cninfo.com.cn/finalpage/2011-08-22/59850317.PDF",
}
# The early-expiring securities absent from the 2007–09 study's 48-issue table.
EARLY = {"580000":"600019", "580001":"600005", "580998":"600004", "580999":"600005",
         "030001":"000898", "038002":"000002", "038005":"000027"}
# Printed numbers in the archived daily table, where old HTML concatenates columns.
# Underlying unadjusted close, published break-even premium %, published IV %.
PRINTED = {
    ("2006-07-03","580000"):(4.41,16.1,118.5), ("2006-07-04","580000"):(4.37,15.0,109.2),
    ("2006-07-03","580001"):(2.84,26.3,127.4), ("2006-07-04","580001"):(2.77,26.2,120.9),
}
TERMS = {"580000":(4.20,"2006-08-30"), "580001":(2.62,"2006-11-22")}

SQL = {
    "catalog": """SELECT n.nspname,c.relname,has_schema_privilege(n.oid,'USAGE'),
            has_table_privilege(c.oid,'SELECT') FROM pg_namespace n
            JOIN pg_class c ON c.relnamespace=n.oid WHERE n.nspname LIKE 'csmar%'
            AND c.relkind IN ('v','r','m','p','f') ORDER BY 1,2""",
    "fields": """SELECT table_schema,table_name,column_name FROM information_schema.columns
            WHERE table_schema LIKE 'csmar%' AND (column_name ILIKE '%warrant%' OR
            (table_schema='csmar_funds' AND table_name='fund_ptf_warrant'))
            ORDER BY 1,2,ordinal_position""",
    "fund_example": """SELECT warrantcode,warrantname,startdate,enddate,shares,fairvalue
            FROM csmar_funds.fund_ptf_warrant WHERE warrantcode IS NOT NULL
            ORDER BY enddate, warrantcode, fundid LIMIT 1""",
    "spot": """SELECT stkcd,trddt,clsprc,dnshrtrd FROM csmar_trade.trdnew_dalyr
            WHERE stkcd=ANY(%s) AND trddt=ANY(%s::date[]) ORDER BY stkcd,trddt""",
}


def signed(name, origin, obtain, fetch):
    path = CACHE / name
    receipt = path.with_name(name + ".sha256.json")
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"Run --fetch first for {name}")
        payload = obtain()
        if name.endswith(".pdf") and not payload.startswith(b"%PDF"):
            raise ValueError(f"{name}: expected PDF")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        receipt.write_text(json.dumps({"origin": origin, "sha256": hashlib.sha256(payload).hexdigest()}))
    payload = path.read_bytes()
    expected = json.loads(receipt.read_text())
    assert expected == {"origin": origin, "sha256": hashlib.sha256(payload).hexdigest()}, name
    return payload


def web(name, url, fetch):
    def download():
        res = requests.get(url, timeout=(8,25), headers={"User-Agent": "Mozilla/5.0"})
        res.raise_for_status()
        return res.content
    return signed(name, url, download, fetch)


def paper(day, fetch):
    name = "paper" + day[-2:] + ".html"
    html = web(name, SOURCES[name], fetch).decode("gb18030")
    p = BeautifulSoup(html, "html.parser")
    text = p.get_text()
    assert f"2006年7月{int(day[-2:])}日" in text and "数据由平安证券提供" in text
    rows = []
    side = None
    for para in p.find_all("p"):
        row = "".join(para.stripped_strings).strip()
        if row in ("认购权证", "认沽权证"):
            side = "call" if row == "认购权证" else "put"
        m = re.match(r"^(\d{6})[\u4e00-\u9fff]+[A-Z]{2,3}1(\d+\.\d{3})", row)
        if m:
            assert side is not None
            rows.append((m[1],side,float(m[2]),row))
    assert len(rows) == len({r[0] for r in rows}) == 27
    return rows


def trade_periods(fetch):
    name = "contracts.pdf"
    web(name, SOURCES[name], fetch)
    pdf = subprocess.check_output(["pdftotext","-layout",str(CACHE/name),"-"]).decode()
    rows = []
    for line in pdf.splitlines():
        m = re.match(r"^[A-Za-z]+\s+(\d{6})\s+(\d{6})\s+(Call|Put)\b",line)
        if m:
            start, end, _, _ = re.findall(r"\d\d/\d\d/\d{4}",line)
            rows.append((*m.groups(),pd.to_datetime(start,format="%m/%d/%Y"),pd.to_datetime(end,format="%m/%d/%Y")))
    frame = pd.DataFrame(rows, columns=["code","stock","type","begin","end"])
    assert len(frame) == frame.code.nunique() == 48 and frame.stock.nunique() == 41
    return frame


def tencent(code, fetch):
    ticker = ("sh" if code.startswith(("5","6")) else "sz") + code
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=" + ticker + ",day," + ",".join(DAYS) + ",10,"
    data = json.loads(web(ticker+".json",url,fetch))
    if data.get("code") != 0:
        raise ValueError(f"{ticker}: explicit upstream error {data.get('msg')}")
    obj = data["data"]
    rows = obj.get(ticker,{}).get("day",[]) if isinstance(obj,dict) else []
    out = {}
    for row in rows:
        day, opn, close, high, low, volume, *_ = row
        opn,close,high,low,volume = map(float,(opn,close,high,low,volume))
        assert day in DAYS and day not in out and low <= min(opn,close) <= max(opn,close) <= high and low>0
        out[day] = (close,volume)
    return out


def wrds(stocks, warrants, fetch):
    args = (sorted(set(stocks)|set(warrants)),list(DAYS))
    result = {}
    conn = None
    try:
        for key, sql in SQL.items():
            params = args if key == "spot" else ()
            def query():
                nonlocal conn
                if conn is None:
                    conn = connect()
                with conn.cursor() as cur:
                    cur.execute(sql,params or None)
                    return json.dumps(cur.fetchall(), default=str).encode()
            origin = json.dumps([sql,params])
            result[key] = json.loads(signed("wrds_"+key+".json",origin,query,fetch))
    finally:
        if conn is not None:
            conn.close()
    return result


def call(s,k,t,r,vol):
    d1 = (log(s/k)+(r+vol**2/2)*t)/(vol*sqrt(t))
    return s*ndtr(d1) - k*exp(-r*t)*ndtr(d1-vol*sqrt(t))


def early_overlap(periods):
    books = pd.read_csv(HERE/"china_early_clock_books.csv")
    checked = []
    for book in books.itertuples():
        path = OUT/"china_early_clock"/book.start/"roster.json"
        roster = json.loads(path.read_text())
        assert len(set(roster)) == book.fixed == 50
        assert hashlib.sha256("\n".join(roster).encode()).hexdigest() == book.roster_hash
        active = periods[(periods.begin<=book.end)&(periods.end>=book.start)]
        checked.append(dict(start=book.start,end=book.end,fixed=book.fixed,
                        dated_warrant_underlyings=active.stock.nunique(),
                        joint_underlyings=len(set(roster)&set(active.stock))))
    return pd.DataFrame(checked)


def run(fetch, early=False):
    for name,url in SOURCES.items():
        web(name,url,fetch)
    periods = trade_periods(fetch)
    stock_of = dict(zip(periods.code,periods.stock)) | EARLY
    panels = {day:paper(day,fetch) for day in DAYS}
    codes = sorted({r[0] for panel in panels.values() for r in panel})
    assert all(len(panel)==len(codes) for panel in panels.values())
    tickers = {code:tencent(code,fetch) for code in codes}
    stocks = {stock_of[code] for code in codes}
    db = wrds(stocks,codes,fetch)
    spot = {(day,code):float(px) for code,day,px,volume in db["spot"] if px and int(volume)>0}
    assert all(code not in codes for code,_,_,_ in db["spot"])
    assert len(db["spot"]) == len({(r[0],r[1]) for r in db["spot"]}) == 2*len(stocks)
    broad, sample, local = [], [], []
    for day, panel in panels.items():
        counts = {}
        for side in ("call","put","all"):
            rows = [r for r in panel if side=="all" or r[1]==side]
            counts[side+"_contracts"] = len(rows)
            counts[side+"_underlyings"] = len({stock_of[r[0]] for r in rows})
        for code,side,published,row in panel:
            vendor,volume = tickers[code].get(day,(None,None))
            exact = vendor == published and volume is not None and volume > 0
            local.append(dict(date=day,code=code,stock=stock_of[code],side=side,matched=exact,
                              paper_close=published,tencent_close=vendor,vendor_volume=volume))
            if code not in TERMS:
                continue
            assert exact
            k, expiry = TERMS[code]
            s = spot[day,stock_of[code]]
            s_print, premium, pubiv = PRINTED[day,code]
            t = (date.fromisoformat(expiry)-date.fromisoformat(day)).days/365
            assert s == s_print and f"{s:.2f}{premium:.1f}{pubiv:.1f}" in row
            assert abs(100*((published+k)/s-1)-premium)<0.051
            vals = []
            for r in (0.0,0.0225):
                assert max(s-k*exp(-r*t),0)<published<s
                vol = brentq(lambda v: call(s,k,t,r,v)-published,0.000001,10)
                assert abs(call(s,k,t,r,vol)-published)<1e-9
                vals.append(vol*100)
            assert round(vals[1], 1) == pubiv
            sample.append(dict(date=day,code=code,stock=stock_of[code],days=round(t*365),
                               formula_iv_r0_pct=vals[0],formula_iv_r225_pct=vals[1],published_iv_pct=pubiv))
        localday = [r for r in local if r["date"]==day]
        broad.append(dict(date=day,**counts,paper_vendor_positive_volume_exact=sum(r["matched"] for r in localday),
                          csmar_positive_volume_underlyings=sum((day,stock) in spot for stock in stocks)))
    receipt = pd.DataFrame(local)
    receipt.to_csv(CACHE/"per_warrant_source.csv",index=False)
    ivs = pd.DataFrame(sample)
    assert len(ivs)==4
    ivs.to_csv(CACHE/"per_name_iv.csv",index=False)
    changes = []
    for code, group in ivs.sort_values("date").groupby("code"):
        first,last = group.iloc[0],group.iloc[-1]
        changes.append(dict(code=code,underlying=first.stock,first=first.date,last=last.date,
                            iv_change_pp_r225=last.formula_iv_r225_pct-first.formula_iv_r225_pct,
                            iv_change_pp_r0=last.formula_iv_r0_pct-first.formula_iv_r0_pct,
                            published_iv_change_pp=last.published_iv_pct-first.published_iv_pct,
                            max_abs_published_gap_pp=(group.formula_iv_r225_pct-group.published_iv_pct).abs().max()))
    pd.DataFrame(changes).to_csv(HERE/"china_warrant_iv_changes.csv",index=False,float_format="%.6f")
    if early:
        overlap = early_overlap(periods)
        overlap.to_csv(HERE/"china_warrant_early_overlap.csv",index=False)
        print(overlap.to_string(index=False))
    summary = pd.DataFrame(broad)
    summary.to_csv(HERE/"china_warrant_coverage.csv",index=False)
    # Maxima within the authors' 2007-01-04 to 2009-10-16 panel only.
    # A change in an active count can first occur only at a trading-interval start.
    begin,end = pd.Timestamp("2007-01-04"),pd.Timestamp("2009-10-16")
    observations = []
    for d in sorted({begin} | {x for x in periods.begin if begin<=x<=end}):
        active = periods[(periods.begin<=d)&(periods.end>=d)]
        calls = active[active.type.eq("Call")]
        observations.append([d.date(),len(active),active.stock.nunique(),len(calls),calls.stock.nunique()])
    peaks = pd.DataFrame(observations,columns=["date","contracts","names","calls","call_names"])
    print(summary.to_string(index=False))
    print(ivs.to_string(index=False))
    print("2007–09 maxima",peaks.iloc[:,1:].max().to_dict())
    print("WRDS catalog, schema+SELECT, matched relation names",len(db["catalog"]),
          sum(u and s for _,_,u,s in db["catalog"]),
          [r[:2] for r in db["catalog"] if re.search("warr|wrnt|wnt|wrt|option|deriv",r[1])])
    print("visible warrant columns",sorted({(s,t) for s,t,c in db["fields"] if "warrant" in c}))
    print("WRDS sampled warrant rows, positive-volume stock rows",sum(code in codes for code,_,_,_ in db["spot"]),len(spot))
    print("missing/conflicting OHLC",receipt[~receipt.matched][["date","code"]].values.tolist())


if __name__=="__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--fetch", action="store_true",help="Fetch missing raw inputs into ignored cache.")
    ap.add_argument("--early",action="store_true",help="Verify the three existing private fixed-roster receipts.")
    opts = ap.parse_args()
    run(opts.fetch, opts.early)
