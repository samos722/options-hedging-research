"""Download dated public exchange responses. Run stages in order; completed keys resume."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import requests
import urllib3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
OLD = ROOT / "outputs/data_validation_20261123"
START, END = date(2015, 2, 9), date(2026, 11, 23)
CFFEX = "http://www.cffex.com.cn/sj"
SSE = "https://query.sse.com.cn/commonQuery.do"
SSE_K = "https://yunhq.sse.com.cn:32042/v1/sho/dayk/"
SZSE = "https://www.szse.cn/api/report/ShowReport"
SZSE_K = "https://www.szse.cn/api/market/ssjjhq/getHistoryData"
THREAD = threading.local()
PACE_LOCK = threading.Lock()
next_request = 0.0


def pace(kind):
    global next_request
    interval = float(os.getenv("OPTION_REQUEST_INTERVAL", "0.5" if kind.startswith("sz_") else "0"))
    if interval > 0:
        with PACE_LOCK:
            wait = next_request - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            next_request = time.monotonic() + interval


def connect():
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / "sources.sqlite", timeout=90)
    db.execute("pragma journal_mode=WAL")
    db.execute("pragma synchronous=NORMAL")
    db.execute("""create table if not exists source (
        kind text, key text, url text, retrieved text, sha256 text, bytes integer,
        status text, payload blob, primary key(kind,key))""")
    db.execute("create table if not exists failure(kind text,key text,url text,error text,primary key(kind,key))")
    return db


def contents(payload):
    return gzip.decompress(payload)


def cached_old(kind, key):
    if kind == "cf_month":
        p = OLD / "cffex_index_iv_mark" / f"historysj_{key}_zip_{key}.zip"
        receipt = p.with_suffix(".zip.json")
    elif kind == "cf_day":
        p = OLD / "cffex_index_iv_mark" / f"hqsj_rtj_{key[:6]}_{key[6:]}_{key}_1.csv"
        receipt = p.with_suffix(".csv.json")
    elif kind == "sz_risk":
        p = OLD / "china_szse_option_source" / f"risk_{key}.xlsx"
        receipt = p.with_suffix(".json")
    elif kind == "sh_risk":
        p = ROOT / "outputs/20261123_cn_option_sources" / f"sse_risk_{key}.raw"
        receipt = p.with_suffix(".json")
    elif kind == "sz_bar":
        p = OLD / "china_szse_option_source" / f"chart_{key}_True.raw"
        receipt = p.with_suffix(".json")
        other = ROOT / "outputs/20261123_cn_option_sources" / f"szse_bar_{key}.raw"
        if other.is_file():
            p, receipt = other, other.with_suffix(".json")
    else:
        return None
    if p.is_file() and receipt.is_file():
        raw = p.read_bytes()
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Archive checksum error: {p}")
        return raw, record["url"], record.get("retrieved_utc")


def request_url(kind, key):
    if kind == "cf_month":
        return f"{CFFEX}/historysj/{key}/zip/{key}.zip", {}
    if kind == "cf_day":
        return f"{CFFEX}/hqsj/rtj/{key[:6]}/{key[6:]}/{key}_1.csv", {}
    if kind == "sh_risk":
        return SSE, {"sqlId": "SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L", "trade_date": key.replace("-", "")}
    if kind == "sz_risk":
        return SZSE, {"SHOWTYPE": "xlsx", "CATALOGID": "option_hyfxzb", "txtSearchDate": key, "TABKEY": "tab1"}
    if kind == "sz_risk_meta":
        return SZSE + "/data", {"CATALOGID": "option_hyfxzb", "txtSearchDate": key, "PAGENO": 1}
    if kind == "sz_totals":
        return SZSE + "/data", {"CATALOGID": "option_jycchztj", "txtSearchDate": key}
    if kind == "sh_totals":
        return SSE, {"sqlId": "COMMON_SSE_ZQPZ_YSP_QQ_SJTJ_MRTJ_CX", "tradeDate": key.replace("-", "")}
    if kind == "sh_listing":
        return SSE, {"sqlId": "SSE_ZQPZ_YSP_OPTZSXT_ADJUST_INFO_HYXG_SEARCH_L", "adjustDate": key.replace("-", ""), "isPagination": "false"}
    if kind == "sh_bar":
        return SSE_K + key, {"select": "date,open,high,low,close,volume,amount,open_interest", "begin": 0, "end": -1}
    if kind == "sz_bar":
        return SZSE_K, {"code": key, "marketId": 70, "cycleType": 32, "moduleType": "realoption"}
    raise ValueError(kind)


def check(kind, key, raw):
    if kind == "cf_month":
        with ZipFile(io.BytesIO(raw)) as archive:
            names = [n for n in archive.namelist() if re.fullmatch(key + r"\d{2}_1\.csv", n)]
            if not names or archive.testzip():
                raise ValueError("Incomplete or unexpected monthly ZIP")
    elif kind == "cf_day":
        if not raw.lstrip().startswith("合约代码".encode("gbk")):
            raise ValueError("Missing daily market CSV header")
    elif kind == "sz_risk":
        with ZipFile(io.BytesIO(raw)) as archive:
            if not archive.read("xl/worksheets/sheet1.xml") or archive.testzip():
                raise ValueError("Invalid Shenzhen workbook")
    elif kind == "sh_listing":
        rows = json.loads(raw)["result"]
        if not rows:
            return "empty"
        if any(r["ADJUST_DATE"] != key.replace("-", "") for r in rows):
            raise ValueError("Different SSE listing date")
    elif kind in ("sh_risk", "sh_totals"):
        rows = json.loads(raw)["result"]
        if not rows:
            return "empty"
        if any(r["TRADE_DATE"] != key for r in rows):
            raise ValueError("Different risk-sheet date")
    elif kind in ("sz_risk_meta", "sz_totals"):
        page = json.loads(raw)[0]
        if not page["data"] and int(page["metadata"]["recordcount"]) == 0:
            return "empty"
        if page["metadata"]["subname"] != key:
            raise ValueError("Different Shenzhen report date")
    elif kind == "sh_bar":
        market = json.loads(raw)
        if str(market.get("code")) != key:
            raise ValueError(f"Unexpected SSE contract: {str(market)[:100]}")
        rows = market.get("kline") or []
        if int(market["total"]) != len(rows):
            raise ValueError("Partial SSE bar response")
        if not rows:
            return "empty"
    elif kind == "sz_bar":
        market = json.loads(raw)
        if str(market.get("code")) == "-1" and "历史K线数据获取失败" in str(market.get("message")):
            return "unavailable"
        if str(market.get("code")) != "0" or market.get("data", {}).get("code") != key:
            raise ValueError(f"Unexpected Shenzhen response: {str(market)[:90]}")
        if not market["data"].get("picupdata"):
            return "empty"
    return "ok"


def fetch(kind, key):
    url, params = request_url(kind, key)
    prior = cached_old(kind, key)
    if prior:
        raw, origin, stamp = prior
        status = check(kind, key, raw)
    else:
        if not hasattr(THREAD, "session"):
            THREAD.session = requests.Session()
        referer = "https://www.szse.cn/option/quotation/delay/marketprice/index.html" if kind.startswith("sz") else "https://www.sse.com.cn/" if kind.startswith("sh") else "http://www.cffex.com.cn/"
        for attempt in range(3):
            try:
                pace(kind)
                headers = {"Referer": referer, "User-Agent": "Mozilla/5.0"}
                address = os.environ.get("SZSE_HTTPS_ADDRESS") if kind.startswith("sz_") else None
                if address:
                    # Use a working public DNS answer when the local resolver's route is down.
                    # Preserve the official Host header, TLS SNI and certificate validation.
                    if not hasattr(THREAD, "sz_pool"):
                        THREAD.sz_pool = urllib3.HTTPSConnectionPool(address, server_hostname="www.szse.cn",
                            assert_hostname="www.szse.cn", cert_reqs="CERT_REQUIRED", ca_certs=requests.certs.where())
                    req = requests.Request("GET", url, params=params).prepare()
                    resp = THREAD.sz_pool.request("GET", req.path_url, headers={**headers, "Host": "www.szse.cn"},
                        timeout=urllib3.Timeout(connect=6, read=25), retries=False, redirect=False)
                    if resp.status != 200:
                        raise IOError(f"SZSE HTTP {resp.status}")
                    raw, origin = resp.data, req.url
                else:
                    r = THREAD.session.get(url, params=params, timeout=(6, 25), headers=headers)
                    if kind == "sh_bar" and r.status_code == 404:
                        raw, origin, status = r.content, r.url, "http_404"
                        break
                    r.raise_for_status()
                    raw, origin = r.content, r.url
                status = check(kind, key, raw)
                break
            except (requests.RequestException, urllib3.exceptions.HTTPError, ValueError, KeyError, IOError) as exc:
                if attempt == 2 or (isinstance(exc, requests.HTTPError) and exc.response.status_code == 404):
                    raise
                time.sleep(1 + attempt)
        stamp = datetime.now(timezone.utc).isoformat()
    return (kind, key, origin, stamp, hashlib.sha256(raw).hexdigest(), len(raw), status, gzip.compress(raw, compresslevel=1, mtime=0))


def run_jobs(db, tasks, workers):
    done = set(db.execute("select kind,key from source"))
    pending = [k for k in tasks if k not in done]
    print(f"stage tasks={len(tasks)} to_fetch={len(pending)}", flush=True)
    errors = consecutive_errors = index = 0
    queue = iter(pending)
    with ThreadPoolExecutor(workers) as pool:
        futures = {}
        paused = False
        while True:
            while not paused and len(futures) < workers:
                job = next(queue, None)
                if job is None:
                    break
                futures[pool.submit(fetch, *job)] = job
            if not futures:
                break
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                index += 1
                kind, key = futures.pop(future)
                try:
                    item = future.result()
                except Exception as exc:
                    errors += 1
                    consecutive_errors += 1
                    origin, params = request_url(kind, key)
                    url = requests.Request("GET", origin, params=params).prepare().url
                    db.execute("insert or replace into failure values(?,?,?,?)", (kind, key, url, str(exc)[:700]))
                    if errors <= 5:
                        print(f"{kind} {key}: {exc}", flush=True)
                    if consecutive_errors >= 8:
                        paused = True
                else:
                    consecutive_errors = 0
                    db.execute("insert or replace into source values(?,?,?,?,?,?,?,?)", item)
                    db.execute("delete from failure where kind=? and key=?", (kind, key))
                db.commit()
                if index % 500 == 0:
                    print(f"{index}/{len(pending)}, failures={errors}", flush=True)
        if paused:
            raise SystemExit(f"Source repeatedly failed. Saved progress after {index}/{len(pending)} requests.")
    print(f"stage finished, failures={errors}", flush=True)


def calendar(db):
    days = set()
    for (body,) in db.execute("select payload from source where kind='cf_month'"):
        with ZipFile(io.BytesIO(contents(body))) as z:
            days.update(n[:8] for n in z.namelist() if re.fullmatch(r"\d{8}_1\.csv", n))
    days.update(k for (k,) in db.execute("select key from source where kind='cf_day'"))
    return sorted(date.fromisoformat(k[:4] + "-" + k[4:6] + "-" + k[6:]) for k in days
                  if START.strftime("%Y%m%d") <= k <= END.strftime("%Y%m%d"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["calendar", "risk", "bars", "controls", "cached", "listings"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--venue", choices=["sh", "sz"], help="Limit the risk, controls or bars stage to one exchange")
    args = p.parse_args()
    with connect() as db:
        if args.stage == "calendar":
            tasks = []
            day = START.replace(day=1)
            while day < END.replace(day=1):
                tasks.append(("cf_month", day.strftime("%Y%m")))
                day = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
            while day <= END:
                if day.weekday() < 5:
                    tasks.append(("cf_day", day.strftime("%Y%m%d")))
                day += timedelta(days=1)
        elif args.stage == "cached":
            tasks = [("sz_risk", p.stem[5:]) for p in (OLD / "china_szse_option_source").glob("risk_*.xlsx")]
            ids = {p.stem.split("_")[1] for p in (OLD / "china_szse_option_source").glob("chart_9*_True.raw")}
            ids.update(p.stem.split("_")[-1] for p in (ROOT / "outputs/20261123_cn_option_sources").glob("szse_bar_*.raw"))
            tasks.extend(("sz_bar", ident) for ident in sorted(ids))
        elif args.stage == "listings":
            tasks = [("sh_listing", day.isoformat()) for day in calendar(db)]
        elif args.stage in ("risk", "controls"):
            kinds = ("sh_risk", "sz_risk") if args.stage == "risk" else ("sz_risk_meta", "sh_totals", "sz_totals")
            tasks = [(kind, day.isoformat()) for day in calendar(db)
                     for kind in kinds if kind.startswith("sh") or day >= date(2019, 12, 23)]
        else:
            with (OUT / "contracts.csv").open(encoding="utf-8-sig") as f:
                contracts = sorted(csv.DictReader(f), key=lambda r: (r["last_risk_date"], r["contract_id"]), reverse=True)
                tasks = [(r["venue"].lower() + "_bar", r["contract_id"]) for r in contracts]
        if args.venue:
            tasks = [t for t in tasks if t[0].startswith(args.venue + "_")]
        if args.venue == "sz" and args.stage != "bars":
            tasks.sort(key=lambda x: x[1], reverse=True)
        run_jobs(db, tasks, args.workers)


if __name__ == "__main__":
    main()
