"""Extra unadjusted reference prices, holiday/suspension evidence and gap-specific intraday downloads."""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from sources import CACHE, END, HF, REPO, VALIDATION, record, roster

LAKE = "https://huggingface.co/datasets/zzlmgg/Quant_DataLake/resolve/18256032931a7189f113019cea967ed07c68b604/00_Source_Data/tushare/stock/quotes"
ARCHIVE = "https://huggingface.co/datasets/OpenFinMind/stock_dataset/resolve/51f2e1ea9c53fa9a8c47412724ff18559440521d"
SINA = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
TENCENT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


def request(url, **kwargs):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=(8, 75), **kwargs)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def collect(item):
    kind, key = item
    dest = CACHE / kind / (str(key) + ".parquet")
    if dest.exists():
        return
    if kind == "factor":
        r = request(f"{LAKE}/adj_factor/year={key}/adj_factor_{key}.parquet")
        d = pd.read_parquet(io.BytesIO(r.content))
        d = d[d.ts_code.isin({c + ".SZ" for c in roster()})]
    elif kind == "actions":
        r = request(f"https://finance.sina.com.cn/realstock/company/sz{key}/hfq.js")
        if r is None:
            raise ValueError((kind, key))
        js, _ = json.JSONDecoder().raw_decode(r.text.split("=", 1)[1].lstrip())
        d = pd.DataFrame(js["data"], columns=["d", "f"])
    elif kind in ("tushare", "suspend"):
        table = "daily" if kind == "tushare" else "suspend"
        r = request(f"{LAKE}/{table}/year={key}/{table}_{key}.parquet")
        if r is None:
            raise ValueError((table, key))
        d = pd.read_parquet(io.BytesIO(r.content))
        d = d[d.ts_code.isin({c + ".SZ" for c in roster()})]
        d = d[
            [
                c
                for c in [
                    "ts_code",
                    "trade_date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "vol",
                    "suspend_type",
                    "suspend_timing",
                ]
                if c in d
            ]
        ]
    elif kind == "hf":
        r = request(f"{REPO}/resolve/{HF}/data/stock_1m/SZ/{key}.parquet")
        d = (
            pd.DataFrame(columns=["timestamp", "close", "volume"])
            if r is None
            else pd.read_parquet(io.BytesIO(r.content), columns=["timestamp", "close", "volume"])
        )
        if len(d):
            assert pd.api.types.is_datetime64_any_dtype(d.timestamp)
            d = d[
                (d.timestamp.dt.minute.isin([0, 30]))
                & ((d.timestamp.dt.hour * 100 + d.timestamp.dt.minute).isin([1430, 1500]))
            ]
    elif kind == "raw_daily":
        r = request(SINA, params={"symbol": "sz" + key, "scale": "240", "ma": "no", "datalen": 15})
        d = pd.DataFrame(r.json()).rename(columns={"day": "date"})
        if len(d):
            d = d[d.date <= END][["date", "low", "high", "close", "volume"]]
    elif kind == "sina":
        r = request(SINA, params={"symbol": "sz" + key, "scale": "30", "ma": "no", "datalen": 950})
        d = pd.DataFrame(r.json())
        if len(d):
            d = d[d.day.str.endswith(("14:30:00", "15:00:00"))][["day", "close", "volume"]]
    elif kind == "tencent":
        r = request(TENCENT, params={"param": f"sz{key},day,2026-07-01,{END},160,"})
        js = r.json()
        if str(js["code"]) != "0":
            raise ValueError(js.get("msg"))
        payload = js["data"].get("sz" + key, {}) if isinstance(js["data"], dict) else {}
        d = pd.DataFrame(
            [row[:6] for row in payload.get("day", [])],
            columns=["date", "open", "close", "high", "low", "vol"],
        )
    elif kind == "archive":
        code, year = key.split("_")
        r = request(f"{ARCHIVE}/A股分钟/2000-2024/{year}/30分钟/sz{code}.csv")
        if r is None:
            d = pd.DataFrame(columns=["day", "close", "volume"])
        else:
            raw = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig", dtype={"时间": str})
            d = pd.DataFrame(
                {"day": raw["日期"] + " " + raw["时间"], "close": raw["收盘"], "volume": raw["成交量"]}
            )
            d = d[d.day.str.contains(r" (?:14:30|15:00)(?::00)?$", regex=True)]
    else:
        raise ValueError(kind)
    record(d, dest)


def run(jobs):
    def safe(x):
        try:
            collect(x)
        except (requests.RequestException, ValueError, OSError, KeyError, TypeError) as e:
            print("Download error:", x, repr(e)[:240], flush=True)
            return x

    with ThreadPoolExecutor(max_workers=8) as p:
        fail = []
        for i, err in enumerate(p.map(safe, jobs), 1):
            if err:
                fail.append(err)
            if i % 200 == 0:
                print("processed", i, "of", len(jobs), flush=True)
    if fail:
        raise RuntimeError(f"{len(fail)} downloads failed, rerun to retry")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["bulk", "gaps", "factors", "latest", "tencent"])
    a = p.parse_args()
    if a.mode in ("latest", "tencent"):
        jobs = [("raw_daily" if a.mode == "latest" else "tencent", c) for c in roster()]
    elif a.mode == "factors":
        jobs = [("factor", y) for y in range(2013, 2027)] + [("actions", c) for c in roster()]
    elif a.mode == "bulk":
        jobs = [(k, y) for y in range(2013, 2027) for k in ("tushare", "suspend")]
        jobs.extend(
            ("hf", c)
            for c in roster()
            if not (VALIDATION / "china_preclose" / HF / (c + ".parquet")).exists()
        )
        jobs.extend((k, c) for c in roster() for k in ("sina", "raw_daily"))
    else:
        pairs = pd.read_csv(CACHE / "archive_jobs.csv", dtype={"code": str})
        jobs = [("archive", f"{r.code}_{r.year}") for r in pairs.itertuples(index=False)]
    run(jobs)
