"""Download unadjusted daily reference data, trading calendars and recent 30-minute bars."""

import argparse
import hashlib
import io
import os
import socket
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VALIDATION = ROOT / "outputs/data_validation_20261123"
CACHE = ROOT / "outputs/20261124_cn_1430_data"
OUT = DATA / "cn_963_1430_close"
START, END = "2013-01-01", "2026-11-24"
HF = "ba589a11534825044fe5a6b84838f50ba8d8d188"
REPO = "https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv"
WHEEL = VALIDATION / "china_locked_sources/baostock-0.9.4-py3-none-any.whl"


def roster():
    path = DATA / "标的清单.xlsx"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "31b26857328d8aa4cb7c3b3e5b78348cb651bc5de56c40bed5c7a3d778ae039a"
    )
    prefix = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as z:
        strings = ["".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = [
        [strings[int(c.find(prefix + "v").text)] for c in row.findall(prefix + "c")]
        for row in sheet.iter(prefix + "row")
    ]
    assert rows[0] == ["标的代码", "标的名称"] and all(c.endswith(".SZ") for c, n in rows[1:])
    result = {c[:6]: n for c, n in rows[1:]}
    assert len(result) == len(rows) - 1 == 963
    return result


def record(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def public_api():
    global bs
    if not WHEEL.exists():
        from importlib.metadata import version

        if version("baostock") != "0.9.4":
            raise RuntimeError("Install baostock 0.9.4")
    else:
        sys.path.insert(0, str(WHEEL))
    import baostock as bs

    socket.setdefaulttimeout(30)
    login()


def login():
    r = bs.login()
    if r.error_code != "0":
        raise RuntimeError(r.error_msg)


def frame(r):
    rows = []
    while r.error_code == "0" and r.next():
        rows.append(r.get_row_data())
    if r.error_code != "0":
        raise RuntimeError(r.error_msg)
    return pd.DataFrame(rows, columns=r.fields)


def meta():
    # Use the calendar and listing-date snapshot obtained with query_trade_dates and
    # query_stock_basic. Rebuild these inputs offline with the same exchange dates.
    here = Path(__file__).parent
    days = pd.read_csv(here / "market_days.csv")
    cal = pd.DataFrame({"calendar_date": pd.date_range(START, END).strftime("%Y-%m-%d")})
    cal["is_trading_day"] = cal.calendar_date.isin(days.calendar_date).astype(int).astype(str)
    assert days.calendar_date.max() == END and len(days) == 3372
    record(cal, CACHE / "calendar.parquet")
    if not (CACHE / "basics.parquet").exists():
        listing = pd.read_csv(here / "stock_listings.csv")
        record(
            pd.DataFrame({"code": "sz." + listing.code.str[:6], "ipoDate": listing.ipo}),
            CACHE / "basics.parquet",
        )
    for key in ["coverage_by_instrument", "no_bar_day_classification"]:
        path = CACHE / (key + ".parquet")
        r = requests.get(f"{REPO}/resolve/{HF}/metadata/{key}.csv", timeout=90)
        r.raise_for_status()
        record(pd.read_csv(io.BytesIO(r.content), dtype={"symbol": str}), path)


def get(code, kind):
    dest = CACHE / kind / (code + ".parquet")
    if dest.exists():
        return
    fields = "date,code,close,volume,tradestatus" if kind == "daily" else "date,time,code,close,volume"
    for attempt in range(3):
        try:
            start = START if kind == "daily" else "2026-08-01"
            freq = "d" if kind == "daily" else "30"
            d = frame(
                bs.query_history_k_data_plus(
                    "sz." + code, fields, start_date=start, end_date=END, frequency=freq, adjustflag="3"
                )
            )
            if len(d) and set(d.code) != {"sz." + code}:
                raise ValueError(code)
            if kind == "recent" and len(d):
                d = d[d.time.str.slice(8, 12).isin(["1430", "1500"])].copy()
            record(d, dest)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
            login()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["meta", "both", "daily", "recent"])
    args = parser.parse_args()
    if args.kind == "meta":
        meta()
    else:
        inventory = pd.read_csv(Path(__file__).parent / "stock_listings.csv")
        public_api()
        try:
            for row in inventory.itertuples():
                for kind, available in (("daily", row.bao_daily), ("recent", row.bao_30m)):
                    if available and args.kind in ("both", kind):
                        get(row.code[:6], kind)
        finally:
            bs.logout()
