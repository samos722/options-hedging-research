"""Download pinned turnover and pre-2013 warm-up prices from the project's TuShare archive."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "outputs" / HERE.name
SOURCE = "https://huggingface.co/datasets/zzlmgg/Quant_DataLake/resolve/18256032931a7189f113019cea967ed07c68b604/00_Source_Data/tushare/stock/quotes"
ROSTER = pd.read_csv(HERE.parent / "20261124_cn_1430_data/stock_listings.csv")
CODES = sorted(ROSTER.code.str[:6])
SYMBOLS = set(ROSTER.code) | {"300114.SZ"}


def download(job):
    table, year = job
    dest = CACHE / f"{table}_{year}.parquet"
    if dest.exists():
        return
    with requests.Session() as client:
        client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            ),
        )
        url = f"{SOURCE}/{table}/year={year}/{table}_{year}.parquet"
        response = client.get(url, timeout=(10, 120))
        response.raise_for_status()
    data = pd.read_parquet(BytesIO(response.content))
    data = data[data.ts_code.isin(SYMBOLS)].copy()
    day = pd.to_datetime(data.trade_date.astype(str))
    data = data[
        ~(
            (data.ts_code.eq("302132.SZ") & day.lt("2025-02-17"))
            | (data.ts_code.eq("300114.SZ") & day.ge("2025-02-17"))
        )
    ].drop_duplicates()
    data["ts_code"] = data.ts_code.replace({"300114.SZ": "302132.SZ"})
    assert not data.duplicated(["ts_code", "trade_date"]).any()
    data.to_parquet(dest.with_suffix(".tmp"), index=False)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                download,
                [("daily", y) for y in range(2011, 2027)] + [("adj_factor", y) for y in (2011, 2012, 2013)],
            )
        )
