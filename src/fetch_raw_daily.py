"""新浪不复权日线（含成交量、成交额）→ data/stocks_raw/：用于收盘价相对当日 VWAP（成交额 / 成交量）的偏离。
只拉 963 只里已有行情的股票，已存在的跳过（不改动已有数据）。

python -m src.fetch_raw_daily
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .config import DATA_DIR
from . import stock_pipeline as P

RAW_DIR = DATA_DIR / "stocks_raw"


def fetch_one(code):
    import akshare as ak
    path = RAW_DIR / f"{code}.csv"
    if path.exists():
        return code, "skip"
    for i in range(4):
        try:
            d = ak.stock_zh_a_daily(symbol=f"sz{code}", start_date="20160101", end_date="20261030", adjust="")
            if len(d):
                d.to_csv(path, index=False)
                return code, len(d)
        except Exception:
            time.sleep(2 * (i + 1))
    return code, "fail"


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    codes = [c for c in info.code if (P.STOCK_DIR / f"{c}.csv").exists()]
    fails = []
    with ThreadPoolExecutor(4) as ex:
        for n, f in enumerate(as_completed([ex.submit(fetch_one, c) for c in codes])):
            c, r = f.result()
            if r == "fail":
                fails.append(c)
            if n % 200 == 0:
                print(n, len(fails), flush=True)
    print("done; fail:", len(fails), fails[:10])
