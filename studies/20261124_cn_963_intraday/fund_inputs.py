"""Combine audited fund closes with date-matched raw 14:30 observations for ETF order sizing."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
import pandas as pd
import requests
from market_sources import CACHE, ROOT

BASE = "https://huggingface.co/datasets/neigezhu/china-etf-1min-ohlcv/resolve/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d/data/etf_1m"
FUNDS = ["159915", "510300", "510500", "159845", "159939"]


def prepare(code):
    unit = ROOT / "outputs/20261124_cn_fee_objective/fund_quotes" / (code + ".csv")
    df = pd.read_csv(unit, parse_dates=["date"]).set_index("date")
    venue = "SH" if code.startswith("5") else "SZ"
    if code != "159939":
        r = requests.get(f"{BASE}/{venue}/{code}.parquet", timeout=80)
        r.raise_for_status()
        bars = pd.read_parquet(BytesIO(r.content), columns=["timestamp", "close", "volume"])
        bars["date"] = bars.timestamp.dt.normalize()
        clock = bars.timestamp.dt.strftime("%H:%M")
        mid = bars[clock.le("14:30") & bars.volume.gt(0)].groupby("date", sort=False).last().close
        prior = df.raw.shift() / df.split
        quote = mid.reindex(df.index)
        df["mid"] = quote.where(quote.div(prior).between(0.79, 1.21))
    else:
        df["mid"] = np.nan
    df.to_parquet(CACHE / f"fund_{code}.parquet")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prepare, FUNDS))
