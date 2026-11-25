"""Add 5-minute unadjusted bars from the pinned Baostock-based bulk archive, 2022 onward."""

import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
from bulk import request
from sources import CACHE, END, record, roster

BASE = "https://huggingface.co/datasets/CryUshio/ashare-market-base/resolve/de48d435bf1366e038f36be839507645e41f0c0c/base/5min_clean"


def year(y):
    dst = CACHE / "recent_archive" / f"{y}.parquet"
    if dst.exists():
        return
    local = CACHE / "bulk5" / f"{y}.parquet"
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        temp = local.with_suffix(".tmp")
        r = request(f"{BASE}/year={y}/part-0.parquet", stream=True)
        with r, temp.open("wb") as handle:
            for block in r.iter_content(4 << 20):
                handle.write(block)
        pq.ParquetFile(temp)
        os.replace(temp, local)
    pf = pq.ParquetFile(local)
    names = set(roster()) | {"300114"}
    parts = []
    for i in range(pf.num_row_groups):
        bounds = pf.metadata.row_group(i).column(0).statistics
        if bounds and bounds.min > "399999":
            continue
        d = pf.read_row_group(i, columns=["stock_code", "datetime", "close", "volume"]).to_pandas()
        dt = pd.to_datetime(d.datetime)
        select = (
            d.stock_code.isin(names)
            & dt.dt.hour.isin([14, 15])
            & ((dt.dt.hour * 100 + dt.dt.minute).isin([1430, 1500]))
            & (dt < pd.Timestamp(END) + pd.Timedelta(days=1))
        )
        d = d.loc[select, ["stock_code", "close", "volume"]].copy()
        d["timestamp"] = dt[select]
        parts.append(d)
    data = pd.concat(parts, ignore_index=True)
    # The series used either the old or new ticker in some vintages.
    data.loc[(data.stock_code == "300114") & (data.timestamp < "2025-02-17"), "stock_code"] = "302132"
    record(data, dst)
    print(y, len(data), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(year, [2025, 2026, 2024, 2023, 2022]))
    # Coalesce identical duplicate aliases, let the assembler reject genuinely conflicting marks.
    d = pd.concat(
        [pd.read_parquet(p) for p in sorted((CACHE / "recent_archive").glob("*.parquet"))],
        ignore_index=True,
    )
    for code, g in d.groupby("stock_code"):
        record(g.drop(columns="stock_code"), CACHE / "extra" / (code + ".parquet"))
