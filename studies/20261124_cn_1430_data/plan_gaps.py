"""Plan stock-year downloads where the first minute archive lacks a verified pair."""

import pandas as pd
from sources import CACHE, HF, VALIDATION

batch = pd.concat(
    [pd.read_parquet(p) for p in sorted((CACHE / "tushare").glob("*.parquet"))], ignore_index=True
)
batch = batch[pd.to_numeric(batch.vol) > 0].copy()
batch["date"] = pd.to_datetime(batch.trade_date)
batch["code"] = batch.ts_code.str[:6]
batch = batch[batch.date.dt.year <= 2024]
jobs = []
for c, g in batch.groupby("code"):
    p = VALIDATION / "china_preclose" / HF / (c + ".parquet")
    if not p.exists():
        p = CACHE / "hf" / (c + ".parquet")
    x = pd.read_parquet(p)
    dates = x.timestamp.dt.normalize()
    idx = (x.timestamp.dt.hour == 14) & (x.timestamp.dt.minute == 30) & (x.volume > 0)
    h = x.loc[idx, "close"].set_axis(dates[idx]).round(2)
    t = x.timestamp.dt.hour == 15
    close = x.loc[t, "close"].set_axis(dates[t]).round(2)
    g = g.set_index("date")
    price = h.reindex(g.index)
    end = close.reindex(g.index)
    bad = (
        price.isna()
        | (price < g.low - 0.006)
        | (price > g.high + 0.006)
        | ((end - g.close).abs() > 0.006)
        | end.isna()
    )
    y = g.index[bad].year.unique()
    for a in y:
        jobs.append((c, a))
print("archive_jobs:", len(jobs), "names:", len({k for k, y in jobs}), flush=True)
pd.DataFrame(jobs, columns=["code", "year"]).to_csv(CACHE / "archive_jobs.csv", index=False)
