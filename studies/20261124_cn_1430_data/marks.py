"""For residual gaps, verify the last price already traded by 14:30 against a complete bar sequence."""

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from bulk import ARCHIVE, request
from sources import CACHE, HF, OUT, REPO, VALIDATION, record

CLOCK = ("10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30")
COLS = ["date", "price", "end", "last_label", "mark_kind", "source"]


def prove(group, expected, source):
    group = group.sort_index()
    if group.index.has_duplicates:
        return
    end = group.loc["15:00", "close"] if "15:00" in group.index else np.nan
    earlier = group.loc[:"14:30"]
    observed = earlier[earlier.volume.gt(0) & earlier.close.gt(0)]
    if observed.empty:
        return
    fallback = (
        round(float(observed.close.iloc[-1]), 2),
        end,
        observed.index[-1],
        "one_price_witness",
        source,
    )
    if not set(expected).issubset(group.index):
        return fallback
    bars = group.loc[list(expected)]
    if bars.volume.isna().any() or bars.volume.lt(0).any():
        return fallback
    active = bars[bars.volume.gt(0) & bars.close.gt(0)]
    if active.empty:
        return fallback
    last = active.iloc[-1]
    close = round(float(last.close), 2)
    trailing = bars.loc[active.index[-1] :].close
    if trailing.isna().any() or (trailing.sub(close).abs() > 0.0051).any():
        return fallback
    kind = "positive_label_bar" if active.index[-1] == "14:30" else "last_traded_mark"
    return (close, end, active.index[-1], kind, source)


def parse(d, dates, expected, source):
    out = []
    for date, g in d[d.date.isin(dates)].groupby("date"):
        p = prove(g.set_index("time"), expected, source)
        if p:
            out.append((date, *p))
    return pd.DataFrame(out, columns=COLS)


def archived(job):
    (code, y), data = job
    path = CACHE / "archive_marks" / f"{code}_{y}.parquet"
    if path.exists():
        return
    r = request(f"{ARCHIVE}/A股分钟/2000-2024/{y}/30分钟/sz{code}.csv")
    d = pd.DataFrame(columns=COLS)
    if r is not None:
        b = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig").rename(
            columns={"日期": "date", "时间": "time", "收盘": "close", "成交量": "volume"}
        )
        b.time = b.time.str[:5]
        d = parse(b, set(data.date), CLOCK, "OpenFinMind_30m")
    record(d, path)


def minute(job):
    code, g = job
    dest = CACHE / "minute_marks" / f"{code}.parquet"
    if dest.exists():
        return
    d = pd.DataFrame(columns=COLS)
    local = VALIDATION / "china_clock_labels" / f"{code}.parquet"
    if local.exists():
        b = pd.read_parquet(local, columns=["timestamp", "close", "volume"])
    else:
        r = request(f"{REPO}/resolve/{HF}/data/stock_1m/SZ/{code}.parquet")
        if r is None:
            record(d, dest)
            return
        b = pd.read_parquet(io.BytesIO(r.content), columns=["timestamp", "close", "volume"])
    # Include the auction or the first interval when the vendor supplies either, plus all
    # subsequent minutes up to 14:30. Zero-volume trailing bars must carry the same price.
    b = b[b.timestamp.dt.normalize().isin(pd.to_datetime(g.date))].copy()
    b["date"] = b.timestamp.dt.strftime("%Y-%m-%d")
    b["time"] = b.timestamp.dt.strftime("%H:%M")
    expected = [
        t.strftime("%H:%M") for t in pd.date_range("2000-01-01 09:31", "2000-01-01 11:30", freq="min")
    ] + [t.strftime("%H:%M") for t in pd.date_range("2000-01-01 13:01", "2000-01-01 14:30", freq="min")]
    rows = []
    for date, group in b.groupby("date"):
        extra = sorted(set(group.time) & {"09:25", "09:30", "13:00"})
        p = prove(group.set_index("time"), sorted(expected + extra), "HF_1m_history")
        if p:
            rows.append((date, *p))
    record(pd.DataFrame(rows, columns=COLS), dest)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["archive", "minute"])
    mode = p.parse_args().mode
    d = pd.read_csv(OUT / "missing_dates.csv", dtype={"code": str})
    d = d[d.needs_1430].copy()
    d["year"] = d.date.str[:4].astype(int)
    jobs = (
        list(d[d.year <= 2024].groupby(["code", "year"]))
        if mode == "archive"
        else list(d.groupby("code"))
    )
    with ThreadPoolExecutor(6 if mode == "archive" else 4) as pool:
        for i, _ in enumerate(pool.map(archived if mode == "archive" else minute, jobs), 1):
            if i % 100 == 0:
                print(i, len(jobs), flush=True)
