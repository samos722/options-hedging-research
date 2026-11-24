"""Independent evidence for missing clocks. Never installs a scenario as an executed price."""

from concurrent.futures import ThreadPoolExecutor

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from china_market_data.china_early_clock import ROOT, STARTS, TABLE, book, read
from china_forward_source_external import BASE, TUSHARE, PATHS, fetch
from china_market_data.china_early_clock_probe import checked, sign
from us_option_pilot import source_connection

UNADJUSTED = "neigezhu/china-a-share-1min-ohlcv"
UNADJUSTED_REV = "ba589a11534825044fe5a6b84838f50ba8d8d188"
ADJUSTED = "q1232990/StockChina-Minute-Parquet"
ADJUSTED_REV = "9402df3620bcdbea5efd5f2f1f8c7fce8a2c018d"
CNINFO = "https://static.cninfo.com.cn/finalpage/2011-02-23/59032706.PDF"


def documented(path, url):
    if not checked(path, dict(url=url)):
        r = requests.get(url, timeout=(10, 30))
        r.raise_for_status()
        sign(path, r.content, dict(url=url))
    return path


def market_range(start):
    dates, names, *_ = book(start)
    dates = dates[120:]
    rows = read(
        start,
        "hl",
        f"""SELECT stkcd,trddt,hiprc,loprc FROM {TABLE}
       WHERE markettype IN (4,16) AND stkcd=ANY(%s) AND trddt BETWEEN %s AND %s
       ORDER BY trddt,stkcd""",
        (names, start, str(dates[-1].date())),
    )
    rows.stkcd = rows.stkcd.astype(str).str.zfill(6)
    rows.trddt = pd.to_datetime(rows.trddt)
    assert (
        len(rows) == len(dates) * len(names)
        and not rows.duplicated(["stkcd", "trddt"]).any()
    )
    return tuple(
        rows.pivot(index="trddt", columns="stkcd", values=key).reindex(
            index=dates, columns=names
        )
        for key in ("loprc", "hiprc")
    )


def independent_actions(start, names, end):
    """Implementation date in TuShare and actual ex-date action ratios in TongdaXin."""
    records = pd.read_parquet(
        fetch("actions", BASE + PATHS["actions"]), use_threads=False
    )
    tdx = pd.read_parquet(
        fetch("tdx_events", BASE + PATHS["tdx_events"]), use_threads=False
    )
    a = start.replace("-", "")
    b = str(end.date()).replace("-", "")
    d = records[
        records.ts_code.str[:6].isin(names) & records.ex_date.fillna("").between(a, b)
    ]
    e = tdx[
        tdx.code.isin(names)
        & tdx.date_raw.between(int(a), int(b))
        & tdx.category_raw.eq(1)
    ]
    if start == "2011-03-01":
        assert len(d) == len(e) == 1
        row = d.iloc[0]
        t = e.iloc[0]
        assert (
            row.ts_code,
            row.imp_ann_date,
            row.record_date,
            row.ex_date,
            row.pay_date,
        ) == ("002249.SZ", "20110223", "20110301", "20110302", "20110302")
        assert (row.cash_div_tax, row.cash_div, row.stk_div) == (0.28, 0.252, 0)
        assert (
            t.code == "002249"
            and t.date_raw == 20110302
            and abs(t.cash_per_10_shares - 2.8) < 1e-5
        )
        assert t.bonus_shares_per_10 == 0 and t.rights_shares_per_10 == 0
    else:
        assert d.empty and e.empty


def documentation():
    for start in STARTS:
        documented(
            ROOT / start / "exchange.raw",
            f"https://www.szse.cn/api/report/ShowReport/data?CATALOGID=1803_sczm&txtQueryDate={start}",
        )
    for year in (2010, 2011):
        documented(
            ROOT / f"suspend_{year}.parquet",
            BASE + TUSHARE + f"quotes/suspend/year={year}/suspend_{year}.parquet",
        )
    documented(ROOT / "2011-03-01" / "issuer.pdf", CNINFO)


def _get_frames(start, code, *, allow_fetch=False):
    dates = book(start)[0][120:]
    source, rev, stamp = (
        (UNADJUSTED, UNADJUSTED_REV, "timestamp")
        if code != "000022"
        else (ADJUSTED, ADJUSTED_REV, "datetime")
    )
    key = (
        f"data/stock_1m/SZ/{code}.parquet"
        if source == UNADJUSTED
        else f"{code}.XSHE.parquet"
    )
    url = f"https://huggingface.co/datasets/{source}/resolve/{rev}/{key}"
    cols = [stamp, "close", "volume"] + ([] if source == UNADJUSTED else ["factor"])
    meta = dict(
        url=url, start=start, code=code, fields=cols, labels=["14:29", "14:30", "15:00"]
    )
    out = ROOT / start / "alternate" / (code + ".parquet")
    if not checked(out, meta):
        if not allow_fetch:
            raise FileNotFoundError(out)
        with fsspec.open(
            url + "?download=true", "rb", block_size=1 << 17, cache_type="readahead"
        ) as f:
            pf = pq.ParquetFile(f)
            ti = pf.schema.names.index(stamp)
            groups = []
            for i in range(pf.num_row_groups):
                stats = pf.metadata.row_group(i).column(ti).statistics
                if (
                    not stats
                    or not stats.has_min_max
                    or (
                        pd.Timestamp(stats.max) >= dates[0]
                        and pd.Timestamp(stats.min) < dates[-1] + pd.Timedelta(days=1)
                    )
                ):
                    groups.append(i)
            x = (
                pf.read_row_groups(groups, columns=cols, use_threads=False)
                .to_pandas()
                .rename(columns={stamp: "time"})
            )
        window = x[x.time.dt.normalize().isin(dates)].copy()
        if source == ADJUSTED:
            # The vendor rescales even its volume. Check against actual CSMAR shares.
            window["restored_volume"] = window.volume * window.factor
            daily = (
                window.groupby(window.time.dt.normalize())
                .restored_volume.sum()
                .reindex(dates)
            )
            wrds = book(start)[2]
            shares = (
                wrds[wrds.stkcd.eq(code)].set_index("trddt").dnshrtrd.reindex(dates)
            )
            assert ((daily / shares - 1).abs() < 0.00002).all()
        x = window[window.time.dt.strftime("%H:%M").isin(meta["labels"])][
            list(x.columns)
        ]
        assert not x.time.duplicated().any()
        sign(out, x.to_parquet(index=False), meta)
    return pd.read_parquet(out, use_threads=False), source


def alternatives(start, missing, close, low, high):
    raw = {
        k: pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        for k in (
            "alternate_previous",
            "alternate_at",
            "alternate_previous_volume",
            "alternate_at_volume",
            "alternate_previous_factor",
            "alternate_at_factor",
            "alternate_same_day_close_matches",
            "alternate_at_lo_cent",
            "alternate_at_hi_cent",
            "alternate_previous_lo_cent",
            "alternate_previous_hi_cent",
        )
    }
    source = pd.DataFrame("", index=close.index, columns=close.columns)
    for c in missing.columns[missing.any()]:
        q, vendor = _get_frames(start, c)
        q = q.set_index("time")
        for day in missing.index[missing[c]]:
            # These are observed archive values in the archive's native price units:
            # raw CNY for UNADJUSTED and adjusted CNY for ADJUSTED.
            cclose = day + pd.Timedelta(hours=15)
            if cclose not in q.index:
                continue
            check = q.loc[cclose]
            factor = 1.0 if vendor == UNADJUSTED else check.factor
            matched = abs(check.close - close.at[day, c] * factor) < 0.00501
            raw["alternate_same_day_close_matches"].at[day, c] = float(matched)
            source.at[day, c] = vendor
            for label, k in (("14:29", "previous"), ("14:30", "at")):
                t = day + pd.Timedelta(label + ":00")
                if t not in q.index:
                    continue
                a = q.loc[t]
                factor = 1.0 if vendor == UNADJUSTED else a.factor
                raw[f"alternate_{k}"].at[day, c] = a.close
                raw[f"alternate_{k}_volume"].at[day, c] = a.volume
                raw[f"alternate_{k}_factor"].at[day, c] = factor
                if matched and a.volume > 0 and factor > 0:
                    # Native prices are reported to cents, adjustment factors to six decimals.
                    # Rounding convention and interval timing are sensitivity assumptions.
                    if vendor == UNADJUSTED:
                        lo = hi = round(a.close * 100)
                        assert (
                            abs(lo - a.close * 100) < 0.003
                        )  # float32 archive of a cent-tick quote
                    else:
                        eps = 0.0050001
                        f_eps = 0.00000051
                        lo = np.ceil(100 * (a.close - eps) / (factor + f_eps) - 1e-7)
                        hi = np.floor(100 * (a.close + eps) / (factor - f_eps) + 1e-7)
                    lo = max(lo, np.rint(low.at[day, c] * 100))
                    hi = min(hi, np.rint(high.at[day, c] * 100))
                    if lo <= hi:
                        raw[f"alternate_{k}_lo_cent"].at[day, c] = lo
                        raw[f"alternate_{k}_hi_cent"].at[day, c] = hi
    raw["alternate_vendor"] = source
    return raw


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ranges", action="store_true")
    ap.add_argument("--alternates", action="store_true")
    args = ap.parse_args()
    if args.ranges:
        documentation()
        with source_connection():
            for start in STARTS:
                market_range(start)
                print(start, "range ready", flush=True)
    if args.alternates:
        from china_market_data.china_early_clock_source import strict

        jobs = []
        for start in STARTS:
            miss = ~strict(start)["clock_verified"]
            jobs.extend((start, c) for c in miss.columns[miss.any()])
        with ThreadPoolExecutor(2) as pool:
            for job, res in zip(
                jobs, pool.map(lambda x: _get_frames(*x, allow_fetch=True), jobs)
            ):
                print(*job, len(res[0]), flush=True)
