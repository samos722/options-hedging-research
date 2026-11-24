"""Capped early market clock observations. No outcomes or issuer replacement."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from china_market_data.china_early_clock import ROOT, STARTS, book, HERE
from tempfile import NamedTemporaryFile

HOST = "180.153.18.170"


def tdx_library():
    from china_market_data.china_independent_source_nov_fetch import tdx_library as pinned_sdk

    return pinned_sdk()


def checked(path, meta):
    if not path.exists() or not path.with_suffix(".json").exists():
        return False
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert (
        all(receipt[k] == v for k, v in meta.items())
        and receipt["sha256"] == sha256(path.read_bytes()).hexdigest()
    ), path
    return True


def sign(path, data, meta):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)
    path.with_suffix(".json").write_text(
        json.dumps(meta | {"sha256": sha256(data).hexdigest()}, ensure_ascii=False)
    )


REPO = "OpenFinMind/stock_dataset"
REV = "51f2e1ea9c53fa9a8c47412724ff18559440521d"
REMOTE = "https://huggingface.co"
SELECTED = (0, 20, 40)


def snapshots():
    for start in STARTS:
        ds, names, b, *_ = book(start)
        b = b.set_index(["trddt", "stkcd"])
        for j in SELECTED:
            for day in (ds[0], ds[120], ds[-1]):
                s = names[j]
                yield start, s, day, b.loc[(day, s)]


def suffix(s, y):
    return f"A股分钟/2000-2024/{y}/1分钟/sz{s}.csv"


def file_index():
    jobs = {}
    for start in STARTS:
        ds, names, *_ = book(start)
        for y in set(ds.year):
            jobs.setdefault(y, set()).update(names)
    out = {}
    for y, syms in sorted(jobs.items()):
        paths = [suffix(s, y) for s in sorted(syms)]
        p = ROOT / f"paths_{y}.json"
        if not p.exists():
            r = requests.post(
                f"{REMOTE}/api/datasets/{REPO}/paths-info/{REV}",
                data=[("paths", v) for v in paths],
                timeout=20,
            )
            r.raise_for_status()
            p.write_bytes(r.content)
        result = json.loads(p.read_bytes())
        assert set(r["path"] for r in result) <= set(paths)
        out.update({r["path"]: r for r in result})
    return out


def year_file(s, y, cm):
    name = suffix(s, y)
    meta = cm[name]
    url = f"{REMOTE}/datasets/{REPO}/resolve/{REV}/" + quote(name)
    p = ROOT / "archive" / str(y) / (s + ".csv")
    req = dict(url=url, repo_sha=REV, blob_sha=meta["lfs"]["oid"])
    if not checked(p, req):
        r = requests.get(url, timeout=(8, 30))
        r.raise_for_status()
        assert (
            len(r.content) == meta["size"]
            and sha256(r.content).hexdigest() == req["blob_sha"]
        )
        sign(p, r.content, req)
    h = pd.read_csv(p, usecols=["日期", "时间", "收盘", "成交量"])
    h.index = pd.to_datetime(h["日期"] + " " + h["时间"])
    assert h.index.is_unique and h.index.is_monotonic_increasing
    return h


def market_ticks(api, s, d):
    ds = d.strftime("%Y%m%d")
    p = ROOT / "clock" / ds / (s + ".parquet")
    q = p.with_name(s + "_ticks.parquet")
    req = dict(host=HOST, port=7709, code=s, day=ds)
    m = req | dict(endpoint="historical_minute_240")
    if not checked(p, m):
        d0 = api.get_history_minute_time_data(0, s, int(ds))
        if d0 is None:
            raise OSError("minute request failed")
        sign(p, pd.DataFrame(d0, columns=["price", "vol"]).to_parquet(index=False), m)
    m = req | dict(endpoint="historical_transactions", limit=2000)
    if not checked(q, m):
        parts = []
        for off in range(0, 24001, 2000):
            items = api.get_history_transaction_data(0, s, off, 2000, int(ds))
            if items is None:
                raise OSError("transaction request failed")
            if not items:
                break
            f = pd.DataFrame(items)
            assert f.time.is_monotonic_increasing
            parts.insert(0, f)
            if f.time.iloc[0] < "14:00" or len(f) < 2000:
                break
        ticks = (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=["time", "price", "vol", "buyorsell"])
        )
        assert ticks.time.is_monotonic_increasing
        signed = ticks[ticks.time.between("14:00", "14:30")]
        sign(
            q,
            signed.to_parquet(index=False),
            m | dict(earliest=ticks.time.min() if len(ticks) else None),
        )
    return pd.read_parquet(p, use_threads=False), pd.read_parquet(q, use_threads=False)


def run():
    files = file_index()
    samples = list(snapshots())
    jobs = sorted({(s, d.year) for _, s, d, _ in samples if suffix(s, d.year) in files})
    with ThreadPoolExecutor(2) as pool:
        archive = dict(zip(jobs, pool.map(lambda k: year_file(*k, files), jobs)))
    result = []
    with tdx_library()(raise_exception=True).connect(HOST, 7709, time_out=10) as api:
        for start, s, d, daily in samples:
            x, ticks = market_ticks(api, s, d)
            at = d + pd.Timedelta(minutes=870)
            last = d + pd.Timedelta(minutes=900)
            drop = archive.get((s, d.year))
            actual = ticks[ticks.time.lt("14:30") & ticks.vol.gt(0)]
            one = actual[actual.time.eq("14:29")]
            record = dict(
                start=start,
                symbol=s,
                day=str(d.date()),
                live=bool(daily.filling == 0 and daily.dnshrtrd > 0),
                vendor_minute_points=len(x),
                linked_1429_prints=len(one),
                public_1430=drop is not None and at in drop.index,
                public_1500=drop is not None and last in drop.index,
                tdx_1430_matches_last=False,
                tdx_minute_volume_matches=False,
                public_1430_matches_last=False,
                public_1430_volume_matches=False,
                public_1500_matches_daily=False,
                tdx_1500_matches_daily=False,
            )
            if len(x) == 240:
                record["tdx_1500_matches_daily"] = (
                    abs(x.price.iloc[-1] - daily.clsprc) < 0.005
                )
                if len(one):
                    record["tdx_1430_matches_last"] = (
                        abs(x.price.iloc[209] - one.price.iloc[-1]) < 0.005
                    )
                    record["tdx_minute_volume_matches"] = (
                        x.vol.iloc[209] == one.vol.sum()
                    )
            if record["public_1430"] and len(one):
                record["public_1430_matches_last"] = (
                    abs(drop.at[at, "收盘"] - one.price.iloc[-1]) < 0.005
                )
                record["public_1430_volume_matches"] = (
                    drop.at[at, "成交量"] == one.vol.sum()
                )
            if record["public_1500"]:
                record["public_1500_matches_daily"] = (
                    abs(drop.at[last, "收盘"] - daily.clsprc) < 0.005
                )
            result.append(record)
    detail = pd.DataFrame(result)
    detail.to_csv(ROOT / "probe.csv", index=False)
    fields = [
        c
        for c in detail
        if c
        not in ["start", "symbol", "day", "vendor_minute_points", "linked_1429_prints"]
    ]
    coverage = detail.groupby("start")[fields].sum().reset_index()
    coverage["inspected_asset_days"] = detail.groupby("start").size().to_numpy()
    coverage["with_240_tdx_minutes"] = (
        detail.vendor_minute_points.eq(240).groupby(detail.start).sum().to_numpy()
    )
    for i, start in enumerate(STARTS):
        ds, names, *_ = book(start)
        coverage.loc[i, "need_symbol_years"] = len(names) * len(set(ds.year))
        coverage.loc[i, "catalogued_symbol_years"] = sum(
            suffix(s, y) in files for s in names for y in set(ds.year)
        )
    coverage.to_csv(HERE / "china_early_clock_probes.csv", index=False)
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    run()
