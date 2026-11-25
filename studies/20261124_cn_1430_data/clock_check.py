"""Audit the 14:30 bar convention against second-stamped prints on three fixed dates."""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
from bulk import request
from sources import CACHE, OUT, record

REV = "74b51850d9a4098a1ad97662b981a2b98afb3850"
REPO = "https://huggingface.co/datasets/phields/a-share-l2-trades"
DATES = ("2026-04-01", "2026-08-07", "2026-11-24")


def aggregate(path):
    date = path.split("trade_date=")[1][:10]
    name = path.split("code_prefix=")[1].replace("/", "_")
    dest = CACHE / "clock_sample" / date / name
    if dest.exists():
        return
    r = request(f"{REPO}/resolve/{REV}/{path}", stream=True)
    # Use a local seekable spill file to keep peak memory bounded on large partitions.
    import tempfile

    with r, tempfile.TemporaryFile() as buf:
        for chunk in r.iter_content(4 << 20):
            buf.write(chunk)
        buf.seek(0)
        pf = pq.ParquetFile(buf)
        parts = []
        for batch in pf.iter_batches(
            batch_size=250000, columns=["ticker", "time_s", "tran_id", "price_x10000", "volume"]
        ):
            b = batch.to_pandas()
            b = b[b.price_x10000.gt(0) & b.volume.gt(0)]
            for sec, label in ((52199, "pre"), (52200, "at"), (52259, "end_min"), (54000, "close")):
                z = b[b.time_s.le(sec)].drop_duplicates("ticker", keep="last").copy()
                z["slot"] = label
                parts.append(z)
    d = (
        pd.concat(parts)
        .sort_values(["time_s", "tran_id"])
        .drop_duplicates(["ticker", "slot"], keep="last")
    )
    record(d, dest)


if __name__ == "__main__":
    ref = request(f"https://huggingface.co/api/datasets/phields/a-share-l2-trades/revision/{REV}").json()
    paths = [
        s["rfilename"]
        for s in ref["siblings"]
        if s["rfilename"].startswith("data/l2_trades/")
        and any(x in s["rfilename"] for x in DATES)
        and any("code_prefix=" + p + "/" in s["rfilename"] for p in ("00", "30"))
    ]
    assert len(paths) >= 6
    with ThreadPoolExecutor(3) as p:
        list(p.map(aggregate, paths))
    parts = []
    for date in DATES:
        ticks = pd.concat(
            [pd.read_parquet(p) for p in (CACHE / "clock_sample" / date).glob("*.parquet")]
        )
        ticks = ticks.sort_values(["time_s", "tran_id"]).drop_duplicates(["ticker", "slot"], keep="last")
        ticks["price"] = ticks.price_x10000 / 10000
        d = ticks.pivot(index="ticker", columns="slot", values="price")
        refs = pd.read_parquet(
            OUT / "prices_963_qfq.parquet",
            filters=[("date", "==", pd.Timestamp(date))],
            columns=["code", "price_1430_raw", "close_raw", "mid_source", "mid_check"],
        )
        out = refs.join(d, on="code")
        out.insert(0, "date", date)
        parts.append(out)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(OUT / "clock_sample.csv", index=False, encoding="utf-8-sig")
    for date, g in result.groupby("date"):
        g = g[(g.close - g.close_raw).abs() < 0.0051]
        print(
            date,
            len(g),
            {k: int((g[k] - g.price_1430_raw).abs().lt(0.0051).sum()) for k in ("pre", "at", "end_min")},
            flush=True,
        )
