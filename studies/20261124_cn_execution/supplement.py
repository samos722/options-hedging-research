"""Rebuild the raw quote fallback from dated on-disk snapshots and one pinned 2016 file."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / "outputs" / HERE.name
URL = (
    "https://huggingface.co/datasets/zzlmgg/Quant_DataLake/resolve/"
    "18256032931a7189f113019cea967ed07c68b604/00_Source_Data/tushare/stock/quotes/"
    "daily/year=2016/daily_2016.parquet"
)
DIGEST = "75dd3c09ada9736c43271869127e89c9970e80ebc10eac3d10776510e81693b8"


def checked(path, digest):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path


def fallback(verified_table):
    LOCAL.mkdir(parents=True, exist_ok=True)
    cache = LOCAL / "raw_fallback.parquet"
    if not cache.is_file():
        roster = {p.stem for p in (ROOT / "data/pre289/raw").glob("*.csv")}
        frames = []
        for path in sorted(
            (ROOT / "outputs/data_validation_20261123/china_historical_universe").glob(
                "shenzhen_a_*.csv"
            )
        ):
            checked(path, json.loads(path.with_suffix(".json").read_text())["sha256"])
            a = pd.read_csv(
                path,
                usecols=["stkcd", "trddt", "clsprc", "dnvaltrd"],
                dtype={"stkcd": str},
            )
            a = a[a.stkcd.isin(roster) & a.dnvaltrd.gt(0) & a.clsprc.gt(0)].copy()
            a["day"] = a.pop("trddt").str.replace("-", "").astype(int)
            frames.append(
                a.rename(
                    columns={"stkcd": "code", "clsprc": "close", "dnvaltrd": "amount"}
                )
            )
        file = LOCAL / "raw_2016.parquet"
        if not file.is_file():
            with urlopen(URL, timeout=90) as response:
                payload = response.read()
            assert hashlib.sha256(payload).hexdigest() == DIGEST
            file.write_bytes(payload)
        checked(file, DIGEST)
        cols = ["ts_code", "trade_date", "close", "amount"]
        for a in (
            pd.read_parquet(file, columns=cols),
            verified_table("quotes26", cols),
        ):
            a = a[
                a.ts_code.str.endswith(".SZ")
                & a.ts_code.str[:6].isin(roster)
                & a.close.gt(0)
                & a.amount.gt(0)
            ].copy()
            a["code"] = a.pop("ts_code").str[:6]
            a["day"] = a.pop("trade_date").astype(int)
            a["amount"] *= 1000
            frames.append(a)
        panel = pd.concat(frames, ignore_index=True)
        assert not panel.duplicated(["code", "day"]).any()
        tmp = cache.with_suffix(".tmp")
        panel.to_parquet(tmp, index=False)
        tmp.replace(cache)
    return {
        c: a.set_index("day")[["close", "amount"]]
        for c, a in pd.read_parquet(cache).groupby("code")
    }
