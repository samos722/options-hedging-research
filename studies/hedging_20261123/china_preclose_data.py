"""Acquire pinned A-share and ETF minute bars and verify frozen-book closing marks."""
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from china_historical import inputs
from provider_audit import OUT
from size_execution import FUNDS, matched_groups, prepared_books
from split_policy import CMS, HERE

CACHE = OUT / "china_preclose"
START = "2025-01-20"
VERSIONS = {"stock": "ba589a11534825044fe5a6b84838f50ba8d8d188",
            "etf": "4b7e48c1e8265cc7d25baee55879dd5bbb24f74d"}


def frozen_book(start=START):
    def target(adv, cap, date):
        return (g for g in matched_groups(adv, cap, date) if g[:3]==("low","small",100))
    return next(prepared_books(cash_inputs=True,group_builder=target,fixed_signals=[start],
                               **inputs(int(start[:4]))))


def minute_marks(symbol,last_trade=False):
    fund = symbol in FUNDS
    kind = "etf" if fund else "stock"
    repo = "china-etf-1min-ohlcv" if fund else "china-a-share-1min-ohlcv"
    exchange = "SH" if symbol.startswith("5") else "SZ"
    url = (f"https://huggingface.co/datasets/neigezhu/{repo}/resolve/{VERSIONS[kind]}/"
           f"data/{kind}_1m/{exchange}/{symbol}.parquet?download=true")
    folder = CACHE / VERSIONS[kind]
    dest = folder / ("recent" if last_trade else "") / f"{symbol}.parquet"
    dest.parent.mkdir(parents=True,exist_ok=True)
    manifest=dest.with_suffix(".json")
    if dest.exists() and manifest.exists():
        meta=json.loads(manifest.read_text())
        assert meta["url"]==url and hashlib.sha256(dest.read_bytes()).hexdigest()==meta["extracted_sha256"]
        return pd.read_parquet(dest)
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix=".parquet") as source:
        digest=hashlib.sha256()
        with requests.get(url,stream=True,timeout=(10,45)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1024*1024):
                source.write(chunk)
                digest.update(chunk)
        source.flush()
        selected=[]
        columns=["exchange","symbol","timestamp","close","volume"]
        for batch in pq.ParquetFile(source.name).iter_batches(batch_size=65536,columns=columns):
            frame=batch.to_pandas()
            assert frame.symbol.eq(symbol).all() and frame.exchange.eq(exchange).all()
            stamp=frame.timestamp
            minutes=stamp.dt.hour*60+stamp.dt.minute
            keep=(minutes.between(840,870)&frame.volume.gt(0)&frame.close.gt(0)
                  if last_trade else minutes.isin([870,900]))
            selected.append(frame.loc[keep,["timestamp","close","volume"]])
        marks=pd.concat(selected,ignore_index=True).sort_values("timestamp")
        assert len(marks) and marks.timestamp.is_unique and marks.timestamp.dt.second.eq(0).all()
        if last_trade:
            canonical=json.loads((folder/f"{symbol}.json").read_text())
            assert digest.hexdigest()==canonical["full_sha256"]
            marks=marks.groupby(marks.timestamp.dt.normalize(),sort=False).tail(1).copy()
        staging=dest.with_suffix(".tmp")
        marks.to_parquet(staging,index=False)
        staging.replace(dest)
        manifest.write_text(json.dumps(dict(url=url,full_sha256=digest.hexdigest(),rows=len(marks),
            extracted_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())))
    return marks


def fetch_symbol(symbol,last_trade=False):
    for attempt in range(3):
        try:
            return symbol,minute_marks(symbol,last_trade)
        except requests.RequestException:
            if attempt==2:
                raise
            sleep(2**attempt)


def verify(start=START):
    _,_,path=frozen_book(start)
    assets=path.members+FUNDS
    result=[]
    with ThreadPoolExecutor(4) as executor:
        for j,(code,bars) in enumerate(executor.map(fetch_symbol,assets)):
            indexed=bars.set_index("timestamp")
            m=indexed.reindex(path.dates+pd.Timedelta(hours=14,minutes=30))
            c=indexed.reindex(path.dates+pd.Timedelta(hours=15))
            daily=path.raw_prices[:,j]
            tick=.001 if code in FUNDS else .01
            match=np.isclose(c.close,daily,atol=tick/2,rtol=0)
            other=CMS/"data/minute30_bs"/f"{code}.csv"
            compared=agreed=0
            if other.is_file() and other.stat().st_size:
                spot=pd.read_csv(other,parse_dates=["day"]).set_index("day").close.reindex(m.index)
                valid=spot.gt(0)&m.close.gt(0)
                compared=int(valid.sum())
                agreed=int(np.isclose(spot[valid],m.close[valid],atol=tick/2,rtol=0).sum())
            result.append(dict(signal=start,asset_type="etf" if code in FUNDS else "stock",
                symbol=code,days=len(daily),present_1430=int(m.close.gt(0).sum()),
                positive_volume_1430=int(m.volume.gt(0).sum()),present_1500=int(c.close.gt(0).sum()),
                matched_close=int(match.sum()),baostock_1430_compared=compared,baostock_1430_matched=agreed))
    out=pd.DataFrame(result)
    out.to_csv(HERE/"china_preclose_source_checks.csv",index=False)
    print(out.groupby("asset_type").sum(numeric_only=True).to_string())


if __name__=="__main__":
    verify()
