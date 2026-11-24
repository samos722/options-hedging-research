"""Compare 30-minute archived prices and volume with neighboring one-minute bar labels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from china_preclose_data import CACHE, VERSIONS, minute_marks
from provider_audit import OUT
from split_policy import CMS, HERE


def bars(code):
    minute_marks(code)
    meta=json.loads((CACHE/VERSIONS["stock"]/(code+".json")).read_text())
    folder=OUT/"china_clock_labels"
    folder.mkdir(exist_ok=True)
    file=folder/(code+".parquet")
    if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=meta["full_sha256"]:
        with NamedTemporaryFile(dir=folder,delete=False) as staged:
            with requests.get(meta["url"],stream=True,timeout=(10,60)) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1<<20):
                    staged.write(chunk)
        from pathlib import Path
        stage=Path(staged.name)
        assert hashlib.sha256(stage.read_bytes()).hexdigest()==meta["full_sha256"]
        stage.replace(file)
    cols=["timestamp","symbol","open","high","low","close","volume","turnover"]
    x=pq.read_table(file,columns=cols).to_pandas()
    assert x.symbol.eq(code).all() and x.timestamp.is_unique
    return x.set_index("timestamp").sort_index()


def compare(code):
    old=pd.read_csv(CMS/"data/minute30_bs"/(code+".csv"),parse_dates=["day"]).set_index("day")
    old=old[(old.index.hour==14)&(old.index.minute==30)&old.volume.gt(0)&old.index.year.isin(range(2020,2026))]
    x=bars(code)
    positive=x.close.where(x.volume.gt(0))
    result=[]
    for offset in range(-2,3):
        times=old.index+pd.Timedelta(minutes=offset)
        latest=positive.reindex(times)
        v=x.volume.rolling("30min",min_periods=30).sum().reindex(times)
        a=x.turnover.rolling("30min",min_periods=30).sum().reindex(times)
        for year in range(2020,2026):
            use=old.index.year==year
            b=old[use]
            data=pd.DataFrame(dict(close=latest[use].to_numpy(),volume=v[use].to_numpy(),amount=a[use].to_numpy()),
                              index=b.index)
            px=b.close.notna()&data.close.notna()
            active=b.volume.gt(0)&data.volume.notna()
            result.append(dict(code=code,year=year,label_offset=offset,price_days=px.sum(),
                price_matches=(abs(b.close[px]-data.close[px])<.005).sum(),complete_volume_days=active.sum(),
                volume_matches=(abs(b.volume[active]-data.volume[active])<.5).sum(),
                volume_within_1pct=(abs(data.volume[active]/b.volume[active]-1)<=.01).sum(),
                turnover_within_1pct=(abs(data.amount[active]/b.amount[active]-1)<=.01).sum()))
    return result


def main():
    codes=sorted(p.stem for p in (CMS/"data/minute30_bs").glob("*.csv") if p.stat().st_size>100)[::5]
    with ThreadPoolExecutor(3) as executor:
        detail=pd.DataFrame([r for part in executor.map(compare,codes) for r in part])
    detail.to_csv(HERE/"china_clock_labels_details.csv",index=False)
    summary=detail.drop(columns="code").groupby(["year","label_offset"]).sum().reset_index()
    summary.to_csv(HERE/"china_clock_labels_summary.csv",index=False)
    summary["price_agreement"]=summary.price_matches/summary.price_days
    summary["volume_agreement"]=summary.volume_matches/summary.complete_volume_days
    print(summary[["year","label_offset","price_agreement","volume_agreement"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
