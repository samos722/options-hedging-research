"""Acquire and sign fixed BaoStock bars and TongdaXin minute observations, with bounded connections."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile
from time import sleep

import numpy as np
import pandas as pd
import requests

from china_market_data.china_independent_source import ASSETS,BASE,CACHE,FUNDS,NAMES,bound_days,raw
from china_market_data.china_locked_vendor import connect as baologin,FIELDS

PYTDX_SHA="91ccac0919cc28a9f8c4aee19d770fab06d38da9503148dfe78bdc200706afad"
ROOT=CACHE/"nov"
ROOT.mkdir(exist_ok=True)
START="2026-11-02"
END="2026-11-16"
HOST="180.153.18.170"
PACKAGE="https://files.pythonhosted.org/packages/source/p/pytdx/pytdx-1.72.tar.gz"
DATES=pd.bdate_range(START,END)
# Last 120 official mainland sessions through inception plus the ten decision dates.
_Q=raw("quotes26")
ALL=pd.DatetimeIndex(pd.to_datetime(sorted(_Q.loc[_Q.trade_date.le("20261116"),"trade_date"].unique())))
HISTORY=ALL[ALL<=START][-120:]
DAYS=HISTORY.union(DATES)


def sign(path,data,meta):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)
    path.with_suffix(".json").write_text(json.dumps(meta|{"sha256":sha256(data).hexdigest()},ensure_ascii=False))


def checked(path,meta):
    if not path.exists() or not path.with_suffix(".json").exists():return False
    m=json.loads(path.with_suffix(".json").read_text())
    assert all(m[k]==v for k,v in meta.items()) and m["sha256"]==sha256(path.read_bytes()).hexdigest(),path
    return True


def bao():
    # One (shared) read-only market-data session for the complete roster.
    baologin()
    import baostock as bs
    try:
        for c in ASSETS:
            prefix="sh." if c=="510500" else "sz."
            day=(HISTORY[0]-pd.Timedelta(days=40)).strftime("%Y-%m-%d")  # additional 20-day ADV lookback
            p=ROOT/"baostock"/(c+".parquet")
            m=dict(provider="BaoStock 0.9.4",symbol=prefix+c,frequency="30",adjustflag="3",start=day,end=END,fields=FIELDS)
            if checked(p,m):continue
            r=bs.query_history_k_data_plus(prefix+c,FIELDS,start_date=day,end_date=END,frequency="30",adjustflag="3")
            if r.error_code!="0":raise ValueError((c,r.error_code,r.error_msg))
            frame=r.get_data()
            assert len(frame) and frame.adjustflag.eq("3").all() and frame.code.eq(prefix+c).all()
            assert frame.time.is_unique
            sign(p,frame.to_parquet(index=False),m)
            print("bao",c,len(frame),flush=True)
    finally:bs.logout()


def tdx_library():
    pkg=CACHE/"pytdx-1.72.tar.gz"
    if not pkg.exists():
        r=requests.get(PACKAGE,timeout=20);r.raise_for_status();pkg.write_bytes(r.content)
    import hashlib
    assert hashlib.sha256(pkg.read_bytes()).hexdigest()==PYTDX_SHA
    root=CACHE/"pylib"
    if not (root/"pytdx-1.72"/"pytdx"/"hq.py").exists():
        root.mkdir(exist_ok=True)
        with tarfile.open(pkg) as tar:tar.extractall(root,filter="data")
    sys.path.insert(0,str(root/"pytdx-1.72"))
    from pytdx.hq import TdxHq_API
    return TdxHq_API


def tdx_group(jobs):
    lib=tdx_library()
    def open_feed():
        api=lib(raise_exception=True)
        if not api.connect(HOST,7709,time_out=8):raise ConnectionError(HOST)
        return api
    api=open_feed()
    try:
        for c,day in jobs:
            market=int(c=="510500");stamp=day.strftime("%Y%m%d");p=ROOT/"tdx"/stamp/(c+".parquet")
            m=dict(provider="TongdaXin standard quote service",ip=HOST,port=7709,client="pytdx 1.72",symbol=c,date=stamp,market=market)
            if checked(p,m):continue
            for attempt in range(3):
                try:
                    rows=api.get_history_minute_time_data(market,c,int(stamp))
                    if rows is None:raise ValueError("empty response")
                    break
                except Exception:
                    api.disconnect()
                    if attempt==2:raise
                    sleep(1+attempt);api=open_feed()
            f=pd.DataFrame(rows,columns=["price","vol"])
            if len(f) not in (0,240):raise ValueError((c,stamp,len(f)))
            sign(p,f.to_parquet(index=False),m)
    finally:api.disconnect()


def tdx(days,connections=2):
    jobs=[(c,d) for d in days for c in ASSETS]
    with ThreadPoolExecutor(connections) as pool:
        list(pool.map(tdx_group,[jobs[j::connections] for j in range(connections)]))


if __name__=="__main__":
    from argparse import ArgumentParser
    opts=ArgumentParser()
    opts.add_argument("kind",choices=["bao","tdx","history"])
    o=opts.parse_args()
    if o.kind=="bao":bao()
    else:
        days=DATES if o.kind=="tdx" else HISTORY[(HISTORY>"2026-08-06")&(HISTORY<START)]
        tdx(days,2)
