"""One identical 15:45 TAQ scan for registered style and industry portfolios."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from filelock import FileLock
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd
import psycopg2

from us_portfolios.us_joint_data_taq import collect, read_snapshot
from us_market_data.us_style_data import CACHE, EARLY, TAPE, dates_for, raw, starts

SHARED=CACHE/"style_and_industry_taq"


def union_inputs(start):
    from us_portfolios.us_industry_study import raw as industry_raw
    pool,draws,_,_,funds,market,_=raw(start)
    style=sorted({int(i) for names in draws.values() if names is not None for i in names})
    industry_pool,sector,control,_,_,three_funds,industry_market,_=industry_raw(start)
    industry=np.r_[sector,control].astype(int).tolist()
    assert set(funds.permno)<=set(three_funds.permno)
    assert set(three_funds.ticker)=={"SPY","QQQ","IGV"}
    fields=["date","permno","ticker","cusip"]
    days=dates_for(start)[0][1:]
    a=market.loc[market.date.isin(days),fields]
    b=industry_market.loc[industry_market.date.isin(days),fields]
    overlap=set(style+funds.permno.to_list())&set(industry+three_funds.permno.to_list())
    order=["date","permno"]
    pd.testing.assert_frame_equal(a[a.permno.isin(overlap)].sort_values(order).reset_index(drop=True),
                                  b[b.permno.isin(overlap)].sort_values(order).reset_index(drop=True),
                                  check_dtype=False)
    dc=pd.concat([a,b]).drop_duplicates().sort_values(order)
    assert not dc.duplicated(order).any()
    # Mapping in the pooled query must not introduce a CUSIP conflict across books.
    assert not dc.loc[dc.cusip.notna()].duplicated(["date","cusip"]).any()
    book=pd.DataFrame({"permno":sorted(set(style+industry))})
    assert not set(book.permno)&set(three_funds.permno)
    return book,three_funds,dc,style+funds.permno.to_list(),industry+three_funds.permno.to_list()


def copy_subset(start,destination,tape,ids):
    if read_snapshot(start,destination) is not None:
        return
    days=[d for d in dates_for(start)[0][1:] if d not in EARLY]
    grid=pd.MultiIndex.from_product([days,ids],names=["date","permno"])
    sub=tape.set_index(["date","permno"]).loc[grid].reset_index()
    assert len(sub)==len(days)*len(ids) and not sub.duplicated(["date","permno"]).any()
    assert sub.loc[sub.mid.notna(),"age_sec"].between(0,60).all()
    assert sub.loc[sub.mid.notna(),"verified_map"].all()
    dest=destination/start
    dest.mkdir(parents=True,exist_ok=True)
    data_path=dest/"preclose.csv"
    with NamedTemporaryFile(mode="w",dir=dest,delete=False) as f:
        sub.to_csv(f,index=False)
        stage=Path(f.name)
    sha=hashlib.sha256(stage.read_bytes()).hexdigest()
    upstream=json.loads((SHARED/start/"preclose.json").read_text())
    stage.replace(data_path)
    # The source SQL, identity records and complete raw NBBO rows live in the union cache.
    manifest={"sha256":sha,"rows":len(sub),"regular_days":len(days),"source":"style_and_industry_taq",
              "source_sha256":upstream["sha256"],"source_rows":len(tape)}
    with NamedTemporaryFile(mode="w",dir=dest,delete=False) as f:
        json.dump(manifest,f,indent=2)
        stage=Path(f.name)
    stage.replace(dest/"preclose.json")
    pd.testing.assert_frame_equal(read_snapshot(start,destination),sub,check_dtype=False,atol=1e-10)


def _shared(start):
    from us_portfolios.us_industry_study import TAPE as industry_tape
    if read_snapshot(start,TAPE) is not None and read_snapshot(start,industry_tape) is not None:
        return
    book,funds,dc,style_ids,industry_ids=union_inputs(start)
    if read_snapshot(start,SHARED) is None:
        collect(start,dates_for(start)[0],book,funds,dc,SHARED,EARLY,complete_grid=True)
    tape=read_snapshot(start,SHARED)
    copy_subset(start,TAPE,tape,style_ids)
    copy_subset(start,industry_tape,tape,industry_ids)
    print("both published",start,len(style_ids),len(industry_ids),flush=True)


def shared(start):
    lock_dir=TAPE/start
    lock_dir.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock_dir/"snapshot.lock")):
        for attempt in range(4):
            try:
                _shared(start)
                return
            except psycopg2.OperationalError:
                if attempt==3:
                    raise
                time.sleep(attempt+2)


if __name__=="__main__":
    months=starts()[5:8]
    parser=ArgumentParser()
    parser.add_argument("--start",choices=months)
    parser.add_argument("--workers",type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    with ThreadPoolExecutor(args.workers) as workers:
        list(workers.map(shared,[args.start] if args.start else months))
