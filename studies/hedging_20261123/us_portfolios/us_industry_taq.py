"""Acquire the preregistered industry NBBO using prior verified records exactly once."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from filelock import FileLock
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd
import psycopg2

from us_portfolios.us_joint_data_taq import collect, latest, read_snapshot
from us_market_data.us_style_data import EARLY, TAPE as STYLE, dates_for, raw as style_raw, starts
from us_portfolios.us_industry_study import TAPE, raw


def combine(start,style_market,style_tape):
    def quotes(date,day,root):
        tag=date.replace("-","")
        base_name="nbbo_"+tag
        path=root/(base_name+".csv")
        meta=path.with_suffix(".json")
        style_root=STYLE/start/"taq"
        source=style_root/path.name
        head=json.loads(source.with_suffix(".json").read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest()==head["sha256"]
        if meta.exists() and path.exists():
            record=json.loads(meta.read_text())
            if record.get("source")!="verified_style_plus_industry_remainder":
                return latest(date,day,root)
            assert record["style_sha256"]==head["sha256"]
            assert record["sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
            return pd.read_csv(path)
        mapped=day.loc[day.verified_map,["permno","symbol_15","ticker","cusip"]].copy()
        prior=style_tape.loc[style_tape.date.eq(date)&style_tape.verified_map,"permno"]
        repeated=mapped[mapped.permno.isin(prior)]
        assert repeated.symbol_15.is_unique
        cols=["permno","ticker","cusip"]
        original=style_market.loc[style_market.date.eq(date)&style_market.permno.isin(repeated.permno),cols]
        pd.testing.assert_frame_equal(repeated[cols].set_index("permno").sort_index(),
                                      original.set_index("permno").sort_index(),check_dtype=False)
        # An absent row among previously requested symbols means no event inside the time range.
        previous=pd.read_csv(source)
        old=previous[previous.sym_root.isin(repeated.symbol_15)]
        new_mask=day.verified_map & ~day.permno.isin(repeated.permno)
        residual=day.assign(verified_map=new_mask)
        addition=latest(date,residual,root/"remaining")
        assert set(addition.sym_root)<=set(day.loc[new_mask,"symbol_15"])
        assert not set(addition.sym_root)&set(old.sym_root)
        result=pd.concat([old,addition],ignore_index=True).sort_values("sym_root").reset_index(drop=True)
        assert result.sym_root.is_unique
        with NamedTemporaryFile(mode="w",dir=root,delete=False) as f:
            result.to_csv(f,index=False)
            staging=Path(f.name)
        sha=hashlib.sha256(staging.read_bytes()).hexdigest()
        staging.replace(path)
        extra=json.loads((root/"remaining"/meta.name).read_text())
        evidence=dict(source="verified_style_plus_industry_remainder",sha256=sha,style_sha256=head["sha256"],
                      remaining_sha256=extra["sha256"],rows=len(result),requested=len(mapped),reused_requested=len(repeated),
                      reused_rows=len(old),remaining_requested=int(new_mask.sum()),remaining_rows=len(addition),
                      retrieved=datetime.now(timezone.utc).isoformat(),vintage="current WRDS research snapshot")
        with NamedTemporaryFile(mode="w",dir=root,delete=False) as f:
            json.dump(evidence,f,indent=2)
            staging=Path(f.name)
        staging.replace(meta)
        return result
    return quotes


def obtain(start):
    if read_snapshot(start,TAPE) is not None:
        return
    root=TAPE/start
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/"industry_query.lock")):
        if read_snapshot(start,TAPE) is not None:
            return
        p,sector,controls,_,_,funds,market,_=raw(start)
        from us_market_data.us_style_shared_taq import SHARED,copy_subset
        existing_joint=read_snapshot(start,SHARED)
        if existing_joint is not None:
            ids=np.r_[sector,controls,funds.permno].astype(int).tolist()
            copy_subset(start,TAPE,existing_joint,ids)
            return
        style_tape=read_snapshot(start,STYLE)
        if style_tape is None:
            reader=latest
        else:
            _,_,_,_,_,style_market,_=style_raw(start)
            reader=combine(start,style_market,style_tape)
        for attempt in range(4):
            try:
                collect(start,dates_for(start)[0],p.loc[np.r_[sector,controls]],funds,market,
                        TAPE,EARLY,complete_grid=True,quote_reader=reader)
                return
            except psycopg2.OperationalError:
                if attempt==3:
                    raise
                time.sleep(2+attempt)


def acquire(workers=3):
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(obtain,starts()))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,choices=[1,2,3],default=3)
    args=parser.parse_args()
    acquire(args.workers)
