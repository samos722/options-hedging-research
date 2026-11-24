"""Acquire and independently check fixed-issuer 15:45 stock and ETF NBBO snapshots."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from time import sleep

import pandas as pd
import psycopg2

from us_portfolios.us_joint_data_taq import collect, read_snapshot
from us_market_data.us_long_pool import CACHE, dates_for, source_limits, starts
from us_market_data.us_long_validation import EARLY_BY_YEAR, raw
from us_market_data.us_style_checks import verify_sources


def obtain(start):
    year=int(start[:4])
    early=EARLY_BY_YEAR[year]
    base = CACHE/str(year)
    dates, _ = dates_for(start)
    source = raw(start)
    if source is None:
        print(f"No fixed books on {start}",flush=True)
        return
    p, books, _, _, funds, market, _ = source
    ids = books[100] if books[100] is not None else books[50]
    book = p.loc[ids]
    if books[50] is not None:
        assert set(books[50]) <= set(ids)
    for attempt in range(3):
        try:
            if read_snapshot(start,base) is None:
                collect(start,dates,book,funds,market,base,early,complete_grid=True)
            break
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled):
            if attempt==2:
                raise
            sleep(2**attempt)
    tape = read_snapshot(start,base)
    regular = [day for day in dates[1:] if day not in early]
    expected = pd.MultiIndex.from_product([regular,list(ids)+funds.permno.tolist()],names=["date","permno"])
    assert tape.set_index(["date","permno"]).index.sort_values().equals(expected.sort_values())
    verify_sources(start,tape,base,(funds,market))
    proof=base/start/"preclose_checked.json"
    record=json.loads((base/start/"preclose.json").read_text())
    stage=proof.with_suffix(".tmp")
    stage.write_text(json.dumps(dict(source_sha256=record["sha256"],validated_rows=len(tape),
                                     valid_quotes=int(tape.mid.notna().sum()),regular_days=len(regular))))
    stage.replace(proof)
    print(f"Verified {start}: {tape.mid.notna().sum()} / {len(tape)} stock and ETF observations",flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,choices=[1,2,3],default=2)
    parser.add_argument("--first",action="store_true")
    parser.add_argument("--year",type=int,choices=sorted(EARLY_BY_YEAR),default=2025)
    args=parser.parse_args()
    first,last=source_limits(args.year)
    eligible=[s for s in starts(args.year) if first<=s and dates_for(s)[0][-1]<=last]
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(obtain,eligible[:1] if args.first else eligible))
