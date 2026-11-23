"""Check the actual 14:30 signal against a second archived bar stream on common stock-days."""
from functools import lru_cache
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from china_historical import inputs
from china_preclose_data import minute_marks
from size_execution import prepared_books
from split_policy import CMS,HERE


@lru_cache(None)
def compare_marks(code,first,last):
    source=CMS/"data/minute30_bs"/f"{code}.csv"
    b=pd.read_csv(source,parse_dates=["day"]).set_index("day")
    assert b.index.is_unique
    m=minute_marks(code).set_index("timestamp")
    stamp=m.index
    days=stamp[(stamp.year>=first)&(stamp.year<=last)&(stamp.hour==14)&(stamp.minute==30)]
    local=b.close.reindex(days)
    observed=m.close.reindex(days).where(m.volume.reindex(days)>0)
    missing=observed.isna()
    if missing.any():
        recent=minute_marks(code,True)
        lookup=recent.set_index(recent.timestamp.dt.normalize()).close
        observed.loc[missing]=lookup.reindex(days[missing].normalize()).to_numpy()
    q=pd.DataFrame(dict(source=observed.to_numpy(),archived=local.to_numpy()),
                   index=days.normalize())
    closing=q.index+pd.Timedelta(hours=15)
    q["source_close"]=m.close.reindex(closing).to_numpy()
    q["archived_close"]=b.close.reindex(closing).to_numpy()
    return q


def main(locked=False):
    controls={p.stem for p in (CMS/"data/minute30_bs").glob("*.csv") if p.stat().st_size>100}
    examples=[]
    coverage=[]
    years=range(2019,2024) if locked else (2024,2025)
    prefix="china_locked_eras_minute" if locked else "china_minute_crosscheck"
    for year in years:
        file=f"china_locked_eras_{year}.csv.gz" if locked else f"china_intraday_styles_{year}_coverage.csv"
        frozen=pd.read_csv(HERE/file)
        eligible=frozen[frozen.status.eq("complete")].set_index(["signal","names","adv_band","cap_band"])
        sources=inputs(year)
        all_keys=set()
        matched=set()
        for e,_,path in prepared_books(cash_inputs=True,fixed_signals=sorted(frozen.signal.unique()),**sources):
            key=(e["signal"],e["names"],e["adv_band"],e["cap_band"])
            if key not in eligible.index:
                continue
            assert path is not None
            days=path.dates[1:]
            all_keys.update((code,day) for code in path.members for day in days)
            for j,code in enumerate(path.members):
                if code not in controls:
                    continue
                marks=compare_marks(code,min(years),max(years)).reindex(days)
                for i,day in enumerate(days):
                    if (code,day) in matched:
                        continue
                    matched.add((code,day))
                    row=marks.iloc[i]
                    examples.append(dict(year=year,code=code,day=day,signal_tick=(row.source-row.archived)/.01,
                        signal_bp=10000*(row.source/row.archived-1) if row.archived>0 else np.nan,
                        close_source_tick=(row.source_close-path.raw_prices[i+1,j])/.01,
                        close_archived_tick=(row.archived_close-path.raw_prices[i+1,j])/.01))
        coverage.append(dict(year=year,eligible_stock_days=len(all_keys),archive_intersection=len(matched)))
    df=pd.DataFrame(examples).drop_duplicates(["code","day"])
    discrepancies=df[df.signal_tick.abs().ge(.5)|df.close_source_tick.abs().ge(.5)|df.close_archived_tick.abs().ge(.5)]
    discrepancies.to_csv(HERE/(prefix+"_exceptions.csv"),index=False)
    summaries=[]
    for meta in coverage:
        g=df[df.year.eq(meta["year"])]
        ok=g.signal_tick.notna()
        summaries.append(meta|dict(covered_names=g.loc[ok,"code"].nunique(),compared=ok.sum(),
            same_tick=g.signal_tick[ok].abs().lt(.5).sum(),at_most_one_tick=g.signal_tick[ok].abs().lt(1.5).sum(),
            median_abs_bp=g.signal_bp[ok].abs().median(),p99_abs_bp=g.signal_bp[ok].abs().quantile(.99),
            max_abs_bp=g.signal_bp[ok].abs().max(),
            closing_triplets=(g.close_source_tick.notna()&g.close_archived_tick.notna()).sum(),
            closing_both_match=(g.close_source_tick.abs().lt(.5)&g.close_archived_tick.abs().lt(.5)).sum()))
    out=pd.DataFrame(summaries)
    out.to_csv(HERE/(prefix+".csv"),index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--locked",action="store_true")
    main(parser.parse_args().locked)
