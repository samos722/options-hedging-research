"""Resolve limit-price exceptions and independently compare recent Yahoo returns."""
import json
import numpy as np
import pandas as pd
from provider_audit import OUT
from split_policy import HERE
import replay


def limit_checks():
    old = pd.read_csv(HERE/"replay_limit_exceptions.csv", dtype={"code":str})
    old["trddt"] = pd.to_datetime(old.date.astype(str))
    records = []
    for f in sorted(OUT.glob("csmar_universe_*.csv")):
        if "discrepancies" in f.name:
            continue
        d = pd.read_csv(f, dtype={"stkcd":str}, parse_dates=["trddt"],
            usecols=["stkcd","trddt","clsprc","dnshrtrd","limitup","limitdown","precloseprice","limitstatus","filling"])
        d = d[d.stkcd.isin(old.code)]
        records.append(d)
    ref = pd.concat(records).rename(columns={"stkcd":"code"})
    joined = old.merge(ref, on=["code","trddt"], how="left", validate="one_to_one")
    assert joined.clsprc.notna().all()
    traded = joined.dnshrtrd>0
    up = np.isclose(joined.clsprc, joined.limitup, atol=.0051, rtol=0)
    down = np.isclose(joined.clsprc, joined.limitdown, atol=.0051, rtol=0)
    flag = np.where(up, 1, np.where(down, -1, 0)).astype(float)
    flag[~traded | joined.limitup.isna() | joined.limitdown.isna()] = np.nan
    joined["wrds_price_bound_flag"] = flag
    joined["archive_matches_wrds"] = joined.archived_flag.eq(flag)
    joined["reconstruction_matches_wrds"] = joined.reconstructed_flag.eq(flag)
    joined.to_csv(OUT/"limit_exception_detail.csv", index=False)
    columns = ["code","date","archived_flag","reconstructed_flag","wrds_price_bound_flag",
               "archive_matches_wrds","reconstruction_matches_wrds"]
    joined[columns].to_csv(HERE/"provider_limit_summary.csv", index=False)
    return dict(cases=len(joined), provider_positive_volume=int(traded.sum()),
                finite_price_bound_cases=int(np.isfinite(flag).sum()),
                archive_matches=int(joined.archive_matches_wrds.sum()),
                reconstruction_matches=int(joined.reconstruction_matches_wrds.sum()))


def yahoo_checks():
    rows = []
    for code in ("000155","000938","300180","300308","002434"):
        d = pd.read_csv(OUT/f"yahoo_{code}.SZ.csv", index_col=0, parse_dates=True)
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        raw, _ = replay.quote(code, raw=True)
        adj, _ = replay.quote(code)
        j = raw.rename(columns={"close":"local_raw"}).join(d, how="inner")
        recent = j.index>=pd.Timestamp("2026-01-01")
        # Yahoo Close is split-adjusted. Report returns only outside known split dates.
        pairs = j[["local_raw","Close"]].pct_change(fill_method=None)
        difference = (pairs.local_raw-pairs.Close)*1e4
        mask = recent & j["Stock Splits"].eq(0) & j.Volume.gt(0) & difference.notna()
        a = adj.rename(columns={"close":"local_adjusted"}).join(d, how="inner")
        diff_adj = a.local_adjusted.pct_change(fill_method=None)-a["Adj Close"].pct_change(fill_method=None)
        amask = (a.index>=pd.Timestamp("2026-01-01")) & a.Volume.gt(0) & a.Dividends.eq(0) & a["Stock Splits"].eq(0) & diff_adj.notna()
        rounding = (0.005/a.local_adjusted.shift()+0.005*a.local_adjusted/a.local_adjusted.shift()**2)+1e-6
        rows.append(dict(code=code, recent_raw_return_pairs=int(mask.sum()),
            recent_raw_return_max_error_bp=difference[mask].abs().max(),
            recent_raw_return_gt_1bp=int((difference[mask].abs()>1).sum()),
            recent_adjusted_nonaction_pairs=int(amask.sum()),
            recent_adjusted_error_gt_rounding=int((diff_adj[amask].abs()>rounding[amask]).sum())))
    result = pd.DataFrame(rows)
    result.to_csv(HERE/"provider_yahoo_summary.csv", index=False)
    return result


if __name__ == "__main__":
    limits = limit_checks()
    print("Prior 27 limit cases:",limits)
    print(yahoo_checks().to_string(index=False))
    (HERE/"provider_followup_summary.json").write_text(json.dumps(limits,indent=2)+"\n")
