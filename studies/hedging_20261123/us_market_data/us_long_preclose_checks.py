"""Reconcile annual preclose paired ledgers, snapshots and capacity across both clocks."""
from argparse import ArgumentParser
import json
import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_long_pool import CACHE, starts
from split_policy import HERE


def size_and_date_sensitivity(windows):
    main = windows.query("size_rule=='oi_10pct' and boundary=='existing_mark'")
    dates = set.intersection(*(set(g.start) for _, g in main.groupby("names")))
    assert len(dates)>1 and set(main.names)=={50,100}
    if set(main.year)=={2025}:
        assert len(dates)==7
    rows = []
    for (names, method), group in main.groupby(["names", "method"]):
        for calendar, sample in [("all", group), ("same_dates", group[group.start.isin(dates)])]:
            def metrics(frame):
                base, alt = top_mean(-frame[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
                return frame.net_gain_bp.mean(), alt - base

            net, es = metrics(sample)
            deleted = np.array([metrics(sample.drop(i)) for i in sample.index])
            rows.append(dict(names=names, method=method, calendar=calendar, windows=len(sample),
                net_gain_bp=net, es_change_bp=es, cost_saved_bp=sample.cost_saved_bp.mean(),
                stock_gain_bp=sample.stock_gain_bp.mean(), etf_gain_bp=sample.etf_gain_bp.mean(),
                baseline_worst=sample.loc[sample.daily_pnl_bp.idxmin(), "start"],
                candidate_worst=sample.loc[sample.alt_pnl_bp.idxmin(), "start"],
                deletion_net_low_bp=deleted[:, 0].min(), deletion_net_high_bp=deleted[:, 0].max(),
                deletion_es_low_bp=deleted[:, 1].min(), deletion_es_high_bp=deleted[:, 1].max(),
                infeasible_decisions=sample.infeasible.sum(), decisions=sample.decisions.sum()))
    return pd.DataFrame(rows)


def terminal_mark_sensitivity(windows):
    """Revalue the shared short calls inside the quoted terminal spread, holding cash and hedges fixed."""
    from portfolio_methods.common_mark_bounds import upper
    from us_joint_hedge import Market
    from us_market_data.us_long_validation import load, sized

    main = windows.query("size_rule=='oi_10pct' and boundary=='existing_mark'").copy()
    openings = {}
    terminal_spreads = {}
    for (start, names), book in main.groupby(["start", "names"]):
        source, opening = load(start, names, "preclose")
        counts = next(lots for size, lots, _ in sized(source, opening) if size == "oi_10pct")
        market = Market(source, initial_lots=counts, existing_mark=True)
        np.testing.assert_allclose(book.nominal_usd, market.net_notional, atol=1e-6)
        half = (market.option_ask[-1] - market.option_bid[-1]) / 2
        assert np.isfinite(half).all() and (half >= 0).all()
        ids = source.optionid.reindex(source.names).to_numpy()
        assert len(set(ids)) == names
        openings[start,names] = set(ids)
        units = 100 * market.contracts[-1] * half * 10000 / market.net_notional
        terminal_spreads[start,names] = (book.terminal.iloc[0], pd.Series(units,index=ids))
    bands = []
    for (start,names), (terminal,spreads) in terminal_spreads.items():
        # Hold a shared contract at its midpoint if it is also an opening mark fixed on this date.
        shared = spreads.index.isin(openings.get((terminal,names),set()))
        bands.append(dict(start=start,names=names,terminal_band_bp=spreads.sum(),
            same_date_band_bp=spreads[~shared].sum(),shared_option_marks=int(shared.sum())))
    main = main.merge(pd.DataFrame(bands), on=["start", "names"], validate="many_to_one")
    output = []
    for (names, method), sample in main.groupby(["names", "method"]):
        base, alt = -sample[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T
        band = sample.terminal_band_bp.to_numpy()
        low = -upper(alt, base, -band, band)[0]
        high = upper(base, alt, -band, band)[0]
        linked = sample.same_date_band_bp.to_numpy()
        linked_low = -upper(alt, base, -linked, linked)[0]
        linked_high = upper(base, alt, -linked, linked)[0]
        mid = (top_mean(alt) - top_mean(base)).item()
        assert low - 1e-9 <= mid <= high + 1e-9
        assert low-1e-9 <= linked_low <= mid+1e-9 and mid-1e-9 <= linked_high <= high+1e-9
        output.append(dict(names=names,method=method,windows=len(sample),net_gain_bp=sample.net_gain_bp.mean(),
            median_terminal_halfspread_bp=np.median(band),midpoint_es_change_bp=mid,
            min_es_change_bp=low,max_es_change_bp=high,shared_option_marks=sample.shared_option_marks.sum(),
            linked_min_es_change_bp=linked_low,linked_max_es_change_bp=linked_high))
    return pd.DataFrame(output)


def main(year=2025):
    prefix=f"us_long_{year}_"
    cov=pd.read_csv(HERE/(prefix+"preclose_coverage.csv"))
    prior=pd.read_csv(HERE/(prefix+"prior_coverage.csv"))
    keys=["start","names"]
    m=cov.merge(prior,on=keys,suffixes=("","_prior"),validate="one_to_one")
    dates=starts(year)
    assert sorted(cov.start.unique())==dates
    assert len(m)==len(cov)==len(prior)==2*len(dates)
    for field in ["status","one_contract","oi_10pct","oi_100pct","terminal"]:
        pd.testing.assert_series_equal(m[field],m[field+"_prior"],check_names=False)
    checks=[]
    for day,g in cov[cov.regular_sessions.notna()].groupby("start"):
        root=CACHE/str(year)
        frame=read_snapshot(day,root)
        manifest=json.loads((root/day/"preclose.json").read_text())
        cert=json.loads((root/day/"preclose_checked.json").read_text())
        assert manifest["sha256"]==cert["source_sha256"] and len(frame)==cert["validated_rows"]==manifest["rows"]
        assert frame.mid.count()==cert["valid_quotes"]
        assert not frame.duplicated(["date","permno"]).any()
        assert frame.loc[frame.mid.notna(),"age_sec"].between(0,60).all()
        checks.append(dict(start=day,regular_days=cert["regular_days"],rows=len(frame),usable_quotes=frame.mid.count(),
                           max_quote_age_seconds=frame.loc[frame.mid.notna(),"age_sec"].max()))
    w=pd.read_csv(HERE/(prefix+"preclose_windows.csv.gz"))
    previous=pd.read_csv(HERE/(prefix+"prior_windows.csv.gz"))
    key=["start","names","size_rule","boundary","method"]
    assert not w.duplicated(key).any()
    common=w.merge(previous,on=key,validate="one_to_one",suffixes=("","_prior"))
    assert len(common)==len(previous)
    np.testing.assert_allclose(common.nominal_usd,common.nominal_usd_prior,atol=1e-8)
    np.testing.assert_allclose(w.alt_pnl_bp-w.daily_pnl_bp,w.net_gain_bp,atol=1e-7)
    np.testing.assert_allclose(w.cost_saved_bp+w.gross_holding_gain_bp,w.net_gain_bp,atol=1e-7)
    by=key[:-1]
    for _,g in w.groupby(by):
        np.testing.assert_allclose(g.daily_pnl_bp,g.daily_pnl_bp.iloc[0],atol=1e-8)
        assert "daily" in set(g.method)
    summary=pd.read_csv(HERE/(prefix+"preclose_summary.csv"))
    for row in summary.itertuples():
        g=w[(w.names==row.names)&(w.size_rule==row.size_rule)&(w.boundary==row.boundary)&(w.method==row.method)]
        b,a=top_mean(-np.stack([g.daily_pnl_bp,g.alt_pnl_bp]))
        np.testing.assert_allclose([len(g),g.net_gain_bp.mean(),b,a,a-b],
            [row.windows,row.net_gain_bp,row.daily_es95_bp,row.alt_es95_bp,row.es_change_bp],atol=1e-8)
    pd.DataFrame(checks).to_csv(HERE/(prefix+"preclose_source_checks.csv"),index=False)
    size_and_date_sensitivity(w).to_csv(HERE/(prefix+"preclose_sensitivity.csv"),index=False)
    terminal_mark_sensitivity(w).to_csv(HERE/(prefix+"preclose_mark_bounds.csv"),index=False)
    print("Reconciled",len(w),"ledgers,",len(summary),"summary rows and",len(checks),"source windows")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--year",type=int,choices=[2020,2021,2025],default=2025)
    main(parser.parse_args().year)
