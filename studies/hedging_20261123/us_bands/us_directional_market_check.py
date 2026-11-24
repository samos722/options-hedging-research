"""Independently check each realized SPY label against CRSP closes, distributions and returns."""

import json
import numpy as np
import pandas as pd
from provider_audit import OUT
from us_bands.us_directional_bands import ALL_YEARS, read, save
from us_bands.us_directional_diagnostics import regimes
from us_option_pilot import cached
from us_risk.us_paired_tv_study import PERIODS


def main():
    w = pd.concat(
        [read(f"{year}_windows").query("method=='daily'") for year in ALL_YEARS]
    )
    assert w.groupby(["start", "terminal"]).spy_ten_day_pct.nunique().eq(1).all()
    windows = w.drop_duplicates(["start", "terminal"])
    cache = OUT / "us_directional_spy"
    sql = """SELECT ticker,permno,dlycaldt AS date,dlyprevdt AS prevdate,dlyclose,
             dlyret,dlyretx,dlyorddivamt,dlynonorddivamt,dlycumfacpr
             FROM crsp.dsf_v2 WHERE permno=%s AND dlycaldt BETWEEN %s AND %s ORDER BY dlycaldt"""
    frame = cached(
        "spy_calendar", sql, (84398, windows.start.min(), windows.terminal.max()), cache
    )
    assert not frame.date.duplicated().any() and set(frame.ticker) == {"SPY"}
    frame = frame.set_index("date").sort_index()
    assert (
        frame.dlycumfacpr.nunique() == 1 and frame.dlynonorddivamt.fillna(0).eq(0).all()
    )
    receipt = json.loads((cache / "spy_calendar.json").read_text())
    output = []
    for r in windows.itertuples():
        f = frame.loc[r.start : r.terminal]
        assert len(f) == 11 and f.index[[0, -1]].tolist() == [r.start, r.terminal]
        assert (f.prevdate.iloc[1:].to_numpy() == f.index[:-1]).all()
        p = f.dlyclose.to_numpy()
        div = f.dlyorddivamt.fillna(0).to_numpy()[1:]
        ret, ex = f.dlyret.to_numpy()[1:], f.dlyretx.to_numpy()[1:]
        assert np.isfinite(np.r_[p, ret, ex, div]).all() and (p > 0).all()
        direct = 100 * (np.prod(1 + ret) - 1)
        rebuilt = 100 * (np.prod((p[1:] + div) / p[:-1]) - 1)
        # CRSP stores rounded daily returns. Price and dividend reconstruction has its own precision.
        np.testing.assert_allclose(direct, r.spy_ten_day_pct, atol=2e-9, rtol=0)
        np.testing.assert_allclose((p[1:] + div) / p[:-1] - 1, ret, atol=1e-6, rtol=0)
        np.testing.assert_allclose(p[1:] / p[:-1] - 1, ex, atol=1e-6, rtol=0)
        output.append(
            dict(
                start=r.start,
                rebuilt=rebuilt,
                windows_with_cash=int(np.any(div)),
                price_error_bp=abs(rebuilt - direct) * 100,
                published_error_bp=abs(direct - r.spy_ten_day_pct) * 100,
            )
        )
    checks = pd.DataFrame(output)
    rows = []
    for period, years in {
        "train": (2013,),
        **PERIODS,
        "late_common": PERIODS["late"],
    }.items():
        sub = w[w.year.isin(years)]
        if period == "late_common":
            sub = sub[
                sub.start.isin(
                    sub.groupby("start").names.nunique().loc[lambda x: x.eq(2)].index
                )
            ]
        for n, g in sub.merge(checks, on="start", validate="many_to_one").groupby(
            "names"
        ):
            assert np.array_equal(regimes(g.spy_ten_day_pct), regimes(g.rebuilt))
            rows.append(
                dict(
                    period=period,
                    names=n,
                    windows=len(g),
                    windows_with_cash=int(g.windows_with_cash.sum()),
                    max_window_error_published_bp=g.published_error_bp.max(),
                    max_window_error_close_cash_bp=g.price_error_bp.max(),
                    regime_disagreements=0,
                    source_request=receipt["request"],
                    source_sha256=receipt["sha256"],
                )
            )
    save("spy_check", pd.DataFrame(rows))
    print(
        f"Verified {len(checks)} distinct ten-session windows against CRSP. Maximum close-plus-cash error {checks.price_error_bp.max():.4f} bp."
    )


if __name__ == "__main__":
    main()
