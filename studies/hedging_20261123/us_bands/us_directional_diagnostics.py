"""Explain mirror-band returns, realized market regimes and date-paired sampling uncertainty."""

import numpy as np
import pandas as pd

from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_directional_bands import ALL_YEARS, METHODS, read, save
from us_risk.us_paired_tv_study import PERIODS
from us_risk.us_renewal import summary_row
from us_risk.us_renewal_summary import compare


def reconcile(y, w):
    if y == 2017:
        old = pd.read_csv(DATA / "us_fund_tail_2017_windows.csv").query(
            "scope=='linked_class'"
        )
    elif y == 2018:
        old = pd.read_csv(DATA / "us_renewal_2018_windows.csv")
    else:
        old = pd.read_csv(DATA / f"us_persistent_etf_{y}_windows.csv")
    names = set(old.method.unique()) & set(METHODS)
    ix = ["start", "names", "method"]
    left = w[w.method.isin(names)].set_index(ix).sort_index()
    right = old[old.method.isin(names)].set_index(ix).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    for field in (
        "alt_pnl_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "tickets",
        "both_ask_shift_bp",
        "rejected",
    ):
        np.testing.assert_allclose(left[field], right[field], atol=2e-7, rtol=0)


def regimes(values):
    low, high = np.quantile(values, [0.25, 0.75])
    if low == high:
        return np.full(len(values), "middle")
    return np.select(
        [values <= low, values >= high], ["bottom", "top"], default="middle"
    )


def main():
    chunks, calendars = [], []
    for year in ALL_YEARS:
        w, c = read(f"{year}_windows"), read(f"{year}_coverage")
        reconcile(year, w)
        np.testing.assert_allclose(
            w.net_gain_bp, w.cost_saved_bp + w.gross_holding_gain_bp, atol=2e-7, rtol=0
        )
        assert w.groupby("start").spy_ten_day_pct.nunique().eq(1).all()
        chunks.append(w)
        calendars.append(c)
    all_w, all_c = (
        pd.concat(chunks),
        pd.concat(calendars).rename(columns={"start": "signal"}),
    )
    selection = (
        read("selection")
        .query("radius==0.01 and allowance_bp==0 and chosen")
        .method.item()
    )
    summary, diagnosis, intervals = [], [], []
    periods = {"train": (2013,), **PERIODS}
    for period, years in periods.items():
        x = all_w[all_w.year.isin(years)]
        c = all_c[all_c.year.isin(years)]
        groups = [(period, x)]
        if period == "late":
            sizes = x[x.method.eq("daily")].groupby("start").names.nunique()
            groups.append(("late_common", x[x.start.isin(sizes[sizes.eq(2)].index)]))
        for label, books in groups:
            for (n, m), g in books.groupby(["names", "method"]):
                summary.append(
                    dict(
                        period=label,
                        names=n,
                        method=m,
                        planned=c.names.eq(n).sum(),
                        **summary_row(g),
                        mean_signed_gap_bp=g.mean_signed_gap_bp.mean(),
                        worst_up_bp=g.jump_up_relative_bp.max(),
                        worst_down_bp=g.jump_down_relative_bp.max(),
                    )
                )
            for n, panel in books.groupby("names"):
                source = panel[panel.method.eq("daily")].set_index("start").sort_index()
                tag = pd.Series(regimes(source.spy_ten_day_pct), index=source.index)
                for name, idx in [
                    ("all", source.index),
                    *((name, v.index) for name, v in tag.groupby(tag)),
                ]:
                    group = panel[panel.start.isin(idx)]
                    mirror = group.pivot(
                        index="start", columns="method", values="net_gain_bp"
                    )
                    odd = (mirror.sell04 - mirror.buy04) / 2
                    even = (mirror.sell04 + mirror.buy04) / 2
                    for method, g in group.groupby("method"):
                        diagnosis.append(
                            dict(
                                period=label,
                                names=n,
                                regime=name,
                                method=method,
                                windows=len(g),
                                spy_avg_pct=g.spy_ten_day_pct.mean(),
                                spy_min_pct=g.spy_ten_day_pct.min(),
                                spy_max_pct=g.spy_ten_day_pct.max(),
                                net_gain_bp=g.net_gain_bp.mean(),
                                cost_saved_bp=g.cost_saved_bp.mean(),
                                holding_gain_bp=g.gross_holding_gain_bp.mean(),
                                rms_hold_bp=np.sqrt(
                                    np.mean(g.gross_holding_gain_bp**2)
                                ),
                                signed_gap_bp=g.mean_signed_gap_bp.mean(),
                                worst_up_bp=g.jump_up_relative_bp.max(),
                                worst_down_bp=g.jump_down_relative_bp.max(),
                                mirror_half_difference_bp=odd.mean(),
                                mirror_average_vs_03_bp=(even - mirror.band03).mean(),
                            )
                        )
        if period in ("early", "late"):
            comparisons = [
                (selection, "daily"),
                ("buy04", "daily"),
                ("sell04", "daily"),
                ("band03", "daily"),
            ]
            tests = pd.concat(
                [
                    compare(x, m, r, mark)
                    for m, r in dict.fromkeys(comparisons)
                    for mark in ["mid", "ask"]
                ]
            )
            for block in (3, 6):
                intervals.append(
                    simultaneous(
                        tests,
                        c,
                        block,
                        ["method", "names", "quote"],
                        require_joint_coverage=True,
                        strata_column="year",
                    ).assign(period=period)
                )
    save("summary", pd.DataFrame(summary))
    save("regimes", pd.DataFrame(diagnosis))
    save("sampling_bounds", pd.concat(intervals))


if __name__ == "__main__":
    main()
