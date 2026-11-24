"""Transfer the frozen rule to matched industry and within-parent volatility/gamma books."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from delta_bands import DATA
from us_bands.us_band_traits import run as trait_books
from us_risk.us_renewal import book, read, save, summary_row
from us_risk.us_structural_data import sector_books


def score(z, qty):
    return book(z, qty, study_controls=False)[0]


def traits(year):
    w, c = trait_books(year, scorer=score)
    pd.testing.assert_frame_equal(
        c, pd.read_csv(DATA / f"us_band_{year}_trait_coverage.csv")
    )
    fields = ["start", "sorting", "half", "size_rule"]
    original = (
        pd.read_csv(DATA / f"us_band_{year}_trait_windows.csv.gz")
        .query("method=='daily'")
        .set_index(fields)
        .sort_index()
    )
    now = w[w.method == "daily"].set_index(fields).sort_index()
    pd.testing.assert_index_equal(original.index, now.index)
    for v in [
        "effective_names",
        "avg_correlation",
        "volatility",
        "cash_gamma",
        "delta",
        "spot_over_strike",
        "dte_days",
        "weighted_cap_bn",
        "weighted_adv_million",
        "nominal_usd",
    ]:
        np.testing.assert_allclose(now[v], original[v], atol=1e-7, rtol=1e-11)
    return w.assign(names=50), c.assign(names=50)


def industry():
    windows, coverage = [], []
    for meta, z, qty in sector_books():
        if meta["funds"] != "SPY_QQQ":
            continue
        info = dict(
            start=meta["start"],
            terminal=meta["terminal"],
            year=2022,
            names=meta["names"],
            sorting="industry",
            half=meta["portfolio"],
            size_rule=meta["size_rule"],
        )
        coverage.append(info | dict(status=meta["status"]))
        if z is not None:
            assert meta["status"] == "complete"
            windows.append(score(z, qty).assign(**info))
    return pd.concat(windows), pd.DataFrame(coverage)


def run():
    tables = []
    with patch(
        "us_option_pilot.connect", side_effect=AssertionError("audited sources only")
    ):
        for y in (2020, 2021, 2025):
            tables.append(traits(y))
        tables.append(industry())
    w = pd.concat([a for a, _ in tables], ignore_index=True)
    c = pd.concat([b for _, b in tables], ignore_index=True)
    save("groups_windows", w)
    save("groups_coverage", c)


def summary():
    w, c = read("groups_windows"), read("groups_coverage")
    rows = []
    for period, years in {
        **{str(y): [y] for y in (2020, 2021, 2022, 2025)},
        "pooled_traits": [2020, 2021, 2025],
    }.items():
        x = w[w.year.isin(years)]
        for (n, axis, half, sizing, method), g in x.groupby(
            ["names", "sorting", "half", "size_rule", "method"]
        ):
            plan = c[
                c.year.isin(years)
                & c.names.eq(n)
                & c.sorting.eq(axis)
                & c.size_rule.eq(sizing)
            ]
            if axis == "industry":
                plan = plan[plan.half.eq(half)]
            assert len(g) == plan.status.eq("complete").sum()
            rows.append(
                dict(
                    period=period,
                    names=n,
                    sorting=axis,
                    half=half,
                    size_rule=sizing,
                    method=method,
                    planned=len(plan),
                    **summary_row(g),
                )
            )
    s = save("groups_summary", pd.DataFrame(rows))
    print(
        s.query("period in ['2022','pooled_traits'] and method=='renew_four'")[
            [
                "period",
                "sorting",
                "half",
                "size_rule",
                "windows",
                "planned",
                "net_gain_bp",
                "es_mid_bp",
                "es_ask_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["replay", "summary"])
    a = ap.parse_args()
    if a.action == "replay":
        run()
    summary()
