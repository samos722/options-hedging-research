"""Score the frozen calendar-clock selection and explicitly retain the simple controls."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from style_calendar_bounds import simultaneous
from us_risk.us_discrete_width import book, read, save
from us_risk.us_renewal import YEARS, read as continuous, summary_row
from us_risk.us_renewal_summary import compare


def summarize():
    windows = []
    calendar = []
    for year in YEARS:
        w = read(f"{year}_windows")
        base = continuous(f"{year}_windows")
        cols = ["start", "names", "method"]
        controls = ["daily", "band02", "renew_four"]
        a = w[w.method.isin(controls)].set_index(cols).sort_index()
        b = base[base.method.isin(controls)].set_index(cols).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        fields = [
            "daily_pnl_bp",
            "alt_pnl_bp",
            "net_gain_bp",
            "both_ask_shift_bp",
            "cost_saved_bp",
            "tickets",
            "rejected",
        ]
        np.testing.assert_allclose(a[fields], b[fields], atol=1e-7, rtol=0)
        windows.append(w)
        calendar.append(continuous(f"{year}_coverage"))
    w = pd.concat(windows)
    c = pd.concat(calendar).rename(columns={"start": "signal"})
    choice = read("selection").query("chosen and allowance==0").method.item()
    rows = []
    bounds = []
    for period, ys in {
        **{str(y): [y] for y in YEARS},
        "early_holdout": [2014, 2015],
        "later": [2019, 2021, 2023, 2025],
    }.items():
        g = w[w.year.isin(ys)]
        cal = c[c.year.isin(ys)]
        for (n, m), b in g.groupby(["names", "method"]):
            rows.append(
                dict(
                    period=period,
                    names=n,
                    method=m,
                    selected=m == choice,
                    planned=len(cal[cal.names.eq(n)]),
                    **summary_row(b),
                )
            )
        if period not in ("early_holdout", "later"):
            continue
        paired = pd.concat(
            [
                compare(g, choice, ref, quote)
                for ref in ("daily", "band02", "renew_four")
                for quote in ("mid", "ask")
            ]
        )
        for k in (3, 6):
            bounds.append(
                simultaneous(
                    paired,
                    cal,
                    k,
                    ["names", "reference", "quote"],
                    require_joint_coverage=True,
                    strata_column="year",
                ).assign(period=period, method=choice)
            )
    s = save("summary", pd.DataFrame(rows))
    b = save("bounds", pd.concat(bounds))
    print(
        s.query("period=='later'")[
            [
                "names",
                "method",
                "saved_bp",
                "holding_bp",
                "net_gain_bp",
                "es_mid_bp",
                "es_ask_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        b.query("period=='later' and block==6 and quote=='mid'")[
            ["names", "reference", "net_joint_lo", "es_joint_hi"]
        ]
        .round(3)
        .to_string(index=False)
    )


def new_windows():
    from us_risk.us_renewal_2018_source import file_receipts, source_book
    from delta_bands import DATA

    receipts = pd.read_csv(DATA / "us_renewal_2018_coverage.csv")
    selected = read("selection").query("chosen").set_index("allowance").method
    rows = []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("2018 requires signed sources"),
    ):
        for r in receipts.itertuples():
            assert file_receipts(r.start) == r.bundle_sha256
            if r.status != "complete":
                continue
            z, _, qty, info = source_book(r.start, r.names)
            assert info["status"] == "complete"
            w, _ = book(z, qty)
            rows.append(
                w.assign(
                    start=r.start,
                    terminal=r.terminal,
                    names=r.names,
                    zero_selected=w.method.eq(selected.loc[0]),
                    one_selected=w.method.eq(selected.loc[1]),
                )
            )
    if not rows:
        raise ValueError("no complete 2018 books")
    saved = save("2018_windows", pd.concat(rows))
    keys = ["start", "names", "method"]
    reference = (
        pd.read_csv(DATA / "us_renewal_2018_windows.csv").set_index(keys).sort_index()
    )
    controls = (
        saved[saved.method.isin(reference.index.get_level_values("method"))]
        .set_index(keys)
        .sort_index()
    )
    pd.testing.assert_index_equal(reference.index, controls.index)
    fields = [
        "alt_pnl_bp",
        "daily_pnl_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "tickets",
        "rejected",
    ]
    np.testing.assert_allclose(reference[fields], controls[fields], rtol=0, atol=1e-7)
    print(
        saved.query("zero_selected or one_selected")[
            ["start", "names", "method", "net_gain_bp", "cost_saved_bp", "alt_pnl_bp"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["summary", "2018"])
    if ap.parse_args().action == "2018":
        new_windows()
    else:
        summarize()
