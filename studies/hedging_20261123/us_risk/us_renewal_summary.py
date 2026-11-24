"""Reconstruct US width-rule comparisons and synchronous bounds from public aggregates."""

import numpy as np
import pandas as pd
from style_calendar_bounds import simultaneous
from us_risk.us_renewal import YEARS, read, save, summary_row
from delta_bands import DATA


def reconcile(year, w):
    src = (
        f"us_band_confirm_{year}_windows.csv"
        if year <= 2015
        else f"us_structural_{year}_windows.csv.gz"
    )
    ref = pd.read_csv(DATA / src)
    key = ["start", "names", "method"]
    methods = ["daily", "band02"]
    old = ref[ref.method.isin(methods)].set_index(key).sort_index()
    new = w[w.method.isin(methods)].set_index(key).sort_index()
    pd.testing.assert_index_equal(old.index, new.index)
    for k in [
        "alt_pnl_bp",
        "daily_pnl_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "gross_holding_gain_bp",
        "tickets",
        "rejected",
    ]:
        np.testing.assert_allclose(
            new[k], old[k], rtol=0, atol=1e-7, err_msg=f"{year} {k}"
        )


def compare(w, method, ref, quote):
    fields = ["start", "year", "names", "alt_pnl_bp", "both_ask_shift_bp"]
    x = w.loc[w.method.eq(method), fields]
    b = w.loc[w.method.eq(ref), fields]
    z = x.merge(
        b, on=["start", "year", "names"], validate="one_to_one", suffixes=("", "_ref")
    )
    np.testing.assert_allclose(z.both_ask_shift_bp, z.both_ask_shift_bp_ref)
    shift = z.both_ask_shift_bp if quote == "ask" else 0.0
    return z.assign(
        signal=z.start,
        reference=ref,
        method=method,
        quote=quote,
        daily_loss_bp=-z.alt_pnl_bp_ref + shift,
        alt_loss_bp=-z.alt_pnl_bp + shift,
        net_gain_bp=z.alt_pnl_bp - z.alt_pnl_bp_ref,
    )


def main():
    frozen = read("selection").query("chosen").set_index("allowance").method
    main_method = frozen.loc[0]
    blocks, schedules = [], []
    for year in YEARS:
        w = read(f"{year}_windows")
        reconcile(year, w)
        blocks.append(w)
        schedules.append(read(f"{year}_coverage"))
    w, c = pd.concat(blocks), pd.concat(schedules).rename(columns={"start": "signal"})
    samples = {str(y): [y] for y in YEARS}
    samples.update(early_holdout=[2014, 2015], later=[2019, 2021, 2023, 2025])
    sums, bounds, paired = [], [], []
    for period, years in samples.items():
        books = w[w.year.isin(years)]
        cal = c[c.year.isin(years)]
        for (n, m), g in books.groupby(["names", "method"]):
            sums.append(
                dict(
                    period=period,
                    names=n,
                    method=m,
                    planned=len(cal[cal.names == n]),
                    selected_zero=m == main_method,
                    **summary_row(g),
                )
            )
        if period not in ("early_holdout", "later"):
            continue
        g = pd.concat(
            [
                compare(books, main_method, ref, quote)
                for ref in ("daily", "band02")
                for quote in ("mid", "ask")
            ]
        )
        for block in [3, 6]:
            s = simultaneous(
                g,
                cal,
                block,
                ["names", "reference", "quote"],
                require_joint_coverage=True,
                strata_column="year",
            )
            bounds.append(s.assign(period=period, method=main_method))
        for tag in ("quarter", "one", "four"):
            for (n,), a in compare(
                books, "renew_" + tag, "uniform_" + tag, "mid"
            ).groupby(["names"]):
                from conditional_tail_policy import top_mean

                base, alt = top_mean(np.stack([a.daily_loss_bp, a.alt_loss_bp]))
                paired.append(
                    dict(
                        period=period,
                        names=n,
                        tag=tag,
                        windows=len(a),
                        paired_gain_bp=a.net_gain_bp.mean(),
                        es_change_bp=alt - base,
                        positive_windows=(a.net_gain_bp > 1e-8).sum(),
                    )
                )
    s = save("summary", pd.DataFrame(sums))
    b = save("bounds", pd.concat(bounds, ignore_index=True))
    save("allocation", pd.DataFrame(paired))
    print(
        s.query("selected_zero")[
            [
                "period",
                "names",
                "windows",
                "net_gain_bp",
                "saved_bp",
                "es_mid_bp",
                "es_ask_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        b.query("period=='later' and block==6")[
            ["names", "reference", "quote", "net_joint_lo", "es_joint_hi", "joint_pass"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
