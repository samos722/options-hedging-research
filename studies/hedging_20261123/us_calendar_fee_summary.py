"""Evaluate the ticket minimum on observed books, including intraknot ES ranks and joint sampling bounds."""

import numpy as np
import pandas as pd
from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_calendar_fee import GRID
from us_calendar_missing import LATE, census

EARLY = (2014, 2015)
FLOORS = np.arange(8) / 20


def read(tag):
    return pd.read_csv(DATA / f"us_calendar_fee_{tag}.csv.gz")


def marks(w):
    return pd.concat(
        [
            w.assign(mark="mid"),
            w.assign(
                mark="both_ask",
                daily_loss_bp=w.daily_loss_bp + w.shift_bp,
                alt_loss_bp=w.alt_loss_bp + w.shift_bp,
            ),
        ],
        ignore_index=True,
    )


def summaries(w):
    out = []
    fields = [
        "net_gain_bp",
        "holding_bp",
        "cost_saved_bp",
        "tickets_saved",
        "commission_saved_bp",
        "funding_saved_bp",
        "impact_saved_bp",
        "slippage_saved_bp",
        "equity_spread_saved_bp",
    ]
    for (n, unit, floor, mark), g in w.groupby(
        ["names", "per_share", "minimum", "mark"]
    ):
        daily, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
        out.append(
            dict(
                names=n,
                per_share=unit,
                minimum=floor,
                mark=mark,
                windows=len(g),
                daily_es_bp=daily,
                alt_es_bp=alt,
                es_diff_bp=alt - daily,
                **g[fields].mean().to_dict(),
            )
        )
    return pd.DataFrame(out)


def fee_segments(w):
    # Financed paths with integer fills have affine endpoint losses between any consecutive ticket-fee knots.
    # Examine every ES crossing of either account at either mark within each segment. ES need not be monotone.
    z = w[w.per_share.eq(0.005)].sort_values(["minimum", "signal"])
    assert (
        z[["daily_min_zero_fee_debt_pct", "alt_min_zero_fee_debt_pct"]].min().min() > 0
    )
    col = ["daily_loss_bp", "alt_loss_bp"]
    groups = list(z.groupby("minimum"))
    assert len(groups) == 71
    pieces = []

    def append(a, b, left_in, right_in):
        if pieces and abs(pieces[-1][1] - a) <= 1e-12 and (pieces[-1][3] or left_in):
            x, _, incl, _ = pieces.pop()
            pieces.append((x, b, incl, right_in))
        else:
            pieces.append((a, b, left_in, right_in))

    def okay(values):
        return values[0] > 1e-10 and np.max(values[1:]) <= 1e-10

    for (low_fee, a), (high_fee, b) in zip(groups, groups[1:]):
        assert np.array_equal(a.signal, b.signal)
        start, end = a[col].to_numpy().T, b[col].to_numpy().T
        shift = a.shift_bp.to_numpy()
        intercept = np.vstack([start, start + shift])
        slope = np.vstack([end - start, end - start])
        i, j = np.triu_indices(len(shift), 1)
        cuts = [0.0, 1.0]
        for x, y in zip(intercept, slope):
            diff = y[i] - y[j]
            nz = np.abs(diff) > 1e-14
            cross = (x[j[nz]] - x[i[nz]]) / diff[nz]
            cuts.extend(cross[(cross > 0) & (cross < 1)])

        def metrics(u):
            losses = intercept + u * slope
            es = top_mean(losses)
            return np.array(
                [(losses[0] - losses[1]).mean(), es[1] - es[0], es[3] - es[2]]
            )

        v = np.unique(cuts)
        vals = np.stack([metrics(u) for u in v])
        for k in range(3):
            for idx in np.flatnonzero(vals[:-1, k] * vals[1:, k] < 0):
                ui, uj = v[idx : idx + 2]
                ai, aj = vals[idx : idx + 2, k]
                cuts.append(ui - ai * (uj - ui) / (aj - ai))
        v = np.unique(cuts)
        for idx, ui in enumerate(v):
            left = low_fee + (high_fee - low_fee) * ui
            if okay(metrics(ui)):
                append(left, left, True, True)
            if idx + 1 < len(v):
                uj = v[idx + 1]
                if okay(metrics((ui + uj) / 2)):
                    append(left, low_fee + (high_fee - low_fee) * uj, False, False)
    if not pieces:
        return [
            dict(
                lower=np.nan,
                upper=np.nan,
                lower_included=False,
                upper_included=False,
                feasible=False,
            )
        ]
    return [
        dict(lower=low, upper=high, lower_included=li, upper_included=ri, feasible=True)
        for low, high, li, ri in pieces
    ]


def validate_controls(late):
    old = pd.read_csv(DATA / "us_renewal_late_fee_windows.csv").rename(
        columns={"floor": "minimum"}
    )
    sub = late[late.per_share.eq(0.005) & late.minimum.isin([0.0, 0.35])]
    pair = old.merge(
        sub,
        on=["signal", "names", "minimum"],
        validate="one_to_one",
        suffixes=("_old", "_new"),
    )
    assert len(pair) == len(old) == len(sub)
    for col in (
        "alt_loss_bp",
        "daily_loss_bp",
        "commission_saved_bp",
        "funding_saved_bp",
        "shift_bp",
        "net_gain_bp",
    ):
        np.testing.assert_allclose(
            pair[col + "_old"], pair[col + "_new"], atol=3e-7, rtol=0
        )


def validate_supplements():
    for tag, filename in [
        ("recovered", "us_calendar_source_windows.csv"),
        ("identified", "us_calendar_source_terms_windows.csv"),
    ]:
        old = pd.read_csv(DATA.parent / filename)
        if tag == "identified":
            old = pd.concat(
                [old, pd.read_csv(DATA.parent / "us_calendar_source_nyse_window.csv")]
            )
        if tag == "recovered":
            old = old[old.scenario.eq("original_decision")]
        old = old[old.method.eq("band02")].rename(columns={"start": "signal"})
        w = read(tag)
        w = w[w.per_share.eq(0.005) & w.minimum.eq(0.35)]
        fields = [
            "daily_pnl_bp",
            "alt_pnl_bp",
            "net_gain_bp",
            "cost_saved_bp",
            "gross_holding_gain_bp",
            "both_ask_shift_bp",
        ]
        left = old.set_index(["signal", "names"]).sort_index()
        right = w.set_index(["signal", "names"]).sort_index()
        pd.testing.assert_index_equal(left.index, right.index)
        want = np.column_stack(
            [
                -right.daily_loss_bp,
                -right.alt_loss_bp,
                right.net_gain_bp,
                right.cost_saved_bp,
                right.holding_bp,
                right.shift_bp,
            ]
        )
        np.testing.assert_allclose(left[fields], want, atol=3e-7, rtol=0)


def main():
    windows = pd.concat([read(y) for y in (2013, *EARLY, *LATE)], ignore_index=True)
    known = read("recovered")
    late = windows[windows.year.isin(LATE)]
    validate_controls(late)
    validate_supplements()
    c = census().rename(columns={"start": "signal"})
    outputs, confidence, intervals = [], [], []
    for period, years, w in [
        ("training", (2013,), windows[windows.year.eq(2013)]),
        ("early", EARLY, windows[windows.year.isin(EARLY)]),
        ("late_original", LATE, late),
        ("late_supplement", LATE, pd.concat([late, known], ignore_index=True)),
        (
            "late_identified",
            LATE,
            pd.concat([late, known, read("identified")], ignore_index=True),
        ),
    ]:
        assert not w.duplicated(["signal", "names", "minimum", "per_share"]).any()
        assert (w.groupby(["names", "signal"]).size() == len(GRID)).all()
        cal = (
            c[c.year.isin(years)]
            if years == LATE
            else pd.concat(
                [
                    pd.read_csv(DATA / f"us_paired_tv_{y}_coverage.csv").rename(
                        columns={"start": "signal"}
                    )
                    for y in years
                ]
            )
        )
        q = marks(w)
        outputs.append(summaries(q).assign(period=period))
        for n, book in w.groupby("names"):
            intervals.extend(
                row
                | dict(
                    period=period,
                    names=n,
                    windows=book.signal.nunique(),
                    per_share=0.005,
                )
                for row in fee_segments(book)
            )
        if period == "training":
            continue
        q = q[q.minimum.isin(FLOORS)]
        for block in (3, 6):
            confidence.append(
                simultaneous(
                    q,
                    cal,
                    block,
                    ["names", "per_share", "minimum", "mark"],
                    require_joint_coverage=True,
                    strata_column="year",
                ).assign(period=period)
            )
    for tag, o in [
        ("summary", pd.concat(outputs)),
        ("bounds", pd.concat(confidence)),
        ("intervals", pd.DataFrame(intervals)),
    ]:
        o.to_csv(DATA / f"us_calendar_fee_{tag}.csv", index=False, float_format="%.12g")
    print(pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    main()
