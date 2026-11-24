"""Joint date-block bounds and all feasible historical cost scales for a two-ledger comparison."""

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_center_execution import CASES, PARTS, YEARS


def boundaries(low, high):
    """ES of each affine loss path re-ranks only at pairwise intersections."""
    d = high - low

    def evaluate(x):
        losses = low + x * d
        return np.array(
            [(losses[0] - losses[1]).mean(), top_mean(losses)[0] - top_mean(losses)[1]]
        )

    cuts = [0.0, 1.0]
    i, j = np.triu_indices(low.shape[1], 1)
    for z, s in zip(low, d):
        different = s[i] != s[j]
        roots = (z[j][different] - z[i][different]) / (
            s[i][different] - s[j][different]
        )
        cuts.extend(roots[(roots > 0) & (roots < 1)])
    grid = np.unique(cuts)
    values = np.array([evaluate(x) for x in grid])
    for k in range(2):
        for idx in np.flatnonzero(values[:-1, k] * values[1:, k] < 0):
            a, b = grid[idx : idx + 2]
            va, vb = values[idx : idx + 2, k]
            cuts.append(a - va * (b - a) / (vb - va))
    grid = np.unique(cuts)

    def passes(x):
        gain, headroom = evaluate(x)
        return bool(gain > 1e-10 and headroom >= -1e-10)

    pieces = []
    for i, left in enumerate(grid):
        if passes(left):
            pieces.append((left, left, True, True))
        if i < len(grid) - 1:
            right = grid[i + 1]
            if passes((left + right) / 2):
                pieces.append((left, right, False, False))
    merged = []
    for left, right, lclosed, rclosed in pieces:
        if merged and merged[-1][1] == left and (merged[-1][3] or lclosed):
            prev = merged.pop()
            merged.append((prev[0], right, prev[2], rclosed))
        else:
            merged.append((left, right, lclosed, rclosed))
    for x in np.unique(
        np.r_[grid, (grid[:-1] + grid[1:]) / 2, np.linspace(0, 1, 1001)]
    ):
        covered = any(
            (x > a or (x == a and ca)) and (x < b or (x == b and cb))
            for a, b, ca, cb in merged
        )
        assert covered == passes(x)
    return merged


def summarize():
    w = pd.read_csv(DATA / "us_center_execution_windows.csv.gz")
    c = pd.concat(
        [pd.read_csv(DATA / f"us_band_confirm_{y}_coverage.csv") for y in YEARS]
    ).rename(columns={"start": "signal"})
    w["daily_loss_bp"], w["alt_loss_bp"] = -w.daily_pnl_bp, -w.alt_pnl_bp
    out, limits, intervals = [], [], []
    for period in ("all", *YEARS):
        s = w if period == "all" else w[w.year.eq(period)]
        for key, g in s.groupby(["price", "scale", "no_floor"]):
            b, a = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            rows = dict(
                period=period,
                price=key[0],
                scale=key[1],
                no_floor=key[2],
                windows=len(g),
                daily_es_bp=b,
                alt_es_bp=a,
                es_change_bp=a - b,
            )
            for col in [
                "net_gain_bp",
                "cost_saved_bp",
                "holding_gain_bp",
                "close_fill_difference_bp",
                "mark_difference_bp",
                "daily_fills",
                "alt_fills",
                *[v + "_saved_bp" for v in PARTS],
            ]:
                rows[col] = g[col].mean()
            out.append(rows)
        for p, g in s[~s.no_floor].groupby("price"):
            if g.financing_segment_crossings.gt(0).any():
                intervals.append(
                    dict(period=period, price=p, status="nonlinear_financing")
                )
                continue
            end = []
            for level in [0.0, 1.0]:
                h = g[g.scale.eq(level)].sort_values("signal")
                end.append(h[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            for level in [0.25, 0.5, 0.75]:
                h = g[g.scale.eq(level)].sort_values("signal")
                np.testing.assert_allclose(
                    h[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T,
                    (1 - level) * end[0] + level * end[1],
                    atol=5e-9,
                    rtol=0,
                )
            parts = boundaries(*end)
            intervals.extend(
                [
                    dict(
                        period=period,
                        price=p,
                        status="feasible",
                        lower=a,
                        upper=b,
                        include_lower=ca,
                        include_upper=cb,
                    )
                    for a, b, ca, cb in parts
                ]
                or [dict(period=period, price=p, status="empty")]
            )
    test = w[w.price.isin(["Q", "C"]) & w.scale.isin([0.5, 1.0])]
    assert test.groupby(["price", "scale", "no_floor"]).ngroups == 6
    for block in (3, 6):
        limits.append(
            simultaneous(
                test,
                c,
                block,
                group_columns=["price", "scale", "no_floor"],
                require_joint_coverage=True,
                strata_column="year",
            )
        )
    for label, frame in (
        ("summary", pd.DataFrame(out)),
        ("bounds", pd.concat(limits)),
        ("intervals", pd.DataFrame(intervals)),
    ):
        frame.to_csv(
            DATA / f"us_center_execution_{label}.csv", index=False, float_format="%.12g"
        )
    assert len(out) == 4 * len(CASES)


if __name__ == "__main__":
    summarize()
