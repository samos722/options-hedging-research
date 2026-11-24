"""Test the continuous hitting-time and the discrete one-session threshold prediction."""

from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import ndtr
from us_risk.us_renewal import YEARS, RenewalPolicy, source, read, save
from us_tail_fee import StockExecutionMarket


def measures(z, qty):
    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    p = RenewalPolicy(z.gamma)
    counts = np.zeros((4, 5))
    possible = 0
    for k in range(1, len(m.dates) - 2):
        possible += m.n
        if not m.regular[k : k + 2].all():
            continue
        info = m.context(k, "preclose")
        widths = p.widths(m, k, info, "four")[0]
        spot, after = m.preclose[k : k + 2, : m.n]
        valid = z.preclose_used.iloc[k : k + 2].all().to_numpy() & (widths > 0)
        valid &= (m.splits[k + 1, : m.n] == 1) & (m.strikes[k + 1] == m.strikes[k])
        valid &= (
            (m.context(k + 1, "preclose")[2][: m.n] > 0)
            & np.isfinite(spot)
            & np.isfinite(after)
        )
        g = p.gamma[k - 1] * m.splits[k, : m.n]
        valid &= (
            np.isfinite(g)
            & (g > 0)
            & np.isfinite(m.sigma[k, : m.n])
            & (m.sigma[k, : m.n] > 0)
        )
        h = widths[valid]
        g = g[valid]
        s = spot[valid]
        sd = g * s * m.sigma[k, : m.n][valid]
        T = (h / sd) ** 2
        bins = np.searchsorted([0.25, 1.0, 4.0], T, side="right")
        changes = (m.signals["preclose"][k + 1] - m.signals["preclose"][k])[valid]
        obs = np.stack(
            [
                np.ones_like(T),
                2 * ndtr(-np.sqrt(T)),
                np.abs(changes) > h,
                np.abs(g * (after[valid] - s)) > h,
                T,
            ],
            axis=1,
        )
        np.add.at(counts, bins, obs)
    return pd.DataFrame(
        counts,
        columns=[
            "cells",
            "predicted_crossings",
            "signal_crossings",
            "spot_gamma_crossings",
            "duration_sum",
        ],
    ).assign(
        duration_bin=["under_0.25", "0.25_to_1", "1_to_4", "4_plus"],
        book_possible=possible,
    )


def run():
    rows = []
    with patch(
        "us_option_pilot.connect", side_effect=AssertionError("audited sources only")
    ):
        for y in YEARS:
            for meta, z, qty in source(y):
                if meta["status"] == "complete":
                    rows.append(
                        measures(z, qty).assign(
                            year=y, start=meta["start"], names=meta["names"]
                        )
                    )
    save("clock_windows", pd.concat(rows, ignore_index=True))


def summarize():
    x = read("clock_windows")
    fields = [
        "cells",
        "predicted_crossings",
        "signal_crossings",
        "spot_gamma_crossings",
        "duration_sum",
    ]
    rows = []
    for period, yrs in {
        **{str(y): [y] for y in YEARS},
        "early": [2013, 2014, 2015],
        "later": [2019, 2021, 2023, 2025],
    }.items():
        for n, g in x[x.year.isin(yrs)].groupby("names"):
            usable = g.cells.sum()
            possible = g.drop_duplicates("start").book_possible.sum()
            sets = {**dict(list(g.groupby("duration_bin"))), "all": g}
            for tag, r in sets.items():
                v = r[fields].sum()
                rows.append(
                    dict(
                        period=period,
                        names=n,
                        duration_bin=tag,
                        windows=g.start.nunique(),
                        candidate_cells=possible,
                        effective_cells=usable,
                        **v.to_dict(),
                        probability=v.predicted_crossings / v.cells
                        if v.cells
                        else np.nan,
                        signal_rate=v.signal_crossings / v.cells if v.cells else np.nan,
                        spot_gamma_rate=v.spot_gamma_crossings / v.cells
                        if v.cells
                        else np.nan,
                    )
                )
    s = save("clock_summary", pd.DataFrame(rows))
    print(
        s.query("period=='later'")[
            [
                "names",
                "duration_bin",
                "cells",
                "candidate_cells",
                "probability",
                "signal_rate",
                "spot_gamma_rate",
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
    summarize()
