"""Cross-check cash ledgers against an earlier engine and annual tails against sorted local books."""

import numpy as np
import pandas as pd

from evaluate import BOOKS, CLOCKS, GROUPS, RULES, TERMS
from inputs import HERE, MONTHS
from simulator import contract_terms, path_ledgers, NOTIONAL
from portfolio_methods.lagged_execution import contract_results


def match_old_engine():
    checked = 0
    for date in (
        "2013-02",
        "2015-05",
        "2016-01",
        "2017-09",
        "2018-07",
        "2020-01",
        "2023-03",
        "2024-10",
    ):
        with np.load(MONTHS / f"{date}.npz") as z:
            names = np.random.default_rng(481).choice(len(z["S"]), 24, replace=False)
            spot, sd, adv, limit, mk, dm = [
                z[k][names].astype(float) if k in ("S", "sd", "adv") else z[k][names]
                for k in ("S", "sd", "adv", "lim", "mk", "dm")
            ]
        for term in TERMS:
            delta, width, fix, option = contract_terms(dm, spot, sd, term)
            got, _, end = path_ledgers(
                spot, sd, adv, limit, mk, dm, delta, width, fix, option
            )
            roll = np.arange(dm.shape[1])[None, :] >= fix[:, None]
            for clock in range(2):
                for period, slots in [
                    (5, [4, 5, 6, 7, 8, 0]),
                    (7, [9, 10, 11, 12, 13, 14, 15, 0]),
                ]:
                    old, _, _ = contract_results(
                        spot,
                        delta,
                        sd,
                        adv,
                        limit,
                        roll,
                        dm > 0,
                        mk,
                        np.zeros_like(mk, bool),
                        bool(clock),
                        period,
                    )
                    net = (
                        option[:, None] * NOTIONAL
                        + (old[:, :, 0] - old[:, :, 1] - old[:, :, 2]) * 300
                    )
                    closed = end[clock][:, slots] > 0
                    np.testing.assert_allclose(
                        got[clock][:, slots][closed], net[closed], rtol=0, atol=0.0001
                    )
                    checked += int(closed.sum())
    return checked


def match_annual():
    annual = pd.read_csv(HERE / "annual.csv")
    rows = pd.read_csv(HERE / "recommendations.csv")
    tested = 0
    for year, frame in annual.groupby("year"):
        sample = {g: [] for g in GROUPS}
        for month in range(1, 13):
            with np.load(BOOKS / f"{year}-{month:02d}.npz") as z:
                for g in z.files:
                    sample[g].append(z[g])
        for (group, term, clock), s in frame.groupby(["group", "term", "clock"]):
            ti, ci = TERMS.index(str(term)), CLOCKS.index(clock)
            raw = np.concatenate([v[ti, ci, :, :, 0] for v in sample[group]], axis=1)
            if raw.shape != (8, 6000):
                raise ValueError("Unbalanced annual sample")
            pnl = pd.DataFrame(raw.T, columns=RULES)
            for row in s.itertuples():
                tail = pnl[row.rule].nsmallest(300).mean()
                np.testing.assert_allclose(
                    [
                        tail,
                        pnl[row.rule].mean(),
                        tail - pnl.daily.nsmallest(300).mean(),
                    ],
                    [row.tail_cny, row.mean_cny, row.tail_gain_cny],
                    atol=1e-6,
                    rtol=0,
                )
                tested += 1
    for row in rows.itertuples():
        f = annual[
            (annual.group == row.group)
            & (annual.term == row.term)
            & (annual.clock == row.clock)
        ]
        candidates = [
            (s.mean_cny.mean(), -s.fills_per_name.mean(), r)
            for r, s in f.groupby("rule")
            if (s.tail_cny > s.daily_tail_cny).all()
        ]
        assert (max(candidates)[2] if candidates else "daily") == row.recommended
    return tested


if __name__ == "__main__":
    print("Earlier-engine cash ledgers matched:", match_old_engine())
    print("Annual tail and average P&L rows matched:", match_annual())
