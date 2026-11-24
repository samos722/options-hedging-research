"""Enumeration, common-cash reconciliation and direct replay of mixed selections."""

from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from china_portfolios.china_band_run import notices
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_risk.china_stock_subset import assign
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast, opening_history
from size_execution import matched_groups, prepared_books


def enumeration():
    rng = np.random.default_rng(9276)
    for paths, count in ((9, 4), (40, 6), (83, 8)):
        daily = rng.normal(0, 25, paths)
        gains = rng.normal(0, 2, (paths, count)) + rng.uniform(-0.25, 0.35, count)
        risk = top_mean(-daily)[0]
        masks = np.array(list(product((False, True), repeat=count))).T
        payoffs = gains @ masks
        feasible = top_mean((-daily[:, None] - payoffs).T) <= risk + 1e-9
        target = payoffs.mean(axis=0)[feasible].max()
        mask, diag = assign(daily, gains)
        np.testing.assert_allclose((gains @ mask).mean(), target, atol=1e-8)
        assert diag["predicted_es_diff_bp"] <= 1e-9
    base = np.arange(31, dtype=float)
    for k, expected in ((0, 0), (-1, 0), (1, 6)):
        mask, diag = assign(base, np.full((31, 6), float(k)))
        assert mask.sum() == expected and diag["predicted_es_diff_bp"] <= 1e-9


def mixed_replays(year):
    summary = pd.read_csv(DATA / f"horizon_band_shenzhen_{year}.csv")
    eligible = summary.query(
        "names==50 and adv_band=='high' and cap_band=='large' and reason=='forecast'"
    ).signal
    starts = [eligible.min(), eligible.max()]
    source = inputs(year)
    ann = notices(CashDistributions.load())
    bars = bars_for_year(year)

    def group(adv, cap, day):
        return (
            g for g in matched_groups(adv, cap, day) if g[:3] == ("high", "large", 50)
        )

    checked = 0
    for _, _, p in prepared_books(
        cash_inputs=True, group_builder=group, fixed_signals=starts, **source
    ):
        hist = opening_history(p, source["panels"], bars)
        _, (daily, gains) = forecast(p, hist, ann, stock_paths=True)
        choice, _ = assign(daily, gains)
        for mask in (np.arange(len(p.members)) % 3 == 1, choice):
            direct, (daily_check, picked) = forecast(
                p, hist, ann, stock_paths=True, band_stocks=mask
            )
            np.testing.assert_allclose(daily_check, daily, rtol=0, atol=1e-9)
            np.testing.assert_allclose(picked, gains * mask, rtol=0, atol=1e-8)
            np.testing.assert_allclose(
                direct["predicted_net_bp"], (gains @ mask).mean(), rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(
                direct["predicted_band_es_bp"],
                top_mean(-daily - gains @ mask)[0],
                rtol=0,
                atol=1e-8,
            )
            checked += 1
    assert checked == 4


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--licensed", action="store_true")
    args = parser.parse_args()
    enumeration()
    if args.licensed:
        for y in (2024, 2025):
            mixed_replays(y)
    print("Subset optimization and requested replay checks passed.")
