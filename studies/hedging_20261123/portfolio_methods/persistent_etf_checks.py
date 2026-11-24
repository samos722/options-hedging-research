"""Compare the discrete solver with full enumeration, including zero-cost flat intervals."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from conditional_tail_policy import top_mean
from portfolio_methods.persistent_etf import choose_inventory


def check():
    rng = np.random.default_rng(20261123)
    for trial in range(1200):
        count = int(rng.choice([1, 9, 20, 21, 120, 141]))
        upper = int(rng.integers(0, 100))
        lower = int(rng.integers(0, upper + 1))
        held = int(rng.integers(0, 110))
        fund = rng.standard_normal(count)
        residual = fund * rng.uniform(-10, 80) + rng.normal(0, 12, count)
        if trial % 7 == 0:
            fund *= 0
        if trial % 9 == 0:
            residual *= 0
        params = rng.uniform(0, 1, 6) * rng.integers(0, 2, 6)
        if trial % 13 == 0:
            params[:] = 0
        minimum, per_lot, linear, impact, carry, weight = params
        selected = choose_inventory(
            residual,
            fund,
            held,
            lower,
            upper,
            minimum=minimum,
            per_lot=per_lot,
            linear=linear,
            impact=impact,
            carry=carry,
            risk_weight=weight,
        )
        grid = np.arange(lower, upper + 1)

        def charge(quantity):
            return (
                np.maximum(minimum * (quantity > 0), per_lot * quantity)
                + linear * quantity
                + impact * quantity**1.5
            )

        score = (
            weight * top_mean(abs(residual - grid[:, None] * fund))
            + charge(abs(grid - held))
            + charge(grid)
            + carry * grid
        )
        optima = grid[np.isclose(score, score.min(), rtol=2e-14, atol=2e-13)]
        expected = min(optima, key=lambda u: (abs(u - held), u))
        assert selected == expected, (trial, selected, expected)
    print(
        "1,200 inventory optimizations matched exhaustive grid objectives and tie-breaking."
    )


def check_accounts(root, licensed):
    from us_fixed_book import simulate
    from us_fixed_book_checks import independent, write_example, write_historical_bundle
    from us_portfolios.us_persistent_etf import STOCKS
    from us_portfolios.us_persistent_summary import read
    from us_risk.us_renewal import source

    folder = root / "synthetic"
    write_example(folder)
    tables, info = simulate(folder, persistent_etf="ETF_SECTOR", valuation_check=True)
    independent(folder, tables, center_band=True)
    assert info["persistent_etf"] == "ETF_SECTOR" and len(tables["summary"]) == 5
    orders = (
        tables["orders"]
        .query("kind == 'stock'")
        .set_index(["method", "date", "asset"])
        .sort_index()
    )
    for name in STOCKS:
        pd.testing.assert_frame_equal(orders.loc[name], orders.loc[name + "_etf"])
    if licensed:
        cases = [(2014, "2014-05-28", 50), (2023, "2023-01-03", 100)]
        for year, start, n in cases:
            meta, z, lots = next(
                x for x in source(year) if x[0]["start"] == start and x[0]["names"] == n
            )
            assert meta["status"] == "complete"
            folder = root / start
            write_historical_bundle(folder, z, lots)
            t, _ = simulate(folder, persistent_etf="SPY", valuation_check=True)
            independent(folder, t, center_band=True)
            actual = (
                t["summary"]
                .set_index("method")
                .rename(index=lambda x: x.replace("_etf", "_spy"))
                .sort_index()
            )
            expected = (
                read(f"{year}_windows")
                .query("start==@start and names==@n")
                .set_index("method")
                .sort_index()
            )
            pd.testing.assert_index_equal(actual.index, expected.index)
            fields = [
                "daily_pnl_bp",
                "alt_pnl_bp",
                "cost_saved_bp",
                "impact_bp",
                "tickets",
                "etf_tickets",
                "net_gain_bp",
            ]
            np.testing.assert_allclose(
                actual[fields], expected[fields], atol=2e-7, rtol=0
            )
    print(
        "Reconciled per-session account cash and holdings, matching all paired stock orders."
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--licensed", action="store_true", help="verify 50/100-name archived US books"
    )
    args = parser.parse_args()
    check()
    with TemporaryDirectory() as tmp:
        check_accounts(Path(tmp), args.licensed)
