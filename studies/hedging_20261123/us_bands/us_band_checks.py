"""Independent tests of band boundaries, ES ordering, book-level contrasts and as-of data."""

from argparse import ArgumentParser
from copy import deepcopy
from math import ceil, floor
from unittest.mock import patch

import numpy as np
import pandas as pd

from conditional_tail_policy import etf_cover
from delta_bands import DATA
from us_band import GUARDS, WIDTHS, YEARS, band_trade, decide
from us_bands.us_band_attribution import factor_split
from us_bands.us_band_fees import MECHANICAL, accrue, feasible_intervals
from us_bands.us_band_summary import BOOK, PAIRS, aligned, read
from us_joint_hedge import BP, Market, commission, full_order
from us_joint_run import Account, match_daily_inventory
from us_market_data.us_reentry import panels


def tail(losses):
    ranked = sorted(losses, reverse=True)
    mass = 0.05 * len(ranked)
    return (
        sum(ranked[: floor(mass)]) / mass + (mass % 1) * ranked[ceil(mass) - 1] / mass
    )


def numerical():
    hedge = np.array([20.0, 400.0, 85.0, 77.0, 12.0, 60.0])
    unit = np.array([100.0, 1000.0, 100.0, 100.0, 100.0, 100.0])
    signal = hedge / unit + np.array(
        [0.05, -0.05, 0.05 - 1e-9, -0.05 + 1e-9, 0.05 + 1e-9, -0.05 - 1e-9]
    )
    full = np.clip(np.floor(unit * signal + 0.5) - hedge, -3, 3)
    np.testing.assert_equal(
        band_trade(signal, unit, hedge, full, 0.05), [0.0, 0.0, 0.0, 0.0, 3.0, -3.0]
    )
    for center in (0.0, 0.23, 0.5, 0.91):
        for width in WIDTHS.values():
            lower, upper = center - width, center + width
            inputs = [
                lower,
                upper,
                np.nextafter(lower, -np.inf),
                np.nextafter(upper, np.inf),
            ]
            lots = np.full(4, 100.0)
            held = np.full(4, np.round(100 * center))
            np.testing.assert_equal(
                band_trade(np.array(inputs), lots, held, np.ones(4), width),
                [0.0, 0.0, 1.0, 1.0],
            )
    v = np.array([0.2, -0.4, 0.1])
    cov = np.array([[5.0, 1.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 1.0]])
    total, common, pnl = factor_split(v, cov, [0.01, -0.02, 0.03])
    loadings = np.array([v[0] * 0.5 + v[1], v[0] + v[2]])
    np.testing.assert_allclose(
        [total, common, pnl],
        [
            v @ cov @ v,
            2 * loadings[0] ** 2 + loadings[1] ** 2,
            loadings @ [-0.02, 0.03],
        ],
    )
    # Every book is ranked independently; positive mean gain can still increase absolute ES.
    b = np.array([-3.0, 2.0, 5.0, 10.0])
    g = np.array([2.0, 2.0, 2.0, -1.0])
    a = b - g
    assert g.mean() > 0 and tail(a) - tail(b) == 1


def fee_examples():
    knots = np.array([0.0, 4.0])
    x, cash = accrue(knots, np.array([-4.0, 4.0]), 0.1)
    np.testing.assert_allclose(x, [0.0, 2.0, 4.0])
    np.testing.assert_allclose(cash, [-4.4, 0.0, 4.0])

    def curves(loss):
        return [(knots, -np.array(row, dtype=float)) for row in loss]

    a = curves([[10.0, 14.0], [-10.0, -10.0], [-10.0, -10.0]])
    b = curves([[11.0, 11.0], [5.0, 17.0], [9.0, 9.0]])
    pieces = feasible_intervals(a, b)
    np.testing.assert_allclose(
        [part[:2] for part in pieces], [[0, 1], [2.5, 4]], atol=1e-12
    )
    assert all(part[2:] == [True, True] for part in pieces)
    assert feasible_intervals(curves([[4, 16]]), curves([[3, 19]])) == [
        [1.0, 4.0, False, True]
    ]
    # Perfect substitutes and a zero-variance fund have well-defined bounded minima.
    z = etf_cover(
        np.array([2.0]),
        np.ones((1, 2)),
        np.ones((2, 2)),
        np.zeros(2),
        np.array([0.2, 1.9]),
    )
    np.testing.assert_allclose(z.sum(), 2.0)
    z = etf_cover(
        np.array([2.0]),
        np.array([[1.0, 0.0]]),
        np.diag([1.0, 0.0]),
        np.array([0.0, 2.0]),
        np.array([1.0, 3.0]),
    )
    np.testing.assert_allclose(z, [1.0, 2.0])


def check_fee_book(m, meta):
    # Independent single-fee-rate ledger on the same tape, including weekends and dividend payments.
    paths = pd.read_csv(DATA / f"us_band_{meta['year']}_fee_paths.csv.gz")
    for key in ("start", "names", "adv_band", "cap_band", "size_rule"):
        paths = paths[paths[key].eq(meta[key])]
    for method in MECHANICAL:
        p = paths[paths.method.eq(method)].sort_values("multiplier")
        for multiple in (0.0, 0.5, 1.0, 2.0, 3.37, 4.0):
            book = Account(m)
            with patch(
                "us_joint_run.commission",
                side_effect=lambda order: multiple * commission(order),
            ):
                for k in range(1, len(m.dates)):
                    book.held *= m.splits[k]
                    inp = m.context(k, "preclose")
                    q = full_order(book, inp)
                    if k < len(m.dates) - 1:
                        if method == "alternate" and k % 2:
                            q[:] = 0
                        elif method in WIDTHS:
                            sig = m.signals["preclose" if inp[-1] else "prior"][k]
                            for j in range(m.n):
                                if (
                                    abs(
                                        sig[j]
                                        - book.held[j] / (100 * m.contracts[k, j])
                                    )
                                    <= WIDTHS[method] + 1e-15
                                ):
                                    q[j] = 0
                    book.record(m, k, q)
            np.testing.assert_allclose(
                book.pnl * BP / m.net_notional,
                np.interp(multiple, p.multiplier, p.pnl_bp),
                rtol=0,
                atol=3e-7,
            )


def from_tape(year):
    meta, z, counts = next(t for t in panels(year) if t[1].history_complete)
    m = Market(z, counts, existing_mark=True)
    check_fee_book(m, meta)
    info = m.context(1, "preclose")
    assert info[-1]
    ref = Account(m)
    book = Account(m)
    scene = m.scenario(1, info)
    target = np.r_[info[1], 0.0, 0.0]
    daily = np.clip(target - ref.held, -info[2], info[2])

    def score(q, b):
        values = []
        for first, second, liability in zip(scene.p1, scene.p2, scene.liability):
            cash = b.cash - max(0.0, -b.cash) * scene.first_rate
            for qty, price, half in zip(q, first, scene.half):
                if qty:
                    cash -= (
                        qty * price
                        + abs(qty) * price * (half + 0.0001)
                        + max(0.35, 0.005 * abs(qty))
                    )
            cash -= max(0.0, -cash) * scene.second_rate
            values.append(
                -(cash + b.receivable - b.origin + (b.held + q) @ second - liability)
            )
        return tail(values)

    budget = score(daily, ref)
    np.testing.assert_allclose(
        budget, scene.score(daily[None, :], ref)[0][0], atol=1e-7, rtol=0
    )
    for label in (*WIDTHS, *GUARDS):
        guard = label in GUARDS
        width = WIDTHS.get(label, 0.05)

        def action(mark, acct):
            inp = mark.context(1, "preclose")
            forecast = mark.scenario(1, inp)
            return decide(
                mark,
                1,
                acct,
                inp,
                forecast,
                budget,
                ref,
                daily,
                width=width,
                guard=guard,
                etfs=label == GUARDS[1],
            )

        altered = deepcopy(m)
        for name in ("mid", "bid", "ask", "stock_close", "iv", "half", "adv"):
            getattr(altered, name)[1:] *= 1.71
        altered.preclose[2:] = np.nan
        altered.signals["preclose"][2:] = 0.001
        altered.tradeable[1:] = False
        for cash_gap in (0.0, -5000.0, 5000.0):
            book.cash = ref.cash + cash_gap
            q, log = action(m, book)
            disturbed, log2 = action(altered, book)
            np.testing.assert_equal(q, disturbed)
            if guard:
                check = score(q, book) - budget
                np.testing.assert_allclose(
                    check, log["forecast_excess_usd"], rtol=0, atol=2e-7
                )
                np.testing.assert_allclose(
                    log2["forecast_excess_usd"], log["forecast_excess_usd"], atol=1e-10
                )
                if not log["band_admitted"] and not log["etf_admitted"]:
                    np.testing.assert_equal(
                        q, match_daily_inventory(book, ref, daily, info[2])
                    )
                if log["etf_admitted"]:
                    # Independently project today's residual dollar delta on historical ETF returns.
                    from scipy.optimize import lsq_linear

                    h = m.history - m.history.mean(axis=0)
                    spot = info[0]
                    held = book.held[m.n :]
                    d = (info[1] - book.held[: m.n] - q[: m.n]) * spot[: m.n]
                    lo = np.maximum(0, held - info[2][m.n :]) * spot[m.n :]
                    hi = (held + info[2][m.n :]) * spot[m.n :]
                    if (hi > lo).all():
                        fit = lsq_linear(
                            h[:, -2:], h[:, : m.n] @ d, bounds=(lo, hi), tol=1e-12
                        )
                        np.testing.assert_equal(
                            q[m.n :], np.floor(fit.x / spot[m.n :] + 0.5) - held
                        )
            else:
                expected = []
                for j in range(m.n):
                    lots = counts[j]
                    d = m.signals["preclose"][1, j] - book.held[j] / (100 * lots)
                    expected.append(daily[j] if abs(d) > width + 1e-15 else 0.0)
                np.testing.assert_equal(q, np.r_[expected, 0.0, 0.0])
    print(year, meta["start"], "scalar ES, own cash and as-of orders verified")


def published(year):
    w = read(year, "windows")
    compared = pd.read_csv(DATA / f"us_band_{year}_comparisons.csv")
    data = compared.query("block==6").set_index([*BOOK[:-1], "method", "reference"])
    for a, b in PAIRS:
        left, right = aligned(w, a, b)
        for group, rows in left.groupby(BOOK[:-1]):
            other = right.loc[rows.index]
            row = data.loc[(*group, a, b)]
            net = rows.alt_pnl_bp - other.alt_pnl_bp
            risk = tail(-rows.alt_pnl_bp) - tail(-other.alt_pnl_bp)
            np.testing.assert_allclose(
                [len(rows), net.mean(), risk],
                [row.windows, row.net_gain_bp, row.es_change_bp],
                atol=2e-8,
                rtol=0,
            )
            assert bool(row.joint_pass) == (
                row.net_joint_lo > 1e-8 and row.es_joint_hi <= 1e-8
            )
            np.testing.assert_allclose(
                net.mean(), row.cost_saved_bp + row.holding_gain_bp, atol=3e-8
            )
    j = pd.read_csv(DATA / f"us_band_{year}_orders.csv.gz")
    assert not j.duplicated([*BOOK, "method", "k"]).any()
    a = j[j.risk_checked.eq(True)]
    ref = w.set_index([*BOOK, "method"]).nominal_usd
    scale = BP / ref.reindex(pd.MultiIndex.from_frame(a[[*BOOK, "method"]])).to_numpy()
    assert (a.infeasible == (a.forecast_excess_usd * scale > 1e-7)).all()
    monthly = pd.read_csv(DATA / f"us_band_{year}_attribution.csv.gz")
    np.testing.assert_allclose(
        monthly.dropna(subset="factor_holding_bp").eval(
            "factor_holding_bp+residual_holding_bp-holding_bp"
        ),
        0.0,
        atol=3e-8,
    )
    print(year, len(data), "paired risk/earnings comparisons verified")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("years", nargs="+", type=int, choices=YEARS)
    cli.add_argument("--tape", action="store_true")
    args = cli.parse_args()
    numerical()
    fee_examples()
    for year in args.years:
        published(year)
        if args.tape:
            from_tape(year)
