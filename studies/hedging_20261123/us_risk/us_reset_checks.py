"""Independent whole-share enumeration, covariance projection and financed scenario ledgers."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd

from conditional_tail_policy import etf_cover
from us_joint_hedge import EquityCosts
from us_reset import depth_order, fund_projection, price, stock_menu, wealth


def integer_menu():
    rng = np.random.default_rng(39207)
    for _ in range(50):
        lots = rng.integers(1, 11, size=9)
        gap = rng.integers(-33, 34, size=9)
        cap = rng.integers(0, 30, size=9)
        active = rng.random(9) > 0.25
        # Exhaustively sample every threshold and every open interval between thresholds.
        cuts = sorted(
            {Fraction(0), Fraction(1)}
            | {
                Fraction(2 * j - 1, 4 * int(lot_count))
                for lot_count in lots
                for j in range(1, 2 * int(lot_count) + 1)
            }
        )
        results = []
        for f in sorted(set(cuts) | {(x + y) / 2 for x, y in zip(cuts, cuts[1:])}):
            q = []
            for lot_count, g, c, use in zip(lots, gap, cap, active):
                retained = int(2 * int(lot_count) * f + Fraction(1, 2))
                q.append(
                    int(np.sign(g)) * min(c, max(0, abs(g) - retained)) if use else 0
                )
            if not results or q != results[-1]:
                results.append(q)
        z, _ = stock_menu(lots, gap, cap, active, np.zeros_like(gap))
        np.testing.assert_array_equal(z[:-1], results)
        for numer, denom in ((0, 2), (1, 2), (2, 2)):
            assert tuple(depth_order(lots, gap, cap, active, numer, denom)) in {
                tuple(r) for r in results
            }
    for mat in (rng.normal(size=(15, 5)), np.tile(rng.normal(size=(15, 1)), (1, 5))):
        cov = mat.T @ mat
        gaps = rng.normal(size=(70, 3))
        lower = np.array([0.4, 0])
        upper = np.array([1.6, 0.8])
        actual = fund_projection(gaps, cov[:3, 3:], cov[3:, 3:], lower, upper)
        for g, x in zip(gaps, actual):
            y = etf_cover(g, cov[:3, 3:], cov[3:, 3:], lower, upper)

            def fun(v):
                return v @ cov[3:, 3:] @ v - 2 * g @ cov[:3, 3:] @ v

            np.testing.assert_allclose(fun(x), fun(y), atol=1e-10)


def funded_cash():
    rng = np.random.default_rng(273)
    costs = EquityCosts(annual_funding=0.24)
    m = SimpleNamespace(
        n=3,
        dates=pd.to_datetime(["2023-01-05", "2023-01-06", "2023-01-10"]),
        sigma=np.tile(0.035, (3, 5)),
        adv=np.tile(75000.0, (3, 5)),
        eta=0.2,
        costs=costs,
        net_notional=40000.0,
    )
    held = np.array([45, 80, 70, 3, 2])
    p1 = np.array([22.0, 53.0, 145.0, 55.0, 91.0])
    p2 = p1 * rng.uniform(0.85, 1.15, size=(23, 5))
    nextdiv = np.array([0, 1.2, 0, 0, 0.5])
    todaydiv = np.array([1.75, 0, 0, 0, 0])
    sc = SimpleNamespace(
        p2=p2,
        half=np.full(5, 0.0017),
        next_cash=nextdiv,
        liability=rng.uniform(1200, 1400, len(p2)),
        recourse=SimpleNamespace(limit=rng.integers(6, 150, (23, 5))),
        today_cash=todaydiv,
        today_payments=[(0, pd.Timestamp("2023-01-09"), 1.75)],
    )
    req = rng.integers(-40, 50, size=(12, 5))
    req = np.maximum(req, -held)
    ref = held + rng.integers(-25, 35, size=(23, 5))
    ref = np.maximum(ref, 0)
    table = price(m, 1, (p1,), sc, held, req, ref)

    def fee(q, p):
        return max(abs(q) * costs.per_share, costs.minimum if q else 0) + abs(q) * p * (
            0.0017 + costs.slippage_rate + 0.2 * 0.035 * np.sqrt(abs(q) * p / 75000)
        )

    for seed in (-12200.0, -153.0, 620.0):
        b = SimpleNamespace(
            cash=seed,
            held=held,
            payments={
                pd.Timestamp("2023-01-06"): 113.0,
                pd.Timestamp("2023-01-08"): 71.0,
            },
            receivable=184.0,
            origin=500.0,
        )
        observed = wealth(m, 1, b, sc, table)
        for a, q in enumerate(req):
            for j, spot in enumerate(p2):
                cash = seed
                rights = 184.0
                for d in pd.date_range("2023-01-06", "2023-01-10"):
                    cash -= max(-cash, 0) * 0.24 / 365
                    if d.day == 6:
                        rights += 1.75 * held[0] - 113.0
                        cash += 113.0
                        cash -= sum(q[i] * p1[i] + fee(q[i], p1[i]) for i in range(5))
                    if d.day == 8:
                        rights -= 71.0
                        cash += 71.0
                    if d.day == 9:
                        rights -= 1.75 * held[0]
                        cash += 1.75 * held[0]
                h = held + q
                rights += h @ nextdiv
                gap = ref[j] - h
                repair = np.maximum(
                    -sc.recourse.limit[j], np.minimum(sc.recourse.limit[j], gap)
                )
                cash -= sum(
                    repair[i] * spot[i] + fee(repair[i], spot[i]) for i in range(5)
                )
                net = cash + rights + (h + repair) @ spot - sc.liability[j] - 500
                np.testing.assert_allclose(
                    observed[a, j], net * 10000 / 40000, atol=2e-9, rtol=0
                )
            assert table.reachable[a] == np.all(
                abs(ref - held - q) <= sc.recourse.limit
            )


def stratified_tail():
    from style_calendar_bounds import simultaneous

    # Within-year dates can move; years with different constant outcomes must keep their weight.
    dates = pd.DataFrame({"signal": range(20), "year": [2019] * 13 + [2021] * 7})
    rows = pd.concat(
        [
            dates.assign(
                names=n,
                method="center",
                daily_loss_bp=np.where(dates.year == 2019, 12.0, 4.0),
                net_gain_bp=np.where(dates.year == 2019, 1.0, -2.0) * n / 50,
            )
            for n in (50, 100)
        ]
    )
    rows["alt_loss_bp"] = rows.daily_loss_bp - rows.net_gain_bp
    ci = simultaneous(
        rows, dates, 3, group_columns=["names", "method"], strata_column="year"
    )
    np.testing.assert_allclose(ci.net_joint_lo, ci.net_gain_bp, atol=1e-12)
    np.testing.assert_allclose(ci.es_joint_hi, ci.es_change_bp, atol=1e-12)
    np.testing.assert_allclose(ci.net_gain_bp, [-0.05, -0.1], atol=1e-12)


def licensed():
    from copy import deepcopy
    from us_joint_hedge import full_order
    from us_joint_run import Account
    from us_reset import ResetMarket, choose
    from us_reset_data import panels, distribution_source, schedule

    items = list(panels("2023"))
    db = distribution_source("2023", items)
    for row, z, lots in items:
        if row["status"] != "complete" or not z.history_complete:
            continue
        dates, changes, _ = schedule(z, db)
        z.block_unknown_capacity = True
        m = ResetMarket(z, lots, dates, changes)
        k = 1
        ref = Account(m)
        book = deepcopy(ref)

        def action(m):
            info = m.context(k, "preclose")
            scene = m.scenario(k, info)
            return choose(
                m,
                k,
                book,
                info,
                scene,
                None,
                ref,
                full_order(ref, info),
                allowance=0,
                etfs=True,
            )

        q, log = action(m)
        if not log["risk_checked"]:
            continue
        altered = deepcopy(m)
        for arr in (
            altered.mid,
            altered.option_mid,
            altered.stock_close,
            altered.iv,
            altered.gamma,
            altered.adv,
        ):
            arr[k:] = arr[k:] * 1.8
        altered.tradeable[k:] = ~altered.tradeable[k:]
        altered.preclose[k + 1 :] *= 0.6
        q2, log2 = action(altered)
        np.testing.assert_array_equal(q, q2)
        for key in (
            "forecast_gain_bp",
            "forecast_excess_bp",
            "feasible_vectors",
            "order_vectors",
        ):
            np.testing.assert_allclose(log[key], log2[key], atol=1e-12)
        assert not log["infeasible"]
        return
    raise AssertionError("no source-supported order audited")


if __name__ == "__main__":
    import sys

    integer_menu()
    funded_cash()
    stratified_tail()
    if "--licensed" in sys.argv:
        licensed()
    print(
        "Verified all share discontinuities, fund projection and daily cash with interest, dividends and recourse."
    )
