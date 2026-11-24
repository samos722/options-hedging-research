"""Independent scenario construction, funding and mixed-distribution solver checks."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np

from us_joint_hedge import DEFAULT_COSTS, full_order
from us_joint_run import Account
from us_structural import (
    Problem,
    StructuralMarket,
    evaluate,
    fixed,
    relaxed,
    select,
    stress_returns,
    rule,
)
from us_tail_fee import Projected


def factor_check():
    rng = np.random.default_rng(1632)
    u = rng.normal(size=(120, 7))
    u, _ = np.linalg.qr(u - u.mean(axis=0))
    market, first, second, e1, e2, e3 = u[:, :6].T * 0.04
    beta = np.array([1, 1.3, 0.8, 0.5, 1.2, 1, 0.9])
    system = market[:, None] * beta
    system[:, [0, 1]] += first[:, None] * np.array([0.8, 1.2])
    system[:, [2, 3]] += second[:, None] * np.array([0.6, 1.4])
    system[:, -1] += 0.4 * first - 0.2 * second
    raw = system.copy()
    raw[:, 0] += e1
    raw[:, 1] -= e1
    raw[:, 2] += e2
    raw[:, 3] -= e2
    raw[:, 4] += e3
    shocks, groups = stress_returns(np.expm1(raw), np.array([73, 73, 60, 60, -1]))
    logs = np.log1p(shocks)
    np.testing.assert_allclose(logs[groups == 1], market[:, None] * beta, atol=1e-13)
    np.testing.assert_allclose(logs[groups == 2], system, atol=1e-13)
    idio = raw[:, :5] - system[:, :5]
    np.testing.assert_allclose(np.diag(logs[240:245, :5]), idio.max(axis=0), atol=1e-13)
    np.testing.assert_allclose(np.diag(logs[245:, :5]), idio.min(axis=0), atol=1e-13)
    assert np.count_nonzero(np.abs(logs[groups == 3]) > 1e-12) == 10


def solver_check():
    rng = np.random.default_rng(231126)
    gain = rng.normal(0.12, 0.8, (120, 4))
    fee_stress = rng.normal(-0.2, 10.0, (13, 4))
    wealth = np.linspace(-0.8, 1.1, 120)
    for cash in (80.0, -4.0, -90.0):
        b = Projected(
            wealth,
            gain,
            cash,
            np.array([50.0, -10.0, 31.0, -23.0]),
            0.003,
            2.5,
            np.arange(4),
        )
        z = Problem(
            b, fee_stress, 0.0, np.zeros(len(fee_stress)), 0.003 * max(-cash, 0.0)
        )
        masks = np.array(list(product((0.0, 1.0), repeat=4)))
        for eps in [0.0, 1 / 121, 6 / 126]:
            mean, worst, es, ok = evaluate(z, masks, eps, 2.5)
            independent = []
            for x in masks:
                interest = 0.003 * max(-cash - x @ b.freed, 0.0)
                delta = gain @ x - interest + z.full_funding
                surprise = fee_stress @ x - interest + z.full_funding
                mixtures = [np.mean(delta)] + [
                    (1 - eps) * np.mean(delta) + eps * g for g in surprise
                ]
                losses = -(wealth + gain @ x - interest)
                independent.append(
                    [np.mean(delta), min(mixtures), np.sort(losses)[-6:].mean()]
                )
            np.testing.assert_allclose(
                np.column_stack([mean, worst, es]), independent, atol=3e-11
            )
            lp = relaxed(z, eps, 2.5, [(0, 1)] * 4)
            best = fixed(z, np.zeros(2), eps, 2.5)
            assert lp.success and best.feasible and ok.any()
            assert best.mean <= mean[ok].max() + 1e-7 <= -lp.fun + z.full_funding + 3e-7
    # A cheap ticket with a sufficiently large idiosyncratic risk passes zero contamination only.
    b = Projected(
        np.zeros(120), np.ones((120, 1)), 0, np.zeros(1), 0.0, 0.0, np.arange(1)
    )
    z = Problem(b, np.array([[-150.0], [3.0]]), 0.0, np.zeros(2), 0.0)
    assert fixed(z, np.zeros(2), 0, 0).mask[0]
    assert not fixed(z, np.zeros(2), 1 / 121, 0).mask[0]


def etf_check():
    factor = np.tile([-1.0, 1.0], 60)
    prices = np.tile([50.0, 10.0, 20.0], (120, 1))
    p2 = prices * np.column_stack(
        [1 - 0.03 * factor, 1 + 0.1 * factor, np.ones_like(factor)]
    )
    m = SimpleNamespace(
        n=1,
        costs=DEFAULT_COSTS,
        sigma=np.tile([0.01, 0.025, 0.035], (2, 1)),
        adv=np.array([[4.0e6, 3e6, 2e6]]),
        eta=0.2,
        net_notional=1e4,
    )
    limit = np.array([10.0, 4.0, 3.0])
    sc = SimpleNamespace(
        p1=prices,
        p2=p2,
        half=np.array([0.0005, 0.00004, 0.0001]),
        recourse=SimpleNamespace(limit=np.tile(limit, (120, 1))),
    )
    p = Projected(
        np.zeros(120),
        (1.0 - 2 * factor)[:, None],
        100.0,
        np.zeros(1),
        0.0002,
        0.0,
        np.arange(1),
    )
    z = Problem(p, p.gain, 0.0, np.zeros(120), 0.0)
    best, upper, _ = select(
        m,
        1,
        (prices[0], None, limit, None, True),
        sc,
        sc,
        z,
        np.ones(120, bool),
        1 / 121,
        0.0,
    )
    vals = []
    for skip, y1, y2 in product((0, 1), range(5), range(4)):
        y = np.array([y1, y2])

        def charge(price):
            v = price * y
            return (
                np.where(y > 0, np.maximum(0.35, 0.005 * y), 0)
                + v * (sc.half[1:] + 0.0001)
                + 0.2 * v * m.sigma[1, 1:] * np.sqrt(v / m.adv[0, 1:])
            ).sum(axis=-1)

        cash = 100.0 - y @ prices[0, 1:] - charge(prices[0, 1:])
        amt = (
            skip * p.gain[:, 0]
            + cash
            - 100.0
            - 0.0002 * max(-cash, 0)
            + p2[:, 1:] @ y
            - charge(p2[:, 1:])
        )
        if (
            np.sort(-amt)[-6:].mean() <= 1e-7
            and (120 * amt.mean() + amt.min()) / 121 >= -1e-7
        ):
            vals.append(amt.mean())
    assert best.feasible and best.mask.all() and tuple(best.funds) == (2, 0)
    np.testing.assert_allclose(best.mean, max(vals), atol=1e-9)
    assert upper + 1e-7 >= best.mean


def licensed():
    from us_market_data.us_long_validation import load, sized
    from us_risk.us_structural_data import classifications, books

    z, listing = load("2021-01-04", 50, "preclose")
    codes = (
        classifications(2021, list(books(2021)))
        .loc[z.start]
        .reindex(z.names)
        .to_numpy()
    )
    lots = next(v for name, v, _ in sized(z, listing) if name == "oi_10pct")
    z.block_unknown_capacity = True
    m = StructuralMarket(z, lots, codes)
    ref = Account(m)
    book = Account(m)
    k = 1
    info = m.context(k, "preclose")
    daily = full_order(ref, info)

    def choose(model, inputs):
        return rule(
            model,
            k,
            book,
            inputs,
            model.scenario(k, inputs),
            None,
            ref,
            daily,
            extra=1,
            family=3,
            allowance=0,
        )

    q, log = choose(m, info)
    future = deepcopy(m)
    for arr in (future.mid, future.option_mid, future.stock_close, future.iv):
        arr[k:] *= 1.8
    future.gamma[k:] = np.nan
    future.adv[k:] = 0
    future.sigma[k + 1 :] = np.nan
    future.preclose[k + 1 :] *= 0.6
    q2, log2 = choose(future, future.context(k, "preclose"))
    np.testing.assert_array_equal(q, q2)
    for key in (
        "projected_gain_bp",
        "projected_fee_saving_bp",
        "guard_floor_bp",
        "stress_market_bp",
        "stress_industry_bp",
        "stress_single_bp",
    ):
        np.testing.assert_allclose(log[key], log2[key], atol=1e-10)
    assert log["infeasible"] or log["guard_floor_bp"] >= -1e-7


if __name__ == "__main__":
    import sys

    factor_check()
    solver_check()
    etf_check()
    if "--licensed" in sys.argv:
        licensed()
    print(
        "Verified orthogonal factor reconstruction, exact mixed gains, ETF round trips, integer bounds and cash regimes."
    )
