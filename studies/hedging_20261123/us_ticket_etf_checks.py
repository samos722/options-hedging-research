"""Exhaustive check of a small joint stock-ticket/ETF risk-budget problem."""

from itertools import product
from types import SimpleNamespace

import numpy as np

from conditional_tail_policy import top_mean
from us_joint_hedge import DEFAULT_COSTS
from us_tail_fee import Projected, solve
from us_ticket_etf import combined, joint_relaxation


def example():
    factor = np.tile([-1.0, 1.0], 60)
    n = 1
    p1 = np.tile([50.0, 10.0, 20.0], (120, 1))
    p2 = p1 * np.column_stack(
        [1 - 0.03 * factor, 1 + 0.1 * factor, np.ones_like(factor)]
    )
    p = Projected(
        np.zeros(120),
        (1.0 - 2 * factor)[:, None],
        100.0,
        np.array([0.0]),
        0.0002,
        0.0,
        np.array([0]),
    )
    market = SimpleNamespace(
        n=n,
        costs=DEFAULT_COSTS,
        sigma=np.tile([0.01, 0.025, 0.035], (2, 1)),
        adv=np.array([[4.0e6, 3e6, 2e6]]),
        eta=0.2,
        net_notional=1e4,
    )
    cap = np.array([10.0, 4.0, 3.0])
    scene = SimpleNamespace(
        p1=p1,
        p2=p2,
        half=np.array([0.0005, 0.00004, 0.0001]),
        recourse=SimpleNamespace(limit=np.tile(cap, (120, 1))),
    )
    info = (p1[0], None, cap, None, True)
    assert not solve(p, 0)[0].any()
    stock, y, log = combined(market, 1, info, scene, p)
    np.testing.assert_array_equal(stock, [True])
    np.testing.assert_array_equal(y, [2, 0])
    assert (
        log["projected_gain_bp"] > 0 and log["fund_selected"] and not log["infeasible"]
    )
    lp = joint_relaxation(market, 1, info, scene, p)[0]
    vals = []
    for skip, y1, y2 in product((0, 1), range(5), range(4)):
        quantities = np.array([y1, y2])

        def costs(price):
            value = price * quantities
            return (
                np.where(quantities > 0, np.maximum(0.35, 0.005 * quantities), 0.0)
                + value * (scene.half[1:] + 0.0001)
                + 0.2 * value * market.sigma[1, 1:] * np.sqrt(value / market.adv[0, 1:])
            ).sum(axis=-1)

        today = costs(p1[0, 1:])
        cash = 100.0 - quantities @ p1[0, 1:] - today
        # Liquidate both ETFs and mark the common rest of the book.
        wealth = (
            skip * p.gain[:, 0]
            + cash
            - 100.0
            - 0.0002 * max(-cash, 0.0)
            + p2[:, 1:] @ quantities
            - costs(p2[:, 1:])
        )
        if top_mean(-wealth)[0] <= 1.0e-7:
            vals.append(wealth.mean())
    np.testing.assert_allclose(max(vals), log["projected_gain_bp"], rtol=0, atol=1e-10)
    assert -lp.fun >= max(vals) - 1e-9
    # With an already affordable stock ticket, its zero-drift ETF round trip is costly.
    good = Projected(
        p.wealth, np.ones((120, 1)), p.cash, p.freed, p.rate, p.reference_es, p.index
    )
    chosen, y2, valid = combined(market, 1, info, scene, good)
    assert chosen.all() and not y2.any() and valid["projected_gain_bp"] == 1.0
    print(
        "Enumerated all 40 integer stock/ETF combinations; independent terminal cash and LP bound match."
    )


if __name__ == "__main__":
    example()
