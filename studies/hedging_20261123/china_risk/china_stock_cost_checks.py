"""Exhaustive cost optimization and distributional ordering checks."""

from itertools import product

import numpy as np

from china_risk.china_stock_cost import assign_tail_order, tail_averages
from china_risk.china_stock_subset import assign
from conditional_tail_policy import top_mean


def checks():
    rng = np.random.default_rng(137125)
    cut_rounds = []
    for j in (7, 22, 65):
        n = 7
        masks = np.array(list(product((False, True), repeat=n))).T
        for _ in range(12):
            daily = rng.normal(0, 0.6, j)
            gains = rng.normal(0.04, 0.55, (j, n))
            scores = rng.normal(0.12, 0.20, n)
            loss = -daily[:, None] - gains @ masks
            stop = np.array([tail_averages(a) for a in loss.T])
            daily_tail = tail_averages(-daily)
            full = np.all(stop <= daily_tail + 1e-9, axis=1)
            one = top_mean(loss.T) <= top_mean(-daily)[0] + 1e-9
            # Compare all thresholds from both distributions, including tied losses.
            for idx in (0, 12, 31, 127):
                u = np.unique(np.r_[loss[:, idx], -daily])

                def hinge(z):
                    return np.maximum(z[:, None] - u, 0).mean(axis=0)

                assert full[idx] == np.all(hinge(loss[:, idx]) <= hinge(-daily) + 1e-9)
            for solve, feasible in ((assign, one), (assign_tail_order, full)):
                chosen, result = solve(daily, gains, objective=scores)
                np.testing.assert_allclose(
                    scores @ chosen,
                    (scores @ masks[:, feasible]).max(),
                    atol=1e-8,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    result["predicted_net_bp"],
                    (gains @ chosen).mean(),
                    atol=1e-8,
                    rtol=0,
                )
                if solve == assign_tail_order:
                    cut_rounds.append(result["rounds"])
    assert max(cut_rounds) > 1
    # Different baseline states with unequal mixing weights. Each conditional
    # upper-tail order implies the unconditional order at every confidence.
    states = [
        (np.array([6.0, 0.0, 1.0, 3.0]), np.array([4.0, -1.0, 3.0, 2.0])),
        (np.array([20.0, 4.0, -1.0]), np.array([14.0, 7.0, -1.0])),
    ]
    for daily, alt in states:
        assert np.all(tail_averages(alt) <= tail_averages(daily) + 1e-12)
    daily, alt = (
        np.r_[np.tile(states[0][i], 3), np.tile(states[1][i], 7)] for i in (0, 1)
    )
    assert np.all(tail_averages(alt) <= tail_averages(daily) + 1e-12)
    print(
        "Checked 72 cost optima against every binary choice and verified tail-order identities."
    )


if __name__ == "__main__":
    checks()
