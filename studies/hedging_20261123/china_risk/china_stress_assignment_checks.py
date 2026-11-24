"""Exhaustively validate finite-scenario stock assignments with added stress constraints."""

from itertools import product

import numpy as np

from china_risk.china_stock_subset import EPS_BP, assign
from conditional_tail_policy import top_mean


def checks():
    rng = np.random.default_rng(20261123)
    count = 0
    for n, j in ((6, 7), (7, 22), (8, 65)):
        masks = np.array(list(product((False, True), repeat=n))).T
        for k in range(12):
            daily = rng.normal(size=j)
            gain = rng.normal(0.03, 0.3, (j, n))
            c = rng.normal(0.09, 0.07, n)
            h = rng.normal(0.01, 0.22, (5, n))
            if k == 0:
                h[:] = -1
            if k == 1:
                h[:] = 1
            if k == 2:
                h[:] = 0
            if k == 3:
                daily[:] = 0
            old, _ = assign(daily, gain, objective=c)
            valid = (
                top_mean((-daily[:, None] - gain @ masks).T)
                <= top_mean(-daily)[0] + EPS_BP
            ) & (h @ masks >= -EPS_BP).all(axis=0)
            optimal = (c @ masks[:, valid]).max()
            selected, result = assign(
                daily, gain, objective=c, stress_gains=h, incumbent=old
            )
            assert (h @ selected >= -EPS_BP).all()
            assert result["predicted_es_diff_bp"] <= EPS_BP
            np.testing.assert_allclose(c @ selected, optimal, atol=EPS_BP, rtol=0)
            assert result["objective_upper_bp"] >= optimal - EPS_BP
            count += 1
    print(f"Verified all binary subsets in {count} stress-constrained examples.")


if __name__ == "__main__":
    checks()
