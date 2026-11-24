"""Check the daily stationary law, commission kink and cost-risk threshold separately."""

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as gamma_function
from portfolio_methods.discrete_renewal import GRID, density, state, widths
from us_risk.us_discrete_width import save
import pandas as pd


def check():
    rows = []
    for a in GRID:
        x, y = state(a), state(a, 80)
        args = (0.35, np.array([0.0, 0.1, 0.5, 2.0]))
        np.testing.assert_allclose(
            [x.trade, x.risk, x.quantity, x.impact],
            [y.trade, y.risk, y.quantity, y.impact],
            atol=1e-10,
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            x.commission(*args), y.commission(*args), atol=1e-10, rtol=1e-10
        )

        # Independent integral over absolute dollar commission, with the broker's breakpoint.
        def execution(v):
            return float(x.pi @ (density(v - x.x) + density(v + x.x)))

        for u, measured in zip(args[1], x.commission(*args)):
            kink = max(a, 0.35 / u) if u > 0 else a
            expected = (
                quad(lambda t: 0.35 * execution(t), a, kink)[0]
                + quad(lambda t: max(0.35, u * t) * execution(t), kink, np.inf)[0]
            )
            np.testing.assert_allclose(expected, measured, atol=1e-10)
        rows.append(
            dict(
                a=a,
                probability=x.trade,
                squared_error=x.risk,
                mean_abs_order=x.quantity,
                mean_impact_units=x.impact,
            )
        )
    x = state(0)
    np.testing.assert_allclose(
        [x.trade, x.risk, x.quantity, x.impact],
        [1, 0, np.sqrt(2 / np.pi), 2**0.75 * gamma_function(1.25) / np.sqrt(np.pi)],
    )
    rng = np.random.default_rng(26611)
    for a in (0.3, 1.25, 3.5):
        X = np.zeros(2500)
        totals = np.zeros(4)
        for k in range(650):
            before = X + rng.normal(size=len(X))
            cross = abs(before) > a
            step = abs(before) * cross
            X = np.where(cross, 0, before)
            if k >= 50:
                totals += np.array(
                    [cross.mean(), (X * X).mean(), step.mean(), (step**1.5).mean()]
                )
        x = state(a)
        measured = totals / 600
        expected = np.array([x.trade, x.risk, x.quantity, x.impact])
        np.testing.assert_allclose(measured, expected, rtol=0.012, atol=0.0015)
        for row in rows:
            if row["a"] == a:
                row.update(
                    zip(
                        [
                            "mc_probability",
                            "mc_squared_error",
                            "mc_mean_abs_order",
                            "mc_mean_impact_units",
                        ],
                        measured,
                    )
                )
    # For a single name the median is its switch point. Enumerate all actions directly
    # just either side to ensure the max-min formula finds the global envelope crossing.
    for b in (1.0, 8.0, 55.0, 400.0):
        q = np.array([1000.0])
        s = np.array([50.0])
        sig = np.array([0.018])
        g = b / (q * s * sig)
        args = (
            q,
            g,
            s,
            sig,
            0.35,
            0.005,
            np.array([0.019]),
            np.array([0.00012]),
            np.array([True]),
        )
        w, actions, anchor, number = widths(*args, [0.99999, 1.00001])
        if number == 0:
            assert np.isnan(w).all() and max(GRID) * b / q[0] < 0.02
            continue
        assert w[0, 0] >= 0.02 and w[1, 0] < 0.02
        for i, m in enumerate((0.99999, 1.00001)):
            obj = np.array(
                [
                    state(a).commission(0.35, 0.005 * np.array([b]))[0]
                    + 0.019 * b * state(a).quantity
                    + 0.00012 * b**1.5 * state(a).impact
                    + anchor * m * (s[0] * sig[0] * b) ** 2 * state(a).risk
                    for a in GRID
                ]
            )
            assert np.argmin(obj) == actions[i, 0]
    save("stationary_checks", pd.DataFrame(rows))
    print(
        "Verified 14 stationary laws against double resolution and direct fee integration, three via Monte Carlo, and the global risk-price switch."
    )


if __name__ == "__main__":
    check()
