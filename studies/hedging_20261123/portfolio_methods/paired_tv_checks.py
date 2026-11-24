"""Check the LP against explicit polygon vertices, fractional atoms and radius inversions."""

from itertools import combinations
import numpy as np
from portfolio_methods.paired_tv import PairedBudget, weighted_es


def vertices(budget, rho):
    # p3=1-p1-p2. Include boundaries of simplex, signed TV faces, and both ES order regions.
    lines = []

    def add(mask, rhs):
        m = np.asarray(mask, dtype=float)
        line = m[:2] - m[2]
        if np.any(line):
            lines.append((line, rhs - m[2]))

    for i in range(3):
        add(np.eye(3)[i], 0.0)
    for i in range(1, 7):
        m = np.array([(i >> j) & 1 for j in range(3)])
        add(m, m.mean() + rho)
    for loss in (budget.a, budget.b):
        for k in (1, 2):
            mask = np.zeros(3)
            mask[np.argsort(-loss)[:k]] = 1
            add(mask, budget.alpha)
    pts = [budget.p0]
    for (a, u), (b, v) in combinations(lines, 2):
        mat = np.stack([a, b])
        if abs(np.linalg.det(mat)) < 1e-9:
            continue
        x, y = np.linalg.solve(mat, [u, v])
        p = np.array([x, y, 1 - x - y])
        if p.min() >= -1e-10 and budget.radius(p) <= rho + 1e-10:
            pts.append(np.maximum(p, 0) / np.maximum(p, 0).sum())
    return pts


def check():
    rng = np.random.default_rng(241126)
    for case in range(45):
        b = rng.integers(-10, 10, size=3)
        a = b + rng.integers(-4, 4, size=3)
        budget = PairedBudget(b, a, alpha=(0.05, 0.34, 0.67, 1.0)[case % 4])
        rho = (0.0, 0.01, 0.05, 0.2, 0.45, 1.0)[case % 6]
        pts = vertices(budget, rho)
        np.testing.assert_allclose(
            budget.worst_es(rho).value, max(budget.es_gap(p) for p in pts), atol=1e-7
        )
        np.testing.assert_allclose(
            budget.worst_mean(rho).value, min(p @ budget.gain for p in pts), atol=1e-7
        )
        inv = budget.failure_radius(measure="es")
        if np.isfinite(inv.value):
            assert budget.es_gap(inv.weights) >= 1e-5 - 1e-7
            if inv.value > 1e-6:
                assert budget.worst_es(inv.value - 1e-6).value < 1e-5 + 1e-8
        else:
            assert budget.worst_es(1.0).value < 1e-5
    for _ in range(25):
        n = 7
        a, b = rng.normal(size=(2, n))
        counts = rng.integers(0, 11, n)
        p = counts / counts.sum()
        repeated = np.sort(np.repeat(a, counts))[::-1]
        mass = len(repeated) * 0.05
        w = np.clip(mass - np.arange(len(repeated)), 0, 1) / mass
        np.testing.assert_allclose(weighted_es(a, p), w @ repeated, atol=1e-12)
        sol = PairedBudget(b, a).worst_es(0.025)
        assert abs(sol.weights.sum() - 1) < 1e-9 and sol.weights.min() >= 0
    print(
        "Verified 45 independent three-state polygon optima, radius inversions and 25 replicated discrete tails."
    )


if __name__ == "__main__":
    check()
