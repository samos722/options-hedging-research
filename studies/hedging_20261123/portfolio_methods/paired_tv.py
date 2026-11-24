"""Sharp common-distribution bounds for paired finite-sample expected shortfall."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Bound:
    value: float
    weights: np.ndarray


def weighted_es(loss, weights, alpha=0.05):
    """Integrate the upper alpha mass, splitting atoms at the threshold."""
    order = np.argsort(-loss, kind="stable")
    p = weights[order]
    take = np.minimum(p, np.maximum(alpha - np.r_[0.0, p.cumsum()[:-1]], 0.0))
    return float(take @ loss[order] / alpha)


class PairedBudget:
    """A probability radius acts on calendar windows shared by both whole books."""

    def __init__(self, baseline, candidate, alpha=0.05):
        self.b = np.asarray(baseline, dtype=float)
        self.a = np.asarray(candidate, dtype=float)
        if (
            self.a.ndim != 1
            or self.a.shape != self.b.shape
            or not self.a.size
            or not np.isfinite(self.a).all()
            or not np.isfinite(self.b).all()
            or not 0 < alpha <= 1
        ):
            raise ValueError(
                "paired finite loss vectors and positive tail mass at most one required"
            )
        self.alpha = float(alpha)
        self.n = len(self.a)
        self.p0 = np.full(self.n, 1.0 / self.n)
        self.gain = self.b - self.a

    @staticmethod
    def radius(p):
        return float(np.abs(p - 1 / len(p)).sum() / 2.0)

    def es_gap(self, p):
        return weighted_es(self.a, p, self.alpha) - weighted_es(self.b, p, self.alpha)

    def worst_mean(self, rho):
        """Move mass from the largest gains to a smallest-gain state."""
        if not 0 <= rho <= 1:
            raise ValueError("total variation radius must be between zero and one")
        p = self.p0.copy()
        low = np.argmin(self.gain)
        remaining = min(rho, 1 - p[low])
        for i in np.argsort(-self.gain, kind="stable"):
            if remaining <= 0 or self.gain[i] <= self.gain[low]:
                break
            transfer = min(remaining, p[i])
            p[i] -= transfer
            p[low] += transfer
            remaining -= transfer
        return Bound(float(p @ self.gain), p)

    def _thresholds(self, losses, rho):
        # An alpha-tail threshold must have P(L>t)<=alpha<=P(L>=t).
        return [
            x
            for x in np.unique(losses)
            if (losses > x).mean() <= self.alpha + rho + 1e-12
            and (losses >= x).mean() >= self.alpha - rho - 1e-12
        ]

    def _threshold_lp(self, cut, rho, target):
        # Variables are p, the positive part of p-p0, and the lower envelope of hinge differences.
        n, alpha = self.n, self.alpha
        levels = np.array(self._thresholds(self.a, rho))
        hinge = (
            np.maximum(self.a[None, :] - levels[:, None], 0)
            - np.maximum(self.b - cut, 0)[None, :]
        ) / alpha
        rows = len(levels)
        mat = np.zeros((rows + n + 3, 2 * n + 1))
        rhs = np.zeros(len(mat))
        mat[:rows, :n] = -hinge
        mat[:rows, -1] = 1
        rhs[:rows] = levels - cut
        mat[rows : rows + n, :n] = np.eye(n)
        mat[rows : rows + n, n : 2 * n] = -np.eye(n)
        rhs[rows : rows + n] = self.p0
        mat[-3, n : 2 * n] = 1
        rhs[-3] = rho
        mat[-2, :n] = self.b > cut
        rhs[-2] = alpha
        mat[-1, :n] = -(self.b >= cut).astype(float)
        rhs[-1] = -alpha
        total = np.zeros((1, 2 * n + 1))
        total[0, :n] = 1
        objective = np.zeros(2 * n + 1)
        if target is None:
            objective[-1] = -1
        else:
            objective[n : 2 * n] = 1
        solution = linprog(
            objective,
            A_ub=mat,
            b_ub=rhs,
            A_eq=total,
            b_eq=[1.0],
            bounds=[(0, 1)] * (2 * n) + [(target, None)],
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if solution.status == 2:
            return None
        if not solution.success:
            raise ArithmeticError(solution.message)
        p = np.maximum(solution.x[:n], 0.0)
        p /= p.sum()
        gap = self.es_gap(p)
        budget = self.radius(p)
        if budget > rho + 1e-7:
            raise ArithmeticError("invalid probability budget from solver")
        if target is None:
            if abs(gap + solution.fun) > 2e-6:
                raise ArithmeticError("weighted-atom ES does not match linear program")
            return Bound(gap, p)
        if gap < target - 2e-6 or abs(solution.fun - budget) > 1e-7:
            raise ArithmeticError("uncertified minimum distance")
        return Bound(budget, p)

    def worst_es(self, rho):
        if not 0 <= rho <= 1:
            raise ValueError("total variation radius must be between zero and one")
        original = Bound(self.es_gap(self.p0), self.p0.copy())
        if rho == 0 or np.ptp(self.gain) == 0:
            return original
        best = original
        for cut in self._thresholds(self.b, rho):
            candidate = self._threshold_lp(cut, rho, None)
            if candidate is not None and candidate.value > best.value:
                best = candidate
        return best

    def failure_radius(self, *, measure, allowance=0.0, upper=1.0):
        """Minimum mass to erase positive mean or exceed ES allowance by 1e-5 bp; NaN if unreachable."""
        if not 0 <= upper <= 1:
            raise ValueError("upper radius must be in [0,1]")
        if measure == "mean":
            if self.gain.mean() <= 0:
                return Bound(0.0, self.p0.copy())
            if self.worst_mean(upper).value > 0:
                return Bound(np.nan, self.p0.copy())
            lo, hi = 0.0, upper
            for _ in range(50):
                mid = (lo + hi) / 2
                if self.worst_mean(mid).value <= 0:
                    hi = mid
                else:
                    lo = mid
            return Bound(hi, self.worst_mean(hi).weights)
        if measure != "es":
            raise ValueError("measure must be mean or es")
        target = allowance + 1e-5
        if self.es_gap(self.p0) >= target:
            return Bound(0.0, self.p0.copy())
        if (-self.gain).max() < target:
            return Bound(np.nan, self.p0.copy())
        best = None
        for cut in sorted(self._thresholds(self.b, upper), reverse=True):
            bound = upper if best is None else min(upper, best.value + 1e-8)
            if cut not in self._thresholds(self.b, bound):
                continue
            r = self._threshold_lp(cut, bound, target)
            if r is not None and (best is None or r.value < best.value):
                best = r
        return best if best is not None else Bound(np.nan, self.p0.copy())
