"""Choose joint stock deferrals and ETF round trips with a prospective structural stress test."""

from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from conditional_tail_policy import top_mean
from us_joint_hedge import BP, Market
from us_joint_run import match_daily_inventory
from us_tail_fee import TOL, TicketMarket, alternatives, fees, project
from us_ticket_etf import add_funds
from us_two_session import forecast

# Extra observations, stress families available, incremental whole-book ES allowance.
PARAMETERS = {
    "capacity_only": (0, 0, 0),
    "market_guard": (1, 1, 0),
    "industry_guard": (1, 2, 0),
    "structural": (1, 3, 0),
    "six_stresses": (6, 3, 0),
    "structural5": (1, 3, 5),
    "structural10": (1, 3, 10),
    "structural25": (1, 3, 25),
}


def stress_returns(raw, codes):
    """Log-return projections use only the common 120 observations preceding the book."""
    n = len(codes)
    values = np.log1p(raw)
    if values.shape != (120, n + 2) or not np.isfinite(values).all():
        raise ValueError(
            "a full 120-day synchronized stock and ETF history is required"
        )
    values = values - values.mean(axis=0)
    spy = values[:, n : n + 1]
    broad = spy @ np.linalg.lstsq(spy, values, rcond=1e-10)[0]
    residual = values - broad
    system = broad.copy()
    sector_series = []
    for code in np.unique(codes[codes >= 0]):
        members = np.flatnonzero(codes == code)
        if len(members) < 2:
            continue
        group = residual[:, members].mean(axis=1, keepdims=True)
        if np.linalg.norm(group) < 1e-12:
            continue
        sector_series.append(group)
        system[:, members] += (
            group @ np.linalg.lstsq(group, residual[:, members], rcond=1e-10)[0]
        )
    if sector_series:
        exposure = np.hstack(sector_series)
        system[:, -1:] += (
            exposure @ np.linalg.lstsq(exposure, residual[:, -1:], rcond=1e-10)[0]
        )
    remainder = values[:, :n] - system[:, :n]
    jumps = np.zeros((2 * n, n + 2))
    pos = np.arange(n)
    jumps[pos, pos] = np.maximum(remainder.max(axis=0), 0.0)
    jumps[n + pos, pos] = np.minimum(remainder.min(axis=0), 0.0)
    shocks = np.expm1(np.vstack([broad, system, jumps]))
    if not np.isfinite(shocks).all() or (1 + shocks <= 0).any():
        raise ValueError("stress price relatives are outside the supported domain")
    return shocks, np.repeat([1, 2, 3], [len(broad), len(system), len(jumps)])


class StructuralMarket(TicketMarket):
    def __init__(self, data, lots, codes):
        super().__init__(data, lots)
        if self.assets[-2] != "SPY":
            raise ValueError("the first ETF must be the market proxy SPY")
        self.codes = np.array(codes, dtype=int)
        if self.has_history:
            self.shocks, self.families = stress_returns(
                data.history_returns.to_numpy(), self.codes
            )

    def scenarios_for_stress(self, k, info):
        # A shallow view only replaces the finite forecast scenarios, leaving the actual tape immutable.
        view = copy(self)
        view.history = self.shocks
        sc = Market.scenario(view, k, info)
        sc.recourse = forecast(
            self.signals["preclose"][k],
            self.gamma[k - 1] * self.splits[k, : self.n],
            self.contracts[k],
            self.adv[k - 1],
            sc,
        )
        sc.recourse.limit[:, ~self.observed(k)] = 0.0
        return sc


@dataclass
class Problem:
    base: object
    stress_gain: np.ndarray
    ordinary_offset: float
    stress_offset: np.ndarray
    full_funding: float

    def guard(self, eps):
        mean = self.base.gain.mean(axis=0)
        if eps == 0:
            return mean[None, :], np.array([self.ordinary_offset])
        return (
            np.vstack([mean, (1 - eps) * mean + eps * self.stress_gain]),
            np.r_[
                self.ordinary_offset,
                (1 - eps) * self.ordinary_offset + eps * self.stress_offset,
            ],
        )


def templates(m, k, info, ordinary, ref, q):
    if not hasattr(ordinary, "structures"):
        stress = m.scenarios_for_stress(k, info)
        base = project(m, k, ref, ref, q, ordinary)
        extra = project(m, k, ref, ref, q, stress)
        ids, i, j = np.intersect1d(
            base.index, extra.index, assume_unique=True, return_indices=True
        )
        base = replace(base, index=ids, freed=base.freed[i], gain=base.gain[:, i])
        ordinary.structures = base, extra.gain[:, j], stress
    return ordinary.structures


def own_problem(m, book, ref, ordinary, base, gain):
    rate = ordinary.first_rate
    diff = book.cash - rate * max(-book.cash, 0) - (ref.cash - rate * max(-ref.cash, 0))
    scale = BP / m.net_notional
    own = replace(
        base,
        cash=base.cash + diff * scale,
        wealth=base.wealth
        + (diff + book.receivable - ref.receivable - book.origin + ref.origin) * scale,
    )
    return Problem(own, gain, 0.0, np.zeros(len(gain)), own.rate * max(-own.cash, 0))


def relaxed(problem, eps, cap, bounds):
    b = problem.base
    count, n = b.gain.shape
    guard, offset = problem.guard(eps)
    end = hstack(
        [csr_matrix(-b.gain), np.ones((count, 1)), -np.ones((count, 1)), -eye(count)]
    )
    ceiling = csr_matrix(
        np.r_[np.zeros(n + 1), 1.0, np.full(count, 1 / (0.05 * count))]
    )
    financing = csr_matrix(np.r_[-b.rate * b.freed, -1.0, np.zeros(count + 1)])
    robust = hstack(
        [
            csr_matrix(-guard),
            np.ones((len(guard), 1)),
            csr_matrix((len(guard), count + 1)),
        ]
    )
    result = linprog(
        np.r_[-b.gain.mean(axis=0), 1.0, np.zeros(count + 1)],
        A_ub=vstack([end, ceiling, financing, robust], format="csr"),
        b_ub=np.r_[b.wealth, cap, b.rate * b.cash, problem.full_funding + offset],
        bounds=bounds + [(0, None), (None, None)] + [(0, None)] * count,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return result


def evaluate(problem, masks, eps, cap):
    b = problem.base
    financing = b.rate * np.maximum(-b.cash - masks @ b.freed, 0)
    mean = (
        masks @ b.gain.mean(axis=0)
        + problem.ordinary_offset
        + problem.full_funding
        - financing
    )
    guard, offset = problem.guard(eps)
    floor = (masks @ guard.T + offset).min(axis=1) + problem.full_funding - financing
    es = top_mean(-b.wealths(masks))
    return mean, floor, es, (floor >= -TOL) & (es <= cap + TOL)


@dataclass
class Choice:
    mask: np.ndarray
    funds: np.ndarray
    feasible: bool
    mean: float
    floor: float
    es: float


def fixed(problem, y, eps, cap):
    n = len(problem.base.index)
    lp = relaxed(problem, eps, cap, [(0, 1)] * n) if n else None
    masks = (
        alternatives(lp.x[:n])
        if lp is not None and lp.success
        else np.zeros((1, n), bool)
    )
    mean, floor, es, valid = evaluate(problem, masks, eps, cap)
    if valid.any():
        tied = np.flatnonzero(valid & (mean >= mean[valid].max() - TOL))
        pos = min(tied, key=lambda i: (masks[i].sum(), tuple(np.flatnonzero(masks[i]))))
    else:
        pos = np.flatnonzero(~masks.any(axis=1))[0]
    return Choice(
        masks[pos],
        y,
        bool(valid[pos]),
        float(mean[pos]),
        float(floor[pos]),
        float(es[pos]),
    )


def etf_linear(m, scene):
    price = scene.p1[0, m.n :]
    ratio = scene.p2[:, m.n :] / price
    rate = scene.half[m.n :] + m.costs.slippage_rate
    per_share = m.costs.per_share / price
    c1 = rate + per_share
    return ratio - 1 - c1 - ratio * rate - per_share, 1 + c1


def extra_fund_gain(m, k, sc, y):
    f = slice(m.n, None)
    p1 = sc.p1[0, f]
    p2 = sc.p2[:, f]
    args = (sc.half[f], m.sigma[k, f], m.adv[k - 1, f], m.costs, m.eta)
    return (
        ((p2 - p1) @ y - fees(y, p1, *args).sum() - fees(-y, p2, *args).sum(axis=1))
        * BP
        / m.net_notional
    )


def select(m, k, info, ordinary, shock, z, rows, eps, allowance):
    base = z.base
    cap = base.reference_es + allowance
    unit = info[0][m.n :] * BP / m.net_notional
    max_shares = np.minimum.reduce(
        [
            info[2][m.n :],
            ordinary.recourse.limit[:, m.n :].min(axis=0),
            shock.recourse.limit[:, m.n :].min(axis=0),
        ]
    )
    regular, funding = etf_linear(m, ordinary)
    stress, _ = etf_linear(m, shock)
    branch = replace(
        z,
        base=replace(
            base,
            gain=np.column_stack([base.gain, regular]),
            freed=np.r_[base.freed, -funding],
        ),
        stress_gain=np.column_stack([z.stress_gain, stress[rows]]),
    )
    n = len(base.index)
    optimistic = relaxed(
        branch, eps, cap, [(0, 1)] * n + [(0, float(v)) for v in max_shares * unit]
    )
    zero = np.zeros(2)
    if not optimistic.success:
        mean, floor, es, valid = evaluate(z, np.zeros((1, n), bool), eps, cap)
        return (
            Choice(np.zeros(n, bool), zero, bool(valid[0]), mean[0], floor[0], es[0]),
            np.nan,
            True,
        )
    upper = z.full_funding + z.ordinary_offset - optimistic.fun
    continuous = np.clip(optimistic.x[n : n + 2] / unit, 0, max_shares)
    best = fixed(z, zero, eps, cap)
    if best.feasible and best.mean >= upper - TOL:
        return best, upper, False
    options = [
        np.unique([0.0, np.floor(v), min(c, np.ceil(v))])
        for v, c in zip(continuous, max_shares)
    ]
    for shares in product(*options):
        if sum(shares) == 0:
            continue
        y = np.array(shares)
        funded, _ = add_funds(m, k, ordinary, base, y)
        with_etf = Problem(
            funded,
            z.stress_gain,
            (funded.wealth - base.wealth).mean(),
            extra_fund_gain(m, k, shock, y)[rows],
            z.full_funding,
        )
        cand = fixed(with_etf, y, eps, cap)
        if not cand.feasible:
            continue
        better_tie = (cand.funds @ unit, cand.mask.sum()) < (
            best.funds @ unit,
            best.mask.sum(),
        )
        if (
            not best.feasible
            or cand.mean > best.mean + TOL
            or (abs(cand.mean - best.mean) <= TOL and better_tie)
        ):
            best = cand
    if best.feasible and best.mean > upper + 4 * TOL:
        raise AssertionError("integer result exceeds the joint upper bound")
    return best, upper, False


def rule(m, k, book, info, ordinary, budget, ref, daily, *, extra, family, allowance):
    reason = (
        "history"
        if ordinary is None
        else "calendar"
        if not ordinary.allow_entry
        else "recovery"
        if not np.array_equal(book.held, ref.held)
        else "entry"
    )
    report = dict(
        stock=reason,
        overlay="close",
        infeasible=False,
        risk_checked=False,
        forecast_excess_usd=0.0,
    )
    if reason != "entry":
        return match_daily_inventory(book, ref, daily, info[2]), report
    assert not daily[m.n :].any() and not ref.held[m.n :].any()
    base, all_gains, shock = templates(m, k, info, ordinary, ref, daily)
    rows = m.families <= family
    z = own_problem(m, book, ref, ordinary, base, all_gains[rows])
    # Identical starting states and settings give identical solutions across equal routes.
    eps = extra / (120 + extra)
    best, upper, impossible = select(
        m, k, info, ordinary, shock, z, rows, eps, allowance
    )
    q = daily.copy()
    q[base.index[best.mask]] = 0.0
    q[m.n :] = best.funds
    assert (q[m.n :] <= info[2][m.n :]).all()
    # Score the actual selection against *all* extra scenarios to separate the origins of risk.
    funding_s = book_funding(m, k, ordinary, base, z, best)
    stress_gain = (
        all_gains @ best.mask + extra_fund_gain(m, k, shock, best.funds) + funding_s
    )
    floors = {
        f"stress_{key}_bp": float(stress_gain[m.families == group].min())
        for group, key in enumerate(("market", "industry", "single"), 1)
    }
    chosen = best.funds.any() or best.mask.any()
    return q, report | floors | dict(
        infeasible=not best.feasible,
        lp_infeasible=impossible,
        risk_checked=True,
        chosen=bool(chosen),
        eligible=len(base.index),
        skipped=int(best.mask.sum()),
        fund_chosen=bool(best.funds.any()),
        projected_gain_bp=best.mean,
        projected_fee_saving_bp=best.mean-funding_s,
        guard_floor_bp=best.floor,
        upper_gap_bp=max(0.0, upper - best.mean)
        if best.feasible and np.isfinite(upper)
        else np.nan,
        forecast_excess_usd=(best.es - base.reference_es) * m.net_notional / BP,
    )


def book_funding(m, k, ordinary, base, z, best):
    # Whole-book financing difference versus executing all stock tickets from the candidate's own cash.
    funded = z.base
    if best.funds.any():
        funded, _ = add_funds(m, k, ordinary, z.base, best.funds)
    return z.full_funding - funded.rate * max(
        -funded.cash - best.mask @ base.freed, 0.0
    )


def rules():
    return {
        name: partial(rule, extra=obs, family=family, allowance=budget)
        for name, (obs, family, budget) in PARAMETERS.items()
    }
