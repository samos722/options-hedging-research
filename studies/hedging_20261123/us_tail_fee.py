"""Whole-ticket deferral with joint ES, convex funding, and executable integer recovery."""

from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from conditional_tail_policy import top_mean
from us_band import decide
from us_portfolios.us_industry_impact import past_volatility
from us_joint_hedge import BP, DEFAULT_COSTS, Market
from us_joint_run import match_daily_inventory
from us_two_session import forecast

TOL = 1e-7  # basis points of opening stock notional
BUDGETS = {"ticket_es": 0, "ticket_es5": 5, "ticket_es10": 10, "ticket_es25": 25}


def impact(q, spot, sigma, adv, eta):
    value = np.abs(q) * spot
    valid = np.isfinite(sigma) & np.isfinite(adv) & (adv > 0)
    if np.any((value != 0) & ~valid):
        raise ValueError("impact cannot be priced for an executable trade")
    fraction = np.divide(value, adv, out=np.zeros_like(value, dtype=float), where=valid)
    return eta * value * np.where(valid, sigma, 0.0) * np.sqrt(fraction)


def fees(q, spot, half, sigma, adv, costs, eta):
    ticket = np.maximum(costs.per_share * abs(q), costs.minimum * (q != 0))
    return (
        ticket
        + abs(q) * spot * (half + costs.slippage_rate)
        + impact(q, spot, sigma, adv, eta)
    )


class StockExecutionMarket(Market):
    def __init__(
        self,
        data,
        lots,
        *,
        eta=0.2,
        costs=DEFAULT_COSTS,
        opening=None,
        max_adv_fraction=0.01,
    ):
        super().__init__(
            data,
            initial_lots=lots,
            existing_mark=True,
            costs=costs,
            opening=opening,
            max_adv_fraction=max_adv_fraction,
        )
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("impact coefficient must be finite and nonnegative")
        self.eta = eta
        self.sigma = past_volatility(data)

    def observed(self, k):
        return np.isfinite(self.sigma[k]) & (self.adv[k - 1] > 0)

    def context(self, k, clock):
        spot, target, limit, half, live = super().context(k, clock)
        return spot, target, np.where(self.observed(k), limit, 0), half, live

    def fill_impact(self, k, q):
        return impact(q, self.mid[k], self.sigma[k], self.adv[k - 1], self.eta).sum()


class TicketMarket(StockExecutionMarket):
    def __init__(self, data, lots, **kwargs):
        super().__init__(data, lots, **kwargs)
        self.gamma = data.gamma.to_numpy(float, copy=True)
        if self.has_history:
            gross = 1 + self.history
            if (gross <= 0).any():
                raise ValueError("positive historical price relatives required")
            self.history = gross / gross.mean(axis=0) - 1

    def scenario(self, k, inputs):
        scene = super().scenario(k, inputs)
        scene.allow_entry = inputs[-1] and self.regular[k + 1]
        if scene.allow_entry:
            scene.recourse = forecast(
                self.signals["preclose"][k],
                self.gamma[k - 1] * self.splits[k, : self.n],
                self.contracts[k],
                self.adv[k - 1],
                scene,
                max_adv_fraction=self.max_adv_fraction,
            )
            scene.recourse.limit[:, ~self.observed(k)] = 0.0
        return scene


@dataclass
class Projected:
    # All currency values already converted to bp.
    wealth: np.ndarray
    gain: np.ndarray
    cash: float
    freed: np.ndarray
    rate: float
    reference_es: float
    index: np.ndarray

    def wealths(self, masks):
        funding = self.rate * np.maximum(-self.cash - masks @ self.freed, 0)
        return self.wealth + masks @ self.gain.T - funding[:, None]


def project(m, k, book, ref, q, scene):
    p, p2 = scene.p1[0], scene.p2
    end = book.held + q
    following = scene.recourse
    z = np.clip(following.target - end, -following.limit, following.limit)
    eligible = (q[: m.n] != 0) & (m.costs.per_share * abs(q[: m.n]) <= m.costs.minimum)
    eligible &= np.isfinite(m.gamma[k - 1]) & (m.gamma[k - 1] >= 0)
    eligible &= (abs(z[:, : m.n] + q[: m.n]) <= following.limit[:, : m.n]).all(axis=0)
    ix = np.flatnonzero(eligible)
    sigma, adv = m.sigma[k], m.adv[k - 1]
    args = (scene.half, sigma, adv, m.costs, m.eta)
    today, tomorrow = fees(q, p, *args), fees(z, p2, *args)
    later = fees(
        z[:, ix] + q[ix], p2[:, ix], scene.half[ix], sigma[ix], adv[ix], m.costs, m.eta
    )
    gain = today[ix] + tomorrow[:, ix] - later - q[ix] * (p2[:, ix] - p[ix])
    mult = BP / m.net_notional
    spend = q @ p + today.sum()

    def all_now(b):
        cash = b.cash - scene.first_rate * max(-b.cash, 0) - spend
        wealth = (
            cash
            + b.receivable
            - b.origin
            + p2 @ end
            - scene.liability
            - tomorrow.sum(axis=1)
        )
        return cash * mult, wealth * mult

    cash, wealth = all_now(book)
    refcash, refwealth = all_now(ref)
    es = top_mean(-refwealth + scene.second_rate * max(-refcash, 0))[0]
    return Projected(
        wealth,
        gain * mult,
        cash,
        (q[ix] * p[ix] + today[ix]) * mult,
        scene.second_rate,
        es,
        ix,
    )


def relaxation(p, cap, decision_bounds=None):
    m, n = p.gain.shape
    if decision_bounds is None:
        decision_bounds = [(0, 1)] * n
    # [stock fractions / optional ETF notionals, funding, VaR, scenario shortfalls]
    tail = hstack([csr_matrix(-p.gain), np.ones((m, 1)), -np.ones((m, 1)), -eye(m)])
    ceiling = csr_matrix(np.r_[np.zeros(n + 1), 1.0, np.full(m, 1 / (0.05 * m))])
    financing = csr_matrix(np.r_[-p.rate * p.freed, -1.0, np.zeros(m + 1)])
    res = linprog(
        np.r_[-p.gain.mean(axis=0), 1.0, np.zeros(m + 1)],
        A_ub=vstack([tail, ceiling, financing], format="csr"),
        b_ub=np.r_[p.wealth, cap, p.rate * p.cash],
        bounds=decision_bounds + [(0, None), (None, None)] + [(0, None)] * m,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not res.success and res.status != 2:
        raise RuntimeError(res.message)
    return res


def alternatives(x):
    n = len(x)
    order = np.argsort(-x, kind="stable")
    prefixes = np.zeros((n + 1, n), dtype=bool)
    if n:
        prefixes[1:, order] = np.tri(n, dtype=bool)
    fractional = np.flatnonzero((x > 1e-8) & (x < 1 - 1e-8))
    if 0 < len(fractional) <= 10:
        endpoints = np.tile(x >= 1 - 1e-8, (2 ** len(fractional), 1))
        endpoints[:, fractional] = list(product((False, True), repeat=len(fractional)))
        prefixes = np.vstack([prefixes, endpoints])
    return np.unique(prefixes, axis=0)


def solve(p, allowance):
    cap = p.reference_es + allowance
    n = len(p.index)
    res = relaxation(p, cap) if n else None
    relaxed = res is not None and res.success
    masks = alternatives(res.x[:n]) if relaxed else np.zeros((1, n), bool)
    wealths = p.wealths(masks)
    es = top_mean(-wealths)
    feasible = es <= cap + TOL
    mean = wealths.mean(axis=1)
    # Quantities in the LP objective exclude the common pre-funding base wealth.
    own_full = p.wealth.mean() - p.rate * max(-p.cash, 0)
    if feasible.any():
        candidates = np.flatnonzero(feasible & (mean >= mean[feasible].max() - TOL))
        pick = min(
            candidates, key=lambda i: (masks[i].sum(), tuple(np.flatnonzero(masks[i])))
        )
    else:
        pick = np.flatnonzero(~masks.any(axis=1))[0]
    upper = p.wealth.mean() - res.fun if relaxed else np.nan
    if relaxed and feasible[pick] and upper < mean[pick] - 2 * TOL:
        raise AssertionError("integer solution exceeds the LP upper bound")
    selected = masks[pick]
    return selected, dict(
        infeasible=not feasible[pick],
        eligible=n,
        skipped=int(selected.sum()),
        lp_infeasible=(not relaxed if n else not feasible[0]),
        risk_checked=True,
        reference_es_bp=p.reference_es,
        selected_es_bp=es[pick],
        projected_gain_bp=mean[pick] - own_full,
        projected_fee_saving_bp=float(p.gain.mean(axis=0) @ selected),
        upper_gap_bp=(
            max(0.0, upper - mean[pick])
            if feasible[pick] and np.isfinite(upper)
            else np.nan
        ),
    )


def ticket_order(m, k, book, info, scene, budget, ref, daily, *, allowance):
    follow = match_daily_inventory(book, ref, daily, info[2])
    reason = (
        "history"
        if scene is None
        else "calendar"
        if not scene.allow_entry
        else "recovery"
        if not np.array_equal(book.held, ref.held)
        else "entry"
    )
    log = dict(
        stock=reason,
        overlay="close",
        infeasible=False,
        risk_checked=False,
        forecast_excess_usd=0.0,
    )
    if reason != "entry":
        return follow, log
    p = project(m, k, book, ref, daily, scene)
    selected, audit = solve(p, allowance)
    q = daily.copy()
    q[p.index[selected]] = 0.0
    return q, log | audit | {
        "forecast_excess_usd": (audit["selected_es_bp"] - p.reference_es)
        * m.net_notional
        / BP
    }


def rules():
    return {"band02": partial(decide, width=0.02)} | {
        name: partial(ticket_order, allowance=b) for name, b in BUDGETS.items()
    }
