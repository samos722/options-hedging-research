"""Exact integer breakpoints for a common reset depth, with a financed whole-book ES constraint."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, partial

import numpy as np

from conditional_tail_policy import top_mean
from us_band import decide
from us_joint_hedge import BP, DEFAULT_COSTS, call_value
from us_joint_run import match_daily_inventory
from us_reset_data import eligible_cash
from us_tail_fee import TicketMarket, fees
from us_two_session import forecast

WIDTH = 0.02
TOL = 1e-7  # basis points of opening stock notional
BUDGETS = {
    "daily": 0,
    "band02": 0,
    "half02": 0,
    "edge02": 0,
    "reset_stock": 0,
    "reset": 0,
    "reset5": 5,
    "reset10": 10,
    "reset25": 25,
}
OPTIMIZED = tuple(key for key in BUDGETS if key.startswith("reset"))


@lru_cache(maxsize=256)
def milestones(lots):
    """(j-1/2)/(2*lots) for j=1,...,2*lots. f parametrizes the 0.02 outer width."""
    return tuple(Fraction(2 * j - 1, 4 * lots) for j in range(1, 2 * lots + 1))


def stock_inputs(m, k, book, info):
    signal = m.signals["preclose" if info[-1] else "prior"][k]
    lots = m.contracts[k].astype(int)
    held = book.held[: m.n]
    center = held / (100 * lots)
    active = (signal > center + WIDTH) | (signal < center - WIDTH)
    return lots, info[1] - held, info[2][: m.n], active


def depth_order(lots, gap, limit, active, numerator, denominator):
    retained = (4 * lots * numerator + denominator) // (2 * denominator)
    desired = np.sign(gap) * np.maximum(0, abs(gap) - retained)
    return np.where(active, np.clip(desired, -limit, limit), 0).astype(int)


def stock_menu(lots, gap, limit, active, follow):
    base = depth_order(lots, gap, limit, active, 0, 1)
    updates = defaultdict(list)
    for i in np.flatnonzero(active & (limit > 0)):
        # If the head of the trade is capacity-capped, several early breakpoints
        # give the identical order. When gap is exhausted all later ones also do.
        begin = max(1, int(abs(gap[i]) - limit[i]) + 1)
        end = min(2 * lots[i], int(abs(gap[i])))
        for f in milestones(int(lots[i]))[begin - 1 : end]:
            updates[f].append(i)
    q = base.copy()
    orders, levels = [q.copy()], [0.0]
    sign = np.sign(gap).astype(int)
    for cutoff, indices in sorted(updates.items()):
        q[indices] -= sign[indices]
        orders.append(q.copy())
        levels.append(float(cutoff))
    # When the edge duplicates the last interior vector, keep the first label.
    # Identify true endpoint equivalence from the order itself in the journal.
    return np.stack([*orders, follow.astype(int)]), np.r_[levels, np.nan]


def fund_projection(gap, cross, cov, lower, upper):
    """Exact two-dimensional box projection in notional units, jointly for all stock rows."""
    rhs = gap @ cross
    free = np.linalg.lstsq(cov, rhs.T, rcond=None)[0].T
    possible = [free]
    for i in (0, 1):
        j = 1 - i
        for endpoint in (lower[i], upper[i]):
            x = np.empty_like(rhs)
            x[:, i] = endpoint
            target = (
                (rhs[:, j] - cov[j, i] * endpoint) / cov[j, j] if cov[j, j] > 0 else 0.0
            )
            x[:, j] = np.clip(target, lower[j], upper[j])
            possible.append(x)
    choices = np.stack(possible, axis=1)
    valid = ((choices >= lower) & (choices <= upper)).all(axis=2)
    score = (choices * (choices @ cov - 2 * rhs[:, None, :])).sum(axis=2)
    return choices[
        np.arange(len(gap)), np.argmin(np.where(valid, score, np.inf), axis=1)
    ]


@dataclass
class Menu:
    orders: np.ndarray
    depth: np.ndarray
    route: np.ndarray
    center: np.ndarray
    edge: np.ndarray


def menu(m, k, book, ref, info, daily):
    lots, gap, limit, active = stock_inputs(m, k, book, info)
    follow = match_daily_inventory(book, ref, daily, info[2])
    stocks, levels = stock_menu(lots, gap, limit, active, follow[: m.n])
    center = (stocks == stocks[0]).all(axis=1)
    edge = (stocks == depth_order(lots, gap, limit, active, 1, 1)).all(axis=1)
    opened = book.held[m.n :]
    spot = info[0]
    lower = np.maximum(0, opened - info[2][m.n :])
    upper = opened + info[2][m.n :]
    residual = (info[1] - book.held[: m.n] - stocks) * spot[: m.n]
    fund = spot[m.n :]
    cover = fund_projection(
        residual, m.cov[: m.n, m.n :], m.cov[m.n :, m.n :], lower * fund, upper * fund
    )
    target = np.clip(np.floor(cover / fund + 0.5), lower, upper)
    close = np.broadcast_to(lower - opened, target.shape)
    actions = np.concatenate(
        [
            np.column_stack((stocks, a))
            for a in (close, np.zeros_like(target), target - opened)
        ]
    )
    # Include the fallback literally, even for a book left with an ETF after a rejected liquidation.
    orders = np.vstack([actions, follow])
    order_index = np.sort(np.unique(orders, axis=0, return_index=True)[1])
    return Menu(
        orders[order_index],
        np.r_[np.tile(levels, 3), np.nan][order_index],
        np.r_[np.repeat(["close", "keep", "cover"], len(stocks)), ["follow"]][
            order_index
        ],
        np.r_[np.tile(center, 3), center[-1]][order_index],
        np.r_[np.tile(edge, 3), edge[-1]][order_index],
    )


class ResetMarket(TicketMarket):
    def __init__(
        self,
        z,
        lots,
        dated_cash,
        changes,
        *,
        eta=0.2,
        costs=DEFAULT_COSTS,
        opening=None,
        max_adv_fraction=0.01,
    ):
        super().__init__(
            z,
            lots,
            eta=eta,
            costs=costs,
            opening=opening,
            max_adv_fraction=max_adv_fraction,
        )
        self.dated_cash = dated_cash
        self.changes = changes

    def scenario(self, k, inputs):
        sc = super().scenario(k, inputs)
        d1, d2 = self.dates[k : k + 2]
        sc.announced_action = any(d < d1 for d in self.changes.get(d2, ()))
        sc.today_cash, sc.today_payments = eligible_cash(
            self.dated_cash, d1, d1, len(self.assets)
        )
        sc.next_cash, _ = eligible_cash(self.dated_cash, d2, d1, len(self.assets))
        sc.reset_cache = {}
        if not sc.allow_entry or sc.announced_action:
            return sc
        sc.p2 = sc.p2 - sc.next_cash
        if (sc.p2 <= 0).any():
            sc.allow_entry = False
            return sc
        if sc.next_cash[: self.n].any():
            vol = self.iv[k - 1]
            y0 = (self.expiry - self.dates[k - 1]).days.to_numpy() / 365
            y2 = (self.expiry - d2).days.to_numpy() / 365
            split = self.splits[k, : self.n]
            prev = (
                call_value(self.stock_close[k - 1], self.strikes[k - 1], vol, y0)
                / split
            )
            new = (
                self.option_mid[k - 1] / split
                + call_value(sc.p2[:, : self.n], self.strikes[k], vol, y2)
                - prev
            )
            option = np.maximum.reduce(
                [new, sc.p2[:, : self.n] - self.strikes[k], np.zeros_like(new)]
            )
            sc.liability = 100 * (option @ self.contracts[k])
        sc.recourse = forecast(
            self.signals["preclose"][k],
            self.gamma[k - 1] * self.splits[k, : self.n],
            self.contracts[k],
            self.adv[k - 1],
            sc,
            max_adv_fraction=self.max_adv_fraction,
        )
        sc.recourse.limit[:, ~self.observed(k)] = 0
        return sc


def carry(cash, rates, schedule):
    for payment in schedule:
        cash = cash - np.maximum(-cash, 0) * rates + payment
    return cash


def funding_state(m, k, book, sc):
    d0, d1, d2 = m.dates[k - 1 : k + 2]
    import pandas as pd

    payments = defaultdict(float, book.payments)
    for i, due, amount in sc.today_payments:
        payments[due] += book.held[i] * amount

    def between(a, b):
        return [
            payments.get(day, 0.0) for day in pd.date_range(a + pd.Timedelta(days=1), b)
        ]

    rate = m.costs.annual_funding / 365
    first, second = between(d0, d1), between(d1, d2)
    cash = carry(book.cash, rate, first)
    # Earned and uncollected cash is separate from cash used to fund orders.
    receivable = book.receivable + book.held @ sc.today_cash - sum(first) - sum(second)
    return cash, receivable, rate, second


@dataclass
class ProjectedOrders:
    spending: np.ndarray
    assets: np.ndarray
    reachable: np.ndarray
    turnover: np.ndarray
    fund_value: np.ndarray


def price(m, k, info, sc, held, orders, ref_end):
    p = info[0]
    after = orders + held
    limit = sc.recourse.limit
    lower = (ref_end - limit).max(axis=0)
    upper = (ref_end + limit).min(axis=0)
    reachable = ((after >= lower) & (after <= upper)).all(axis=1)
    sigma, adv = m.sigma[k], m.adv[k - 1]
    fee1 = fees(orders, p, sc.half, sigma, adv, m.costs, m.eta).sum(axis=1)
    # Every candidate owns tomorrow's declared cash right on its held shares.
    assets = after @ (sc.p2 + sc.next_cash).T - sc.liability
    for i in range(len(held)):
        qty, inverse = np.unique(after[:, i], return_inverse=True)
        repair = np.clip(ref_end[:, i] - qty[:, None], -limit[:, i], limit[:, i])
        cost = fees(repair, sc.p2[:, i], sc.half[i], sigma[i], adv[i], m.costs, m.eta)
        assets -= cost[inverse]
    return ProjectedOrders(
        orders @ p + fee1,
        assets,
        reachable,
        abs(orders) @ p,
        after[:, m.n :] @ p[m.n :],
    )


def wealth(m, k, book, sc, table):
    cash, receivable, rate, second = funding_state(m, k, book, sc)
    final = carry(cash - table.spending, rate, second)
    return (table.assets + (final + receivable - book.origin)[:, None]) * (
        BP / m.net_notional
    )


def mechanical(m, k, book, info, sc, budget, ref, daily, *, num):
    x = depth_order(*stock_inputs(m, k, book, info), num, 2)
    qfund = np.maximum(-book.held[m.n :], -info[2][m.n :])
    return np.r_[x, qfund], dict(
        stock="fixed_depth", overlay="close", infeasible=False, risk_checked=False
    )


def choose(m, k, book, info, sc, budget, ref, daily, *, allowance, etfs):
    follow = match_daily_inventory(book, ref, daily, info[2])
    log = dict(
        stock="follow",
        overlay="close",
        infeasible=False,
        risk_checked=False,
        forecast_excess_usd=0.0,
    )
    if sc is None or not sc.allow_entry or sc.announced_action:
        return follow, log
    if not hasattr(sc, "ref_end"):
        rh = ref.held + daily
        sc.ref_end = rh + np.clip(
            sc.recourse.target - rh, -sc.recourse.limit, sc.recourse.limit
        )
        table = price(m, k, info, sc, ref.held, daily[None, :], sc.ref_end)
        sc.daily_wealth = wealth(m, k, ref, sc, table)[0]
        sc.daily_es = top_mean(-sc.daily_wealth)[0]
    key = book.held.tobytes()
    if key not in sc.reset_cache:
        choices = menu(m, k, book, ref, info, daily)
        table = price(m, k, info, sc, book.held, choices.orders, sc.ref_end)
        missing = ~(np.isfinite(m.gamma[k - 1]) & (m.gamma[k - 1] >= 0))
        deviation = (
            book.held[: m.n] + choices.orders[:, : m.n] - (ref.held + daily)[: m.n]
        )
        gamma_ok = (
            abs(deviation[:, missing])
            <= abs(book.held[: m.n] - ref.held[: m.n])[missing]
        ).all(axis=1)
        sc.reset_cache[key] = choices, table, gamma_ok
    choices, table, gamma_ok = sc.reset_cache[key]
    awards = wealth(m, k, book, sc, table)
    means = (awards - sc.daily_wealth).mean(axis=1)
    excess = top_mean(-awards) - sc.daily_es
    allowed = (
        np.ones(len(means), bool)
        if etfs
        else (book.held[m.n :] + choices.orders[:, m.n :] == 0).all(axis=1)
    )
    admitted = allowed & table.reachable & gamma_ok & (excess <= allowance + TOL)
    if admitted.any():
        contenders = np.flatnonzero(admitted & (means >= means[admitted].max() - TOL))
        best = contenders[
            np.lexsort(
                (contenders, table.fund_value[contenders], table.turnover[contenders])
            )[0]
        ]
    else:
        best = np.flatnonzero((choices.orders == follow).all(axis=1))[0]
    return choices.orders[best], log | dict(
        stock="optimized" if admitted.any() else "follow",
        overlay=choices.route[best],
        infeasible=not admitted.any(),
        risk_checked=True,
        order_vectors=int(allowed.sum()),
        reachable_vectors=int((allowed & table.reachable & gamma_ok).sum()),
        feasible_vectors=int(admitted.sum()),
        nonzero_fund_vectors=int((allowed & (table.fund_value > 0)).sum()),
        feasible_fund_vectors=int((admitted & (table.fund_value > 0)).sum()),
        is_center=bool(choices.center[best]),
        is_edge=bool(choices.edge[best]),
        depth=choices.depth[best],
        fund_inventory=bool(table.fund_value[best] > 0),
        same_as_follow=bool((choices.orders[best] == follow).all()),
        forecast_gain_bp=means[best],
        forecast_excess_usd=excess[best] * m.net_notional / BP,
        forecast_excess_bp=excess[best],
    )


def rules():
    return {
        "band02": partial(decide, width=WIDTH),
        "half02": partial(mechanical, num=1),
        "edge02": partial(mechanical, num=2),
    } | {
        key: partial(choose, allowance=BUDGETS[key], etfs=key != "reset_stock")
        for key in OPTIMIZED
    }
