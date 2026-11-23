"""Three precommitted reset depths on physical Shenzhen stock lots and closing-auction directions."""

from argparse import ArgumentParser
from hashlib import sha256

import numpy as np
import pandas as pd

from china_band import outside, plan
from china_reentry import (
    BP,
    CAPITAL,
    EPS,
    Forecast,
    MissingForecast,
    cap_lots,
    fill,
    historical_states,
    known_next_cash,
)
from china_reentry_run import annual
from conditional_tail_policy import top_mean
from provider_audit import OUT
from size_execution import account, compare
from split_policy import HERE
from us_reset import WIDTH, fund_projection

DEPTH = {"band02": 0, "half02": 1, "edge02": 2}
BUDGETS = {"reset_stock": 0, "reset": 0, "reset5": 5, "reset10": 10, "reset25": 25}
METHODS = (*DEPTH, *BUDGETS)


def stock_at(delta, held, weights, ex, cap, mask, num):
    units = ex.units[:-2]
    d = delta - held[:-2]
    gap = (np.sign(d) * np.floor(abs(d) / units + 0.5)).astype(int)
    width = np.floor(WIDTH * weights / units + 0.5).astype(int)
    retained = (num * width + 1) // 2
    q = np.where(mask, np.sign(gap) * np.maximum(abs(gap) - retained, 0), 0)
    return cap_lots(q, np.rint(held[:-2] / units), np.floor(cap[:-2] / units)).astype(
        int
    )


class Mechanical:
    def __init__(self, method, ex, weights):
        self.method, self.ex, self.weights = method, ex, weights
        self.log = []

    def __call__(self, k, T, spot, held, delta, cap, adv, cash):
        mask = outside(delta, held[:-2], self.weights, WIDTH)
        self.log.append(
            dict(k=k, gate="terminal" if k == T else "fixed", outside=int(mask.sum()))
        )
        if k == T:
            return np.r_[delta, 0.0, 0.0] - held
        q = stock_at(delta, held, self.weights, self.ex, cap, mask, DEPTH[self.method])
        return np.r_[q * self.ex.units[:-2], -held[-2:]]


def candidate_menu(delta, held, weights, ex, cap, spot, follow, cov):
    mask = outside(delta, held[:-2], weights, WIDTH)
    stocks = np.vstack(
        [stock_at(delta, held, weights, ex, cap, mask, num) for num in (0, 1, 2)]
        + [follow[:-2]]
    )
    n = len(weights)
    unit = ex.units
    fund = unit[n:] * spot[n:]
    heldlots = np.rint(held[n:] / unit[n:]).astype(int)
    max_order = np.floor(cap[n:] / unit[n:]).astype(int)
    lo = np.maximum(heldlots - max_order, 0)
    hi = heldlots + max_order
    gap = (delta - held[:n] - stocks * unit[:n]) * spot[:n]
    x = fund_projection(gap, cov[:n, n:], cov[n:, n:], lo * fund, hi * fund)
    cover = np.clip(np.floor(x / fund + 0.5), lo, hi)
    orders = np.vstack(
        [
            np.column_stack((stocks, f))
            for f in (
                np.broadcast_to(lo - heldlots, x.shape),
                np.zeros_like(x),
                cover - heldlots,
            )
        ]
        + [follow]
    ).astype(int)
    ix = np.sort(np.unique(orders, axis=0, return_index=True)[1])
    return orders[ix], np.r_[np.tile(np.arange(4), 3), 3][ix], int(mask.sum())


def projected(
    proj,
    orders,
    held,
    cash,
    known_today,
    path,
    *,
    repair_detail=False,
    include_gap=False,
):
    """Price simultaneous actual first fills and feasible second fills in historical direction states."""
    h0 = np.rint(held / proj.units)
    h = proj.hist
    q1 = fill(orders[:, None, :], h.first_buy, h.first_sell)
    h1 = h0 + q1
    req = cap_lots(proj.ref_end - h1, h1, proj.cap2)
    q2 = fill(req, h.next_buy, h.next_sell)
    gap = h1 + q2 - proj.ref_end
    matched = (gap == 0).all(axis=2)
    reachable = matched.all(axis=1)
    fee1 = proj.fee(q1, proj.p1, proj.k, proj.tax1, slice(None)).sum(axis=2)
    fee2 = proj.fee(q2, proj.p2, proj.k + 1, proj.tax2, slice(None)).sum(axis=2)
    cash1 = (
        cash
        - proj.rate1 * max(-cash, 0.0)
        + held @ known_today
        - (q1 * proj.units * proj.p1).sum(axis=2)
        - fee1
    )
    marked = (h1 * proj.units * (proj.p2 + proj.next_div)).sum(axis=2)
    liability = path.option_value(proj.p2[:, : len(path.members)], proj.k + 1)
    wealth = cash1 - proj.rate2 * np.maximum(-cash1, 0) + marked - fee2 - liability
    if repair_detail:
        residual = (abs(gap) * proj.units * proj.p2).sum(axis=2) * BP
        stats = (
            wealth,
            reachable,
            matched.mean(axis=1),
            residual.mean(axis=1),
            residual.max(axis=1),
        )
        return (*stats, gap) if include_gap else stats
    return wealth, reachable


class Selector:
    require_rejoin = True
    cache_group = "exact"

    def metrics(self, projected_inputs):
        proj = projected_inputs[0]
        rewards, reach, frequency, mean_gap, worst_gap = projected(
            *projected_inputs, repair_detail=True
        )
        means = (rewards - proj.ref_wealth).mean(axis=1)
        excess = top_mean(-rewards) - top_mean(-proj.ref_wealth)[0]
        return means, excess, reach, frequency, mean_gap, worst_gap

    def __init__(
        self, method, path, cov, ex, ref, history, scenes, ratio, taxes, future, shared
    ):
        self.method, self.path, self.cov, self.ex = method, path, cov, ex
        self.ref, self.hist, self.scenes, self.ratio = ref, history, scenes, ratio
        self.taxes, self.future, self.shared = taxes, future, shared
        self.weights = np.full(len(path.members), 1 / len(path.members))
        self.log = []

    def __call__(self, k, T, spot, held, delta, cap, adv, cash):
        rh, rc = self.ref[k - 1]
        ex = self.ex
        full = np.r_[delta, 0.0, 0.0]
        daily = plan(ex, full - rh, rh, cap)
        follow = np.rint(plan(ex, rh + daily - held, held, cap) / ex.units).astype(int)
        row = dict(k=k, gate="terminal" if k == T else "unsupported", outside=0)
        self.log.append(row)
        if k == T or self.hist.take.sum() < 60:
            return follow * ex.units
        if k not in self.shared:
            try:
                proj = Forecast(
                    self.path,
                    self.hist,
                    self.scenes[k - 1],
                    self.ratio,
                    k,
                    rh,
                    delta,
                    spot,
                    cap,
                    adv,
                    rc,
                    self.future[k],
                    ex,
                    self.taxes[k : k + 2],
                )
                test, reach = projected(
                    proj,
                    proj.first_order[None, :],
                    rh,
                    rc,
                    self.future[k, 0],
                    self.path,
                )
                assert reach[0]
                np.testing.assert_allclose(test[0], proj.ref_wealth, atol=2e-13, rtol=0)
                self.shared[k] = (proj, {})
            except MissingForecast:
                self.shared[k] = None
        if self.shared[k] is None:
            return follow * ex.units
        proj, cache = self.shared[k]
        key = (self.cache_group, held.tobytes(), float(cash))
        if key not in cache:
            orders, levels, count = candidate_menu(
                delta, held, self.weights, ex, cap, spot, follow, self.cov
            )
            values = self.metrics(
                (proj, orders, held, cash, self.future[k, 0], self.path)
            )
            cache[key] = (orders, levels, count, *values)
        orders, levels, count, means, excess, reach, frequency, mean_gap, worst_gap = (
            cache[key]
        )
        fund = (held[-2:] + orders[:, -2:] * ex.units[-2:]) @ spot[-2:]
        within_risk = excess <= BUDGETS.get(self.method, 0) / BP + EPS
        ok = (within_risk & reach) if self.require_rejoin else within_risk.copy()
        allowed = (
            fund < 1e-12 if self.method == "reset_stock" else np.ones(len(ok), bool)
        )
        ok &= allowed
        partial = allowed & np.isin(levels, [1, 2])
        if ok.any():
            ix = np.flatnonzero(ok & (means >= means[ok].max() - EPS))
            turnover = abs(orders[ix] * ex.units) @ spot
            selected = ix[np.lexsort((ix, fund[ix], turnover))[0]]
        else:
            selected = np.flatnonzero((orders == follow).all(axis=1))[0]
        row.update(
            gate="pass" if ok.any() else "infeasible",
            outside=count,
            menu=int(allowed.sum()),
            reachable=int((reach & allowed).sum()),
            feasible=int(ok.sum()),
            partial_vectors=int(partial.sum()),
            partial_reachable=int((partial & reach).sum()),
            partial_feasible=int((ok & partial).sum()),
            partial_within_es=int((partial & within_risk).sum()),
            partial_95pct_repair_es=int(
                (partial & (frequency >= 0.95) & within_risk).sum()
            ),
            best_partial_rejoin_frequency=frequency[partial].max()
            if partial.any()
            else np.nan,
            least_partial_mean_gap_bp=mean_gap[partial].min()
            if partial.any()
            else np.nan,
            least_partial_worst_gap_bp=worst_gap[partial].min()
            if partial.any()
            else np.nan,
            selected_rejoin_frequency=frequency[selected],
            selected_mean_gap_bp=mean_gap[selected],
            selected_worst_gap_bp=worst_gap[selected],
            level=int(levels[selected]),
            fund_inventory=int(fund[selected] > 1e-12),
            excess_bp=excess[selected] * BP,
            expected_gain_bp=means[selected] * BP,
        )
        return orders[selected] * ex.units


def run(
    e,
    cov,
    p,
    source,
    announcements,
    scenes,
    ratio,
    ex,
    taxes,
    check_future=False,
    *,
    methods=METHODS,
    selector=Selector,
):
    assert p.weights is None
    n = len(p.members)
    weights = np.full(n, 1 / n)
    hist = historical_states(p, source, scenes[0], ratio)
    future = known_next_cash(p, announcements)
    setup = (p, CAPITAL, 1, np.zeros((2, n)), "lag_limits_long")
    kwargs = dict(execution=ex, sell_tax=taxes)
    ref = []
    daily = account(*setup, state_history=ref, **kwargs)
    w = [dict(method="daily", **compare(daily, daily))]
    j = []
    shared = {}
    for method in methods:
        choose = (
            Mechanical(method, ex, weights)
            if method in DEPTH
            else selector(
                method, p, cov, ex, ref, hist, scenes, ratio, taxes, future, shared
            )
        )
        states, orders = [], []
        acct = account(
            *setup, joint_policy=choose, state_history=states, audit=orders, **kwargs
        )
        out = compare(daily, acct)
        gap = np.stack(
            [(a[0] - b[0]) * p.prices[i] for i, (a, b) in enumerate(zip(states, ref))]
        )
        np.testing.assert_allclose(
            out["net_gain_bp"],
            (states[-1][1] - ref[-1][1] + gap[-1].sum()) * BP,
            atol=1e-8,
        )
        for row, order in zip(choose.log, orders):
            k = row["k"]
            q = order[1]
            row.update(
                method=method,
                etf_fills=int(np.count_nonzero(q[-2:])),
                gap_bp=abs(gap[k]).sum() * BP,
                shares_aligned=bool(
                    np.allclose(states[k][0], ref[k][0], rtol=0, atol=1e-13)
                ),
            )
            j.append(row)
        if check_future and method in ("reset", "repair_reserve"):
            from copy import copy

            k = next((row["k"] for row in choose.log if row["gate"] == "pass"), 1)
            alt = copy(p)
            alt.prices = p.prices.copy()
            alt.prices[k:] *= 0.81
            alt.buy = p.buy.copy()
            alt.sell = p.sell.copy()
            alt.buy[k:] = ~alt.buy[k:]
            alt.sell[k:] = ~alt.sell[k:]
            alt.adv = p.adv.copy()
            alt.adv[k:] *= 2
            alt.preclose_prices = p.preclose_prices.copy()
            alt.preclose_prices[k + 1 :] *= 1.32
            cut = selector(
                method, alt, cov, ex, ref[:k], hist, scenes, ratio, taxes, future, {}
            )
            spot = p.preclose_prices[k]
            cap = np.where(
                p.preclose_tradable[k], 0.01 * p.adv[k - 1] / (CAPITAL * spot), 0.0
            )
            q = cut(
                k,
                len(p.dates) - 1,
                spot,
                states[k - 1][0],
                p.delta(spot[:n], k - 30 / 240),
                cap,
                p.adv[k - 1],
                states[k - 1][1],
            )
            np.testing.assert_allclose(q, orders[k - 1][0], rtol=0, atol=1e-13)
        w.append(
            dict(
                method=method,
                terminal_unmatched=not choose.log[-1]["shares_aligned"],
                peak_debt_pct=max(max(0, -s[1]) for s in states) * 100,
                daily_peak_debt_pct=max(max(0, -s[1]) for s in ref) * 100,
                **out,
            )
        )
    return w, j


def score(year, limit=None):
    key = sha256()
    for name in (
        "china_reset.py",
        "china_reset_protocol.md",
        "china_reentry.py",
        "china_reentry_run.py",
        "china_preclose_pilot.py",
        "china_transfer_lots.py",
        "us_reset.py",
        "size_execution.py",
    ):
        key.update((HERE / name).read_bytes())
    w, d = annual(
        year,
        limit,
        book_runner=run,
        checkpoint_dir=OUT / "china_reset" / key.hexdigest()[:20],
        prefix="china_reset",
        method_count=len(METHODS) + 1,
    )
    from delta_bands import DATA

    common = w[w.method.eq("band02")].set_index(
        ["signal", "names", "adv_band", "cap_band"]
    )
    old = (
        pd.read_csv(DATA / f"china_band_windows_{year}.csv.gz")
        .query("method=='band02'")
        .set_index(common.index.names)
    )
    for field in (
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "alt_fills",
        "cost_saved_bp",
    ):
        np.testing.assert_allclose(
            common[field], old.loc[common.index, field], atol=1e-8, rtol=0
        )
    return w, d


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("year", type=int, choices=(2024, 2025))
    args.add_argument("--limit", type=int)
    opts = args.parse_args()
    score(opts.year, opts.limit)
