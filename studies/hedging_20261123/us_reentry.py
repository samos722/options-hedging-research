"""Pair an ES entry test with a scenario-by-scenario recovery test on a fixed US call book."""

from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from split_policy import HERE
from us_delta_signal import books
from us_guard_optimizer import TOL, stress_values
from us_guard_study import registered, risks
from us_industry_impact import price_orders
from us_joint_hedge import BP, EQUITY_SLIPPAGE, Market, commission
from us_joint_run import Account, match_daily_inventory, replay
from us_paired_style import synchronize
from us_two_session import forecast

RULES = ("rejoin_es", "rejoin_all")
KEY = ["year", "adv_band", "cap_band", "names", "size_rule"]
GROUP = KEY + ["method"]


class RecoveryMarket(Market):
    def __init__(self, data, counts):
        super().__init__(data, initial_lots=counts, existing_mark=True)
        self.gamma = data.gamma.to_numpy(dtype=float, copy=True)

    def scenario(self, k, inputs):
        scene = super().scenario(k, inputs)
        scene.allow_entry = inputs[-1] and self.regular[k + 1]
        if scene.allow_entry:
            scene.recourse = forecast(
                self.signals["preclose"][k], self.gamma[k - 1], self.contracts[k], self.adv[k - 1], scene
            )
        return scene


def menu(m, book, info, daily):
    other, _ = m.menu(book.held, info, True)
    tickets = np.flatnonzero(daily[: m.n])
    singly = np.broadcast_to(daily, (len(tickets), len(daily))).copy()
    singly[np.arange(len(tickets)), tickets] = 0.0
    choices = np.vstack([daily, other, singly])
    _, kept = np.unique(choices, axis=0, return_index=True)
    return choices[np.sort(kept)]  # row zero stays the daily order


def projected(orders, book, scene, reference_end):
    """Two-session terminal wealth, in USD, at the attainable recourse trades."""
    spot = scene.p1[0]
    rate = scene.half + EQUITY_SLIPPAGE
    first_fee = abs(orders) @ (spot * rate) + commission(orders)
    after_trade = book.cash - max(0.0, -book.cash) * scene.first_rate - orders @ spot - first_fee
    cash = after_trade - scene.second_rate * np.maximum(-after_trade, 0.0)
    held = book.held + orders
    wealth = cash[:, None] + book.receivable - book.origin + held @ scene.p2.T - scene.liability
    # Limit temporary arrays when the menu contains one deviation per underlying.
    reachable = np.empty((len(orders), len(scene.p2)), bool)
    for i in range(0, len(orders), 12):
        region = slice(i, i + 12)
        gap = reference_end[None, :, :] - held[region, None, :]
        cap = scene.recourse.limit
        reachable[region] = np.all(abs(gap) <= cap, axis=-1)
        repair = np.clip(gap, -cap, cap)
        wealth[region] -= np.einsum("osa,sa->os", abs(repair), scene.p2 * rate) + commission(repair)
    return wealth, reachable


def entry_order(m, book, info, scene, budget, ref, daily, *, require_all):
    follow = match_daily_inventory(book, ref, daily, info[2])
    neutral = dict(stock="rejoin", overlay="close", infeasible=False, forecast_excess_usd=0.0)
    if not scene.allow_entry or not np.array_equal(book.held, ref.held):
        return follow, neutral
    choices = menu(m, book, info, daily)
    scale = BP / m.net_notional
    one_es, _ = scene.score(choices, book)
    current_shock = stress_values(book, ref, daily, info[0], info[3], scene.first_rate, choices, scale)[0]
    ref_first = ref.held + daily
    ref_end = ref_first + np.clip(
        scene.recourse.target - ref_first, -scene.recourse.limit, scene.recourse.limit
    )
    base = projected(daily[None, :], ref, scene, ref_end)[0][0]
    wealth, reachable = projected(choices, book, scene, ref_end)
    gap = (wealth - base) * scale
    es_excess = (top_mean(-wealth) - top_mean(-base)[0]) * scale
    mean = gap.mean(axis=1)
    minimum = gap.min(axis=1)
    feasible = (
        ((one_es - budget) * scale <= TOL)
        & (current_shock >= -TOL)
        & reachable.all(axis=1)
        & (es_excess <= TOL)
    )
    passed = feasible & (minimum >= -TOL) if require_all else feasible
    pick = 0
    if passed.any():
        tied = passed & (mean >= max(mean[passed]) - TOL)
        pick = np.argmin(np.where(tied, abs(choices - daily) @ info[0], np.inf))
    return choices[pick], dict(
        stock="entry" if pick else "daily",
        overlay="selected",
        infeasible=not passed.any(),
        forecast_excess_usd=one_es[pick] - budget,
        reviewed=1,
        options=len(choices) - 1,
        admissible_es=int(feasible[1:].sum()),
        admissible_all=int((feasible[1:] & (minimum[1:] >= -TOL)).sum()),
        proposed=int(pick != 0),
        worst_forecast_surplus_bp=minimum[pick],
        mean_forecast_surplus_bp=mean[pick],
        two_day_es_excess_bp=es_excess[pick],
    )


def realized(m, journal, trace):
    orders = {(k, method): order for k, method, order in trace}
    methods = journal.method.unique()
    held = {method: Account(m).held for method in methods}
    records = []
    for k in range(1, len(m.dates)):
        before = {method: np.array_equal(held[method], held["daily"]) for method in methods}
        for method in methods:
            held[method] = held[method] * m.splits[k] + orders[k, method] * m.tradeable[k]
        for method in methods:
            same = np.array_equal(held[method], held["daily"])
            records.append(
                dict(
                    k=k,
                    method=method,
                    opened=int(before[method] and not same),
                    repair_attempt=int(not before[method]),
                    matched=int(not before[method] and same),
                    still_different=int(not before[method] and not same),
                    aligned_at_close=same,
                )
            )
    return journal.merge(pd.DataFrame(records), on=["k", "method"], validate="one_to_one")


def panels(year):
    if year != 2022:
        for start, n, data, counts, size in books(year):
            yield (
                dict(year=year, start=start, names=n, size_rule=size, adv_band="high", cap_band="large"),
                data,
                counts,
            )
        return
    for start, adv, cap, n, data in registered(year, reconciled=True):
        if data is None:
            continue
        raw_lacked_history = not data.history_complete
        synchronize(start, data)
        data.block_unknown_capacity = raw_lacked_history or getattr(data, "block_unknown_capacity", False)
        unit = 100 * data.stock_mid.iloc[0].to_numpy()
        counts = np.maximum(1, np.floor(5e6 / n / unit + 0.5))
        yield (
            dict(year=year, start=start, names=n, size_rule="fixed_total", adv_band=adv, cap_band=cap),
            data,
            counts,
        )


def study(year):
    windows, logs, impacts = [], [], []
    if year == 2022:
        old = pd.read_csv(HERE / "us_paired_style_synchronized_windows.csv.gz")
    else:
        old = pd.read_csv(HERE / f"us_long_{year}_preclose_windows.csv.gz").query("boundary=='existing_mark'")
    controls = old.query("method=='daily'").copy()
    for meta, z, counts in panels(year):
        m = RecoveryMarket(z, counts)
        w, j, trace = replay(
            m,
            "preclose",
            True,
            not m.has_history,
            additional={rule: partial(entry_order, require_all=rule == "rejoin_all") for rule in RULES},
            method_budgets=dict.fromkeys(("daily", *RULES), 0),
            rejoin_methods=RULES,
        )
        check = controls
        for key in set(meta) & set(controls):
            check = check[check[key].eq(meta[key])]
        assert len(check) == 1, (meta, len(check))
        daily = w[w.method == "daily"].iloc[0]
        for col in ["daily_pnl_bp", "daily_tickets", "nominal_usd", "funding_bp"]:
            np.testing.assert_allclose(daily[col], check[col].iloc[0], atol=1e-7)
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        j = realized(m, j, trace)
        for col in ["reviewed", "options", "admissible_es", "admissible_all", "proposed"]:
            if col not in j:
                j[col] = 0.0
        for col in [
            "reviewed",
            "options",
            "admissible_es",
            "admissible_all",
            "proposed",
            "opened",
            "repair_attempt",
            "matched",
            "still_different",
        ]:
            w[col] = w.method.map(j.groupby("method")[col].sum())
        w["end_divergent"] = w.method.map(~j.groupby("method").aligned_at_close.last())
        assert (w.opened - w.matched == w.end_divergent).all()
        for rule in RULES:
            t = j[j.method.eq(rule) & j.proposed.eq(1)]
            if t.empty:
                continue
            assert (t.two_day_es_excess_bp <= TOL).all()
            if rule == "rejoin_all":
                assert (t.worst_forecast_surplus_bp >= -TOL).all()
        impact = price_orders(m, z, w, {(k, method): q for k, method, q in trace})
        impacts.append(impact.assign(**meta))
        windows.append(w.assign(**meta, terminal=str(m.dates[-1].date()), fallback=not m.has_history))
        logs.append(j.assign(**meta))
    for rows, tag in [(windows, "windows"), (logs, "orders"), (impacts, "impact")]:
        pd.concat(rows, ignore_index=True).to_csv(
            HERE / f"us_reentry_{year}_{tag}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
        )
    print(year, len(windows), "fixed books", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=[2020, 2022, 2025])
    for y in parser.parse_args().years:
        study(y)
