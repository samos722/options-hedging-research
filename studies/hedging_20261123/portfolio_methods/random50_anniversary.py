"""Matched random-50 replay for the registered one-calendar-year sensitivity."""
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
import split_policy as sp
from portfolio_methods.sector_policy import legacy_budget_draws

HERE = Path(__file__).resolve().parents[1]
SEEDS = {"h1617": 2361, "early": 2362, "late": 2363, "h1315": 2364}


def books(part, windows, labels, size=50, period=5):
    rng = np.random.default_rng(SEEDS[part])
    for j, cohort in enumerate(labels):
        pool = np.flatnonzero(windows == cohort)
        selected = pool[np.argsort(rng.random((500, len(pool))), axis=1)[:, :size]]
        phases = np.random.default_rng([9000, period, j]).integers(0, period, size=selected.shape)
        yield selected, phases[:200]


def run(part, budgets):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as z:
        windows = z["window"].astype(str)
        archived_cost = z["c0"].astype(float) * 1e4
        paths = {k: z[k] for k in sp.PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz") as z:
        dm = z["dm"]
    labels = np.unique(windows)
    draws = list(books(part, windows, labels))
    anchors = ([ids for ids, _ in draws] if part == "h1315"
               else list(legacy_budget_draws(part, windows, labels)))
    old_anchor = np.array([archived_cost[ids].mean() for ids in anchors])
    np.testing.assert_allclose(old_anchor.mean(), cr.budgets()[part], rtol=1e-12)
    prior = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS))
    oldlife = paths["mask"].sum(1).astype(int)
    old_stats = []
    max_error = {k: 0.0 for k in ("V", "Vx", "Tr", "daily_Tr", "daily_C0")}
    with np.load(sp.P3 / "final_book328" / f"{part}_50_N5_H0.05_k0.npz") as old, np.load(
            sp.P3 / "final_book308" / f"book_{part}_50.npz") as daily:
        assert np.array_equal(labels, old["wins"].astype(str)) and np.array_equal(labels, daily["wins"].astype(str))
        for j, (all_names, phases) in enumerate(draws):
            idx = all_names[:200]
            stats = sp.aggregate(prior[idx, phases], prior[idx, sp.DAILY])
            for k in ("V", "Vx", "Tr"):
                max_error[k] = max(max_error[k], np.abs(stats[k] - old[k][j]).max())
            old_stats.append(stats)
            all_daily = prior[all_names, sp.DAILY].mean(1)
            comparisons = {"daily_Tr": (all_daily[:, sp.TRADES], daily["Tr|每日对冲"][j]),
                           "daily_C0": (all_daily[:, sp.FEES] + all_daily[:, sp.IMPACT], daily["C0|每日对冲"][j])}
            for k, (x, y) in comparisons.items():
                max_error[k] = max(max_error[k], np.abs(x - y).max())
    assert max(max_error.values()) < 0.0001, (part, max_error)

    dates = av.date_table(dm)
    paths["delta"], paths["roll"], paths["mask"], status, blocked, delay = av.prepare(
        paths["S"], paths["sd"], paths["lim"], dm, oldlife, *dates)
    av.verify_delta(paths, dm, oldlife, dates)
    av.verify_exit(dm, paths["lim"], oldlife, dates, paths["mask"], paths["roll"], status, delay)
    actual = sp.contract_results(*(paths[k] for k in sp.PATH_FIELDS))
    daily_cost = actual[:, sp.DAILY, sp.FEES] + actual[:, sp.DAILY, sp.IMPACT]
    new_anchor = np.array([daily_cost[ids].mean() for ids in anchors])
    openpos = av.open_positions(paths["delta"], paths["mask"], paths["lim"], paths["mk"], paths["roll"], status)
    ratio = paths["mask"].sum(1) / oldlife
    new_stats, picked_costs = [], []
    for all_names, phases in draws:
        idx = all_names[:200]
        selected, daily = actual[idx, phases], actual[idx, sp.DAILY]
        results = sp.aggregate(selected, daily)
        results["Tr_old_life"] = (selected[:, :, sp.TRADES] * ratio[idx]).mean(1)
        results["daily_Tr_old_life"] = (daily[:, :, sp.TRADES] * ratio[idx]).mean(1)
        results["open_names"] = (openpos[idx, phases] != 0).sum(1)
        results["daily_open_names"] = (openpos[idx, sp.DAILY] != 0).sum(1)
        results["unsettled_names"] = (status[idx] != 0).sum(1)
        new_stats.append(results)
        all_daily = actual[all_names, sp.DAILY]
        picked_costs.append((all_daily[:, :, sp.FEES] + all_daily[:, :, sp.IMPACT]).mean(1))
    old = {k: np.stack([s[k] for s in old_stats]) for k in old_stats[0]}
    new = {k: np.stack([s[k] for s in new_stats]) for k in new_stats[0]}
    np.testing.assert_allclose(new["V"], new["gross_diff"] + new["cost_saved"], atol=1e-10)
    results = []
    for scope, keep in av.scopes(part, labels):
        budget = budgets.loc[(part, scope)]
        np.testing.assert_allclose(np.asarray(picked_costs)[keep].mean(), budget.draws308_new, rtol=1e-12)
        np.testing.assert_allclose(new_anchor[keep].mean(), budget.budget, rtol=1e-12)
        scoped = {k: v[keep] for k, v in new.items()}
        row = sp.summarize("r50", part, 0, scope, scoped, labels[keep], budget.budget)
        row["old_V"] = old["V"][keep].mean()
        row["old_ES"] = cr.tail(old["V"][keep])
        row["old_ESx"] = cr.tail(old["Vx"][keep])
        row["archived_budget"] = budget.archived_full_budget
        row["budget_source"] = budget.estimate
        row["archived_budget_pass"] = min(row["mean_V"], row["mean_Vx"]) >= 0 and min(row["ES"], row["ESx"]) >= -budget.archived_full_budget
        if part in cr.STRESS:
            row["archived_budget_L12_incl"], row["archived_budget_L12_joint"] = av.block12(labels[keep], scoped, budget.archived_full_budget)
            av.independently_check_stress(scoped, labels[keep], budget.budget, row)
        row.update({"old_max_error_" + k: err for k, err in max_error.items()})
        results.append(row)
        print(part, scope, {k: round(row[k], 5) for k in ("mean_V", "ES", "ESx", "budget", "mean_Tr")}, flush=True)
    return results


def main():
    budgets = pd.read_csv(HERE / "anniversary_budgets.csv").set_index(["part", "scope"])
    rows = [row for part in sp.PARTS for row in run(part, budgets)]
    pd.DataFrame(rows).to_csv(HERE / "random50_anniversary.csv", index=False)


if __name__ == "__main__":
    main()
