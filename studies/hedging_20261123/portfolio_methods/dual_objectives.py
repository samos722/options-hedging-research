"""Rank matched anniversary same-close hedges using the two registered objectives."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
from portfolio_methods import random50_anniversary as r50
import split_policy as sp


HERE = Path(__file__).resolve().parents[1]
EXTRA = HERE / "dual_random_comparators.csv"
BASELINE = "daily"
STRESS = ("h1315", "late")
LABELS = {"h1617", "early", *STRESS}


def paired_comparators(part, budgets):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as z:
        windows = z["window"].astype(str)
        old = {k: z[k] for k in sp.PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz") as z:
        dm = z["dm"]
    labels = np.unique(windows)
    life = old["mask"].sum(1).astype(int)
    dates = av.date_table(dm)
    new = old.copy()
    new["delta"], new["roll"], new["mask"], status, _, delay = av.prepare(
        old["S"], old["sd"], old["lim"], dm, life, *dates)
    av.verify_delta(new, dm, life, dates)
    av.verify_exit(dm, new["lim"], life, dates, new["mask"], new["roll"], status, delay)
    summaries = []
    for names, period in [(100, 5), (50, 7)]:
        archived = sp.P3 / "final_book328" / f"{part}_{names}_N{period}_H0.05_k0.npz"
        old_paths = sp.contract_results(*(old[k] for k in sp.PATH_FIELDS), period)
        new_paths = sp.contract_results(*(new[k] for k in sp.PATH_FIELDS), period)
        by_month = []
        errors = {key: 0.0 for key in ("V", "Vx", "Tr")}
        with np.load(archived) as control:
            np.testing.assert_array_equal(control["wins"].astype(str), labels)
            for j, (indices, ph) in enumerate(r50.books(part, windows, labels, names, period)):
                idx = indices[:200]
                replay = sp.aggregate(old_paths[idx, ph], old_paths[idx, period])
                for key, value in errors.items():
                    errors[key] = max(value, float(np.max(np.abs(replay[key] - control[key][j]))))
                by_month.append(sp.aggregate(new_paths[idx, ph], new_paths[idx, period]))
        if max(errors.values()) >= 1e-4:
            raise ValueError(f"Original replay mismatch {names} {period} {part} {errors}")
        results = {key: np.stack([r[key] for r in by_month]) for key in by_month[0]}
        np.testing.assert_allclose(results["V"], results["cost_saved"] + results["gross_diff"], atol=1e-10)
        for scope, keep in av.scopes(part, labels):
            scoped = {k: v[keep] for k, v in results.items()}
            budget = budgets.loc[(part, scope), "budget"]
            row = sp.summarize(f"r{names}", part, 0, scope, scoped, labels[keep], budget)
            if part in STRESS:
                av.independently_check_stress(scoped, labels[keep], budget, row)
            row.update(rule=f"N{period}", **{f"old_max_error_{k}": v for k, v in errors.items()})
            summaries.append(row)
        print("Matched original", part, names, period, errors, flush=True)
    return summaries


def refresh_comparators():
    budgets = pd.read_csv(HERE / "anniversary_budgets.csv").set_index(["part", "scope"])
    rows = [r for part in sp.PARTS for r in paired_comparators(part, budgets)]
    pd.DataFrame(rows).to_csv(EXTRA, index=False)


def read_metrics():
    final = pd.concat([pd.read_csv(HERE / f"random100_new_{p}.csv") for p in sp.PARTS])
    tables = [final.assign(group="r100", rule="final"),
              pd.read_csv(HERE / "random50_anniversary.csv").assign(rule="N5"),
              pd.read_csv(EXTRA), pd.read_csv(HERE / "sector_anniversary.csv"),
              pd.read_csv(HERE / "anniversary_summary.csv").assign(rule="split"),
              pd.read_csv(HERE / "anniversary_styles_summary.csv")]
    df = pd.concat(tables, ignore_index=True)
    if df.duplicated(["group", "rule", "part", "scope"]).any():
        raise ValueError("Duplicate candidate period")
    if df.k.ne(0).any() or set(df.group) != set(cr.TYPES):
        raise ValueError("Candidate population or seeds do not match the registration")
    for _, peers in df.groupby(["group", "part", "scope"]):
        for name in ["budget", "cohorts", "books", "mean_cost_daily", "mean_Tr_daily"]:
            np.testing.assert_allclose(peers[name], peers[name].iloc[0], rtol=1e-7, atol=1e-7)
    return df


def score(df):
    df = df.set_index(["part", "scope"])
    expected = {(p, "full") for p in LABELS} | {("late", "trim")}
    if set(df.index) != expected or not df.index.is_unique:
        raise ValueError("Every candidate needs four original periods and late-period truncation")
    first = df.loc["h1617", "full"]
    second = df.loc["early", "full"]
    result = dict(cost_score_bp=(first.mean_cost_saved + second.mean_cost_saved) / 2,
                  net_score_bp=(first.mean_V + second.mean_Vx) / 2)
    np.testing.assert_allclose(df.mean_cost_saved, df.mean_cost_daily - df.mean_cost_policy, atol=1e-7)
    for scope in ("full", "trim"):
        periods = df.loc[[(p, scope if p == "late" else "full") for p in sp.PARTS]]
        stress = periods.loc[[("h1315", "full"), ("late", scope)]]
        point = np.minimum(periods.mean_V, periods.mean_Vx).ge(0) & np.minimum(periods.ES, periods.ESx).ge(-periods.budget)
        incl = stress.L12_incl.min()
        joint = stress.L12_joint.min()
        reserve = (1 + np.minimum(stress.ES, stress.ESx) / stress.budget).min()
        if not np.isfinite(stress[["L12_incl", "L12_joint", "budget", "ES", "ESx"]]).all().all():
            raise ValueError("Missing risk inputs")
        result.update({f"point_pass_{scope}": point.all(), f"L12_incl_{scope}": incl,
                       f"L12_joint_{scope}": joint, f"reserve_{scope}": reserve,
                       f"gate_{scope}": point.all() and incl >= .90})
    result["anniversary_eligible"] = result["gate_full"] and result["gate_trim"]
    result["reserve20"] = min(result["reserve_full"], result["reserve_trim"]) >= .20
    return result


def old_results():
    base = pd.read_csv(HERE / "candidate_checks.csv")
    out = {(r.group, r.rule, r.scope): (r.pass_L12_incl, r.L12_incl) for r in base.itertuples()}
    for file in ("sector_summary.csv", "split_phases.csv"):
        d = pd.read_csv(HERE / file)
        for group, rows in d.groupby("group"):
            for scope in ("full", "trim"):
                shared = (rows.scope == "full") & (rows.part != "late")
                late = (rows.scope == scope) & (rows.part == "late")
                view = rows[shared | late]
                minimum = view.loc[view.part.isin(STRESS), "L12_incl"].min()
                passes = view.point_pass.all() and view.mean_cost_saved.gt(0).all() and minimum >= .90
                out[group, "split", scope] = passes, minimum
    return out


def baseline(group):
    row = dict(group=group, rule=BASELINE, cost_score_bp=0., net_score_bp=0., reserve20=True,
               anniversary_eligible=True)
    for scope in ("full", "trim"):
        row.update({f"point_pass_{scope}": True, f"L12_incl_{scope}": 1., f"L12_joint_{scope}": 1.,
                    f"reserve_{scope}": 1., f"gate_{scope}": True, f"legacy_gate_{scope}": True,
                    f"legacy_L12_incl_{scope}": 1.})
    return row


def evaluate():
    legacy = old_results()
    rows = []
    for (group, rule), periods in read_metrics().groupby(["group", "rule"], sort=False):
        row = dict(group=group, rule=rule, **score(periods))
        for scope in ("full", "trim"):
            row[f"legacy_gate_{scope}"], row[f"legacy_L12_incl_{scope}"] = legacy[group, rule, scope]
        rows.append(row)
    observed = pd.DataFrame(rows)
    all_rows = []
    for group in cr.TYPES:
        group_rows = observed[observed.group == group]
        pool = pd.concat([group_rows, pd.DataFrame([baseline(group)])], ignore_index=True)
        preferred = (group_rows.anniversary_eligible & group_rows.reserve20).any()
        pool["ranking_eligible"] = pool.anniversary_eligible & (pool.reserve20 if preferred else True)
        pool["tested_including_daily"] = len(pool)
        pool["gate_eligible_including_daily"] = int(pool.anniversary_eligible.sum())
        pool["ranked_including_daily"] = int(pool.ranking_eligible.sum())
        for column, key in [("cost_score_bp", "cost_rank"), ("net_score_bp", "net_rank")]:
            pool[key] = pool[column].where(pool.ranking_eligible).rank(method="min", ascending=False).astype("Int64")
        all_rows.append(pool)
    return pd.concat(all_rows, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-comparators", action="store_true")
    args = parser.parse_args()
    if args.refresh_comparators:
        refresh_comparators()
    result = evaluate()
    result.to_csv(HERE / "dual_objectives.csv", index=False)
    print(result.loc[result.cost_rank.eq(1) | result.net_rank.eq(1),
                     ["group", "rule", "cost_score_bp", "net_score_bp", "cost_rank", "net_rank"]].to_string(index=False))
