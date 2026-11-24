"""Rank matched next-close orders and replay the two additional random-book comparators."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
from portfolio_methods import dual_objectives as dual
from portfolio_methods import lagged_execution as engine
from portfolio_methods import random50_anniversary as r50
import split_policy as sp


HERE = Path(__file__).resolve().parents[1]
RANDOM = HERE / "lagged_random_comparators.csv"


def refresh(part, same_reference, lag_budgets):
    data = engine.load_part(part)
    inputs = [data["paths"][k] for k in sp.PATH_FIELDS]
    labels = data["labels"]
    summaries = []
    for names, period in [(100, 5), (50, 7)]:
        if period == 5:
            same = data["same"]
            lagged, tracking = data["lagged"], data["tracking"]
            diagnostics = data["diagnostics"]
        else:
            same, _, _ = engine.contract_results(*inputs, lagged=False, period=period)
            lagged, tracking, diagnostics = engine.contract_results(*inputs, lagged=True, period=period)
        reference = sp.contract_results(*inputs, period)
        np.testing.assert_allclose(same, reference, atol=1e-7, rtol=0)
        same_error = float(np.max(np.abs(same - reference)))
        np.testing.assert_allclose(lagged[:, period], data["lagged"][:, sp.DAILY], atol=1e-12, rtol=0)
        first_fills = diagnostics[:, :, engine.FIRST_FILL]
        assert np.all((first_fills == -1) | (first_fills > 0)) and np.all(first_fills == first_fills[:, :1])
        rows = []
        for members, phases in r50.books(part, data["windows"], labels, names, period):
            idx = members[:200]
            live = sp.aggregate(lagged[idx, phases], lagged[idx, period])
            paired = sp.aggregate(same[idx, phases], same[idx, period])
            for key, value in paired.items():
                live["same_" + key] = value
            live["tracking_error"] = tracking[idx, phases].mean(1)
            live["daily_tracking_error"] = tracking[idx, period].mean(1)
            live["open_names_at_end"] = (diagnostics[idx, phases, engine.END_HOLDING] != 0).sum(1)
            rows.append(live)
        saved = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
        np.testing.assert_allclose(saved["V"], saved["cost_saved"] + saved["gross_diff"], atol=1e-10, rtol=0)
        group, rule = f"r{names}", f"N{period}"
        np.savez_compressed(av.CACHE / f"lagged_{part}_{group}_{rule}.npz", wins=labels, **saved)
        for scope, keep in av.scopes(part, labels):
            scoped = {k: value[keep] for k, value in saved.items()}
            budget = data["budgets"][scope]
            expected = same_reference.loc[(group, rule, part, scope)]
            np.testing.assert_allclose(budget, lag_budgets.loc[(part, scope)], atol=1e-10, rtol=0)
            for key in paired:
                np.testing.assert_allclose(scoped["same_" + key].mean(), expected["mean_" + key], atol=1e-9, rtol=0)
            np.testing.assert_allclose([cr.tail(scoped["same_V"]), cr.tail(scoped["same_Vx"])],
                                       [expected.ES, expected.ESx], atol=1e-9, rtol=0)
            row = sp.summarize(group, part, 0, scope, scoped, labels[keep], budget)
            row.update(rule=rule, same_ES=expected.ES, same_ESx=expected.ESx,
                       max_same_contract_error=same_error, old_archive_net_error_bp=expected.old_max_error_V,
                       old_archive_ex_event_error_bp=expected.old_max_error_Vx,
                       old_archive_trade_count_error=expected.old_max_error_Tr)
            if part in cr.STRESS:
                av.independently_check_stress(scoped, labels[keep], budget, row)
            summaries.append(row)
        print(part, group, rule, "paired controls matched", flush=True)
    return summaries


def refresh_comparators():
    same = pd.read_csv(dual.EXTRA).set_index(["group", "rule", "part", "scope"])
    budgets = pd.read_csv(HERE / "lagged_execution.csv").set_index(["part", "scope"]).budget
    records = [row for part in sp.PARTS for row in refresh(part, same, budgets)]
    pd.DataFrame(records).to_csv(RANDOM, index=False)


def period_inputs():
    random = pd.read_csv(HERE / "lagged_small.csv").query("rule == 'random'").assign(rule="split")
    tables = [pd.read_csv(HERE / "lagged_execution.csv").assign(rule="N5"),
              pd.read_csv(RANDOM), random, pd.read_csv(HERE / "lagged_sectors.csv"),
              pd.read_csv(HERE / "lagged_styles.csv")]
    gpath = HERE / "lagged_random100.csv"
    audit_path = HERE / "lagged_random100_causality.csv"
    if gpath.exists() and audit_path.exists():
        audit = pd.read_csv(audit_path)
        valid_timing = (audit.different_requests.eq(0) & audit.different_selections.eq(0)
                        & audit.changed_actual_fills.gt(0) & audit.greedy_selected.gt(0))
        if audit.empty or not valid_timing.all():
            raise ValueError("Random-100 aggregate exposure rule failed the archived order timing check")
        tables.append(pd.read_csv(gpath).assign(group="r100", rule="final"))
    inputs = pd.concat(tables, ignore_index=True)
    if inputs.duplicated(["group", "rule", "part", "scope"]).any() or inputs.k.ne(0).any():
        raise ValueError("Duplicate candidate or unexpected phase")
    for _, peers in inputs.groupby(["group", "part", "scope"]):
        for key in ["budget", "cohorts", "books", "mean_cost_daily", "mean_Tr_daily"]:
            np.testing.assert_allclose(peers[key], peers[key].iloc[0], rtol=1e-8, atol=1e-8)
    return inputs


def evaluate():
    expected = pd.read_csv(HERE / "dual_objectives.csv").set_index(["group", "rule"])
    inputs = period_inputs()
    by_rule = inputs.groupby(["group", "rule"], sort=False)
    pairs = set(by_rule.groups)
    scheduled = {item for item in expected.index if item[1] != "daily"}
    if scheduled - pairs - {("r100", "final")} or pairs - scheduled:
        raise ValueError(f"Unexpected rule coverage {scheduled ^ pairs}")
    records = []
    for (group, rule), data in by_rule:
        scored = dual.score(data)
        scored["lagged_eligible"] = scored.pop("anniversary_eligible")
        records.append(dict(group=group, rule=rule, availability="verified", **scored))
    for group in cr.TYPES:
        row = dual.baseline(group)
        row.pop("anniversary_eligible")
        row = {k:v for k,v in row.items() if not k.startswith("legacy_")}
        records.append(dict(row, lagged_eligible=True, availability="baseline"))
    if ("r100", "final") not in pairs:
        records.append(dict(group="r100", rule="final", availability="pending_verification", lagged_eligible=False))
    output = []
    observed = pd.DataFrame(records)
    for group in cr.TYPES:
        pool = observed[observed.group.eq(group)].copy()
        verified = pool.availability.ne("pending_verification")
        preferred = (pool.rule.ne("daily") & pool.lagged_eligible & pool.reserve20.eq(True)).any()
        pool["ranking_eligible"] = pool.lagged_eligible & (pool.reserve20.eq(True) if preferred else True)
        pool["tested_including_daily"] = int(verified.sum())
        pool["gate_eligible_including_daily"] = int(pool.lagged_eligible.sum())
        pool["ranked_including_daily"] = int(pool.ranking_eligible.sum())
        for name, key in [("cost_score_bp", "cost_rank"), ("net_score_bp", "net_rank")]:
            pool[key] = pool[name].where(pool.ranking_eligible).rank(method="min", ascending=False).astype("Int64")
        for name in ("cost_score_bp", "net_score_bp", "gate_full", "gate_trim", "reserve20", "cost_rank", "net_rank"):
            pool["same_close_" + name] = [expected.loc[(group, rule), name] for rule in pool.rule]
        output.append(pool)
    return pd.concat(output, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-comparators", action="store_true")
    args = parser.parse_args()
    if args.refresh_comparators:
        refresh_comparators()
    result = evaluate()
    result.to_csv(HERE / "lagged_dual_objectives.csv", index=False)
    print(result.loc[result.net_rank.eq(1) | result.cost_rank.eq(1),
                     ["group", "rule", "cost_score_bp", "net_score_bp", "cost_rank", "net_rank"]].to_string(index=False))
