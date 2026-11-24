"""Next-close risk and costs on six exact step-322 designs and both frozen k=0 policies."""
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np
import pandas as pd

from portfolio_methods import anniversary as ann
from portfolio_methods import calendar_risk as cr
from portfolio_methods import lagged_execution as eng
from portfolio_methods import sector_anniversary as sa
from portfolio_methods import sector_policy as sec
import split_policy as sp

RULES = ("N5", "split")


def run(part, common):
    data = eng.load_part(part)
    wins, labels = data["windows"], data["labels"]
    feats = pd.read_csv(sp.P3 / f"final_book314/feats_{part}.csv", dtype={"window": str, "code": str})
    assert np.array_equal(feats.window, wins)
    with np.load(sp.P3/("final_book292" if part=="h1315" else "final_book283")/f"cal_{part}.npz") as z:
        assert np.array_equal(np.unique(feats.code)[z["cidx"]], feats.code)
    sector = feats.ind.to_numpy()
    rng = np.random.default_rng(sec.SEEDS[part])
    reference, results, errors = {}, {}, {}
    for group, _ in sec.GROUPS:
        for rule in RULES:
            key = (group, rule)
            with np.load(ann.CACHE/f"anniv_{part}_{group}_{rule}.npz") as z:
                assert np.array_equal(labels, z["wins"].astype(str))
                reference[key] = {k: z[k] for k in z.files if k != "wins"}
            results[key] = []
            errors[key] = {}
    lag, same = data["lagged"], data["same"]
    relative_life = data["paths"]["mask"].sum(1) / (data["dm"] > 0).sum(1)
    for j, w in enumerate(labels):
        members = sec.draw_books(rng, np.flatnonzero(wins == w), sector)
        for di, (idx,(group,_)) in enumerate(zip(members,sec.GROUPS)):
            slow, all_ph = sec.allocation(idx.shape, di, j, 0)
            lag_daily, same_daily = lag[idx,sp.DAILY], same[idx,sp.DAILY]
            for rule, ph in (("N5", all_ph), ("split", np.where(slow,all_ph,sp.DAILY))):
                key = (group, rule)
                baseline = sp.aggregate(same[idx,ph], same_daily)
                m = sp.aggregate(lag[idx,ph], lag_daily)
                np.testing.assert_allclose(m["V"],m["cost_saved"]+m["gross_diff"],rtol=0,atol=1e-10)
                for stats, source, diag in ((baseline,same,data["same_diagnostics"]), (m,lag,data["diagnostics"])):
                    stats["open_names"] = (diag[idx,ph,eng.END_HOLDING] != 0).sum(1)
                    stats["daily_open_names"] = (diag[idx,sp.DAILY,eng.END_HOLDING] != 0).sum(1)
                    stats["unsettled_names"] = (data["status"][idx] != 0).sum(1)
                    stats["Tr_old_life"] = (source[idx,ph,sp.TRADES]*relative_life[idx]).mean(1)
                    stats["daily_Tr_old_life"] = (source[idx,sp.DAILY,sp.TRADES]*relative_life[idx]).mean(1)
                for k, expected in reference[key].items():
                    err = np.max(np.abs(baseline[k] - expected[j]))
                    if err >= 1e-7:
                        raise ValueError(f"Archived same-close check failed: {part}, {w}, {group}, {rule}, {k}, {err}")
                    errors[key][k] = max(errors[key].get(k,0),err)
                m["tracking_error"] = data["tracking"][idx,ph].mean(1)
                m["daily_tracking_error"] = data["tracking"][idx,sp.DAILY].mean(1)
                m["same_tracking_error"] = data["same_tracking"][idx,ph].mean(1)
                m["blocked_open_attempts"] = data["diagnostics"][idx,ph,eng.BLOCKED_OPEN].mean(1)
                m["same_blocked_open_attempts"] = data["same_diagnostics"][idx,ph,eng.BLOCKED_OPEN].mean(1)
                m["name_trades_per_book"] = m["Tr"] * idx.shape[1]
                m["daily_name_trades_per_book"] = m["Tr_daily"] * idx.shape[1]
                results[key].append(m)
    rows = []
    adjusted = common.copy()
    for scope, budget in data["budgets"].items():
        adjusted.loc[(part,scope),"budget"] = budget
    for (group,rule), monthly in results.items():
        saved = {key: np.stack([r[key] for r in monthly]) for key in monthly[0]}
        np.savez_compressed(ann.CACHE/f"lagged_{part}_{group}_{rule}.npz",wins=labels,**saved)
        ref = reference[group,rule]
        for row in sa.summary_rows(part,group,rule,saved,labels,adjusted):
            scope = row["scope"]
            keep = dict(ann.scopes(part,labels))[scope]
            row.update(same_mean_V=ref["V"][keep].mean(),same_ES=cr.tail(ref["V"][keep]),
                       same_ESx=cr.tail(ref["Vx"][keep]),same_Tr=ref["Tr"][keep].mean(),
                       same_budget=common.loc[(part,scope),"budget"],
                       same_control_error=max(errors[group,rule].values()))
            rows.append(row)
        print(part, group, rule, flush=True)
    return rows


def check_scenario(row):
    with np.load(ann.CACHE/f"lagged_{row.part}_{row.group}_{row.rule}.npz") as z:
        labels=z["wins"].astype(str)
        keep = dict(ann.scopes(row.part,labels))[row.scope]
        saved = {k: z[k][keep] for k in ("V","Vx")}
    ann.independently_check_stress(saved, labels[keep], row.budget, row._asdict())


def main():
    out=sp.HERE/"lagged_sectors.csv"
    if sys.argv[1:] == ["--check-stress"]:
        rows=pd.read_csv(out)
        stress=rows[rows.part.isin(cr.STRESS)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check_scenario,stress.itertuples(index=False)))
        print("Directly expanded every 12-month pressure draw:",len(stress)*2000,flush=True)
        return
    if sys.argv[1:]:
        raise SystemExit("Optional flag: --check-stress")
    budgets=pd.read_csv(sp.HERE/"anniversary_budgets.csv").set_index(["part","scope"])
    rows=[]
    for part in sp.PARTS:
        rows.extend(run(part,budgets))
    pd.DataFrame(rows).to_csv(out,index=False)


if __name__ == "__main__":
    main()
