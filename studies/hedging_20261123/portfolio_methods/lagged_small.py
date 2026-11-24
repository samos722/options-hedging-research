"""Registered next-close low-turnover test, with fixed random and absolute-beta assignments."""
import numpy as np
import pandas as pd

from portfolio_methods import anniversary as ann
from portfolio_methods import lagged_execution as engine
import split_policy as sp
from portfolio_methods import systematic_allocation as syst


def run(part):
    data = engine.load_part(part)
    wins, labels = data["windows"], data["labels"]
    start = data["dm"][:, 0]
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"cal_{part}.npz") as cal_data:
        cidx, rc, first, cal = (cal_data[key] for key in ("cidx", "Rc", "first", "cal"))
    reference = {}
    errors = {}
    results = {}
    files = {"random": f"anniv_{part}_small.npz", "beta": f"beta_{part}_small.npz"}
    for rule, name in files.items():
        with np.load(ann.CACHE/name) as z:
            assert np.array_equal(labels, z["wins"].astype(str))
            reference[rule] = {key: z[key] for key in ("V", "Vx", "Tr", "cost_saved", "cost_daily",
                                                        "cost_policy", "fees_saved", "impact_saved", "gross_diff", "Tr_daily")}
        errors[rule] = {}
        results[rule] = []
    group = "small"
    adv = data["paths"]["adv"][:, 0]
    for j,(idx, phase) in enumerate(sp.stock_draws(wins, labels, adv, group)):
        cohort = np.flatnonzero(wins == labels[j])
        earliest = start[cohort].min()
        cutoff = np.searchsorted(cal, earliest)
        lo = max(0, cutoff - 60)
        assert cal[cutoff] == earliest and cal[cutoff-1] < earliest
        beta_slow, _ = syst.allocation(rc, first, cidx[idx], lo, cutoff)
        random_slow = np.zeros_like(idx, bool)
        random_slow[:, :50] = True
        for rule, slow in (("random", random_slow), ("beta", beta_slow)):
            phases = np.where(slow, phase, sp.DAILY)
            same, lagged = data["same"], data["lagged"]
            prior = sp.aggregate(same[idx,phases], same[idx,sp.DAILY])
            for key, official in reference[rule].items():
                err = np.max(np.abs(prior[key]-official[j]))
                if err > 1e-7:
                    raise ValueError(f"Failed archived same-close control for {part}, {rule}, {labels[j]}, {key}: {err}")
                errors[rule][key] = max(err, errors[rule].get(key, 0.0))
            cash = sp.aggregate(lagged[idx, phases], lagged[idx, sp.DAILY])
            np.testing.assert_allclose(cash["V"], cash["cost_saved"] + cash["gross_diff"], atol=1e-10, rtol=0)
            cash["tracking_error"] = data["tracking"][idx, phases].mean(axis=1)
            cash["daily_tracking_error"] = data["tracking"][idx, sp.DAILY].mean(axis=1)
            cash["same_tracking_error"] = data["same_tracking"][idx, phases].mean(axis=1)
            cash["same_daily_tracking_error"] = data["same_tracking"][idx, sp.DAILY].mean(axis=1)
            lag_diag = data["diagnostics"][idx, phases]
            same_diag = data["same_diagnostics"][idx, phases]
            cash["blocked_open_attempts"] = lag_diag[:, :, engine.BLOCKED_OPEN].mean(1)
            cash["same_blocked_open_attempts"] = same_diag[:, :, engine.BLOCKED_OPEN].mean(1)
            cash["open_names_at_end"] = (lag_diag[:, :, engine.END_HOLDING] != 0).sum(1)
            cash["same_open_names_at_end"] = (same_diag[:, :, engine.END_HOLDING] != 0).sum(1)
            cash["name_trades_per_book"] = cash["Tr"] * idx.shape[1]
            cash["daily_name_trades_per_book"] = cash["Tr_daily"] * idx.shape[1]
            results[rule].append(cash)
    rows = []
    full = {rule: {key: np.stack([m[key] for m in monthly]) for key in monthly[0]}
            for rule, monthly in results.items()}
    for rule, saved in full.items():
        np.savez_compressed(ann.CACHE/f"lagged_{part}_small_{rule}.npz", wins=labels, **saved)
        for scope, keep in ann.scopes(part, labels):
            budget = data["budgets"][scope]
            row = sp.summarize(group, part, 0, scope, {k: v[keep] for k,v in saved.items()}, labels[keep], budget)
            row.update(rule=rule, same_ES=sp.tail_mean(reference[rule]["V"][keep]),
                       same_ESx=sp.tail_mean(reference[rule]["Vx"][keep]), same_mean_V=reference[rule]["V"][keep].mean(),
                       same_mean_Tr=reference[rule]["Tr"][keep].mean(), max_same_check_error=max(errors[rule].values()),
                       ES_change_vs_random=row["ES"]-sp.tail_mean(full["random"]["V"][keep]),
                       ESx_change_vs_random=row["ESx"]-sp.tail_mean(full["random"]["Vx"][keep]))
            rows.append(row)
            print(part, rule, scope, row["ES"], row.get("L12_incl",""), flush=True)
    return rows


def main():
    rows = []
    for part in sp.PARTS:
        rows.extend(run(part))
    pd.DataFrame(rows).to_csv(sp.HERE/"lagged_small.csv", index=False)


if __name__ == "__main__":
    main()
