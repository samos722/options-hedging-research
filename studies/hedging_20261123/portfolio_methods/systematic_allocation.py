"""Test one registered, strictly pre-issuance allocation rule against the fixed k=0 split."""
import numpy as np
import pandas as pd
from numba import njit

from portfolio_methods import anniversary as ann
from portfolio_methods import calendar_risk as cr
from portfolio_methods import sector_policy as sec
from portfolio_methods import sector_anniversary as sa
import split_policy as sp

GROUPS = ("ind_equip", "small")


@njit
def beta_abs(rc, first, ids, lo, end):
    """End is exclusive. Pre-history is missing; from the first valid return halts carry zero."""
    scores = np.empty(ids.shape)
    for b in range(ids.shape[0]):
        factor = np.zeros(end - lo)
        counts = np.zeros(end - lo, dtype=np.int64)
        for i in ids[b]:
            for t in range(max(lo, first[i]), end):
                factor[t - lo] += rc[i, t]
                counts[t - lo] += 1
        for t in range(end - lo):
            if counts[t] > 0:
                factor[t] /= counts[t]
        for slot, i in enumerate(ids[b]):
            start = max(lo, first[i])
            n = end - start
            scores[b, slot] = np.inf
            if n < 20:
                continue
            mbar = factor[start-lo:].mean()
            ybar = 0.0
            for t in range(start, end):
                ybar += rc[i, t]
            ybar /= n
            cross = 0.0
            variance = 0.0
            for t in range(start, end):
                dx = factor[t - lo] - mbar
                cross += dx * (rc[i, t] - ybar)
                variance += dx * dx
            if variance > 0:
                scores[b, slot] = abs(cross / variance)
    return scores


def allocation(rc, first, ids, lo, cutoff):
    scores = beta_abs(rc, first, ids, lo, cutoff)
    priority = np.argsort(-scores, axis=1, kind="stable")
    slow = np.ones(ids.shape, dtype=bool)
    nfast = ids.shape[1] - ids.shape[1] // 2
    np.put_along_axis(slow, priority[:, :nfast], False, axis=1)
    assert np.all(slow.sum(1) == ids.shape[1] // 2)
    return slow, scores


def inputs(part):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"cal_{part}.npz") as z:
        first_day, ids, rc, first, cal = z["dm"][:, 0], z["cidx"], z["Rc"], z["first"], z["cal"]
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as z:
        adv = z["adv"][:, 0]
        windows = z["window"].astype(str)
    f = pd.read_csv(sp.P3 / f"final_book314/feats_{part}.csv", dtype={"code": str, "window": str})
    assert np.array_equal(windows, f.window)
    assert np.array_equal(np.unique(f.code)[ids], f.code)
    np.testing.assert_allclose(adv, f.adv, rtol=1e-6)
    assert np.isfinite(rc).all() and np.all(np.diff(cal) > 0)
    return windows, f.ind.to_numpy(), first_day, ids, rc, first, cal, adv


def run(part, budgets):
    windows, sectors, first_day, stock_ids, rc, first, cal, adv = inputs(part)
    labels = np.unique(windows)
    actual, _, _, _ = sa.new_outcomes(part, windows)
    rng = np.random.default_rng(sec.SEEDS[part])
    small_picks = sp.stock_draws(windows, labels, adv, "small")
    results = {group: [] for group in GROUPS}
    controls = {}
    errors = {}
    for group in GROUPS:
        suffix = group if group == "small" else group + "_split"
        with np.load(ann.CACHE / f"anniv_{part}_{suffix}.npz") as z:
            assert np.array_equal(z["wins"].astype(str), labels)
            controls[group] = {k: z[k] for k in z.files if k != "wins"}
        errors[group] = {}
    for j, label in enumerate(labels):
        members = np.flatnonzero(windows == label)
        date = int(first_day[members].min())
        cutoff = np.searchsorted(cal, date)
        lo = max(cutoff - 60, 0)
        assert cutoff > lo and cal[cutoff] == date and np.all(cal[lo:cutoff] < date)
        idx = sec.draw_books(rng, members, sectors)[4]
        baseline_slow, phases = sec.allocation(idx.shape, 4, j, 0)
        idx_small, ph_small = next(small_picks)
        baseline_small = np.zeros_like(idx_small, bool)
        baseline_small[:, :50] = True
        selections = ((idx, baseline_slow, phases), (idx_small, baseline_small, ph_small))
        for group, (idx, original_slow, ph) in zip(GROUPS, selections):
            daily = actual[idx, sp.DAILY]
            random_result = sp.aggregate(actual[idx, np.where(original_slow, ph, sp.DAILY)], daily)
            old = controls[group]
            for key, value in random_result.items():
                err = np.max(np.abs(value-old[key][j]))
                if err > 1e-8:
                    raise ValueError(f"Failed anniversary k=0 control {part} {group} {label}: {key} {err}")
                errors[group][key] = max(err, errors[group].get(key, 0.0))
            slow, scores = allocation(rc, first, stock_ids[idx], lo, cutoff)
            result = sp.aggregate(actual[idx, np.where(slow, ph, sp.DAILY)], daily)
            np.testing.assert_allclose(result["V"], result["cost_saved"]+result["gross_diff"], atol=1e-10, rtol=0)
            delayed = first_day[idx] > date
            result["delayed_start_names"] = delayed.sum(1)
            result["any_delayed_start"] = delayed.any(1)
            result["switched_names"] = (slow != original_slow).sum(1)
            result["invalid_beta"] = (~np.isfinite(scores)).sum(1)
            result["invalid_assigned_slow"] = ((~np.isfinite(scores)) & slow).sum(1)
            # Sum of annualised name-level trades: gross desk workload per book.
            result["name_trades_per_book"] = result["Tr"] * idx.shape[1]
            result["daily_name_trades_per_book"] = result["Tr_daily"] * idx.shape[1]
            results[group].append(result)
    rows = []
    for group, chunks in results.items():
        saved = {key: np.stack([c[key] for c in chunks]) for key in chunks[0]}
        np.savez_compressed(ann.CACHE / f"beta_{part}_{group}.npz", wins=labels, **saved)
        random = controls[group]
        for scope, keep in ann.scopes(part, labels):
            budget = budgets.loc[(part, scope), "budget"]
            one = {k: v[keep] for k,v in saved.items()}
            old = {k: v[keep] for k,v in random.items()}
            row = sp.summarize(group, part, 0, scope, one, labels[keep], budget)
            for key, array in (("V",old["V"]),("Vx",old["Vx"])):
                row["random_mean_"+key] = array.mean()
            row.update(random_ES=cr.tail(old["V"]), random_ESx=cr.tail(old["Vx"]), random_Tr=old["Tr"].mean(),
                       paired_mean_V=(one["V"]-old["V"]).mean(), paired_mean_Vx=(one["Vx"]-old["Vx"]).mean(),
                       random_check_V=errors[group]["V"], random_check_Vx=errors[group]["Vx"],
                       random_check_Tr=errors[group]["Tr"], random_check_max=max(errors[group].values()),
                       max_invalid_per_book=one["invalid_beta"].max(), max_invalid_slow_per_book=one["invalid_assigned_slow"].max())
            row.update(ES_change=row["ES"]-row["random_ES"], ESx_change=row["ESx"]-row["random_ESx"])
            if part in cr.STRESS:
                row["random_L12_incl"],row["random_L12_joint"] = ann.block12(labels[keep], old, budget)
            rows.append(row)
            print(group, part, scope, row['ES_change'], row.get('L12_incl',''), flush=True)
    return rows


def main():
    budgets = pd.read_csv(sp.HERE/"anniversary_budgets.csv").set_index(["part","scope"])
    assert not budgets.estimate.str.contains("conditional").any()
    rows=[]
    for part in sp.PARTS:
        rows.extend(run(part, budgets))
    pd.DataFrame(rows).to_csv(sp.HERE/"systematic_allocation.csv", index=False)


if __name__ == "__main__":
    main()
