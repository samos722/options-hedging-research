"""Replay the preregistered 50/50 allocation using the original per-contract daily arrays.

Run with Python, NumPy, pandas and Numba. No historical module import is needed.
The four original arrays use a trusted local NumPy object array for cohort labels.
"""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from numba import njit
from portfolio_methods import calendar_risk


HERE = Path(__file__).resolve().parent
CMS = HERE.parents[1]
P3 = CMS / "outputs/stocks/grid711/p3"
CACHE = P3 / "codex_split_20261123"
PARTS = ("h1617", "early", "late", "h1315")
GROUPS = {"small": (1, "adv", False), "highvol": (4, "sd", True),
          "large": (2, "adv", True), "lowvol": (3, "sd", False)}
PATH_FIELDS = ("S", "delta", "sd", "adv", "lim", "roll", "mask", "mk", "drop")
N_BOOKS, N_NAMES, N_SLOW = 200, 100, 50
GROSS, FEES, IMPACT, NET_EX_EVENT, TRADES = range(5)
DAILY = 5                         # columns 0..4 store the five staggered phases


@njit
def contract_results(S, delta, sd, adv, limit, roll, mask, week_end, event, period=5):
    """Return contract × phase × metric. Positions and P&L use issuance-normalized units."""
    n_names, n_days = S.shape
    out = np.zeros((n_names, period + 1, 5))
    for i in range(n_names):
        life = int(mask[i].sum())
        for phase in range(period + 1):
            holding = 0.0
            pending = False
            gross_total = fees_total = impact_total = ex_event_total = 0.0
            n_trades = 0
            for t in range(life):
                spot = S[i, t]
                target = min(2.0, max(-2.0, delta[i, t]))
                due = (t + phase) % period == 0 or pending
                weekly = week_end[i, t] and abs(holding - target) > 0.05
                reset = phase == period or t == 0 or roll[i, t] > 0 or due or weekly
                next_holding = target if reset else holding
                trade = next_holding - holding
                if (limit[i, t] > 0 and trade > 0) or (limit[i, t] < 0 and trade < 0):
                    next_holding, trade = holding, 0.0
                if t > 0:
                    pending = due and next_holding != target
                turnover = abs(trade) * spot
                phi = turnover * 3_000_000.0 / adv[i, t]
                root_phi = math.sqrt(phi + 1e-10)
                impact = turnover * 0.2 * sd[i, t] * root_phi * min(root_phi / math.sqrt(0.001), 1.0)
                fees = turnover * (0.0002 if trade > 0 else 0.0007)
                gross = 0.0
                if t > 0:
                    previous_spot = S[i, t - 1]
                    gross = holding * (spot - previous_spot) - 0.02 / 252 * holding * previous_spot
                gross_total += gross
                fees_total += fees
                impact_total += impact
                if not event[i, t]:
                    ex_event_total += gross - fees - impact
                n_trades += trade != 0
                holding = next_holding
            out[i, phase, GROSS] = gross_total * 1e4
            out[i, phase, FEES] = fees_total * 1e4
            out[i, phase, IMPACT] = impact_total * 1e4
            out[i, phase, NET_EX_EVENT] = ex_event_total * 1e4
            out[i, phase, TRADES] = max(n_trades - 1, 0) * 252.0 / life
    return out


def stock_draws(windows, labels, feature, group):
    """The exact membership and staggered phases in final_book348.py, including seed order."""
    group_seed, _, upper_tercile = GROUPS[group]
    for j, w in enumerate(labels):
        ids = np.flatnonzero(windows == w)
        ranks = np.argsort(np.argsort(feature[ids], kind="stable"), kind="stable")
        n = len(ids)
        in_group = ranks >= n - n // 3 if upper_tercile else ranks < n // 3
        pool = ids[in_group]
        assert len(pool) >= N_NAMES
        member_rng = np.random.default_rng([3480, group_seed, j])
        indices = pool[np.argsort(member_rng.random((N_BOOKS, len(pool))), axis=1)[:, :N_NAMES]]
        phase_rng = np.random.default_rng([9000, 5, j])
        phases = phase_rng.integers(0, 5, size=indices.shape)
        yield indices, phases


def aggregate(selected, daily):
    """The option leg is common to the paired hedges and cancels."""
    gross, fees, impact, ex, trades = selected.mean(axis=1).T
    gross0, fees0, impact0, ex0, trades0 = daily.mean(axis=1).T
    return {
        "V": gross - gross0 + fees0 - fees + impact0 - impact,
        "Vx": ex - ex0, "Tr": trades, "Tr_daily": trades0,
        "fees_saved": fees0 - fees, "impact_saved": impact0 - impact,
        "cost_saved": fees0 + impact0 - fees - impact, "gross_diff": gross - gross0,
        "cost_daily": fees0 + impact0, "cost_policy": fees + impact,
    }


def tail_mean(a):
    return float(a[a <= np.quantile(a, 0.05)].mean())


def perturbed_assignment(idx, group_id, cohort, k):
    """Select exactly 50 of the same 100 draw slots before prices evolve."""
    assignment_rng = np.random.default_rng([3480, group_id, cohort, k, 50])
    slow = np.zeros_like(idx, dtype=bool)
    selected = np.argsort(assignment_rng.random(idx.shape), axis=1)[:, :N_SLOW]
    np.put_along_axis(slow, selected, True, axis=1)
    phase_rng = np.random.default_rng([9000 + k, 5, cohort])
    return slow, phase_rng.integers(0, 5, size=idx.shape)


def summarize(group, part, k, scope, saved, labels, budget):
    row = dict(group=group, part=part, k=k, scope=scope, cohorts=len(labels),
               books=saved["V"].size, ES=tail_mean(saved["V"]), ESx=tail_mean(saved["Vx"]),
               sd=saved["V"].std(), budget=budget)
    row.update({f"mean_{key}": float(value.mean()) for key, value in saved.items()})
    row["point_pass"] = min(row["mean_V"], row["mean_Vx"]) >= 0 and min(row["ES"], row["ESx"]) >= -budget
    row["reserve_fraction"] = 1 + min(row["ES"], row["ESx"]) / budget
    if part in calendar_risk.STRESS:
        row.update(calendar_risk.stress_probabilities(tuple(labels), saved["V"], saved["Vx"], budget))
    return row


def run(part, budget):
    folder = P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as arrays:
        windows = arrays["window"].astype(str)
        paths = {k: arrays[k] for k in PATH_FIELDS}
    assert np.array_equal(paths["mask"] > 0,
                          np.arange(paths["S"].shape[1])[None, :] < paths["mask"].sum(axis=1)[:, None])
    outcomes = contract_results(*(paths[k] for k in PATH_FIELDS))
    features = {k: paths[k][:, 0].copy() for k in ("adv", "sd")}
    del paths
    rows, phase_rows = [], []
    for group, (group_id, feature, _) in GROUPS.items():
        control_file = P3 / "final_book348" / f"book_{part}_{group}_N5.npz"
        with np.load(control_file) as control:
            labels = control["wins"].astype(str)
            assert np.array_equal(labels, np.unique(windows))
            cohort_results = [[] for _ in range(6)]
            errors = {key: 0.0 for key in ("V", "Vx", "Tr")}
            for j, (idx, phases) in enumerate(stock_draws(windows, labels, features[feature], group)):
                daily = outcomes[idx, DAILY]
                every_five = outcomes[idx, phases]
                all_slow = aggregate(every_five, daily)
                for key in errors:
                    errors[key] = max(errors[key], np.max(np.abs(all_slow[key] - control[key][j])))
                split = np.concatenate((every_five[:, :N_SLOW], daily[:, N_SLOW:]), axis=1)
                cohort_results[0].append(aggregate(split, daily))
                for k in range(1, 6):
                    slow, new_phases = perturbed_assignment(idx, group_id, j, k)
                    split = np.where(slow[:, :, None], outcomes[idx, new_phases], daily)
                    cohort_results[k].append(aggregate(split, daily))
        if errors["V"] > .05 or errors["Vx"] > .05 or errors["Tr"] > 1e-6:
            raise ValueError(f"{part} {group} failed full-N5 replay: {errors}")
        for k, by_month in enumerate(cohort_results):
            saved = {key: np.stack([r[key] for r in by_month]) for key in by_month[0]}
            assert np.allclose(saved["V"], saved["cost_saved"] + saved["gross_diff"], atol=1e-9)
            row = summarize(group, part, k, "full", saved, labels, budget)
            phase_rows.append(row)
            if k == 0:
                np.savez_compressed(CACHE / f"fixedsplit_{part}_{group}.npz", wins=labels, **saved)
                row = dict(row, **{f"max_error_{key}": v for key, v in errors.items()})
                rows.append(row)
                print(group, part, errors, f"mean {row['mean_V']:.2f} ES {row['ES']:.2f}", flush=True)
            if part == "late":
                keep = ~np.isin(labels, list(calendar_risk.CUTOFF))
                trimmed = {key: value[keep] for key, value in saved.items()}
                phase_rows.append(summarize(group, part, k, "trim", trimmed, labels[keep], budget))
    return rows, phase_rows


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, phases = [], []
    budgets = calendar_risk.budgets()
    for part in PARTS:
        primary_rows, phase_rows = run(part, budgets[part])
        rows.extend(primary_rows)
        phases.extend(phase_rows)
    pd.DataFrame(rows).to_csv(HERE / "split_summary.csv", index=False)
    table = pd.DataFrame(phases)
    table.to_csv(HERE / "split_phases.csv", index=False)
    metrics = ["mean_V", "ES", "mean_Vx", "ESx", "mean_cost_saved", "mean_Tr",
               "reserve_fraction", "L12_incl", "L12_joint"]
    ranges = table.groupby(["group", "part", "scope"])[metrics].agg(["min", "max"])
    ranges.columns = ["_".join(pair) for pair in ranges.columns]
    ranges.to_csv(HERE / "split_phase_ranges.csv")


if __name__ == "__main__":
    main()
