"""Re-evaluate saved step 349 books by jointly resampling calendar months."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parents[1]
CMS = HERE.parents[1]
DATA = CMS / "outputs/stocks/grid711/p3"
PARTS = ("h1617", "early", "late", "h1315")
STRESS = ("late", "h1315")
RULES = ("final", "E20", "G025", "band", "N5", "N7")
INDUSTRIES = {"div": 0, "ind_other": 1, "ind_mat": 2, "ind_elec": 3, "ind_equip": 4, "ind_cons": 5}
TYPES = ("r100", "r50", "div", "ind_elec", "ind_equip", "ind_mat", "ind_cons", "ind_other", "small", "large", "lowvol", "highvol")
CUTOFF = {"2025-10", "last1y", "2025-11", "2025-12"}
LENGTHS = (6, 12, 24)
ORIGINAL = dict(zip(TYPES, ("final", "N5", "N5", "N5", "daily", "daily", "daily", "daily", "daily", "final", "final", "daily")))


def budgets():
    table = pd.read_csv(CMS / "outputs/report_simple/budget.csv").set_index("part")
    result = table.budget.to_dict()
    with np.load(DATA / "final_book308/book_h1315_50.npz") as z:
        result["h1315"] = float(z["C0|每日对冲"].mean())
    return result


def load_book(group, rule, part):
    suffix = ""
    if group in ("r100", "r50"):
        n = int(group[1:])
        paths = {"final": f"317/book_{part}_{n}_b0.npz",
                 "E20": f"311/book_{part}_{n}_N20_m0.5_H1.npz",
                 "G025": f"305/book_{part}_{n}_G_0.25.npz",
                 "band": f"308/book_{part}_{n}.npz",
                 "N5": f"328/{part}_{n}_N5_H0.05_k0.npz",
                 "N7": f"328/{part}_{n}_N7_H0.05_k0.npz"}
        path = paths[rule]
        suffix = "|最后交易日 0.05 带" if rule == "band" else ""
        limit = 200
    elif group in INDUSTRIES:
        idx = INDUSTRIES[group]
        if rule in ("N5", "N7"):
            path = f"322/{part}_{idx}_{rule}_H0.05.npz"
        else:
            tag = {"final": "final", "E20": "GE20", "G025": "G0.25", "band": "band"}[rule]
            path = f"320/{part}_{idx}_{tag}.npz"
        limit = 500
    else:
        path = f"348/book_{part}_{group}_{rule}.npz"
        limit = 200
    with np.load(DATA / ("final_book" + path)) as z:
        wins = tuple(z["wins"].astype(str))
        arrays = [np.asarray(z[k + suffix][:, :limit], dtype=float) for k in ("V", "Vx", "Tr")]
    if any(a.shape != (len(wins), limit) or not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Inconsistent book array: {path}")
    return wins, *arrays


def phase_checks():
    table = {}
    rule_names = {"每 5 天 + 末日 0.05": "N5", "每 7 天 + 末日 0.05": "N7",
                  "G h₀×0.5 + 每 20 天 + 末日 0.075": "E20", "最后的规则（第 317 步）": "final"}
    groups = {"6 类各 10": "div", "只有电子信息 50": "ind_elec", "只有装备制造 50": "ind_equip"}
    for step in (324, 328):
        f = DATA / f"final_book{step}/summary{step}.csv"
        for r in pd.read_csv(f).itertuples():
            if r.rule not in rule_names:
                continue
            group = groups[r.design] if step == 324 else f"r{r.nb}"
            table[group, rule_names[r.rule]] = r
    return table


def month_number(label):
    if label == "last1y":
        label = "2025-10"
    y, m = label.split("-") if "-" in label else (label, "01")
    return int(y) * 12 + int(m) - 1


@lru_cache(maxsize=64)
def monthly_weights(wins, length):
    """A draw has as many calendar months as the observed calendar span.

    Columns retain source cohort order. Empty months contribute no books,
    while both October 2025 cohorts receive the same calendar-month weight.
    """
    months = np.array([month_number(w) for w in wins])
    months -= months.min()
    size = int(months.max()) + 1
    rng = np.random.default_rng(np.random.SeedSequence([3122, length, size]))
    draws = np.empty((2000, len(wins)), dtype=np.int64)
    for j in range(len(draws)):
        sampled = []
        while len(sampled) < size:
            start = rng.integers(size)
            run = min(rng.geometric(1 / length), size - len(sampled))
            sampled.extend((start + np.arange(run)) % size)
        draws[j] = np.bincount(sampled, minlength=size)[months]
    if (draws.sum(1) == 0).any():
        raise ValueError("Resample contains no observed inception cohort")
    return draws


@lru_cache(maxsize=12)
def iid_weights(n):
    rng = np.random.default_rng(3080)
    return np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(1000)])


@njit
def weighted_tail(ordered, cohort, counts, books_per_cohort):
    """Match mean(values <= quantile(values, .05)), including ties at the boundary.

    Every draw contains a multiple of 20 books. Its interpolated percentile
    lies at or between the kth and (k+1)st order statistics for k = N/20.
    """
    es = np.empty(len(counts))
    for draw in range(len(counts)):
        w = counts[draw]
        target = (w.sum() * books_per_cohort) // 20
        used, total = 0, 0.0
        cutoff = -np.inf
        for i in range(len(ordered)):
            value = ordered[i]
            if used >= target and value > cutoff:
                break
            freq = w[cohort[i]]
            if freq > 0:
                used += freq
                total += value * freq
                cutoff = value
        es[draw] = total / used
    return es


def tail(a):
    return float(a[a <= np.quantile(a, .05)].mean())


class Distribution:
    def __init__(self, a):
        self.width = a.shape[1]
        if self.width % 20:
            raise ValueError("Expected a multiple of twenty books per cohort")
        flat = a.ravel()
        order = np.argsort(flat, kind="stable")
        self.ordered = flat[order]
        self.cohort = order // self.width
        self.means = a.mean(1)

    def passes(self, counts, budget):
        means_ok = np.sum(counts * self.means, axis=1) >= 0
        return means_ok & (weighted_tail(self.ordered, self.cohort, counts, self.width) >= -budget)


def stress_probabilities(wins, v, vx, budget):
    a, ax = Distribution(v), Distribution(vx)
    result = {}
    for method, counts in [("iid", iid_weights(len(wins)))] + [
            (f"L{k}", monthly_weights(tuple(wins), k)) for k in LENGTHS]:
        incl = a.passes(counts, budget)
        excl = ax.passes(counts, budget)
        result[f"{method}_incl"] = incl.mean()
        result[f"{method}_joint"] = (incl & excl).mean()
    return result


def metrics(part, wins, v, vx, tr, budget):
    s = dict(part=part, cohorts=len(wins), books_per_cohort=v.shape[1], mean=v.mean(), es=tail(v),
             sd=v.std(), mean_x=vx.mean(), es_x=tail(vx), trades=tr.mean(), budget=budget)
    s["pass_sample"] = s["mean"] >= 0 and s["es"] >= -budget
    if part != "h1617":
        s["pass_sample"] &= s["mean_x"] >= 0 and s["es_x"] >= -budget
    if part in STRESS:
        s.update(stress_probabilities(wins, v, vx, budget))
    return s


def assess():
    cash = budgets()
    phases = phase_checks()
    all_stats, all_candidates = [], []
    cohort_ref = {}
    for group in TYPES:
        for rule in RULES:
            both = {"full": {}, "trim": {}}
            for part in PARTS:
                wins, v, vx, tr = load_book(group, rule, part)
                if cohort_ref.setdefault(part, wins) != wins:
                    raise ValueError(f"Inconsistent cohort order in {group}, {rule}, {part}")
                s = metrics(part, wins, v, vx, tr, cash[part])
                both["full"][part] = s
                if part == "late":
                    if not CUTOFF <= set(wins):
                        raise ValueError("Missing expiry-audit labels")
                    keep = np.array([w not in CUTOFF for w in wins])
                    kept = tuple(w for w, ok in zip(wins, keep) if ok)
                    both["trim"][part] = metrics(part, kept, v[keep], vx[keep], tr[keep], cash[part])
                else:
                    both["trim"][part] = s
            phase = phases.get((group, rule))
            original_metrics = both["full"]
            full_ok = all(s["pass_sample"] for s in original_metrics.values())
            for cut, stats in both.items():
                for part, s in stats.items():
                    all_stats.append(dict(group=group, rule=rule, scope=cut, **s))
                margins = []
                for part in STRESS:
                    worst = min(stats[part]["es"], stats[part]["es_x"],
                                original_metrics[part]["es"], original_metrics[part]["es_x"])
                    if phase is not None:
                        worst = min(worst, getattr(phase, f"cvar_min_{part}"), getattr(phase, f"cvarx_min_{part}"))
                    margins.append(1 + worst / cash[part])
                ok = full_ok and all(s["pass_sample"] for s in stats.values())
                phase_ok = phase is None or bool(phase.all_okx)
                row = dict(group=group, rule=rule, scope=cut, point_ok=ok, phase_ok=phase_ok,
                           margin=min(margins), obj=stats["h1617"]["mean"] + stats["early"]["mean_x"])
                for key in ("iid_incl", "iid_joint", "L6_incl", "L12_incl", "L24_incl", "L6_joint", "L12_joint", "L24_joint"):
                    p = min(stats[s][key] for s in STRESS)
                    row[key] = p
                    row[f"pass_{key}"] = ok and phase_ok and p >= 0.90
                if phase is not None:
                    row["original_pass"] = bool(phase.stable)
                else:
                    row["original_pass"] = full_ok and min(original_metrics[s]["iid_incl"] for s in STRESS) >= 0.90
                all_candidates.append(row)
    return pd.DataFrame(all_stats), pd.DataFrame(all_candidates)


def select(candidates):
    rows = []
    gates = ["original_pass", "pass_iid_incl", "pass_iid_joint"] + [
        f"pass_L{n}_{case}" for n in LENGTHS for case in ("incl", "joint")]
    for (group, cut), sub in candidates.groupby(["group", "scope"], sort=False):
        picks = {}
        for gate in gates:
            if gate == "original_pass" and cut == "trim":
                continue
            valid = sub.loc[sub[gate]].copy()
            valid["margin20"] = valid.margin >= 0.20
            valid = valid.sort_values(["margin20", "obj"], ascending=False, kind="stable")
            picks[gate] = valid.rule.iloc[0] if len(valid) else "daily"
        if cut == "full" and picks["original_pass"] != ORIGINAL[group]:
            raise ValueError(f"Original recommendation failed replication: {group} {picks}")
        rows.append(dict(group=group, scope=cut, **picks))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    period, candidate = assess()
    picks = select(candidate)
    period.to_csv(HERE / "period_metrics.csv", index=False)
    candidate.to_csv(HERE / "candidate_checks.csv", index=False)
    picks.to_csv(HERE / "calendar_picks.csv", index=False)
    print(picks[["group", "scope", "original_pass", "pass_L12_incl", "pass_L12_joint"]].to_string(index=False))
