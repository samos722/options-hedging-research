"""Score every rule by issuance year and apply the three registered choices: full sample, rolling by year, robust."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import ANNUAL_BOOKS, CACHE, GROUPS, NOTIONAL, RULES, RULES2, SHUFFLES  # noqa: E402
from replay_books import RULESET  # noqa: E402
from settlements import training_calendar  # noqa: E402

YEARS = list(range(2013, 2026))
ROLLING = list(range(2016, 2026))
OUTSIDE_YEARS = list(range(2019, 2025))
REPORT_ONLY = [r for r in RULESET if r not in ("daily", "week05")]
MERGED = RULES + REPORT_ONLY
MENUS = {"new": RULES, "report": ["daily", "week05"] + REPORT_ONLY, "merged": MERGED}


def names_in(group):
    return 60 if group == "div" else 50 if group == "r50" or group.startswith("ind_") else 100


def months(year):
    return [100 * year + m for m in range(1, 12 if year == 2025 else 13)]


def load(group, year):
    """Books of one issuance year in bp of book notional: real (books, merged rules, 3), shuffled (3, books, new rules, 2)."""
    real, shuffled = [], []
    scale = 10000 / names_in(group)
    for month in months(year):
        with np.load(CACHE / f"{month}.npz") as z, np.load(ANNUAL_BOOKS / f"{month}.npz") as old:
            mine = z[group] * np.array([scale, scale, 1.0])
            report = old[group] * np.array([scale / NOTIONAL, scale / NOTIONAL, 1.0])
            assert np.abs(mine[:, 0, :2] - report[:, 0, :2]).max() < 1e-4
            keep = [RULESET.index(r) for r in REPORT_ONLY]
            real.append(np.concatenate([mine, report[:, keep]], axis=1))
            shuffled.append(z[group + "_shuffled"].astype(float) * scale)
    return np.concatenate(real), np.concatenate(shuffled, axis=1)


def read_months(group, paths):
    real, shuffled = [], []
    for path in paths:
        with np.load(path) as z:
            real.append(z[group])
            shuffled.append(z[group + "_shuffled"].astype(float))
    return np.concatenate(real), np.concatenate(shuffled, axis=1)


def load_second(group, year):
    scale = 10000 / names_in(group)
    real, shuffled = read_months(group, (CACHE / f"second_{month}.npz" for month in months(year)))
    return real * np.array([scale, scale, 1.0]), shuffled * scale


def score(net, cost=None):
    """Mean gain and separately sorted worst-5% gain against column 0."""
    k = len(net) // 20
    tail = np.sort(net, axis=0)[:k].mean(axis=0)
    out = dict(gain_bp=net.mean(axis=0) - net[:, 0].mean(), tail_gain_bp=tail - tail[0], mean_bp=net.mean(axis=0), tail_bp=tail)
    if cost is not None:
        out["saved_bp"] = cost[:, 0].mean() - cost.mean(axis=0)
    return out, k


def yearly(loader=load, real_rules=MERGED, stress_rules=RULES):
    annual, stress = [], []
    for group in GROUPS:
        for year in YEARS:
            real, shuffled = loader(group, year)
            s, k = score(real[:, :, 0], real[:, :, 1])
            for j, rule in enumerate(real_rules):
                annual.append(dict(
                    group=group, rule=rule, year=year, books=len(real), tail_books=k, names=names_in(group),
                    mean_bp=s["mean_bp"][j], gain_bp=s["gain_bp"][j], saved_bp=s["saved_bp"][j],
                    other_bp=s["gain_bp"][j] - s["saved_bp"][j], tail_bp=s["tail_bp"][j], tail_gain_bp=s["tail_gain_bp"][j],
                    fills_per_name=real[:, j, 2].mean() / names_in(group),
                ))
            for path in range(SHUFFLES):
                s, _ = score(shuffled[path][:, :, 0], shuffled[path][:, :, 1])
                for j, rule in enumerate(stress_rules):
                    stress.append(dict(group=group, rule=rule, path=path, year=year, gain_bp=s["gain_bp"][j],
                                       saved_bp=s["saved_bp"][j], tail_gain_bp=s["tail_gain_bp"][j]))
        print("scored", group, flush=True)
    return pd.DataFrame(annual), pd.DataFrame(stress)


def outside(tag="", rules=RULES):
    rows = []
    for group, names in (("r50", 50), ("r100", 100)):
        for year in OUTSIDE_YEARS:
            paths = (CACHE / f"{tag}outside_{100 * year + m}.npz" for m in range(1, 13))
            real, shuffled = read_months(group, paths)
            real = real * 10000 / names
            shuffled = shuffled * 10000 / names
            s, _ = score(real[:, :, 0], real[:, :, 1])
            free = [score(shuffled[p][:, :, 0])[0]["tail_gain_bp"] for p in range(SHUFFLES)]
            for j, rule in enumerate(rules):
                rows.append(dict(group=group, rule=rule, year=year, gain_bp=s["gain_bp"][j], saved_bp=s["saved_bp"][j],
                                 tail_gain_bp=s["tail_gain_bp"][j], shuffled_tail_gain_bp=np.mean([f[j] for f in free])))
    return pd.DataFrame(rows)


def weighted(frame, value, weight):
    return float(np.average(frame[value], weights=frame[weight]))


def ranking(annual, stress):
    rows = []
    for (group, rule), a in annual.groupby(["group", "rule"], sort=False):
        worst = a.loc[a.tail_gain_bp.idxmin()]
        recent = a[a.year == 2025].iloc[0]
        row = dict(
            group=group, rule=rule, names=a.names.iloc[0], books=a.books.sum(),
            passed=int((a.tail_gain_bp > 0).sum()), periods=len(a),
            mean_bp=weighted(a, "mean_bp", "books"), gain_bp=weighted(a, "gain_bp", "books"),
            saved_bp=weighted(a, "saved_bp", "books"), other_bp=weighted(a, "other_bp", "books"),
            tail_bp=weighted(a, "tail_bp", "tail_books"), tail_gain_bp=weighted(a, "tail_gain_bp", "tail_books"),
            worst_year=int(worst.year), worst_tail_bp=worst.tail_gain_bp,
            recent_gain_bp=recent.gain_bp, recent_other_bp=recent.other_bp, recent_tail_gain_bp=recent.tail_gain_bp,
            fills_per_name=weighted(a, "fills_per_name", "books"),
        )
        s = stress[(stress.group == group) & (stress.rule == rule)]
        if len(s):
            row.update(stress_cells=len(s), stress_passed=int((s.tail_gain_bp > 0).sum()), stress_gain_bp=s.gain_bp.mean(),
                       stress_tail_mean_bp=s.tail_gain_bp.mean(), stress_tail_sd_bp=s.tail_gain_bp.std(ddof=0),
                       stress_tail_min_bp=s.tail_gain_bp.min())
        rows.append(row)
    return pd.DataFrame(rows)


def rolling(annual, settlements):
    rows = []
    for menu, rules in MENUS.items():
        for group in GROUPS:
            dates = settlements[settlements.group == group].set_index("year").available_after_close
            a = annual[(annual.group == group) & annual.rule.isin(rules)]
            gain = a.pivot(index="rule", columns="year", values="gain_bp")
            tail = a.pivot(index="rule", columns="year", values="tail_gain_bp")
            for year in ROLLING:
                known = dates.index[dates < year * 10000 + 101].tolist()
                ok = (tail[known] > 0).all(axis=1) & (tail.index != "daily") & bool(known)
                pick = "daily"
                if ok.any():
                    scores = gain.loc[ok, known].mean(axis=1)
                    # The LPR rule can exactly duplicate a plain band before LPR observations.
                    # Resolve numerical ties by name, independent of currency units or summation order.
                    pick = min(scores.index[scores >= scores.max() - 1e-9])
                rows.append(dict(menu=menu, group=group, year=year, known_years=len(known), eligible=int(ok.sum()), rule=pick,
                                 gain_bp=gain.loc[pick, year], tail_gain_bp=tail.loc[pick, year],
                                 week05_gain_bp=gain.loc["week05", year], week05_tail_gain_bp=tail.loc["week05", year]))
    return pd.DataFrame(rows)


def decide(ranks, steps):
    rows = []
    for group in GROUPS:
        r = ranks[ranks.group == group].set_index("rule")
        row = dict(group=group, names=int(r.names.iloc[0]))
        for menu in ("new", "merged"):
            ok = r[(r.passed == r.periods) & r.index.isin(MENUS[menu]) & (r.index != "daily")]
            row[f"full_{menu}"] = ok.gain_bp.idxmax() if len(ok) else "daily"
            row[f"full_{menu}_eligible"] = len(ok)
        ok = r[(r.passed == r.periods) & r.index.isin(RULES) & (r.index != "daily") & (r.stress_tail_mean_bp >= 0)]
        row["robust"] = ok.gain_bp.idxmax() if len(ok) else "daily"
        row["robust_eligible"] = len(ok)
        for menu in MENUS:
            s = steps[(steps.menu == menu) & (steps.group == group)]
            weight = np.where(s.year == 2025, 5500, 6000)
            row[f"rolling_{menu}_gain_bp"] = float(np.average(s.gain_bp, weights=weight))
            row[f"rolling_{menu}_passed"] = int((s.tail_gain_bp > 0).sum() + (s.rule == "daily").sum())
            row[f"rolling_{menu}_worst_tail_bp"] = s.tail_gain_bp.min()
            row[f"rolling_{menu}_daily_years"] = int((s.rule == "daily").sum())
        s = steps[(steps.menu == "new") & (steps.group == group)]
        row["week05_same_years_gain_bp"] = float(np.average(s.week05_gain_bp, weights=np.where(s.year == 2025, 5500, 6000)))
        row["week05_same_years_passed"] = int((s.week05_tail_gain_bp > 0).sum())
        for key in ("full_new", "full_merged", "robust"):
            for column in ("gain_bp", "saved_bp", "other_bp", "worst_tail_bp", "recent_gain_bp", "recent_tail_gain_bp", "passed"):
                row[f"{key}_{column}"] = r.loc[row[key], column]
        rows.append(row)
    return pd.DataFrame(rows)


def second_round():
    """Neighbours of the week-end band, and the registered test for replacing it."""
    annual, stress = yearly(load_second, RULES2, RULES2)
    ranks = ranking(annual, stress)
    wide = ranks[ranks.group.isin(["r50", "r100"])].set_index(["group", "rule"])
    rows = []
    for rule in RULES2[2:]:
        row = dict(rule=rule)
        for group in ("r50", "r100"):
            mine, plain = wide.loc[(group, rule)], wide.loc[(group, "week05")]
            row[f"{group}_passed"] = int(mine.passed)
            row[f"{group}_gain_share"] = mine.gain_bp / plain.gain_bp
            row[f"{group}_stress_sd_share"] = mine.stress_tail_sd_bp / plain.stress_tail_sd_bp
        row["replaces_week05"] = all(row[f"{g}_passed"] == 13 and row[f"{g}_gain_share"] >= 0.8
                                     and row[f"{g}_stress_sd_share"] <= 0.7 for g in ("r50", "r100"))
        rows.append(row)
    save(annual, "second_annual.csv")
    save(stress, "second_stress.csv")
    save(ranks, "second_ranking.csv")
    save(pd.DataFrame(rows), "second_verdict.csv")
    save(outside("second_", RULES2), "second_outside.csv")


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.4f")


def main():
    annual, stress = yearly()
    ranks = ranking(annual, stress)
    settlements = training_calendar(max(ROLLING) - 2)
    steps = rolling(annual, settlements)
    save(settlements, "training_calendar.csv")
    save(annual, "annual.csv")
    save(stress, "stress.csv")
    save(ranks, "ranking.csv")
    save(steps, "rolling.csv")
    save(decide(ranks, steps), "decision_table.csv")
    save(outside(), "outside.csv")
    second_round()


if __name__ == "__main__":
    main()
