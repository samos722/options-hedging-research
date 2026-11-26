"""Annual gates, fixed-training decisions, and matched capacity / beta effects."""

import numpy as np
import pandas as pd
from run50 import CELLS, HERE, LIMITS, OUT, POLICIES, TRAIN, prev

# isort: split
from summary41 import es


def best(passed, count, means):
    candidates = np.flatnonzero(passed == count)
    return int(candidates[np.argmax(means[candidates])]) if len(candidates) else None


def describe_group(key, baseline, months, training):
    g = "large" if key == "large_csi" else key
    stats, weeks, cash, live, nweek = [], [], [], [], []
    for m in months:
        with np.load(OUT / f"{m}.npz") as f:
            np.testing.assert_array_equal(f["ids"], POLICIES)
            cash.append(f[key])
            if m >= 202101:
                stats.append(f[key + "_stats"].sum(axis=0))
                w = f[key + "_week"]
                weeks.append(w.transpose(0, 2, 1).reshape(-1, len(CELLS)))
                live.append(int(f["live"]) * len(w))
                nweek.append(len(w) * len(f["dates"]))
    x = np.stack(cash)
    del cash
    x /= 300 * prev.SIZE[g]
    dates = np.asarray(months)
    years, train, test = dates // 100, np.isin(dates, training), dates >= 202101
    annual = []
    masks = {"train": train, "test": test, "full": np.ones(len(months), bool)}
    passed = {}
    gains = {}
    for fold, mask in masks.items():
        flags = []
        side = x[mask, :, :, 0]
        gains[fold] = (side[:, :, :-1] - side[:, :, [-1]]).mean(axis=(0, 1))
        for year in np.unique(years[mask]):
            vals = side[years[mask] == year].reshape(-1, len(CELLS) + 1)
            improvement = (vals[:, :-1] - vals[:, [-1]]).mean(axis=0)
            tail = es(vals)
            margin = tail[:-1] - tail[-1]
            ok = (improvement >= 0) & (margin > 0)
            flags.append(ok)
            for j, label in enumerate(POLICIES):
                annual.append(
                    [key, label, fold, year, len(vals), improvement[j], tail[j], tail[-1], margin[j], ok[j]]
                )
        passed[fold] = np.sum(flags, axis=0)
    assert (len(set(years[train])), len(set(years[test])), len(set(years))) == (7, 5, 13)
    net = x[test, :, :, 0]
    paired = es((net[:, :, :-1] - net[:, :, [-1]]).reshape(-1, len(CELLS)))
    parts = x[test, :, :-1, 1:].mean(axis=(0, 1)) - x[test, :, -1, 1:].mean(axis=(0, 1))
    fee, impact, financing, stock = parts.T * np.array([[-1], [-1], [-1], [1]])
    np.testing.assert_allclose(fee + impact + financing + stock, gains["test"], rtol=0, atol=2e-7)
    metric = np.sum(stats, axis=0)
    selected, filled, hits = metric[:, :3].T / sum(nweek)
    trigger_days = metric[:, 3] / (sum(test) * 500)
    abs_gap_pct = metric[:, 4] / sum(live) * 100
    pooled = np.concatenate(weeks)
    del weeks
    # Partition one column at a time to avoid a second copy of the full book/week matrix.
    weekend_es = np.array([es(pooled[:, j]) for j in range(len(CELLS))])
    del pooled
    scores = []
    for j, (cap, b) in enumerate(CELLS):
        hi, lo = LIMITS[b]
        scores.append(
            {
                "group": key,
                "name": prev.NAMES[g],
                "factor": "沪深300" if key == "large_csi" else "账本",
                "id": POLICIES[j],
                "base_id": baseline.id,
                "cap_pct": cap,
                "max_names": prev.SIZE[g] * cap // 100,
                "beta": b,
                "trigger_pct": hi,
                "target_pct": lo,
                "train_gain_bp": gains["train"][j],
                "train_passed": passed["train"][j],
                "test_gain_bp": gains["test"][j],
                "test_passed": passed["test"][j],
                "full_gain_bp": gains["full"][j],
                "full_passed": passed["full"][j],
                "test_paired_es_bp": paired[j],
                "test_weekend_es_bp": weekend_es[j],
                "selected_per_week": selected[j],
                "filled_per_week": filled[j],
                "cap_hit_rate": hits[j] if cap else None,
                "beta_days_per_book": trigger_days[j],
                "mean_abs_gap_pct": abs_gap_pct[j],
                "fee_saving_bp": fee[j],
                "impact_saving_bp": impact[j],
                "financing_saving_bp": financing[j],
                "stock_pnl_change_bp": stock[j],
            }
        )
    j = best(passed["train"], 7, gains["train"])
    k = best(passed["full"], 13, gains["full"])
    old = CELLS.index((50 if baseline.weekend else 0, 2 if baseline.beta else 0))
    if j is None:
        pick = {
            **scores[0],
            "id": "daily",
            "test_gain_bp": 0.0,
            "test_paired_es_bp": 0.0,
            "test_weekend_es_bp": 0.0,
            "train_gain_bp": 0.0,
            "full_gain_bp": 0.0,
            "train_passed": 0,
            "test_passed": 0,
            "full_passed": 0,
            "selected_per_week": 0.0,
            "filled_per_week": 0.0,
            "beta_days_per_book": 0.0,
            "mean_abs_gap_pct": None,
        }
        for c in ("fee_saving_bp", "impact_saving_bp", "financing_saving_bp", "stock_pnl_change_bp"):
            pick[c] = 0.0
    else:
        pick = scores[j].copy()
    pick.update(
        train_qualified=int(sum(passed["train"] == 7)),
        full_qualified=int(sum(passed["full"] == 13)),
        full_winner_id=POLICIES[k] if k is not None else "daily",
        full_winner_gain_bp=gains["full"][k] if k is not None else 0.0,
        old_id=POLICIES[old],
        old_test_gain_bp=gains["test"][old],
        old_test_passed=passed["test"][old],
        old_test_paired_es_bp=paired[old],
        old_test_weekend_es_bp=weekend_es[old],
    )
    if not baseline.beta or (baseline.beta_factor == "沪深300") == (key == "large_csi"):
        np.testing.assert_allclose(
            [gains["test"][old], paired[old]],
            [baseline.test_gain_bp, baseline.test_paired_tail_bp],
            rtol=0,
            atol=2e-7,
        )
        assert passed["test"][old] == baseline.both_years
    print(
        key,
        pick["id"],
        pick["full_winner_id"],
        round(pick["test_gain_bp"], 2),
        pick["test_passed"],
        flush=True,
    )
    return scores, pick, annual


def main():
    training = pd.read_csv(TRAIN / "training_dates.csv")
    training = training.loc[training.included, "month"].to_numpy()
    bases = pd.read_csv(TRAIN / "picks.csv").set_index("group")
    scores, picks, annual = [], [], []
    for key in [*prev.GROUPS, "large_csi"]:
        g = "large" if key == "large_csi" else key
        rows, pick, years = describe_group(key, bases.loc[g], prev.MONTHS, training)
        scores.extend(rows)
        picks.append(pick)
        annual.extend(years)
    yearcols = [
        "group",
        "id",
        "fold",
        "year",
        "books",
        "gain_bp",
        "candidate_es_bp",
        "daily_es_bp",
        "es_margin_bp",
        "passed",
    ]
    for name, df in (
        ("screen", pd.DataFrame(scores)),
        ("picks", pd.DataFrame(picks)),
        ("annual", pd.DataFrame(annual, columns=yearcols)),
    ):
        df.to_csv(
            HERE / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.12g"
        )


if __name__ == "__main__":
    main()
