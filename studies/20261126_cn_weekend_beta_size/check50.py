"""Reconstruct gates and the chosen policies using only the published research tables."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-7), (a, b)


def main():
    score = rows("screen.csv")
    years = defaultdict(list)
    for r in rows("annual.csv"):
        years[r["group"], r["id"], r["fold"]].append(r)
    pick = rows("picks.csv")
    frozen = {r["group"]: r for r in rows("train_frozen.csv")}
    audit = rows("validation.csv")
    assert len(score) == 396 and len(pick) == 11 and len(audit) == 216
    ids = [f"Q{pct}-B{b}" for pct in (0, 10, 25, 50, 75, 100) for b in range(6)]
    assert len(years) == 396 * 3
    for r in score:
        for fold, n, bs in (("train", 7, 41500), ("test", 5, 29500), ("full", 13, 77000)):
            annual = years[r["group"], r["id"], fold]
            assert len(annual) == n and sum(int(x["books"]) for x in annual) == bs
            for x in annual:
                close(float(x["candidate_es_bp"]) - float(x["daily_es_bp"]), x["es_margin_bp"])
                assert (x["passed"] == "True") == (float(x["gain_bp"]) >= 0 and float(x["es_margin_bp"]) > 0)
            assert sum(x["passed"] == "True" for x in annual) == int(r[fold + "_passed"])
            close(r[fold + "_gain_bp"], sum(float(x["gain_bp"]) * int(x["books"]) for x in annual) / bs)
        close(
            r["test_gain_bp"],
            sum(
                float(r[f])
                for f in ("fee_saving_bp", "impact_saving_bp", "financing_saving_bp", "stock_pnl_change_bp")
            ),
        )
        assert (
            0
            <= float(r["filled_per_week"])
            <= float(r["selected_per_week"]) + 1e-8
            <= float(r["max_names"]) + 1e-7
        )
        if int(r["cap_pct"]):
            assert 0 <= float(r["cap_hit_rate"]) <= 1
        if int(r["beta"]) == 0:
            close(r["beta_days_per_book"], 0)
    for r in pick:
        old = frozen[r["group"]]
        assert old["id"] == r["id"] and old["eligible"] == r["train_qualified"]
        close(old["train_gain_bp"], r["train_gain_bp"])
        grid = [x for x in score if x["group"] == r["group"]]
        assert [x["id"] for x in grid] == ids
        for fold, n, field in (("train", 7, "id"), ("full", 13, "full_winner_id")):
            eligible = [x for x in grid if int(x[fold + "_passed"]) == n]
            assert len(eligible) == int(r[fold + "_qualified"])
            winner = max(eligible, key=lambda x: float(x[fold + "_gain_bp"])) if eligible else None
            assert r[field] == (winner["id"] if winner else "daily")
            if winner and fold == "train":
                for col in (
                    "test_gain_bp",
                    "test_passed",
                    "test_paired_es_bp",
                    "test_weekend_es_bp",
                    "selected_per_week",
                    "filled_per_week",
                    "beta_days_per_book",
                ):
                    close(r[col], winner[col])
    for month in (201301, 202101, 202511):
        for market in (False, True):
            subset = [x for x in audit if int(x["month"]) == month and (x["group"] == "large_csi") == market]
            assert [x["id"] for x in subset] == ids
    assert all(
        float(x["cash_error_cny"]) < 0.002
        and float(x["week_error_bp"]) < 0.001
        and float(x["statistics_error"]) < 1e-8
        for x in audit
    )
    print(
        "Study 50: all 396 configurations, 9,900 annual tests, 11 frozen / full selections and 216 independent cash and execution replays verified."
    )


if __name__ == "__main__":
    main()
