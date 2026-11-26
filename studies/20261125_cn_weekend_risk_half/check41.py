"""Verify the published comparison against the independent annual screen and paired records."""

import csv
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def equal(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-8, abs_tol=3e-7), (x, y)


def check():
    picks, screen, pairs, annual, validation, alignment = map(
        read, ("picks", "screen", "pairs", "annual", "validation", "weekday_alignment")
    )
    rules = [f"{p}{a}{s}" for p in (5, 10, 15, 20) for a in "DFW" for s in "RH"]
    assert (
        len(picks) == 10
        and len(screen) == 240
        and len(pairs) == 120
        and len(annual) == 3120
    )
    assert len(validation) == 80 and len(alignment) == 160
    contracts = read("daily_validation")
    assert len({r["month"] for r in contracts}) == 154
    assert max(float(r["max_error_cny"]) for r in contracts) < 0.002
    for found in picks:
        group = found["group"]
        records = {r["rule"]: r for r in screen if r["group"] == group}
        assert set(records) == set(rules)
        qualified = []
        for rule in rules:
            row = records[rule]
            Y = [r for r in annual if r["group"] == group and r["rule"] == rule]
            assert len(Y) == 13 and {int(r["year"]) for r in Y} == set(
                range(2013, 2026)
            )
            books = sum(int(r["books"]) for r in Y)
            assert books == int(found["books"]) == 77000
            passed = sum(
                float(y["mean_gain_bp"]) >= 0 and float(y["tail_margin_bp"]) > 0
                for y in Y
            )
            assert int(row["years_passed"]) == passed
            if passed == 13:
                qualified.append(row)
            equal(
                row["gain_bp"],
                sum(float(y["mean_gain_bp"]) * int(y["books"]) for y in Y) / books,
            )
        best = (
            max(qualified, key=lambda r: float(r["mean_net_bp"]))["rule"]
            if qualified
            else "daily"
        )
        assert best == found["id"] and int(found["qualified"]) == len(qualified)
        equal(found["chosen_gain_bp"], records[best]["gain_bp"] if qualified else 0.0)
        assert (
            int(found["weeks_used"]) <= int(found["weeks_total"])
            and float(found["max_daily_error_cny"]) < 0.002
        )
        base = (
            best
            if qualified
            else max(
                records.values(),
                key=lambda r: (int(r["years_passed"]), float(r["mean_net_bp"])),
            )["rule"]
        )
        assert found["random"] == base[:-1] + "R" and found["high"] == base[:-1] + "H"
        all_pairs = [r for r in pairs if r["group"] == group]
        assert len(all_pairs) == 12
        for pair in all_pairs:
            R, H = records[pair["random"]], records[pair["high"]]
            assert (
                R["rule"][:-1] == H["rule"][:-1]
                and R["rule"][-1] + H["rule"][-1] == "RH"
            )
            equal(
                pair["high_minus_random_net_bp"],
                float(H["gain_bp"]) - float(R["gain_bp"]),
            )
            equal(
                pair["weekend_es_change_bp"],
                float(H["weekend_es_bp"]) - float(R["weekend_es_bp"]),
            )
        match = next(p for p in all_pairs if p["random"] == found["random"])
        for field in (
            "high_minus_random_net_bp",
            "random_weekend_es_bp",
            "high_weekend_es_bp",
            "weekend_es_change_bp",
        ):
            equal(match[field], found[field])
        audit = [v for v in validation if v["group"] == group]
        assert len(audit) == 8 and {int(v["month"]) for v in audit} == {
            201301,
            201506,
            202001,
            202511,
        }
        for v in audit:
            assert (
                float(v["parts_error_cny"]) < 0.002
                and float(v["weekend_error_bp"]) < 0.001
            )
            assert int(v["max_extra_orders"]) <= (
                50 if group in ("r100", "large", "small", "lowvol", "highvol") else 25
            )
    print(
        "Study 41: 24 rules, 10 groups, 3,120 annual gates, 120 matched pairs and 80 independent replays verified."
    )


if __name__ == "__main__":
    check()
