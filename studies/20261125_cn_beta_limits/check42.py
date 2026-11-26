"""Verify the annual gates, paired comparisons, and the published cash decomposition."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE / f"{file}.csv").open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def near(a, b):
    assert isclose(float(a), float(b), abs_tol=2e-7, rel_tol=2e-9), (a, b)


def check():
    picks = read("picks")
    screen = read("screen")
    annual = read("annual")
    pairs = read("pairs")
    params = read("parameters")
    assert [len(x) for x in (picks, screen, annual, pairs, params)] == [10, 520, 6760, 240, 60]
    yearly = defaultdict(list)
    for r in annual:
        yearly[r["group"], r["base"], r["setting"]].append(r)
    indexed = {(r["group"], r["base"], r["setting"]): r for r in screen}
    assert len(indexed) == len(yearly) == 520
    for key, group in yearly.items():
        assert {int(r["year"]) for r in group} == set(range(2013, 2026))
        counts = sum(int(r["books"]) for r in group)
        assert counts == 77000
        passed = sum(float(r["gain_vs_daily_bp"]) >= 0 and float(r["tail_margin_bp"]) > 0 for r in group)
        assert passed == int(indexed[key]["years_passed"])
        near(
            indexed[key]["gain_vs_daily_bp"],
            sum(float(r["gain_vs_daily_bp"]) * int(r["books"]) for r in group) / counts,
        )
    for row in pairs:
        g, base = row["group"], row["base"]
        off = indexed[g, base, "off"]
        on = indexed[g, base, "1.5/0.75"]
        near(row["net_change_bp"], float(on["mean_net_bp"]) - float(off["mean_net_bp"]))
        near(row["weekend_es_change_bp"], float(on["weekend_es_bp"]) - float(off["weekend_es_bp"]))
    for r in picks:
        g = r["group"]
        cand = [
            s
            for s in screen
            if s["group"] == g and s["official"] == "True" and int(s["years_passed"]) == 13
        ]
        assert len(cand) == int(r["on_qualified"]) + int(r["off_qualified"])
        best = (
            max(cand, key=lambda s: float(s["mean_net_bp"]))
            if cand
            else {"base": "daily", "setting": "off", "gain_vs_daily_bp": 0}
        )
        assert (r["base"], r["setting"]) == (best["base"], best["setting"])
        near(r["gain_vs_daily_bp"], best["gain_vs_daily_bp"])
        for s in (p for p in params if p["group"] == g):
            assert s["base"] == r["frozen"] and float(s["trigger_share"]) <= 1
            near(
                s["net_change_bp"],
                float(s["stock_change_bp"])
                - float(s["funding_change_bp"])
                - float(s["extra_fee_impact_bp"]),
            )
            if s["setting"] == "1.5/0.75":
                near(s["net_change_bp"], r["original_net_change_bp"])
                near(s["weekend_es_change_bp"], r["original_weekend_change_bp"])
    industrial = read("industrial_parameters")
    industrial_years = read("industrial_annual")
    assert len(industrial) == 6 and len(industrial_years) == 78
    for r in industrial:
        yrs = [v for v in industrial_years if v["setting"] == r["setting"]]
        assert len(yrs) == 13
        assert int(r["years_passed"]) == sum(
            float(v["gain_vs_daily_bp"]) >= 0 and float(v["tail_margin_bp"]) > 0 for v in yrs
        )
        if r["setting"] in ("off", "1.5/0.75"):
            match = indexed["C03", "10FR", r["setting"]]
            near(match["gain_vs_daily_bp"], r["gain_vs_daily_bp"])
            near(match["weekend_es_bp"], r["weekend_es_bp"])
    samples = read("validation")
    assert len(samples) == 80 and {r["group"] for r in samples} == {r["group"] for r in picks}
    assert all(
        float(r["cash_error_cny"]) < 0.002
        and float(r["weekend_error_bp"]) < 0.001
        and float(r["metrics_error"]) < 1e-8
        for r in samples
    )
    print(
        "Study 42: 240 matched toggles, 60 parameter rows, 6760 annual screens, 10 decisions and 80 CPU replays verified."
    )


if __name__ == "__main__":
    check()
