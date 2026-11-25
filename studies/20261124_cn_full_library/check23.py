"""Validate the common rule menu, annual gates and increment amounts from committed tables."""

import csv
import gzip
from collections import defaultdict
from itertools import groupby
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def eq(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-9, abs_tol=3e-8), (x, y)


def main():
    ids = {r["sid"] for r in rows("catalog.csv")}
    aliases = {r["sid"]: r["same_results_as"] for r in rows("aliases.csv")}
    assert set(aliases).issubset(ids) and set(aliases.values()).issubset(ids - set(aliases))
    d = {r["group"]: r for r in rows("decisions.csv")}
    s = {(r["group"], r["sid"]): r for r in rows("all_rules.csv")}
    assert len(ids) == 1841 and len(d) == 10 and len(s) == len(ids) * len(d)
    passed = defaultdict(dict)
    visited = set()
    with gzip.open(HERE / "annual.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for (g, sid), items in groupby(csv.DictReader(f), lambda row: (row["group"], row["sid"])):
            annual = list(items)
            assert sid in ids and g in d and (g, sid) not in visited
            visited.add((g, sid))
            assert [int(r["year"]) for r in annual] == list(range(2013, 2026))
            assert all(int(r["books"]) == (5500 if r["year"] in ("2016", "2025") else 6000) for r in annual)
            checked = s[g, sid]
            joint = sum(float(r["gain_bp"]) >= 0 and float(r["tail_gain_bp"]) > 0 for r in annual)
            assert joint == int(checked["joint_years"])
            eq(min(float(r["tail_gain_bp"]) for r in annual), checked["min_tail_bp"])
            for field in ("gain_bp", "saved_bp"):
                eq(sum(float(r[field]) * int(r["books"]) for r in annual) / 77000, checked[field])
            if joint == 13:
                passed[g][sid] = float(checked["gain_bp"])
    assert visited == s.keys()
    for g, r in d.items():
        win, prior = (s[g, r[k]] for k in ("winner", "previous"))
        assert int(r["passing"]) == len(passed[g])
        assert int(r["distinct_passing"]) == len({aliases.get(k, k) for k in passed[g]})
        eq(max(passed[g].values()), passed[g][r["winner"]])
        assert (r["winner"] != r["previous"]) == (r["changed"] == "True")
        for col in ("gain", "saved", "holding", "linear_saved"):
            delta = float(win[col + "_bp"]) - float(prior[col + "_bp"])
            eq(delta, r["increment_" + col + "_bp"])
            # Independently rounded bp inputs have at most 0.00003 yuan rounding error.
            assert abs(delta * int(r["stocks"]) * 300 - float(r["increment_" + col + "_cny"])) < 0.001
        eq(float(r["increment_saved_bp"]) + float(r["increment_holding_bp"]), r["increment_gain_bp"])
    print(
        "Report 23: verified 239,330 annual entries, ten common-menu winners and incremental fee attribution."
    )


if __name__ == "__main__":
    main()
