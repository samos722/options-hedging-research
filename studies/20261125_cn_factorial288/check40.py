"""Validate the entire published screen; --books additionally reconstructs the ten chosen tails by sorting local books."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def same(a, b, tol=2e-7):
    assert isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol), (a, b)


def check():
    grid = read("grid")
    candidates = {r["id"] for r in grid if r["candidate"] == "True"}
    configs = {tuple(r[c] for c in ("period", "schedule", "action", "weekend", "wed", "beta")) for r in grid}
    assert len(grid) == len(configs) == 288 and len(candidates) == 216
    screen = read("screen")
    years = defaultdict(list)
    for r in read("annual"):
        years[r["group"], r["id"]].append(r)
    assert len(screen) == len(years) == 2880
    rank = defaultdict(list)
    for r in screen:
        runs = years[r["group"], r["id"]]
        assert len(runs) == 13 and {int(a["year"]) for a in runs} == set(range(2013, 2026))
        assert sum(int(a["books"]) for a in runs) == 77000
        passed = 0
        for a in runs:
            delta = float(a["own_es_bp"]) - float(a["daily_es_bp"])
            same(delta, a["margin_bp"])
            same(float(a["mean_net_bp"]) - float(a["daily_mean_net_bp"]), a["mean_gain_bp"])
            ok = float(a["mean_gain_bp"]) >= 0 and delta > 0
            assert ok == (a["passed"] == "True")
            passed += ok
        assert passed == int(r["years_passed"])
        same(sum(float(a["mean_gain_bp"]) * int(a["books"]) / 77000 for a in runs), r["gain_bp"])
        same(min(float(a["margin_bp"]) for a in runs), r["min_tail_margin_bp"])
        same(float(r["saved_bp"]) + float(r["financing_bp"]) + float(r["stock_bp"]), r["gain_bp"])
        if passed == 13 and r["id"] in candidates:
            rank[r["group"]].append(r)
    picks = read("picks")
    assert len(picks) == len({r["group"] for r in picks}) == 10
    for r in picks:
        choices = rank[r["group"]]
        assert len(choices) == int(r["qualified"])
        if choices:
            best = min(choices, key=lambda x: (-float(x["gain_bp"]), x["id"]))
            assert r["id"] == best["id"]
            for field in ("gain_bp", "saved_bp", "paired_es_bp", "own_es_bp", "daily_es_bp"):
                same(r[field], best[field])
        else:
            assert r["id"] == "R20-311"
            same(r["gain_bp"], 0)
            same(r["paired_es_bp"], 0)
    pairs = read("correlation_pairs")
    assert len(pairs) == 1440 and len({(p["group"], p["ranked"]) for p in pairs}) == 1440
    print("Study 40: 288 unique settings, 2,880 screens, 37,440 annual gates and all ten picks verified.")


def books():
    import numpy as np
    from run40 import MONTHS, OUT, SIZE

    samples = read("picks")
    years = np.repeat(np.array(MONTHS) // 100, 500)
    for r in samples:
        g = r["group"]
        k = 288 if r["id"] == "R20-311" else int(r["id"][1:]) - 1
        batches = []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f:
                assert float(f["max_error_cny"]) < 0.002
                batches.append(f[g][:, [k, 288], :] / (SIZE[g] * 300.0))
        table = np.concatenate(batches)

        def tail(x):
            return np.sort(x)[: len(x) // 20].mean()

        gain = table[:, 0, 0] - table[:, 1, 0]
        same(tail(gain), r["paired_es_bp"])
        same(gain.mean(), r["gain_bp"])
        same((table[:, 1, 1:3] - table[:, 0, 1:3]).sum(axis=1).mean(), r["saved_bp"])
        worst = years == int(r["worst_year"])
        same(tail(table[worst, 0, 0]), r["own_es_bp"])
        same(tail(table[worst, 1, 0]), r["daily_es_bp"])
    print("Study 40: full sort of the selected 770,000 paired book records agrees.")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--books", action="store_true")
    check()
    if args.parse_args().books:
        books()
