"""Reconstruct the published modules, gates, winner and worst annual tail from the small tables."""

import csv
import sys
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(stem, folder=HERE):
    with (folder / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def same(a, b):
    assert isclose(float(a), float(b), abs_tol=2e-7, rel_tol=1e-10), (a, b)


def check():
    picks, screen, annual, samples = map(read, ("picks", "screen", "annual", "validation"))
    market_audit = read("market_validation")
    comparisons = read("beta_pairs")
    assert [len(r) for r in (picks, screen, annual, samples, market_audit, comparisons)] == [
        10,
        1440,
        18720,
        384,
        192,
        480,
    ]
    menu = list(product((5, 10, 15, 20), ("S", "R"), "DFW", range(2), range(2)))
    menu += [(p, s, a, w, "M") for p, s, a, w, b in menu if b]
    ordered = [f"{p}{s}{a}-{w}{b}" for p, s, a, w, b in menu]
    years = defaultdict(list)
    for r in annual:
        years[r["group"], r["id"]].append(r)
    assert len(years) == 1440
    matched = 0
    for old in read("annual", HERE.parent / "20261125_cn_beta_limits"):
        if not old["base"].endswith("WR") or old["setting"] not in ("off", "1.5/0.75"):
            continue
        rule = old["base"][:-2] + ("RW-10" if old["setting"] == "off" else "RW-11")
        current = next(v for v in years[old["group"], rule] if v["year"] == old["year"])
        same(current["gain_bp"], old["gain_vs_daily_bp"])
        same(current["candidate_es_bp"], old["own_es_bp"])
        assert current["passed"] == old["passed"]
        matched += 1
    assert matched == 1040
    groups = {p["group"] for p in picks}
    assert len(groups) == 10
    factors = read("factor_stats")
    windows = read("market_windows")
    assert len(factors) == 10 and {r["group"] for r in factors} == groups
    assert all(
        int(r["books"]) == 77000 and -1 <= float(r["mean_book_csi300_return_correlation"]) <= 1
        for r in factors
    )
    assert len({r["month"] for r in windows}) == len(windows) == 154
    assert len({r["prices_sha256"] for r in windows}) == 1
    assert all(
        int(r["observations"]) == 60 and r["first_return"] < r["last_return"] < r["issue"] for r in windows
    )
    for pick in picks:
        g = pick["group"]
        records = [r for r in screen if r["group"] == g]
        assert [r["id"] for r in records] == ordered
        eligible = []
        for r, (p, s, a, w, b) in zip(records, menu):
            assert int(r["period"]) == p and r["schedule"] == {"S": "同步", "R": "随机错峰"}[s]
            assert r["action"] == {"D": "回 Delta", "F": "固定 0.05 到边", "W": "1 倍 WW 到边"}[a]
            assert (r["weekend"] == "True") == bool(w) and (r["beta"] == "True") == bool(b)
            assert r["beta_factor"] == {0: "关", 1: "账本", "M": "沪深300"}[b]
            ys = years[g, r["id"]]
            assert len(ys) == 13 and {int(y["year"]) for y in ys} == set(range(2013, 2026))
            assert sum(int(y["books"]) for y in ys) == 77000
            passed = sum(float(y["gain_bp"]) >= 0 and float(y["es_margin_bp"]) > 0 for y in ys)
            assert int(r["years_passed"]) == passed
            same(r["gain_bp"], sum(float(y["gain_bp"]) * int(y["books"]) for y in ys) / 77000)
            worst = min(ys, key=lambda y: float(y["candidate_es_bp"]))
            assert r["worst_year"] == worst["year"]
            same(r["worst_year_own_es_bp"], worst["candidate_es_bp"])
            same(r["worst_year_daily_es_bp"], worst["daily_es_bp"])
            if passed == 13:
                eligible.append(r)
        assert int(pick["qualified"]) == len(eligible)
        assert int(pick["books"]) == 77000 and int(pick["book_weekends"]) == 3951500
        if eligible:
            best = max(eligible, key=lambda r: float(r["mean_net_bp"]))
            for field in ("id", "action", "period", "schedule", "beta", "weekend", "worst_year"):
                assert pick[field] == best[field]
            for field in ("gain_bp", "paired_es_bp", "worst_year_own_es_bp", "worst_year_daily_es_bp"):
                same(pick[field], best[field])
        else:
            assert pick["id"] == "daily"
            for k in ("gain_bp", "paired_es_bp", "weekend_es_bp"):
                same(pick[k], 0)
            same(pick["worst_year_own_es_bp"], pick["worst_year_daily_es_bp"])
        byid = {r["id"]: r for r in records}
        for r in (r for r in comparisons if r["group"] == g):
            book, market = byid[r["book_id"]], byid[r["market_id"]]
            assert (
                book["id"][:-1] == market["id"][:-1]
                and book["beta_factor"] == "账本"
                and market["beta_factor"] == "沪深300"
            )
            same(r["market_minus_book_net_bp"], float(market["gain_bp"]) - float(book["gain_bp"]))
            same(
                r["market_minus_book_net_bp"],
                sum(
                    float(r[k])
                    for k in (
                        "fee_saving_bp",
                        "impact_saving_bp",
                        "financing_saving_bp",
                        "stock_pnl_change_bp",
                    )
                ),
            )
            same(r["paired_es_change_bp"], float(market["paired_es_bp"]) - float(book["paired_es_bp"]))
        for factor, field in (("账本", "book_menu_id"), ("沪深300", "market_menu_id")):
            candidates = [r for r in eligible if r["beta_factor"] in ("关", factor)]
            rid = max(candidates, key=lambda r: float(r["mean_net_bp"]))["id"] if candidates else "daily"
            assert pick[field] == rid
    for month in ("201301", "201506", "202001", "202511"):
        assert {s["id"] for s in samples + market_audit if s["month"] == month} == set(ordered)
    assert all(
        float(s["cash_error_cny"]) < 0.002 and float(s["weekend_error_bp"]) < 0.001
        for s in samples + market_audit
    )
    print(
        "Study 44: 144 distinct cells, 18,720 yearly screens, 480 beta pairs, 10 decisions and 576 scenario replays verified."
    )


def recheck_book_tails():
    import numpy as np
    from market44 import MARKET_LABELS, MARKET_OUT
    from run44 import LABELS, OUT, prev

    def lower_five_percent(values):
        values = np.sort(np.concatenate(values))
        assert len(values) % 20 == 0
        return values[: len(values) // 20].mean(dtype=np.float64)

    for pick in read("picks"):
        g = pick["group"]
        rid = pick["id"]
        market = rid in MARKET_LABELS
        j = MARKET_LABELS.index(rid) if market else 96 if rid == "daily" else LABELS.index(rid)
        paired = []
        annual_pick = []
        annual_daily = []
        weekends = []
        for m in prev.MONTHS:
            with np.load(OUT / f"{m}.npz") as f, np.load(MARKET_OUT / f"{m}.npz") as other:
                src = other if market else f
                x = np.column_stack((src[g][:, j, 0], f[g][:, 96, 0])) / (300 * prev.SIZE[g])
                paired.append(x[:, 0] - x[:, 1])
                if m // 100 == int(pick["worst_year"]):
                    annual_pick.append(x[:, 0])
                    annual_daily.append(x[:, 1])
                if rid != "daily":
                    weekends.append(src[g + "_week"][:, j].ravel().copy())
        same(lower_five_percent(paired), pick["paired_es_bp"])
        same(lower_five_percent(annual_pick), pick["worst_year_own_es_bp"])
        same(lower_five_percent(annual_daily), pick["worst_year_daily_es_bp"])
        same(lower_five_percent(weekends) if weekends else 0.0, pick["weekend_es_bp"])
    print(
        "Study 44: selected annual, matched-book and weekend tail means independently sorted from monthly ledgers."
    )


if __name__ == "__main__":
    check()
    if "--books" in sys.argv:
        recheck_book_tails()
