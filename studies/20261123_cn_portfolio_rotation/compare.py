"""Compare legacy and adaptive rules on matched A-share issuance books."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261123_cn_lowvol_rotation"))
from dynamic import NAMES, score
from sources import market_inputs, prepare_2025
from inputs import MONTHS
from evaluate import BOOKS, GROUPS, RULES, memberships, allocations
from simulator import NOTIONAL, contract_terms, path_ledgers

OLD = HERE.parent / "20261123_cn_portfolio_recommendations"
CASES = {
    k: v for k, v in GROUPS.items() if k not in ("ind_other", "ind_cons", "lowvol")
}
SIZE = {
    k: 60 if k == "div" else 50 if k == "r50" or k.startswith("ind_") else 100
    for k in CASES
}
EXTRA = ["market_band", "policy_band", "corr_band", "gamma_band", "stack_band"]
METHODS = RULES + NAMES[2:] + EXTRA
CACHE = ROOT / "outputs" / HERE.name


def write(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.9f")


def baseline_2025(z, groups, month):
    # Same original periodic phases, beta allocations and blocked-order retries.
    spot, sd, adv = (z[k].astype(float) for k in ("S", "sd", "adv"))
    delta, width, fix, option = contract_terms(z["dm"], spot, sd, "anniversary")
    net, trades, ends = path_ledgers(
        spot, sd, adv, z["lim"], z["mk"], z["dm"], delta, width, fix, option
    )
    output = {}
    for g, ids in groups.items():
        book = np.empty((500, len(RULES), 3))
        for j, slot in enumerate(allocations(g, ids, z["history"], month)):
            term = ends[1, ids, slot]
            book[:, j, 0] = net[1, ids, slot].sum(axis=1)
            book[:, j, 1] = trades[1, ids, slot].sum(axis=1)
            book[:, j, 2] = np.where((term > 0).all(axis=1), term.max(axis=1), 0)
        output[g] = book
    return output


def monthly(z, month, market):
    rosters = {k: v for k, v in memberships(z, month) if k in CASES}
    if month < 202500:
        with np.load(BOOKS / f"{month // 100}-{month % 100:02d}.npz") as cache:
            orig = {g: cache[g][0, 1].transpose(1, 0, 2) for g in rosters}
    else:
        orig = baseline_2025(z, rosters, month)
    payload = {}
    for g, ids in rosters.items():
        assert ids.shape == (500, SIZE[g])
        a, end = score(z, month, market, ids=ids, band_mix=True)
        base = orig[g]
        assert (base[:, :, 2] > 0).all(), (g, month)
        for old, new in ((0, 0), (3, 1), (2, len(NAMES))):
            np.testing.assert_allclose(
                base[:, old, 0], a[:, new, 0], rtol=0, atol=0.001
            )
            np.testing.assert_array_equal(base[:, old, 1], a[:, new, 2])
        use = list(range(2, len(NAMES))) + list(range(len(NAMES) + 1, len(NAMES) + 6))
        new = a[:, use][:, :, [0, 2]]
        payload[g] = np.concatenate([base[:, :, :2], new], axis=1)
        payload[g + "_end"] = max(end, int(base[:, :, 2].max()))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f"{month}-writing.npz"
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE / f"{month}.npz")


def period_rows(g, books, period, end):
    values = np.concatenate(books)
    net, trades = values[:, :, 0], values[:, :, 1]
    n = len(net)
    assert n % 500 == 0 and net.shape == (n, len(METHODS)) and np.isfinite(values).all()
    k = n // 20
    tail = np.partition(net, k - 1, axis=0)[:k].mean(axis=0)
    np.testing.assert_allclose(
        tail, np.sort(net, axis=0)[:k].mean(axis=0), atol=1e-6, rtol=0
    )
    bp = SIZE[g] * NOTIONAL / 10000
    return [
        dict(
            group=g,
            period=period,
            rule=rule,
            names=SIZE[g],
            books=n,
            tail_books=k,
            daily_tail_cny=tail[0],
            tail_cny=tail[i],
            tail_gain_bp=(tail[i] - tail[0]) / bp,
            mean_cny=net[:, i].mean(),
            mean_gain_bp=(net[:, i] - net[:, 0]).mean() / bp,
            fills_per_name=trades[:, i].mean() / SIZE[g],
            last_settlement=end,
        )
        for i, rule in enumerate(METHODS)
    ]


def collect(year):
    batches = {g: [] for g in CASES}
    ends = {g: [] for g in CASES}
    coverage, rows = [], []
    for m in range(1, 13):
        month = year * 100 + m
        if month == 202512:
            coverage.extend(
                dict(
                    group=g,
                    month=month,
                    books=0,
                    status="not_due",
                )
                for g in CASES
            )
            continue
        with np.load(CACHE / f"{month}.npz") as data:
            for g in CASES:
                assert g in data, (g, month)
                coverage.append(
                    dict(
                        group=g,
                        month=month,
                        books=500,
                        status="settled",
                    )
                )
                values = data[g]
                end = int(data[g + "_end"])
                batches[g].append(values)
                ends[g].append(end)
                if year == 2025:
                    rows.extend(period_rows(g, [values], str(month), end))
    for g in CASES:
        if year == 2025 or len(batches[g]) == 12:
            rows.extend(
                period_rows(
                    g,
                    batches[g],
                    "2025_settled" if year == 2025 else str(year),
                    max(ends[g]),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def historic(first, last):
    market = market_inputs()
    records, coverage = [], []
    for year in range(first, last + 1):
        for m in range(1, 13):
            month = 100 * year + m
            with np.load(MONTHS / f"{year}-{m:02d}.npz") as z:
                monthly(dict(z), month, market)
        a, b = collect(year)
        records.append(a)
        coverage.append(b)
        print("Completed", year, flush=True)
    return pd.concat(records), pd.concat(coverage)


def ranked(frame):
    return (
        frame.groupby(["group", "rule"], sort=False)
        .agg(
            years=("period", "size"),
            passed=("tail_gain_bp", lambda x: (x > 0).sum()),
            mean_gain_bp=("mean_gain_bp", "mean"),
            worst_tail_bp=("tail_gain_bp", "min"),
            fills=("fills_per_name", "mean"),
        )
        .reset_index()
    )


def prior_picks():
    table = pd.read_csv(OLD / "recommendations.csv")
    return (
        table.query("term=='anniversary' and clock=='next'")
        .set_index("group")
        .recommended.to_dict()
    )


def choices(scores):
    original = prior_picks()
    picks = {}
    for g, t in scores.groupby("group"):
        eligible = t[t.worst_tail_bp > 0].copy()
        eligible["old"] = eligible.rule == original[g]
        eligible = eligible.sort_values(
            ["mean_gain_bp", "fills", "old"],
            ascending=[False, True, False],
            kind="stable",
        )
        picks[g] = eligible.rule.iloc[0] if len(eligible) else "daily"
    return picks


def develop():
    data, cov = historic(2013, 2017)
    assert data.last_settlement.max() < 20190101
    write(data, "development.csv")
    write(cov, "coverage_development.csv")
    picks = choices(ranked(data))
    write(pd.DataFrame(picks.items(), columns=["group", "rule"]), "frozen.csv")


def later():
    data, cov = historic(2018, 2024)
    write(data, "later.csv")
    write(cov, "coverage_later.csv")
    all_years = pd.concat(
        [pd.read_csv(HERE / "development.csv", dtype={"period": str}), data]
    )
    check = all_years[all_years.rule.isin(RULES)].sort_values(
        ["group", "period", "rule"]
    )
    legacy = pd.read_csv(OLD / "annual.csv", dtype={"year": str}).query(
        "term=='anniversary' and clock=='next'"
    )
    legacy = legacy[legacy.group.isin(CASES)].sort_values(["group", "year", "rule"])
    np.testing.assert_array_equal(
        check[["group", "period", "rule"]], legacy[["group", "year", "rule"]]
    )
    for c in ("daily_tail_cny", "tail_cny", "mean_gain_bp", "fills_per_name"):
        np.testing.assert_allclose(check[c], legacy[c], atol=1e-5, rtol=0)
    scores = ranked(all_years)
    write(scores, "ranking.csv")
    chosen = choices(scores)
    fixed = pd.read_csv(HERE / "frozen.csv").set_index("group").rule
    original = prior_picks()
    out = []
    for g, pick in chosen.items():
        rows = all_years[all_years.group == g]
        new = rows[rows.rule == pick]
        old = rows[rows.rule == original[g]]
        validation = rows[(rows.rule == fixed[g]) & (rows.period >= "2019")]
        out.append(
            dict(
                group=g,
                names=SIZE[g],
                years=len(new),
                original=original[g],
                recommended=pick,
                mean_gain_bp=new.mean_gain_bp.mean(),
                prior_gain_bp=old.mean_gain_bp.mean(),
                extra_cny=new.mean_cny.mean() - old.mean_cny.mean(),
                min_tail_bp=new.tail_gain_bp.min(),
                min_year=new.sort_values("tail_gain_bp").iloc[0].period,
                fills=new.fills_per_name.mean(),
                frozen=fixed[g],
                frozen_years=len(validation),
                frozen_passed=(validation.tail_gain_bp > 0).sum(),
                frozen_worst_bp=validation.tail_gain_bp.min(),
            )
        )
    write(pd.DataFrame(out), "recommendations.csv")


def recent():
    market = market_inputs()
    for m, z in prepare_2025(market, CASES):
        if m < 202512:
            monthly(z, m, market)
            print("Completed", m, flush=True)
    data, cov = collect(2025)
    write(data, "interim2025.csv")
    write(cov, "coverage2025.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["develop", "later", "recent"])
    set_num_threads(min(get_num_threads(), 8))
    {"develop": develop, "later": later, "recent": recent}[p.parse_args().stage]()
