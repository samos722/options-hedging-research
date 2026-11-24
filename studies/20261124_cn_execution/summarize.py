"""Report lot-versus-continuous comparisons on identical original books and dated liquidity samples."""

import numpy as np
import pandas as pd
from execution import CACHE, HERE, NOTIONAL, RULES, STATS


def write(frame, name):
    frame.to_csv(HERE / name, index=False, float_format="%.8f", lineterminator="\n")


def ratio(a, b):
    return 100 * a / b if b else np.nan


def score(group, names, books, year, expected):
    # Floor to 5% for descriptive incomplete samples. The formal gate needs every book.
    n = len(books)
    k = n // 20
    rows = []
    if not k:
        return rows
    bp = names * NOTIONAL / 10000
    for r, rule in enumerate(RULES):
        for clock, mode in enumerate(("continuous", "lots")):
            a = books[:, clock]
            net = a[:, r, 0]
            daily = a[:, 0, 0]
            gains = net - daily
            saved = a[:, 0, 1] - a[:, r, 1]
            daily_tail = np.sort(daily, kind="stable")[:k].mean()
            tail = np.sort(net, kind="stable")[:k].mean()
            pair = np.sort(gains, kind="stable")[:k].mean()
            rows.append(
                {
                    "group": group,
                    "rule": rule,
                    "mode": mode,
                    "year": year,
                    "names": names,
                    "books": n,
                    "expected": expected,
                    "tail_books": k,
                    "complete": n == expected,
                    "mean_cny": net.mean(),
                    "gain_bp": gains.mean() / bp,
                    "saved_bp": saved.mean() / bp,
                    "other_bp": (gains - saved).mean() / bp,
                    "cost_pct": ratio(saved.mean(), gains.mean()),
                    "daily_tail_cny": daily_tail,
                    "tail_cny": tail,
                    "tail_gain_bp": (tail - daily_tail) / bp,
                    "paired_tail_bp": pair / bp,
                    "daily_cost_bp": a[:, 0, 1].mean() / bp,
                }
            )
    return rows


def main():
    annual, capacity, coverage = [], [], []
    for year in range(2013, 2026):
        groups = {}
        counts = {}
        sizes = {}
        months = 11 if year == 2025 else 12
        for month in range(1, months + 1):
            m = year * 100 + month
            with np.load(CACHE / f"{m}.npz") as z:
                for g, row in zip(z["groups"], z["coverage"], strict=True):
                    requested, complete, names, missing_contracts = row
                    assert len(z[g]) == complete and requested == 500
                    coverage.append(
                        {
                            "group": g,
                            "month": m,
                            "requested": requested,
                            "complete": complete,
                            "names": names,
                            "missing_contracts": missing_contracts,
                        }
                    )
                    sizes[g] = names
                    groups.setdefault(g, []).append(z[g])
                    if g not in counts:
                        counts[g] = z[g + "_counts"].copy()
                    else:
                        counts[g] += z[g + "_counts"]
        for g, parts in groups.items():
            annual += score(g, sizes[g], np.concatenate(parts), year, months * 500)
            for r, rule in enumerate(RULES):
                capacity.append(
                    dict(
                        group=g,
                        rule=rule,
                        year=year,
                        **dict(zip(STATS, counts[g][r], strict=True)),
                    )
                )
    frame = pd.DataFrame(annual)
    traffic = pd.DataFrame(capacity)
    for col, total in [
        ("weekend_regular_cny", "regular_cny"),
        ("over_1pct_adv", "regular_orders"),
        ("over_5pct_adv", "regular_orders"),
        ("close5_orders", "regular_orders"),
        ("over_1pct_close5", "close5_orders"),
        ("over_5pct_close5", "close5_orders"),
        ("over_10pct_close5", "close5_orders"),
    ]:
        traffic[col + "_pct"] = 100 * traffic[col] / traffic[total].replace(0, np.nan)
    write(pd.DataFrame(coverage), "coverage.csv")
    write(traffic, "capacity.csv")
    write(frame, "annual.csv")
    rows = []
    for (g, r), data in frame.groupby(["group", "rule"], sort=False):
        row = {"group": g, "rule": r}
        for mode, a in data.groupby("mode", sort=False):
            for col in ("gain_bp", "saved_bp", "other_bp"):
                row[mode + "_" + col] = np.average(a[col], weights=a.books)
            row[mode + "_passed"] = (
                int(((a.tail_gain_bp >= 0) & a.complete).sum())
                if r != "daily"
                else np.nan
            )
            row[mode + "_nperiods"] = int(a.complete.sum())
            full = a[a.complete]
            row[mode + "_worst_tail_bp"] = full.tail_gain_bp.min()
            row[mode + "_recent_tail_bp"] = (
                a[a.year == 2025].tail_gain_bp.iloc[0]
                if (a.year == 2025).any()
                else np.nan
            )
            row["covered_books"] = int(a.books.sum())
        row["lots_delta_bp"] = row["lots_gain_bp"] - row["continuous_gain_bp"]
        row["lots_cost_pct"] = ratio(row["lots_saved_bp"], row["lots_gain_bp"])
        rows.append(row)
    write(pd.DataFrame(rows), "summary.csv")


if __name__ == "__main__":
    main()
