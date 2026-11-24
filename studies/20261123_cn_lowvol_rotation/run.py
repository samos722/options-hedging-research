"""Score chronology-separated development, later years and complete 2025 cohorts."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads

from dynamic import BOOK_BP, NAMES, score
from sources import CACHE, HERE, market_inputs, prepare_2025
from inputs import MONTHS
from evaluate import BOOKS
from recheck import score_month


def write(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.8f")


def summarize(values, period, end):
    assert len(values) % 500 == 0
    k = len(values) // 20
    rows = []
    net, fees, fills = np.moveaxis(values, -1, 0)
    for rate in (1.0, 0.5):
        price = net + (1 - rate) * fees
        tails = np.sort(price, axis=0)[:k].mean(axis=0)
        np.testing.assert_allclose(
            tails,
            np.partition(price, k - 1, axis=0)[:k].mean(axis=0),
            rtol=0,
            atol=1e-5,
        )
        for s, name in enumerate(NAMES):
            rows.append(
                dict(
                    period=period,
                    rule=name,
                    fee_fraction=rate,
                    books=len(values),
                    tail_books=k,
                    daily_tail_cny=tails[0],
                    tail_cny=tails[s],
                    tail_gain_bp=(tails[s] - tails[0]) / BOOK_BP,
                    mean_gain_bp=np.mean(price[:, s] - price[:, 0]) / BOOK_BP,
                    fees_saved_bp=rate * np.mean(fees[:, 0] - fees[:, s]) / BOOK_BP,
                    fills_per_name=fills[:, s].mean() / 100,
                    last_settlement=end,
                )
            )
    return rows


def checked(z, month, market):
    result, end = score(z, month, market)
    controls = score_month(z, month, [0, 2, 8], False)
    np.testing.assert_allclose(result[:, :3], controls, atol=0.001, rtol=0)
    if month < 202500:
        with np.load(BOOKS / f"{month // 100}-{month % 100:02d}.npz") as f:
            legacy = f["lowvol"][0, 1, [0, 3], :, 0].T
        np.testing.assert_allclose(result[:, :2, 0], legacy, atol=0.001, rtol=0)
    return result, end


def old_years(first, last, market):
    rows = []
    for y in range(first, last + 1):
        batches, dates = [], []
        for m in range(1, 13):
            with np.load(MONTHS / f"{y}-{m:02d}.npz") as inp:
                values, end = checked(dict(inp), y * 100 + m, market)
            batches.append(values)
            dates.append(end)
        rows.extend(summarize(np.concatenate(batches), str(y), max(dates)))
        print("Verified yearly books", y, flush=True)
    return pd.DataFrame(rows)


def ranking(frame):
    old = frame[frame.fee_fraction == 1]
    table = old.groupby("rule", sort=False).agg(
        years=("period", "size"),
        passed=("tail_gain_bp", lambda s: (s > 0).sum()),
        worst_tail_bp=("tail_gain_bp", "min"),
        mean_gain_bp=("mean_gain_bp", "mean"),
        fills_per_name=("fills_per_name", "mean"),
    )
    table["worst_year"] = (
        old.loc[old.groupby("rule").tail_gain_bp.idxmin()].set_index("rule").period
    )
    return table


def develop(market):
    train = old_years(2013, 2017, market)
    assert train.last_settlement.max() < 20190101
    write(train, "development.csv")
    table = ranking(train).loc[NAMES[3:]]
    eligible = table[table.passed == table.years].sort_values(
        ["mean_gain_bp", "fills_per_name"], ascending=[False, True]
    )
    choice = eligible.index[0] if len(eligible) else "daily"
    (HERE / "frozen.json").write_text(
        json.dumps(
            dict(
                choice=choice,
                eligible=list(eligible.index),
                last_training_settlement=int(train.last_settlement.max()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("Frozen", choice)


def later(market):
    decision = json.loads((HERE / "frozen.json").read_text())["choice"]
    later_years = old_years(2018, 2024, market)
    train = pd.read_csv(HERE / "development.csv", dtype={"period": str})
    all_years = pd.concat([train, later_years], ignore_index=True)
    write(later_years, "later.csv")
    groups = []
    for label, sub in [
        ("2013-2017", train),
        ("2019-2024", later_years[later_years.period != "2018"]),
        ("2013-2024", all_years),
    ]:
        table = ranking(sub).reset_index()
        groups.append(table.assign(year_range=label, frozen=table.rule == decision))
    summary = pd.concat(groups)
    write(summary, "ranking.csv")
    print(summary[summary.year_range == "2013-2024"].to_string(index=False))


def recent(market):
    decision = json.loads((HERE / "frozen.json").read_text())["choice"]
    records, coverage, books, ends = [], [], [], []
    for m, z in prepare_2025(market):
        start = int(z["first_session"])
        due = pd.Timestamp(str(start)) + pd.DateOffset(years=1)
        if due > pd.Timestamp("2026-11-23"):
            coverage.append(
                dict(
                    month=m,
                    inception=start,
                    due=due.date(),
                    settled_books=0,
                    scheduled_books=500,
                    status="not_due",
                    last_settlement=None,
                )
            )
            continue
        result, end = checked(z, m, market)
        books.append(result)
        ends.append(end)
        records.extend(summarize(result, str(m), end))
        coverage.append(
            dict(
                month=m,
                inception=start,
                due=due.date(),
                settled_books=len(result),
                scheduled_books=500,
                status="settled",
                last_settlement=end,
            )
        )
    total = summarize(np.concatenate(books), "2025_settled", max(ends))
    write(pd.DataFrame(records + total), "interim2025.csv")
    write(pd.DataFrame(coverage), "coverage2025.csv")
    print("Frozen", decision)
    print(
        pd.DataFrame(total)
        .query("fee_fraction==1")[
            ["rule", "books", "tail_books", "tail_gain_bp", "mean_gain_bp"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["develop", "later", "2025"])
    args = p.parse_args()
    set_num_threads(min(8, get_num_threads()))
    {"develop": develop, "later": later, "2025": recent}[args.stage](market_inputs())
