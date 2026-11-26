"""Select with settled training cohorts, freeze one rule and score later vintages."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261125_cn_module96"
sys.path.insert(0, str(SOURCE))
from summary44 import (
    ALL,
    DAILY,
    LABELS,
    MARKET_LABELS,
    MARKET_OUT,
    OUT,
    es,
    modules,
    prev,
)


def split_dates():
    panel = prev.load()
    test = [m for m in prev.MONTHS if 202101 <= m <= 202511]
    first_test = panel.dates[panel.starts[test[0]]]
    rows = []
    for month in (m for m in prev.MONTHS if m < 202001):
        z = prev.prepare(panel, month)
        last = panel.dates[z.ii[z.last.max()]]
        rows.append(
            {
                "month": month,
                "issue": z.issue.date(),
                "latest_liquidation": last.date(),
                "test_starts": first_test.date(),
                "included": last < first_test,
            }
        )
    audit = pd.DataFrame(rows)
    return audit, audit.loc[audit.included, "month"].tolist(), test


def read_books(group, months, keep=None):
    monthly = []
    for month in months:
        with np.load(OUT / f"{month}.npz") as source, np.load(MARKET_OUT / f"{month}.npz") as market:
            np.testing.assert_array_equal(source["ids"], LABELS)
            np.testing.assert_array_equal(market["ids"], MARKET_LABELS)
            original = source[group][:, :, 0]
            if keep is None:
                net = np.column_stack((original[:, :-1], market[group][:, :, 0], original[:, -1]))
            else:
                candidate = (
                    original[:, -1]
                    if keep == DAILY
                    else (
                        original[:, keep] if keep < len(LABELS) else market[group][:, keep - len(LABELS), 0]
                    )
                )
                net = np.column_stack((candidate, original[:, -1]))
            assert len(net) == 500 and np.isfinite(net).all()
            monthly.append(net / (300.0 * prev.SIZE[group]))
    return np.stack(monthly)


def annual_scores(cash, months):
    years = np.array(months) // 100
    for year in np.unique(years):
        x = cash[years == year].reshape(-1, cash.shape[-1])
        gain = (x - x[:, [-1]]).mean(axis=0)
        tail = es(x)
        yield int(year), len(x), gain, tail


def train(group, months, archive):
    cash = read_books(group, months)
    eligible = np.ones(DAILY, dtype=bool)
    years = list(annual_scores(cash, months))
    assert len(years) == 7
    for year, n, gain, tail in years:
        eligible &= (gain[:-1] >= 0) & (tail[:-1] > tail[-1])
        ref = archive.loc[(group, year)].loc[ALL]
        if n == ref.books.iloc[0]:
            np.testing.assert_allclose(gain[:-1], ref.gain_bp, rtol=0, atol=2e-7)
            np.testing.assert_allclose(tail[:-1] - tail[-1], ref.es_margin_bp, rtol=0, atol=2e-7)
    scores = (cash - cash[:, :, [-1]]).mean(axis=(0, 1))
    chosen = int(np.argmax(np.where(eligible, scores[:-1], -np.inf))) if eligible.any() else DAILY
    return chosen, int(eligible.sum()), float(scores[chosen])


def evaluate(group, chosen, months, archive):
    cash = read_books(group, months, chosen)
    rid = "daily" if chosen == DAILY else ALL[chosen]
    rows = []
    for year, n, gain, tail in annual_scores(cash, months):
        margin = tail[0] - tail[-1]
        if chosen != DAILY:
            ref = archive.loc[group, year, rid]
            assert n == ref.books
            np.testing.assert_allclose([gain[0], margin], [ref.gain_bp, ref.es_margin_bp], rtol=0, atol=2e-7)
        rows.append(
            {
                "group": group,
                "id": rid,
                "year": year,
                "books": n,
                "gain_bp": gain[0],
                "candidate_es_bp": tail[0],
                "daily_es_bp": tail[-1],
                "es_margin_bp": margin,
                "both_passed": bool(gain[0] >= 0 and margin > 0),
            }
        )
    diff = (cash[:, :, 0] - cash[:, :, 1]).ravel()
    assert len(rows) == 5
    return pd.DataFrame(rows), float(diff.mean()), float(es(diff))


def save(data, name):
    data.to_csv(HERE / name, index=False, encoding="utf-8-sig", float_format="%.10g", lineterminator="\n")


def main():
    audit, training, testing = split_dates()
    assert not set(training).intersection(testing)
    archive = pd.read_csv(SOURCE / "annual.csv").set_index(["group", "year", "id"]).sort_index()
    # Finish every training selection before inspecting any selected rule's test scores.
    winners = {g: train(g, training, archive) for g in prev.GROUPS}
    picks, annual = [], []
    for g, (chosen, count, train_gain) in winners.items():
        stats, test_gain, paired_tail = evaluate(g, chosen, testing, archive)
        worst = stats.loc[stats.es_margin_bp.idxmin()]
        picks.append(
            {
                "group": g,
                "name": prev.NAMES[g],
                "id": stats.id.iloc[0],
                **modules(chosen),
                "train_qualified": count,
                "train_books": len(training) * 500,
                "test_books": len(testing) * 500,
                "train_gain_bp": train_gain,
                "test_gain_bp": test_gain,
                "mean_years": int((stats.gain_bp >= 0).sum()),
                "tail_years": int((stats.es_margin_bp > 0).sum()),
                "both_years": int(stats.both_passed.sum()),
                "weakest_tail_year": int(worst.year),
                "weakest_tail_margin_bp": worst.es_margin_bp,
                "test_paired_tail_bp": paired_tail,
            }
        )
        annual.append(stats)
    save(audit, "training_dates.csv")
    save(pd.DataFrame(picks), "picks.csv")
    save(pd.concat(annual), "test_years.csv")
    print(
        pd.DataFrame(picks)[
            [
                "name",
                "id",
                "train_gain_bp",
                "test_gain_bp",
                "mean_years",
                "tail_years",
                "both_years",
                "weakest_tail_margin_bp",
                "test_paired_tail_bp",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        "Training months",
        len(training),
        "test months",
        len(testing),
        "latest settled",
        audit.loc[audit.included, "latest_liquidation"].max(),
        "first test",
        audit.test_starts.iloc[0],
    )


if __name__ == "__main__":
    main()
