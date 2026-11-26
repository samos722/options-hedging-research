"""Score matched beta limits in the study-46 holdout and identify the frozen module settings."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "20261126_cn_time_split"
sys.path.insert(0, str(TRAIN))
from split46 import ALL, SOURCE, annual_scores, es, prev, read_books


def score_group(pick, months, twins, archive):
    cash = read_books(pick.group, months)
    assert cash.shape == (59, 500, len(ALL) + 1)
    relative = (cash[:, :, :-1] - cash[:, :, [-1]]).reshape(-1, len(ALL))
    means, tails = relative.mean(axis=0), es(relative)
    passed = np.zeros(len(ALL), dtype=int)
    for year, size, gain, own_tail in annual_scores(cash, months):
        margin = own_tail[:-1] - own_tail[-1]
        ref = archive.loc[(pick.group, year)].loc[ALL]
        assert (ref.books == size).all()
        np.testing.assert_allclose(ref.gain_bp, gain[:-1], atol=2e-7, rtol=0)
        np.testing.assert_allclose(ref.es_margin_bp, margin, atol=2e-7, rtol=0)
        passed += (gain[:-1] >= 0) & (margin > 0)
    scores = pd.DataFrame(
        {"gain_bp": means, "paired_es_bp": tails, "passed": passed}, index=ALL
    )
    np.testing.assert_allclose(
        scores.loc[pick.id],
        [pick.test_gain_bp, pick.test_paired_tail_bp, pick.both_years],
        atol=2e-7,
        rtol=0,
    )

    pairs = twins.loc[
        twins.group == pick.group, ["group", "name", "book_id", "market_id"]
    ].copy()
    assert len(pairs) == 48 and pairs.book_id.str[:-1].equals(pairs.market_id.str[:-1])
    pairs["off_id"] = pairs.book_id.str[:-1] + "0"
    for factor in ("off", "book", "market"):
        ids = pairs[factor + "_id"]
        for metric in scores:
            pairs[factor + "_" + metric] = ids.map(scores[metric])
    pairs["market_minus_book_gain_bp"] = pairs.market_gain_bp - pairs.book_gain_bp
    pairs["market_minus_book_paired_es_change_bp"] = (
        pairs.market_paired_es_bp - pairs.book_paired_es_bp
    )
    anchor = pairs[pairs.book_id.str[:-1] == pick.id[:-1]].copy()
    assert len(anchor) == 1
    anchor.insert(2, "training_id", pick.id)
    return pairs, anchor


def main():
    months = [m for m in prev.MONTHS if 202101 <= m <= 202511]
    winners = pd.read_csv(TRAIN / "picks.csv")
    twins = pd.read_csv(SOURCE / "beta_pairs.csv")
    archive = (
        pd.read_csv(SOURCE / "annual.csv")
        .set_index(["group", "year", "id"])
        .sort_index()
    )
    rows = [score_group(pick, months, twins, archive) for pick in winners.itertuples()]
    for i, name in enumerate(("pairs", "frozen")):
        frame = pd.concat([row[i] for row in rows], ignore_index=True)
        assert frame.notna().all().all() and len(frame) == (480, 10)[i]
        frame.to_csv(
            HERE / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
            lineterminator="\n",
        )


if __name__ == "__main__":
    main()
