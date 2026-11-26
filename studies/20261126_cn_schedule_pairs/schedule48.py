"""Compare the two schedules on identical settings and books, including the study-46 holdout."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261125_cn_module96"
TRAIN = HERE.parent / "20261126_cn_time_split"
sys.path.insert(0, str(SRC))
from summary44 import LABELS, MARKET_LABELS, MARKET_OUT, OUT, es, prev


def pair_grid():
    grid = pd.read_csv(SRC / "screen.csv")
    keys = ["group", "name", "period", "action", "weekend", "beta_factor"]
    fields = ["id", "gain_bp", "paired_es_bp", "years_passed"]
    sync = grid[grid.schedule == "同步"][keys + fields]
    stagger = grid[grid.schedule == "随机错峰"][keys + fields]
    pairs = sync.merge(
        stagger, on=keys, suffixes=("_sync", "_stagger"), validate="one_to_one"
    )
    assert len(pairs) == 720 and (pairs.groupby("group").size() == 72).all()
    for col in ("gain_bp", "paired_es_bp"):
        pairs["stagger_minus_sync_" + col] = (
            pairs[col + "_stagger"] - pairs[col + "_sync"]
        )
    return pairs


def holdout(pick, pair, annual):
    ids = [pair.id_sync, pair.id_stagger]
    market = pair.beta_factor == "沪深300"
    months = [m for m in prev.MONTHS if 202101 <= m <= 202511]
    columns = [(MARKET_LABELS if market else LABELS).index(i) for i in ids]
    matched, baseline = [], []
    for month in months:
        with np.load(OUT / f"{month}.npz") as ledgers:
            assert ledgers["ids"].tolist() == LABELS
            original = ledgers[pick.group]
            baseline.append(original[:, -1, 0])
            if market:
                with np.load(MARKET_OUT / f"{month}.npz") as other:
                    assert other["ids"].tolist() == MARKET_LABELS
                    np.testing.assert_array_equal(ledgers["dates"], other["dates"])
                    matched.append(other[pick.group][:, columns])
            else:
                matched.append(original[:, columns])
    unit = 300 * prev.SIZE[pick.group]
    cash = np.stack(matched) / unit
    daily = np.stack(baseline) / unit
    assert daily.shape == (59, 500) and cash.shape == (*daily.shape, 2, 5)
    net = cash[:, :, :, 0]
    gain = (net - daily[:, :, None]).reshape(-1, 2)
    means = gain.mean(axis=0)
    tails = es(gain)
    yr = np.array(months) // 100
    passed = np.zeros(2, dtype=int)
    for year in np.unique(yr):
        x = net[yr == year].reshape(-1, 2)
        base = daily[yr == year].ravel()
        avg = (x - base[:, None]).mean(axis=0)
        tail = es(x) - es(base)
        ref = annual.loc[(pick.group, int(year))].loc[ids]
        np.testing.assert_allclose(avg, ref.gain_bp, atol=2e-7, rtol=0)
        np.testing.assert_allclose(tail, ref.es_margin_bp, atol=2e-7, rtol=0)
        passed += (avg >= 0) & (tail > 0)
    pos = ids.index(pick.id)
    np.testing.assert_allclose(
        [means[pos], tails[pos]],
        [pick.test_gain_bp, pick.test_paired_tail_bp],
        atol=2e-7,
        rtol=0,
    )
    assert passed[pos] == pick.both_years
    diff, fee, impact, financing, stock = (cash[:, :, 1] - cash[:, :, 0]).mean(
        axis=(0, 1)
    )
    np.testing.assert_allclose(
        [diff, stock - fee - impact - financing], [means[1] - means[0]] * 2, atol=1e-8
    )
    return {
        "group": pick.group,
        "name": pick.name,
        "training_id": pick.id,
        "id_sync": ids[0],
        "id_stagger": ids[1],
        "sync_gain_bp": means[0],
        "stagger_gain_bp": means[1],
        "stagger_minus_sync_bp": diff,
        "sync_paired_es_bp": tails[0],
        "stagger_paired_es_bp": tails[1],
        "sync_passed_years": passed[0],
        "stagger_passed_years": passed[1],
        "stock_pnl_change_bp": stock,
        "fee_saving_bp": -fee,
        "impact_saving_bp": -impact,
        "financing_saving_bp": -financing,
    }


def main():
    pairs = pair_grid()
    annual = (
        pd.read_csv(SRC / "annual.csv").set_index(["group", "year", "id"]).sort_index()
    )
    rows = []
    for pick in pd.read_csv(TRAIN / "picks.csv").itertuples():
        pair = pairs[
            (pairs.group == pick.group)
            & ((pairs.id_sync == pick.id) | (pairs.id_stagger == pick.id))
        ]
        assert len(pair) == 1
        rows.append(holdout(pick, pair.iloc[0], annual))
    for name, frame in (("pairs", pairs), ("holdout", pd.DataFrame(rows))):
        frame.to_csv(
            HERE / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
            lineterminator="\n",
        )


if __name__ == "__main__":
    main()
