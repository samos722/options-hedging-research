"""Select the current stock-only rules from the corrected, matched cash ledgers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
from ledgers32 import CATALOG, MONTHS, SIZE, YEARS, es, ledger

BASE = "R20-311"


def summarize(group, sid, candidate, daily):
    unit = SIZE[group] * 300.0  # CNY per basis point of book notional.
    net = (candidate[:, :, 0] - daily[:, :, 0]) / unit
    saved = (daily[:, :, 1] - candidate[:, :, 1]) / unit
    annual = []
    for year in np.unique(YEARS):
        use = YEARS == year
        own = es(candidate[use, :, 0]) / unit
        benchmark = es(daily[use, :, 0]) / unit
        annual.append((year, net[use].mean(), own - benchmark, own, benchmark))

    weakest = min(annual, key=lambda row: row[2])
    worst = min(annual, key=lambda row: row[3])
    return dict(
        group=group, sid=sid, books=net.size,
        passed_years=sum(mean >= 0 and margin > 0 for _, mean, margin, _, _ in annual),
        gain_bp=net.mean(), saved_bp=saved.mean(),
        weak_year=int(weakest[0]), min_tail_bp=weakest[2], paired_es_bp=es(net),
        worst_year=int(worst[0]), worst_own_es_bp=worst[3], same_year_daily_es_bp=worst[4],
    )


def main():
    menu = pd.read_csv(HERE / "menu.csv").set_index("sid")
    assert menu.index.is_unique and menu.index[0] == BASE
    assert list(CATALOG.loc[menu.index, "rule"]) == list(menu.rule)
    candidates = menu.index.drop(BASE).tolist()
    selected = []
    screen = []
    for group in SIZE:
        cash = ledger(group, candidates)
        daily = cash[:, :, 0]
        assert daily.shape == (len(MONTHS), 500, 2) and len(MONTHS) == 154
        scores = [summarize(group, sid, cash[:, :, i], daily)
                  for i, sid in enumerate(candidates, start=1)]
        screen.extend(scores)
        passed = [row for row in scores if row["passed_years"] == 13]
        if passed:
            winner = min(passed, key=lambda row: (-row["gain_bp"], row["sid"]))
        else:
            winner = summarize(group, BASE, daily, daily)
        selected.append(dict(
            **winner, qualified=len(passed),
            best_candidate_years=max(row["passed_years"] for row in scores),
        ))

    for records, name in ((screen, "screen"), (selected, "picks")):
        pd.DataFrame(records).to_csv(
            HERE / f"{name}.csv", index=False, float_format="%.9f", lineterminator="\n"
        )
    fields = ["group", "sid", "qualified", "gain_bp", "saved_bp", "min_tail_bp", "paired_es_bp"]
    print(pd.DataFrame(selected)[fields].to_string(index=False))


if __name__ == "__main__":
    main()
