"""Form books in three stock pools and score every rule against daily hedging on the same books."""

from pathlib import Path

import numpy as np
import pandas as pd
from replay import CACHE, EXTRA, HERE, MAIN, NOTIONAL, RULES

POOLS = ("all", "roster", "outside")
GROUPS = {"r50": 50, "r100": 100, "large": 100, "small": 100, "highvol": 100, "lowvol": 100}
SEGMENTS = {"2019-20": (2019, 2020), "2021-24": (2021, 2024)}
BOOKS = 500
OLD = HERE.parent / "20261123_cn_book_risk"


def draw(pool, feature_adv, feature_vol, month, pool_id):
    """500 books per portfolio type from one pool; thirds by lagged turnover and by 60-day volatility."""
    books = {}
    order = pool[np.argsort(np.random.default_rng([2361, month, pool_id]).random((BOOKS, len(pool))), axis=1)]
    books["r50"], books["r100"] = order[:, :50], order[:, :100]
    for j, (low, high, feature) in enumerate((("small", "large", feature_adv), ("lowvol", "highvol", feature_vol))):
        ranked = pool[np.argsort(feature[pool], kind="stable")]
        third = len(pool) // 3
        for key, part in ((low, ranked[:third]), (high, ranked[-third:])):
            assert len(part) >= 100, (key, month, len(part))
            pick = np.argsort(np.random.default_rng([3480, j, month, pool_id]).random((BOOKS, len(part))), axis=1)
            books[key] = part[pick[:, :100]]
    return books


def book_ledgers(months):
    """ledgers[pool][group] -> list of (month, books x rules x 2) plus the per-contract rows."""
    ledgers = {p: {g: [] for g in GROUPS} for p in POOLS}
    contracts = []
    for month in months:
        with np.load(CACHE / f"{month}.npz") as z:
            ledger, inside, adv0, vol60 = z["ledger"], z["in_roster"], z["adv0"], z["vol60"]
        gain = (ledger[:, :, 0] - ledger[:, :1, 0]) / (NOTIONAL / 10000)
        saved = (ledger[:, :1, 1] - ledger[:, :, 1]) / (NOTIONAL / 10000)
        for label, mask in (("roster", inside), ("outside", ~inside)):
            contracts.append(
                pd.DataFrame(dict(month=month, pool=label, rule=RULES, contracts=int(mask.sum()),
                                  gain_bp=gain[mask].mean(axis=0), saved_bp=saved[mask].mean(axis=0),
                                  daily_cost_bp=ledger[mask, 0, 1].mean() / (NOTIONAL / 10000)))
            )
        every = np.arange(len(ledger))
        for pool_id, (pool, members) in enumerate(zip(POOLS, (every, every[inside], every[~inside]))):
            for group, ids in draw(members, adv0, vol60, month, pool_id).items():
                assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
                ledgers[pool][group].append((month, ledger[ids].sum(axis=1)))
    return ledgers, pd.concat(contracts, ignore_index=True)


def score(ledgers, months, label):
    annual, paired = [], []
    for pool in POOLS:
        for group, names in GROUPS.items():
            bp = names * NOTIONAL / 10000
            by_month = dict(ledgers[pool][group])
            years = sorted({m // 100 for m in months})
            for year in years:
                parts = [by_month[m] for m in months if m // 100 == year]
                a = np.concatenate(parts)
                k = len(a) // 20
                tail = np.sort(a[:, :, 0], axis=0)[:k].mean(axis=0)
                for j, rule in enumerate(RULES):
                    annual.append(dict(
                        sample=label, pool=pool, group=group, rule=rule, year=year, months=len(parts), books=len(a),
                        gain_bp=(a[:, j, 0] - a[:, 0, 0]).mean() / bp, saved_bp=(a[:, 0, 1] - a[:, j, 1]).mean() / bp,
                        daily_cost_bp=a[:, 0, 1].mean() / bp, tail_gain_bp=(tail[j] - tail[0]) / bp,
                    ))
            spans = SEGMENTS if label == "main" else {f"{y}": (y, y) for y in years}
            for segment, (first, last) in spans.items():
                a = np.concatenate([by_month[m] for m in months if first <= m // 100 <= last])
                budget = a[:, 0, 1].mean() / bp
                for j, rule in enumerate(RULES):
                    d = (a[:, j, 0] - a[:, 0, 0]) / bp
                    worst = np.sort(d)[: len(d) // 20].mean()
                    paired.append(dict(
                        sample=label, pool=pool, group=group, rule=rule, segment=segment, books=len(d),
                        mean_gain_bp=d.mean(), paired_tail_bp=worst, share_behind_daily=(d < 0).mean(),
                        daily_cost_budget_bp=budget, within_budget=bool(d.mean() >= 0 and worst >= -budget),
                    ))
    annual = pd.DataFrame(annual)
    annual["holding_bp"] = annual.gain_bp - annual.saved_bp
    return annual, pd.DataFrame(paired)


def reconcile(annual):
    """Roster pool against the published annual table: same names and years, different data source and draws."""
    old = pd.read_csv(OLD / "annual.csv")
    old = old.assign(old_gain_bp=old.gain_cny / (old.names * NOTIONAL / 10000),
                     old_saved_bp=old.saved_cny / (old.names * NOTIONAL / 10000),
                     old_tail_gain_bp=old.tail_gain_cny / (old.names * NOTIONAL / 10000))
    new = annual[(annual["sample"] == "main") & (annual.pool == "roster")]
    both = new.merge(old[["group", "rule", "year", "old_gain_bp", "old_saved_bp", "old_tail_gain_bp"]],
                     on=["group", "rule", "year"], validate="one_to_one")
    return both[["group", "rule", "year", "gain_bp", "old_gain_bp", "saved_bp", "old_saved_bp", "tail_gain_bp", "old_tail_gain_bp"]]


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.4f")


def main():
    frames_annual, frames_paired, frames_contract = [], [], []
    for label, months in (("main", MAIN), ("extra", EXTRA)):
        ledgers, contracts = book_ledgers(months)
        annual, paired = score(ledgers, months, label)
        frames_annual.append(annual)
        frames_paired.append(paired)
        frames_contract.append(contracts.assign(sample=label))
    annual, paired, contracts = (pd.concat(f, ignore_index=True) for f in (frames_annual, frames_paired, frames_contract))
    save(annual, "annual.csv")
    save(paired, "paired_tail.csv")
    save(contracts, "contracts_by_month.csv")
    save(reconcile(annual), "roster_reconciliation.csv")
    main_rows = annual[annual["sample"] == "main"]
    summary = main_rows.groupby(["pool", "group", "rule"], sort=False).agg(
        gain_bp=("gain_bp", "mean"), saved_bp=("saved_bp", "mean"), holding_bp=("holding_bp", "mean"),
        annual_passed=("tail_gain_bp", lambda x: int((x > 0).sum())), worst_tail_gain_bp=("tail_gain_bp", "min"),
    ).reset_index()
    passed = paired[paired["sample"] == "main"].groupby(["pool", "group", "rule"]).within_budget.sum().rename("paired_passed")
    summary = summary.merge(passed.reset_index(), on=["pool", "group", "rule"], validate="one_to_one")
    save(summary, "summary.csv")
    pd.set_option("display.width", 220)
    print(summary[summary.group == "r50"].pivot(index="rule", columns="pool", values=["gain_bp", "saved_bp", "holding_bp"]).loc[RULES].round(1))


if __name__ == "__main__":
    main()
