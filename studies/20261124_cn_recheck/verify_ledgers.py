"""Recompute portfolio choices from monthly cash ledgers, independently of their summarizers."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OBJECTIVE = HERE.parent / "20261124_cn_annual_objective"
EXECUTION = HERE.parent / "20261124_cn_execution"
sys.path.insert(0, str(OBJECTIVE))
from run import ANNUAL_BOOKS, CACHE, GROUPS, NOTIONAL, RULES, RULES2
from replay_books import RULESET

LOT_RULES = ["daily", "week05", "wedfri05", "band03_slow_sells"]
ALL = list(dict.fromkeys([*RULESET, *RULES, *RULES2]))
COLUMNS = ["mean_bp", "gain_bp", "saved_bp", "tail_bp", "tail_gain_bp", "paired_tail_bp"]


def scores(cash, rules, unit):
    net, fees = cash[:, :, 0], cash[:, :, 1]
    if not np.isfinite(cash).all():
        raise ValueError("Nonfinite cash ledger")
    difference = net - net[:, :1]
    k = len(cash) // 20
    def worst(values):
        return np.partition(values, k - 1, axis=0)[:k].mean(axis=0)
    tail = worst(net)
    columns = (net.mean(axis=0), difference.mean(axis=0), (fees[:, :1] - fees).mean(axis=0),
               tail, tail - tail[0], worst(difference))
    return pd.DataFrame(np.column_stack(columns) / unit, index=rules, columns=COLUMNS)


def compare(actual, published, columns, tol):
    expected = published.loc[actual.index, columns]
    np.testing.assert_allclose(actual[columns], expected, atol=tol, rtol=0)


def check_training(annual):
    dates = pd.read_csv(OBJECTIVE / "training_calendar.csv").set_index(["group", "year"])
    records = []
    for study in ("20261123_cn_portfolio_rotation", "20261123_cn_lowvol_rotation"):
        for phase in ("development", "later"):
            a = pd.read_csv(HERE.parent / study / f"{phase}.csv")
            if "group" not in a:
                a["group"] = "lowvol"
            records.append(a.rename(columns={"period": "year"}))
    archived = pd.concat(records).groupby(["group", "year"]).last_settlement.max()
    np.testing.assert_array_equal(dates.available_after_close, archived.loc[dates.index])
    menus = {"report": set(RULESET), "new": set(RULES), "merged": set(RULESET) | set(RULES)}
    continuous = annual[annual["mode"] == "continuous"].set_index(["group", "year"])
    for r in pd.read_csv(OBJECTIVE / "rolling.csv").itertuples():
        available = dates.loc[r.group].available_after_close
        years = available.index[available < r.year * 10000 + 101]
        history = continuous.loc[r.group].loc[years]
        scores = history[history.rule.isin(menus[r.menu]) & (history.rule != "daily")].groupby("rule")
        allowed = scores.tail_gain_bp.min() > 0
        means = scores.gain_bp.mean()[allowed]
        assert r.known_years == len(years) and r.eligible == len(means)
        if len(means):
            assert r.rule == min(means.index[means >= means.max() - 1e-9]), (r.menu, r.group, r.year)
        else:
            assert r.rule == "daily"


def main(write):
    risk = pd.read_csv(HERE.parent / "20261123_cn_book_risk/annual.csv").set_index(["group", "year", "rule"])
    primary, second = [pd.read_csv(OBJECTIVE / name).set_index(["group", "year", "rule"])
                       for name in ("annual.csv", "second_annual.csv")]
    execution = pd.read_csv(EXECUTION / "annual.csv").set_index(["group", "year", "mode", "rule"])
    rows = []
    for group in GROUPS:
        for year in range(2013, 2026):
            names = int(primary.loc[(group, year, "daily"), "names"])
            unit = names * NOTIONAL / 10000
            monthly, rounded = [], []
            for month in range(1, 12 if year == 2025 else 13):
                ym = 100 * year + month
                with (np.load(ANNUAL_BOOKS / f"{ym}.npz") as original, np.load(CACHE / f"{ym}.npz") as one,
                      np.load(CACHE / f"second_{ym}.npz") as two,
                      np.load(CACHE.parent / EXECUTION.name / "verified" / f"{ym}.npz") as lots):
                    merged = {}
                    for labels, matrix, scale in ((RULESET, original[group], 1), (RULES, one[group], NOTIONAL),
                                                  (RULES2, two[group], NOTIONAL)):
                        assert matrix.shape == (500, len(labels), 3)
                        for i, rule in enumerate(labels):
                            ledger = matrix[:, i, :2] * scale
                            if rule in merged:
                                np.testing.assert_allclose(ledger, merged[rule], atol=0.01, rtol=0)
                            else:
                                merged[rule] = ledger
                    physical = lots[group]
                    assert physical.shape == (500, 2, len(LOT_RULES), 3)
                    joined = np.stack([merged[r] for r in ALL], axis=1)
                    np.testing.assert_allclose(physical[:, 0, :, :2], joined[:, [ALL.index(r) for r in LOT_RULES]],
                                               atol=0.01, rtol=0)
                    monthly.append(joined)
                    rounded.append(physical[:, 1, :, :2])
            for mode, parts, labels in (("continuous", monthly, ALL), ("lots", rounded, LOT_RULES)):
                cash = np.concatenate(parts)
                frame = scores(cash, labels, unit)
                if mode == "continuous":
                    for source in (primary, second):
                        recorded = source.loc[group, year, :]
                        compare(frame.loc[recorded.index], recorded, COLUMNS[:5], 0.000051)
                    historic = risk.loc[group, year, :]
                    converted = historic[["mean_cny", "gain_cny", "saved_cny", "tail_cny", "tail_gain_cny"]].copy() / unit
                    converted.columns = COLUMNS[:5]
                    compare(frame.loc[converted.index], converted, COLUMNS[:5], 1e-7)
                record = execution.loc[group, year, mode, :].copy()
                record["mean_bp"], record["tail_bp"] = record.mean_cny / unit, record.tail_cny / unit
                compare(frame.loc[LOT_RULES], record, COLUMNS, 1e-7)
                assert (record.books == len(cash)).all() and (record.tail_books == len(cash) // 20).all()
                rows.append(frame.rename_axis("rule").reset_index().assign(group=group, mode=mode, year=year, n=len(cash)))
    annual = pd.concat(rows, ignore_index=True)
    check_training(annual)
    result = []
    for (group, mode), data in annual.groupby(["group", "mode"], sort=False):
        eligible = []
        for rule, v in data.groupby("rule"):
            assert len(v) == 13 and v.n.sum() == 77500
            if rule == "daily" or (v.tail_gain_bp > 0).all():
                gain, saved = [np.average(v[c], weights=v.n) for c in ("gain_bp", "saved_bp")]
                eligible.append(dict(group=group, mode=mode, rule=rule, gain_bp=gain, saved_bp=saved,
                                     other_bp=gain-saved, worst_year_tail_bp=v.tail_gain_bp.min(),
                                     recent_tail_bp=v.loc[v.year == 2025, "tail_gain_bp"].item()))
        best = max(eligible, key=lambda r: r["gain_bp"])
        result.append(dict(**best, eligible_alternatives=len(eligible)-1, tested=data.rule.nunique()))
    output = pd.DataFrame(result)
    if write:
        output.to_csv(HERE / "choices.csv", float_format="%.6f", index=False, lineterminator="\n")
    else:
        pd.testing.assert_frame_equal(output, pd.read_csv(HERE / "choices.csv"), atol=5.1e-7, rtol=0)
    print(f"Verified {len(annual)} group/year/rule/mode scores, {len(ALL)} continuous and {len(LOT_RULES)} board-lot rules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh choices.csv after matching all published annual ledgers")
    main(parser.parse_args().write)
