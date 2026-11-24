"""Rank fixed rules after strict year-by-year ES tests on paired monthly cohorts."""
import argparse

import numpy as np
import pandas as pd

from electronics import ALL, CACHE, GROUP, HERE, MIX, NEW, SETTINGS, ex, previous
from mixing import MIX_CACHE
from score import compile_tables

UNIT = 50 * ex.NOTIONAL / 10000


def books(year):
    parts = []
    for m in range(1, 12 if year == 2025 else 13):
        ym = year * 100 + m
        with (np.load(previous.CACHE / f"{ym}.npz") as old, np.load(CACHE / f"{ym}.npz") as new,
              np.load(MIX_CACHE / f"{ym}.npz") as mix):
            np.testing.assert_array_equal(old["rules"], previous.RULES)
            np.testing.assert_array_equal(new["rules"], list(SETTINGS))
            np.testing.assert_array_equal(mix["rules"], MIX)
            extra = new["cash"][:, [list(SETTINGS).index(r) for r in NEW], :2]
            parts.append(np.concatenate([old[GROUP], extra, mix["cash"][:,:,:2]], axis=1))
    cash = np.concatenate(parts)
    assert cash.shape == (500 * len(parts), len(ALL), 2) and np.isfinite(cash).all()
    return cash


def yearly():
    rows = []
    for year in range(2013, 2026):
        cash = books(year)
        net, fee = cash[:, :, 0], cash[:, :, 1]
        n, k = len(net), len(net) // 20
        tail_ids = np.argsort(net, axis=0, kind="stable")[:k]
        level = np.take_along_axis(net, tail_ids, axis=0).mean(axis=0)
        tail_cost = np.take_along_axis(fee, tail_ids, axis=0).mean(axis=0)
        same_daily_cost = fee[:, 0][tail_ids].mean(axis=0)
        gain = (net - net[:, :1]).mean(axis=0) / UNIT
        saved = (fee[:, :1] - fee).mean(axis=0) / UNIT
        paired = np.sort(net - net[:, :1], axis=0)[:k].mean(axis=0) / UNIT
        for i, rule in enumerate(ALL):
            diff = level[i] - level[0]
            rows.append(dict(group=GROUP, rule=rule, year=year, names=50, books=n, tail_books=k,
                             mean_cny=net[:, i].mean(), tail_cny=level[i], daily_tail_cny=level[0],
                             tail_gain_cny=diff, tail_gain_bp=diff/UNIT, gain_bp=gain[i], saved_bp=saved[i],
                             other_bp=gain[i]-saved[i], paired_tail_bp=paired[i],
                             tail_same_book_saved_bp=(same_daily_cost[i]-tail_cost[i])/UNIT,
                             tail_cost_mix_bp=(tail_cost[0]-same_daily_cost[i])/UNIT,
                             tail_other_bp=(diff-tail_cost[0]+tail_cost[i])/UNIT))
    return pd.DataFrame(rows)


def diagnostics(summary, choice):
    if choice.status == "qualified":
        focus = summary.loc[summary.passed == 13, "rule"].tolist()
    else:
        nearest = summary[summary.rule.isin(NEW + MIX)].sort_values(
            ["passed", "worst_tail_bp", "gain_bp", "rule"], ascending=[False, False, False, True])
        focus = [nearest.iloc[0].rule]
    rows = []
    for year in range(2013, 2026):
        net = books(year)[:, [0] + [ALL.index(rule) for rule in focus], 0]
        months = np.arange(len(net)) // 500
        for m in np.unique(months):
            sub = net[months != m]
            k = len(sub) // 20
            tail = np.partition(sub, k-1, axis=0)[:k].mean(axis=0)
            for rule, level in zip(focus, tail[1:], strict=True):
                rows.append(dict(rule=rule, year=year, omit_month=m+1, books=len(sub), tail_books=k,
                                 tail_gain_bp=(level-tail[0])/UNIT))
    return pd.DataFrame(rows)


def main(check):
    annual = yearly()
    summary, choices = compile_tables(annual)
    omission = diagnostics(summary, choices.iloc[0])
    old = pd.read_csv(previous.HERE / "annual.csv")
    old = old[old.group == GROUP].set_index(["year", "rule"]).sort_index()
    controls = annual[annual.rule.isin(previous.RULES)].set_index(["year", "rule"]).sort_index()
    for col in ("gain_bp", "tail_cny", "daily_tail_cny", "saved_bp", "other_bp"):
        np.testing.assert_allclose(controls[col], old[col], rtol=0, atol=1e-6)
    for frame, name in ((annual,"annual"), (summary,"summary"), (choices,"decision"), (omission,"month_omission")):
        path = HERE / (name + ".csv")
        if check:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), atol=2e-8, rtol=1e-14)
        else:
            frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9f")
    print(choices[["rule","passed","eligible","gain_bp","saved_bp","worst_tail_bp","worst_year"]].to_string(index=False))
    print(summary[summary.rule.isin(NEW + MIX)].sort_values(["passed", "gain_bp"],ascending=False).head(8)
          [["rule","passed","gain_bp","saved_bp","worst_tail_bp","worst_year"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
