"""Form books, score the fifteen registered rules, and apply the registered choice once."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from one_sided import CACHE, RULES, SHUFFLES  # noqa: E402

SAMPLES = {
    "roster": ([100 * y + m for y in range(2013, 2025) for m in range(1, 13)],
               {"2013-15": (2013, 2015), "2016-17": (2016, 2017), "2018-20": (2018, 2020), "2021-24": (2021, 2024)}),
    "outside": ([100 * y + m for y in range(2019, 2025) for m in range(1, 13)],
                {"2019-20": (2019, 2020), "2021-24": (2021, 2024)}),
    "y2025": ([202500 + m for m in range(1, 12)], {"2025": (2025, 2025)}),
}
SIZES = {"r50": 50, "r100": 100}
BOOKS = 500
MOVES = {"fell more than 0.2": (-np.inf, -0.2), "between": (-0.2, 0.2), "rose more than 0.2": (0.2, np.inf)}


def books(sample, months):
    out = {g: {p: {} for p in ["real", *range(SHUFFLES)]} for g in SIZES}
    contracts = []
    for month in months:
        with np.load(CACHE / f"{sample}_{month}.npz") as z:
            real, shuffled, move = z["real"] * 10000, z["shuffled"] * 10000, z["log_return"]
        for label, (low, high) in MOVES.items():
            pick = (move > low) & (move <= high)
            contracts.append(pd.DataFrame(dict(
                sample=sample, month=month, move=label, rule=RULES, contracts=int(pick.sum()),
                gain_bp=(real[pick, :, 0] - real[pick, :1, 0]).sum(axis=0), saved_bp=(real[pick, :1, 1] - real[pick, :, 1]).sum(axis=0))))
        for j, (group, names) in enumerate(SIZES.items()):
            rng = np.random.default_rng([9300, month, j, list(SAMPLES).index(sample)])
            ids = np.argsort(rng.random((BOOKS, len(real))), axis=1)[:, :names]
            out[group]["real"][month] = real[ids].mean(axis=1)
            for s in range(SHUFFLES):
                out[group][s][month] = shuffled[s][ids].mean(axis=1)
    return out, pd.concat(contracts, ignore_index=True)


def score(sample, months, segments, ledgers):
    paired, annual = [], []
    for group in SIZES:
        for path, by_month in ledgers[group].items():
            for segment, (first, last) in segments.items():
                a = np.concatenate([by_month[m] for m in months if first <= m // 100 <= last])
                budget = a[:, 0, 1].mean()
                for j, rule in enumerate(RULES[1:], 1):
                    d = a[:, j, 0] - a[:, 0, 0]
                    saved = (a[:, 0, 1] - a[:, j, 1]).mean()
                    tail = np.sort(d)[: len(d) // 20].mean()
                    paired.append(dict(
                        sample=sample, group=group, path=str(path), segment=segment, rule=rule, books=len(d),
                        fills=a[:, j, 2].mean() / 10000, saved_bp=saved, holding_bp=d.mean() - saved, gain_bp=d.mean(),
                        paired_tail_bp=tail, centred_tail_bp=tail - d.mean(), share_behind_daily=(d < 0).mean(),
                        excess_holding_bp=a[:, j, 3].mean(), daily_cost_bp=budget, within_budget=bool(tail >= -budget)))
            if path == "real":
                for year in sorted({m // 100 for m in months}):
                    a = np.concatenate([by_month[m] for m in months if m // 100 == year])
                    level = np.sort(a[:, :, 0], axis=0)[: len(a) // 20].mean(axis=0)
                    for j, rule in enumerate(RULES[1:], 1):
                        annual.append(dict(sample=sample, group=group, year=year, rule=rule, tail_gain_bp=level[j] - level[0]))
    return pd.DataFrame(paired), pd.DataFrame(annual)


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.4f")


def main():
    paired, annual, contracts = [], [], []
    for sample, (months, segments) in SAMPLES.items():
        ledgers, by_move = books(sample, months)
        p, a = score(sample, months, segments, ledgers)
        paired.append(p)
        annual.append(a)
        contracts.append(by_move)
    paired, annual, contracts = (pd.concat(x, ignore_index=True) for x in (paired, annual, contracts))
    save(paired, "paired.csv")
    save(annual, "annual.csv")
    moves = contracts.groupby(["sample", "move", "rule"], sort=False)[["contracts", "gain_bp", "saved_bp"]].sum().reset_index()
    moves["gain_bp"] /= moves.contracts
    moves["saved_bp"] /= moves.contracts
    save(moves, "by_move.csv")

    basis = paired[(paired["sample"] == "roster") & (paired.group == "r50") & (paired.path != "real")]
    menu = basis.groupby("rule", sort=False).agg(
        cells=("within_budget", "size"), cells_within_budget=("within_budget", "sum"), fills=("fills", "mean"),
        saved_bp=("saved_bp", "mean"), holding_bp=("holding_bp", "mean"), paired_tail_bp=("paired_tail_bp", "mean"),
        centred_tail_bp=("centred_tail_bp", "mean"), worst_cell_tail_bp=("paired_tail_bp", "min"),
        excess_holding_bp=("excess_holding_bp", "mean"), daily_cost_bp=("daily_cost_bp", "mean")).reset_index()
    assert (menu.cells == 12).all() and len(menu) == 15
    menu["one_sided"] = menu.rule.str.contains("_slow_")
    menu["eligible"] = menu.one_sided & (menu.cells_within_budget == menu.cells)
    ranked = menu[menu.eligible].sort_values(["saved_bp", "fills"], ascending=[False, True], kind="stable")
    chosen = ranked.rule.iloc[0] if len(ranked) else "none"
    menu["chosen"] = menu.rule == chosen
    menu["tail_per_bp_saved"] = menu.centred_tail_bp / menu.saved_bp
    save(menu, "selection.csv")

    kinds = paired.assign(kind=np.where(paired.path == "real", "real", "shuffled"))
    frontier = kinds.groupby(["sample", "group", "rule", "kind"], sort=False).agg(
        fills=("fills", "mean"), saved_bp=("saved_bp", "mean"), holding_bp=("holding_bp", "mean"), gain_bp=("gain_bp", "mean"),
        paired_tail_bp=("paired_tail_bp", "mean"), centred_tail_bp=("centred_tail_bp", "mean"),
        worst_cell_tail_bp=("paired_tail_bp", "min"), share_behind_daily=("share_behind_daily", "mean"),
        excess_holding_bp=("excess_holding_bp", "mean"), cells=("within_budget", "size"),
        cells_within_budget=("within_budget", "sum")).reset_index()
    wide = frontier.pivot(index=["sample", "rule", "kind"], columns="group", values="centred_tail_bp")
    frontier = frontier.merge((wide.r100 / wide.r50).rename("tail_100_over_50").reset_index(), on=["sample", "rule", "kind"])
    years = annual.groupby(["sample", "group", "rule"], sort=False).agg(
        years=("tail_gain_bp", "size"), years_above_daily=("tail_gain_bp", lambda x: int((x > 0).sum())),
        worst_year_tail_gain_bp=("tail_gain_bp", "min")).reset_index().assign(kind="real")
    frontier = frontier.merge(years, on=["sample", "group", "rule", "kind"], how="left")
    save(frontier, "frontier.csv")

    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    print(menu.round(2).to_string(index=False))
    print("chosen:", chosen)
    real = frontier[(frontier.group == "r50") & (frontier.kind == "real")]
    print(real[["sample", "rule", "saved_bp", "holding_bp", "gain_bp", "paired_tail_bp", "cells_within_budget", "cells",
                "years_above_daily", "years", "excess_holding_bp"]].round(1).to_string(index=False))
    print(moves[moves["sample"] == "roster"].pivot(index="rule", columns="move", values="gain_bp").loc[RULES[1:]].round(1).to_string())


if __name__ == "__main__":
    main()
