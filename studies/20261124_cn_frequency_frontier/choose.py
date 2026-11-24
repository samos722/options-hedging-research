"""Form books, score every rule on real and shuffled paths, and apply the registered choice once."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frontier import CACHE, NOTIONAL, RULES, SHUFFLES  # noqa: E402

SAMPLES = {
    "roster": ([100 * y + m for y in range(2013, 2025) for m in range(1, 13)],
               {"2013-15": (2013, 2015), "2016-17": (2016, 2017), "2018-20": (2018, 2020), "2021-24": (2021, 2024)}),
    "outside": ([100 * y + m for y in range(2019, 2025) for m in range(1, 13)],
                {"2019-20": (2019, 2020), "2021-24": (2021, 2024)}),
    "y2025": ([202500 + m for m in range(1, 12)], {"2025": (2025, 2025)}),
}
SIZES = {"r50": 50, "r100": 100}
BOOKS = 500


def books(sample, months):
    """books[size][path] -> (month, books x rules x 3); path is 'real' or a shuffle number."""
    out = {g: {p: [] for p in ["real", *range(SHUFFLES)]} for g in SIZES}
    for month in months:
        with np.load(CACHE / f"{sample}_{month}.npz") as z:
            real, shuffled = z["real"], z["shuffled"]
        for j, (group, names) in enumerate(SIZES.items()):
            rng = np.random.default_rng([9300, month, j, list(SAMPLES).index(sample)])
            ids = np.argsort(rng.random((BOOKS, len(real))), axis=1)[:, :names]
            out[group]["real"].append((month, real[ids].sum(axis=1)))
            for s in range(SHUFFLES):
                out[group][s].append((month, shuffled[s][ids].sum(axis=1)))
    return out


def score(sample, months, segments, ledgers):
    paired, annual = [], []
    for group, names in SIZES.items():
        for path, parts in ledgers[group].items():
            by_month = dict(parts)
            for segment, (first, last) in segments.items():
                a = np.concatenate([by_month[m] for m in months if first <= m // 100 <= last]) / names * 10000
                budget = a[:, 0, 1].mean()
                for j, rule in enumerate(RULES):
                    d = a[:, j, 0] - a[:, 0, 0]
                    saved = (a[:, 0, 1] - a[:, j, 1]).mean()
                    tail = np.sort(d)[: len(d) // 20].mean()
                    paired.append(dict(
                        sample=sample, group=group, path=str(path), segment=segment, rule=rule, books=len(d),
                        fills=a[:, j, 2].mean() / 10000, saved_bp=saved, holding_bp=d.mean() - saved, gain_bp=d.mean(),
                        paired_tail_bp=tail, share_behind_daily=(d < 0).mean(), daily_cost_bp=budget,
                        within_budget=bool(tail >= -budget),
                    ))
            for year in sorted({m // 100 for m in months}):
                a = np.concatenate([by_month[m] for m in months if m // 100 == year]) / names * 10000
                level = np.sort(a[:, :, 0], axis=0)[: len(a) // 20].mean(axis=0)
                for j, rule in enumerate(RULES):
                    annual.append(dict(sample=sample, group=group, path=str(path), year=year, rule=rule,
                                       gain_bp=(a[:, j, 0] - a[:, 0, 0]).mean(), tail_gain_bp=level[j] - level[0]))
    return pd.DataFrame(paired), pd.DataFrame(annual)


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.4f")


def main():
    assert NOTIONAL == 3_000_000
    paired, annual = [], []
    for sample, (months, segments) in SAMPLES.items():
        p, a = score(sample, months, segments, books(sample, months))
        paired.append(p)
        annual.append(a)
    paired, annual = pd.concat(paired, ignore_index=True), pd.concat(annual, ignore_index=True)
    save(paired, "paired.csv")
    save(annual, "annual.csv")

    # The registered choice: shuffled paths, roster sample, 50-name books, all 4 segments x 3 shuffles.
    basis = paired[(paired["sample"] == "roster") & (paired.group == "r50") & (paired.path != "real") & (paired.rule != "daily")]
    menu = basis.groupby("rule", sort=False).agg(
        cells=("within_budget", "size"), cells_within_budget=("within_budget", "sum"), saved_bp=("saved_bp", "mean"),
        holding_bp=("holding_bp", "mean"), paired_tail_bp=("paired_tail_bp", "mean"), worst_cell_tail_bp=("paired_tail_bp", "min"),
        daily_cost_bp=("daily_cost_bp", "mean"), fills=("fills", "mean"),
    ).reset_index()
    assert (menu.cells == 12).all()
    menu["eligible"] = menu.cells_within_budget == menu.cells
    ranked = menu[menu.eligible].sort_values(["saved_bp", "fills"], ascending=[False, True], kind="stable")
    chosen = ranked.rule.iloc[0] if len(ranked) else "daily"
    menu["chosen"] = menu.rule == chosen
    save(menu, "selection.csv")

    # Frontier table: one row per rule and sample, real against shuffled, 50-name books.
    r50 = paired[paired.group == "r50"].assign(kind=lambda f: np.where(f.path == "real", "real", "shuffled"))
    frontier = r50.groupby(["sample", "rule", "kind"], sort=False).agg(
        fills=("fills", "mean"), saved_bp=("saved_bp", "mean"), holding_bp=("holding_bp", "mean"), gain_bp=("gain_bp", "mean"),
        paired_tail_bp=("paired_tail_bp", "mean"), worst_cell_tail_bp=("paired_tail_bp", "min"),
        share_behind_daily=("share_behind_daily", "mean"), daily_cost_bp=("daily_cost_bp", "mean"),
        cells=("within_budget", "size"), cells_within_budget=("within_budget", "sum"),
    ).reset_index()
    years = annual[(annual.group == "r50") & (annual.path == "real")].groupby(["sample", "rule"], sort=False).agg(
        years=("tail_gain_bp", "size"), years_above_daily=("tail_gain_bp", lambda x: int((x > 0).sum())),
        worst_year_tail_gain_bp=("tail_gain_bp", "min")).reset_index()
    frontier = frontier.merge(years.assign(kind="real"), on=["sample", "rule", "kind"], how="left")
    save(frontier, "frontier.csv")

    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
    print(menu.round(2).to_string(index=False))
    print("chosen:", chosen)
    show = frontier[frontier.rule.isin([chosen, "week05", "every5", "every7", "band02"])]
    print(show.round(2).to_string(index=False))
    detail = paired[(paired.rule == chosen) & (paired.path == "real")]
    print(detail[["sample", "group", "segment", "saved_bp", "holding_bp", "gain_bp", "paired_tail_bp", "daily_cost_bp", "within_budget"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
