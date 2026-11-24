"""Score the thirteen registered rules on real and shuffled paths and apply the registered choice once."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from overlay import CACHE, OVERLAYS, SHUFFLES, SIZES, SLOW, STOCK  # noqa: E402

SAMPLES = {
    "roster": ([100 * y + m for y in range(2013, 2025) for m in range(1, 13)],
               {"2013-15": (2013, 2015), "2016-17": (2016, 2017), "2018-20": (2018, 2020), "2021-24": (2021, 2024)}),
    "outside": ([100 * y + m for y in range(2019, 2025) for m in range(1, 13)],
                {"2019-20": (2019, 2020), "2021-24": (2021, 2024)}),
    "y2025": ([202500 + m for m in range(1, 12)], {"2025": (2025, 2025)}),
}
FEES = (0.0, 1.0, 2.0, 5.0)   # bp per side on the index position
MAIN_FEE = 2.0
FREE = {"ew_long_short"}      # the untradable factor carries no fee


def variants():
    """(label, stock rule, overlay or None) for the thirteen registered rules."""
    out = [(rule, rule, None) for rule in SLOW + ["band01"]]
    out += [(f"{rule}+{name}", rule, name) for rule in SLOW for name in OVERLAYS]
    return out


def load(sample, months):
    data = {g: {p: {} for p in ["real", *range(SHUFFLES)]} for g in SIZES}
    for month in months:
        with np.load(CACHE / f"{sample}_{month}.npz") as z:
            for group in SIZES:
                for path in data[group]:
                    data[group][path][month] = (z[f"{path}_{group}_stock"] * 10000, z[f"{path}_{group}_overlay"] * 10000)
    return data


def book_series(stock, extra, rule, name, fee_bp):
    """Per book, in bp of book notional: paired difference to daily, stock fee saving, index fee."""
    j = STOCK.index(rule)
    diff = stock[:, j, 0] - stock[:, 0, 0]
    saved = stock[:, 0, 1] - stock[:, j, 1]
    index_fee = np.zeros(len(diff))
    if name is not None:
        r, o = SLOW.index(rule), OVERLAYS.index(name)
        index_fee = (0.0 if name in FREE else fee_bp / 10000) * extra[:, r, o, 1]
        diff = diff + extra[:, r, o, 0] - index_fee
    return diff, saved, index_fee


def score(sample, months, segments, data, fee_bp):
    paired, annual = [], []
    for group in SIZES:
        for path, by_month in data[group].items():
            def stack(chosen):
                return (np.concatenate([by_month[m][0] for m in chosen]), np.concatenate([by_month[m][1] for m in chosen]))

            for segment, (first, last) in segments.items():
                stock, extra = stack([m for m in months if first <= m // 100 <= last])
                budget = stock[:, 0, 1].mean()
                for label, rule, name in variants():
                    d, saved, index_fee = book_series(stock, extra, rule, name, fee_bp)
                    tail = np.sort(d)[: len(d) // 20].mean()
                    net_saved = saved.mean() - index_fee.mean()
                    paired.append(dict(
                        sample=sample, group=group, path=str(path), segment=segment, rule=label, fee_bp=fee_bp, books=len(d),
                        stock_saved_bp=saved.mean(), index_fee_bp=index_fee.mean(), net_saved_bp=net_saved,
                        holding_bp=d.mean() - net_saved, gain_bp=d.mean(), paired_tail_bp=tail,
                        share_behind_daily=(d < 0).mean(), daily_cost_bp=budget, within_budget=bool(tail >= -budget),
                    ))
            if path == "real" and fee_bp == MAIN_FEE:
                for year in sorted({m // 100 for m in months}):
                    stock, extra = stack([m for m in months if m // 100 == year])
                    daily = np.sort(stock[:, 0, 0])[: len(stock) // 20].mean()
                    for label, rule, name in variants():
                        d, _, _ = book_series(stock, extra, rule, name, fee_bp)
                        level = np.sort(stock[:, 0, 0] + d)[: len(stock) // 20].mean()
                        annual.append(dict(sample=sample, group=group, year=year, rule=label, gain_bp=d.mean(), tail_gain_bp=level - daily))
    return pd.DataFrame(paired), pd.DataFrame(annual)


def save(frame, name):
    frame.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.4f")


def main():
    paired, annual = [], []
    for sample, (months, segments) in SAMPLES.items():
        data = load(sample, months)
        for fee_bp in FEES:
            p, a = score(sample, months, segments, data, fee_bp)
            paired.append(p)
            annual.append(a)
    paired, annual = pd.concat(paired, ignore_index=True), pd.concat(annual, ignore_index=True)
    save(paired, "paired.csv")
    save(annual, "annual.csv")
    main_fee = paired[paired.fee_bp == MAIN_FEE]

    # Registered choice: shuffled paths, roster, 50-name books, tradable CSI 500 overlays only.
    basis = main_fee[(main_fee["sample"] == "roster") & (main_fee.group == "r50") & (main_fee.path != "real")]
    menu = basis.groupby("rule", sort=False).agg(
        cells=("within_budget", "size"), cells_within_budget=("within_budget", "sum"), stock_saved_bp=("stock_saved_bp", "mean"),
        index_fee_bp=("index_fee_bp", "mean"), net_saved_bp=("net_saved_bp", "mean"), holding_bp=("holding_bp", "mean"),
        paired_tail_bp=("paired_tail_bp", "mean"), worst_cell_tail_bp=("paired_tail_bp", "min"), daily_cost_bp=("daily_cost_bp", "mean"),
    ).reset_index()
    assert (menu.cells == 12).all() and len(menu) == 13
    menu["tradable"] = menu.rule.str.contains("csi500")
    menu["eligible"] = menu.tradable & (menu.cells_within_budget == menu.cells)
    ranked = menu[menu.eligible].sort_values("net_saved_bp", ascending=False, kind="stable")
    chosen = ranked.rule.iloc[0] if len(ranked) else "none"
    menu["chosen"] = menu.rule == chosen
    save(menu, "selection.csv")

    r50 = main_fee.assign(kind=np.where(main_fee.path == "real", "real", "shuffled"))
    frontier = r50.groupby(["sample", "group", "rule", "kind"], sort=False).agg(
        stock_saved_bp=("stock_saved_bp", "mean"), index_fee_bp=("index_fee_bp", "mean"), net_saved_bp=("net_saved_bp", "mean"),
        holding_bp=("holding_bp", "mean"), gain_bp=("gain_bp", "mean"), paired_tail_bp=("paired_tail_bp", "mean"),
        worst_cell_tail_bp=("paired_tail_bp", "min"), share_behind_daily=("share_behind_daily", "mean"),
        cells=("within_budget", "size"), cells_within_budget=("within_budget", "sum"),
    ).reset_index()
    wide = frontier.pivot(index=["sample", "rule", "kind"], columns="group", values="paired_tail_bp")
    frontier = frontier.merge((wide.r100 / wide.r50).rename("tail_100_over_50").reset_index(), on=["sample", "rule", "kind"])
    years = annual.groupby(["sample", "group", "rule"], sort=False).agg(
        years=("tail_gain_bp", "size"), years_above_daily=("tail_gain_bp", lambda x: int((x > 0).sum())),
        worst_year_tail_gain_bp=("tail_gain_bp", "min")).reset_index().assign(kind="real")
    frontier = frontier.merge(years, on=["sample", "group", "rule", "kind"], how="left")
    save(frontier, "frontier.csv")

    fees = paired[(paired["sample"] == "roster") & (paired.group == "r50") & (paired.path != "real") & paired.rule.str.contains("csi500")]
    sensitivity = fees.groupby(["rule", "fee_bp"], sort=False).agg(
        net_saved_bp=("net_saved_bp", "mean"), paired_tail_bp=("paired_tail_bp", "mean"),
        cells_within_budget=("within_budget", "sum")).reset_index()
    save(sensitivity, "fee_sensitivity.csv")

    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
    print(menu.round(2).to_string(index=False))
    print("chosen:", chosen)
    print(frontier[frontier.group == "r50"].round(2).to_string(index=False))
    print(sensitivity.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
