"""Aggregate matched net/cost ledgers and apply the strict annual tail gate."""

import numpy as np
import pandas as pd
from replay_books import CACHE, GROUPS, HERE, METHODS, NOTIONAL, RULESET


def calculate():
    rows = []
    for year in range(2013, 2026):
        by_group = {g: [] for g in GROUPS}
        for m in range(1, 12 if year == 2025 else 13):
            with np.load(CACHE / f"{100 * year + m}.npz") as data:
                for g in GROUPS:
                    a = data[g]
                    assert a.shape == (500, len(RULESET), 3)
                    by_group[g].append(a)
        for g, arrays in by_group.items():
            a = np.concatenate(arrays)
            n, k = len(a), len(a) // 20
            names = (
                60 if g == "div" else 50 if g == "r50" or g.startswith("ind_") else 100
            )
            net, cost = a[:, :, 0], a[:, :, 1]
            ix = np.argsort(net, axis=0, kind="stable")[:k]
            tail = np.take_along_axis(net, ix, axis=0)
            tail_cost = np.take_along_axis(cost, ix, axis=0)
            for j, rule in enumerate(RULESET):
                gain = (net[:, j] - net[:, 0]).mean()
                saved = (cost[:, 0] - cost[:, j]).mean()
                rest = ((net[:, j] + cost[:, j]) - (net[:, 0] + cost[:, 0])).mean()
                tail_gain = tail[:, j].mean() - tail[:, 0].mean()
                tail_saved = tail_cost[:, 0].mean() - tail_cost[:, j].mean()
                tail_rest = (tail[:, j] + tail_cost[:, j]).mean() - (
                    tail[:, 0] + tail_cost[:, 0]
                ).mean()
                pair_saved = (cost[ix[:, j], 0] - cost[ix[:, j], j]).mean()
                composition = cost[ix[:, 0], 0].mean() - cost[ix[:, j], 0].mean()
                np.testing.assert_allclose(
                    [gain, tail_gain, tail_saved],
                    [saved + rest, tail_saved + tail_rest, pair_saved + composition],
                    rtol=0,
                    atol=1e-6,
                )
                rows.append(
                    {
                        "group": g,
                        "rule": rule,
                        "year": year,
                        "books": n,
                        "tail_books": k,
                        "names": names,
                        "mean_cny": net[:, j].mean(),
                        "daily_mean_cny": net[:, 0].mean(),
                        "cost_cny": cost[:, j].mean(),
                        "daily_cost_cny": cost[:, 0].mean(),
                        "gain_cny": gain,
                        "saved_cny": saved,
                        "other_cny": rest,
                        "tail_cny": tail[:, j].mean(),
                        "daily_tail_cny": tail[:, 0].mean(),
                        "tail_gain_cny": tail_gain,
                        "tail_saved_cny": tail_saved,
                        "tail_other_cny": tail_rest,
                        "tail_same_books_saved_cny": pair_saved,
                        "tail_cost_mix_cny": composition,
                        "common_tail_books": np.intersect1d(ix[:, j], ix[:, 0]).size,
                        "fills_per_name": a[:, j, 2].mean() / names,
                    }
                )
    return pd.DataFrame(rows)


def ranking(annual):
    rows = []
    for (g, r), a in annual.groupby(["group", "rule"], sort=False):
        worst = a.iloc[np.argmin(a.tail_gain_cny.to_numpy())]
        partial = a[a.year == 2025]
        out = {
            "group": g,
            "rule": r,
            "names": a.names.iloc[0],
            "books": a.books.sum(),
            "passed": (a.tail_gain_cny > 0).sum(),
            "periods": len(a),
            "worst_year": int(worst.year),
            "worst_tail_bp": worst.tail_gain_cny / (worst.names * NOTIONAL / 10000),
        }
        for column in (
            "gain_cny",
            "saved_cny",
            "other_cny",
            "tail_gain_cny",
            "tail_saved_cny",
            "tail_other_cny",
            "tail_same_books_saved_cny",
            "tail_cost_mix_cny",
            "fills_per_name",
        ):
            out[column] = np.average(a[column], weights=a.books)
            if len(partial):
                out["recent_" + column] = partial[column].iloc[0]
        for prefix in ("", "recent_"):
            if prefix + "gain_cny" not in out:
                continue
            for component in (
                "gain",
                "saved",
                "other",
                "tail_gain",
                "tail_saved",
                "tail_other",
            ):
                out[prefix + component + "_bp"] = out[prefix + component + "_cny"] / (
                    out["names"] * NOTIONAL / 10000
                )
            for tail in ("", "tail_"):
                gain = out[prefix + tail + "gain_cny"]
                out[prefix + tail + "cost_pct"] = (
                    100 * out[prefix + tail + "saved_cny"] / gain if gain else np.nan
                )
        rows.append(out)
    return pd.DataFrame(rows)


def choose(a):
    feasible = a[(a.passed == a.periods) & (a.rule != "daily")]
    if len(feasible):
        return feasible.sort_values("gain_cny", ascending=False, kind="stable").iloc[0]
    return a[a.rule == "daily"].iloc[0]


def save(df, name):
    df.to_csv(HERE / name, index=False, lineterminator="\n", float_format="%.9f")


def main():
    annual = calculate()
    full = ranking(annual)
    prev = pd.read_csv(
        HERE.parent / "20261123_cn_portfolio_rotation/decision_table.csv"
    ).set_index("group")
    org = ranking(annual[annual.year < 2025])
    decisions = []
    for g in GROUPS:
        a = full[full.group == g]
        winner = choose(a).to_dict()
        winner.update(
            prior=prev.loc[g, "recommended"],
            old_menu_including_2025=choose(a[a.rule.isin(METHODS)]).rule,
            expanded_menu_excluding_2025=choose(org[org.group == g]).rule,
            eligible_rules=int(((a.passed == 13) & (a.rule != "daily")).sum()),
        )
        decisions.append(winner)
    save(annual, "annual.csv")
    save(full, "ranking.csv")
    save(pd.DataFrame(decisions), "decision_table.csv")


if __name__ == "__main__":
    main()
