"""Paired-difference diagnostics for every rule: what slow hedging adds or removes book by book.

For each portfolio type, rule and issuance segment this takes d = rule P&L - daily P&L on the
same book and reports its mean, the mean of its worst 5%, and the daily hedge's own trading cost.
The 2026-11-22 summary accepted a rule only when mean(d) >= 0 and the worst-5% mean of d stayed
above minus that cost. docs/GOAL.md keeps this measure as a diagnostic next to the annual level-tail test.
Writes paired_tail.csv from the matched per-book cache.
"""

import numpy as np
import pandas as pd
from replay_books import CACHE, GROUPS, HERE, NOTIONAL, RULESET

SEGMENTS = {"2013-15": (2013, 2015), "2016-17": (2016, 2017), "2018-20": (2018, 2020), "2021-25": (2021, 2025)}


def size(group):
    return 60 if group == "div" else 50 if group == "r50" or group.startswith("ind_") else 100


def calculate():
    rows = []
    for group in GROUPS:
        bp = size(group) * NOTIONAL / 10000
        for segment, (first, last) in SEGMENTS.items():
            months = [100 * y + m for y in range(first, last + 1) for m in range(1, 13) if 100 * y + m <= 202511]
            books = np.concatenate([np.load(CACHE / f"{m}.npz")[group] for m in months])
            budget = books[:, 0, 1].mean() / bp
            for j, rule in enumerate(RULESET):
                d = (books[:, j, 0] - books[:, 0, 0]) / bp
                tail = np.sort(d)[: len(d) // 20].mean()
                rows.append(
                    dict(
                        group=group,
                        rule=rule,
                        segment=segment,
                        books=len(d),
                        mean_gain_bp=d.mean(),
                        cost_saved_bp=(books[:, 0, 1] - books[:, j, 1]).mean() / bp,
                        paired_tail_bp=tail,
                        share_behind_daily=(d < 0).mean(),
                        daily_cost_budget_bp=budget,
                        within_budget=bool(d.mean() >= 0 and tail >= -budget),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = calculate()
    table.to_csv(HERE / "paired_tail.csv", index=False, lineterminator="\n", float_format="%.6f")
    chosen = pd.read_csv(HERE / "decision_table.csv").set_index("group").rule
    picked = table[table.rule == table.group.map(chosen)]
    print(picked.pivot(index="group", columns="segment", values="within_budget").loc[list(GROUPS)])
