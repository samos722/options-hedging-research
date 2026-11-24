"""Compare the shuffled-path frontier with the textbook scaling of discrete hedging.

With independent returns, rebalancing every N days should save a fraction 1 - N**-0.5 of the
turnover-driven cost, and the tracking loss against daily hedging should grow like (N - 1)**0.5.
Reads paired.csv and writes scaling.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    paired = pd.read_csv(HERE / "paired.csv")
    shuffled = paired[(paired.path != "real") & (paired.rule != "daily")]
    table = shuffled.groupby(["sample", "group", "rule"], sort=False).agg(
        fills=("fills", "mean"), saved_bp=("saved_bp", "mean"), paired_tail_bp=("paired_tail_bp", "mean"),
        daily_cost_bp=("daily_cost_bp", "mean")).reset_index()
    table["tail_per_bp_saved"] = table.paired_tail_bp / table.saved_bp
    every = table.rule.str.startswith("every")
    n = table.rule.where(every).str[5:].astype(float)
    table["interval"] = n
    table["saving_scale_bp"] = table.saved_bp / (1 - n**-0.5)      # constant if cost follows N**-0.5
    table["tail_scale_bp"] = table.paired_tail_bp / np.sqrt(n - 1)  # constant if risk follows (N-1)**0.5
    wide = table.pivot(index=["sample", "rule"], columns="group", values="paired_tail_bp")
    table = table.merge((wide.r100 / wide.r50).rename("tail_100_over_50").reset_index(), on=["sample", "rule"])
    table.to_csv(HERE / "scaling.csv", index=False, lineterminator="\n", float_format="%.4f")
    pd.set_option("display.width", 220, "display.max_rows", 200)
    show = table[table.group == "r50"]
    print(show[["sample", "rule", "fills", "saved_bp", "paired_tail_bp", "tail_per_bp_saved", "saving_scale_bp",
                "tail_scale_bp", "tail_100_over_50", "daily_cost_bp"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
