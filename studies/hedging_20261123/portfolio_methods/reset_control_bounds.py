"""Simultaneous intervals for the four predeclared fixed/optimized controls against daily."""

import argparse

import pandas as pd

from china_reentry_run import KEY
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_risk.us_reset_study import read
from us_risk.us_structural_data import GROUP

METHODS = ("band02", "half02", "edge02", "reset")


def bounds(sample):
    if sample == "shenzhen":
        coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
        raw = pd.concat(
            pd.read_csv(HERE / f"china_reset_windows_{y}.csv.gz") for y in (2024, 2025)
        )
        data = raw[raw.method.isin(METHODS)]
        groups, scopes = KEY[1:] + ["method"], {"pooled": data}
    else:
        coverage = read(sample, "coverage").rename(columns={"start": "signal"})
        raw = read(sample, "windows").rename(columns={"start": "signal"})
        data = raw[raw.method.isin(METHODS)].copy()
        data["daily_loss_bp"], data["alt_loss_bp"] = (
            -data.daily_pnl_bp,
            -data.alt_pnl_bp,
        )
        groups, scopes = (
            GROUP + ["method"],
            {"verified": data, "strict": data[data.original_status.eq("complete")]},
        )
    output = []
    for name, rows in scopes.items():
        for block in (3, 6):
            output.append(
                simultaneous(
                    rows,
                    coverage,
                    block,
                    group_columns=groups,
                    require_joint_coverage=True,
                ).assign(scope=name, sample=sample)
            )
    pd.concat(output).to_csv(
        DATA / f"reset_controls_{sample}_bounds.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sample", choices=("2023", "complement", "annual2023", "shenzhen")
    )
    bounds(parser.parse_args().sample)
