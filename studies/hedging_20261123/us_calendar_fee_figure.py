"""Show the after-fee gain and whole-book risk for a specified US stock-commission schedule."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from delta_bands import DATA


def main():
    summary = pd.read_csv(DATA / "us_calendar_fee_summary.csv")
    bounds = pd.read_csv(DATA / "us_calendar_fee_bounds.csv")
    period = "late_identified"
    summary = summary[
        (summary.period == period)
        & (summary.per_share == 0.005)
        & (summary.mark == "mid")
    ]
    # Each dotted bound takes the adverse block length and includes both option valuation conventions.
    limits = (
        bounds[(bounds.period == period) & (bounds.per_share == 0.005)]
        .groupby(["names", "minimum"])
        .agg(gain=("net_joint_lo", "min"), risk=("es_joint_hi", "max"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.4))
    fig.subplots_adjust(left=0.088, right=0.98, bottom=0.23, top=0.74, wspace=0.3)
    colors = {50: "#066e63", 100: "#8c4f27"}
    for ax, title, point, bound in zip(
        axes,
        ["After-fee gain vs daily hedge", "Whole-book ES95 change"],
        ["net_gain_bp", "es_diff_bp"],
        ["gain", "risk"],
    ):
        ax.axhline(0, color="#485459", lw=0.8)
        for n, color in colors.items():
            w = summary[summary.names.eq(n)]
            q = limits[limits.names.eq(n)]
            ax.plot(100 * w.minimum, w[point], color=color, lw=2.1)
            ax.plot(
                100 * q.minimum, q[bound], color=color, ls=":", marker="o", ms=3, lw=1.4
            )
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set(
            xlabel="Commission minimum per fill (US cents)",
            ylabel="Basis points per ten sessions",
            xticks=[0, 5, 10, 15, 20, 25, 30, 35],
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce1df", lw=0.7)
        ax.set_axisbelow(True)
    fig.text(
        0.087,
        0.935,
        "How much does the minimum commission matter?",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.087,
        0.855,
        "US fixed books, $0.005 per share. Lower losses and positive gains favor the 0.02 band.",
        fontsize=10,
    )
    hands = [
        Line2D([], [], color=c, lw=2, label=f"{n} stocks") for n, c in colors.items()
    ]
    hands.extend(
        [
            Line2D(
                [], [], color="#384346", lw=1.7, label="Observed mean or mid-mark ES"
            ),
            Line2D(
                [],
                [],
                color="#384346",
                ls=":",
                marker="o",
                ms=3,
                label="Adverse joint sampling bound",
            ),
        ]
    )
    fig.legend(handles=hands, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.savefig(DATA / "us_calendar_fee_frontier.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
