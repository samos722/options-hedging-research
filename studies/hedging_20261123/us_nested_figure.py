"""Portfolio sizing and uncertainty using only the published nested-book tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from delta_bands import DATA


def main():
    full = pd.read_csv(DATA / "us_nested_ge_paired.csv")
    intervals = pd.read_csv(DATA / "us_nested_blocks.csv").query(
        "names_or_contrast=='100-50' and metric=='net_gain_bp'"
    )
    specs = [
        ("fixed_total_oi", "Fixed total notional", "#006d77"),
        ("parent_lots", "Parent contract counts", "#9c4a27"),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.35))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.24, top=0.76, wspace=0.4)
    for i, (rule, label, color) in enumerate(specs):
        g = full[full.rule.eq(rule)].sort_values("names")
        v = (g.annual_paired_lower_bp + g.annual_paired_upper_bp) / 2
        left.plot(
            g.names,
            v,
            marker="o" if i == 0 else "s",
            markersize=6 if i == 0 else 4,
            color=color,
            label=label,
            lw=2,
        )
        h = intervals[intervals.rule.eq(rule)].sort_values("block")
        for x in h.itertuples():
            y = i + (x.block - 4.5) / 12
            right.plot([x.joint_lower, x.joint_upper], [y, y], color=color, lw=1.7)
            right.plot(
                x.estimate,
                y,
                marker="o" if x.block == 3 else "s",
                color=color,
                markersize=5,
            )
    left.set(
        xticks=[50, 75, 100],
        xlabel="Number of stocks",
        ylabel="Mean net gain (bp per 10 sessions)",
        ylim=(0, 0.25),
    )
    left.set_title("Net gain over daily hedging", loc="left", fontsize=12)
    left.legend(loc="lower right", frameon=False, fontsize=8)
    right.axvline(0, color="#555555", lw=0.9, ls="--")
    right.set(
        yticks=[0, 1],
        yticklabels=["Fixed total", "Parent contracts"],
        ylim=(1.45, -0.45),
        xlabel="Additional net gain, 100 minus 50 stocks (bp)",
    )
    right.set_title("Uncertainty in the size effect", loc="left", fontsize=12)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is right else "y", alpha=0.16)
    fig.suptitle(
        "How position sizing changes the value of a 0.02 delta band",
        x=0.055,
        ha="left",
        y=0.97,
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.85,
        "US listed calls, 2021. Each larger book retains every stock and call series in the smaller book.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.05,
        "Left: all 25 dates; cash-identification ranges are under 0.0004 bp. Right: 24 fully valued dates, simultaneous 95% intervals.\nCircles use three-window blocks; squares use six. The two position-sizing rules coincide at 100 names.",
        fontsize=8,
        color="#424242",
    )
    fig.savefig(DATA / "us_nested_size_effect.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
