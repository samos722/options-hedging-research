"""Show how the registered US 2023 window gains compare with the costs actually saved."""

from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from split_policy import HERE


def plot():
    data = pd.read_csv(HERE / "delta_bands/us_structural_2023_windows.csv.gz")
    data = data[data.method.eq("structural")].set_index(["names", "start"])
    planned = pd.read_csv(HERE / "delta_bands/us_structural_2023_coverage.csv")
    dates = sorted(planned.start.unique())
    assert len(dates) == 12
    figura, axes = plt.subplots(2, 1, figsize=(9, 5.9), sharex=True, sharey=True)
    blue, orange = "#17579b", "#b64c21"
    for ax, n in zip(axes, (50, 100)):
        g = data.loc[n].reindex(dates)
        x = np.arange(12)
        good = g.net_gain_bp.notna().to_numpy()
        fees = g.cost_saved_bp.to_numpy()
        net = g.net_gain_bp.to_numpy()
        ax.axhline(0, linewidth=0.8, color="#5a6472")
        ax.vlines(x[good], fees[good], net[good], color="#9aa7b4", linewidth=1.6)
        ax.scatter(
            x[good],
            fees[good],
            marker="s",
            facecolor="white",
            edgecolor=orange,
            s=42,
            zorder=2,
        )
        ax.scatter(x[good], net[good], marker="o", color=blue, s=29, zorder=3)
        # Mark a source gap in axis coordinates, with no assigned numerical P&L.
        for idx in x[~good]:
            ax.text(
                idx,
                0.06,
                "n/a",
                ha="center",
                va="bottom",
                fontsize=9,
                transform=ax.get_xaxis_transform(),
                color="#5c6269",
            )
        ax.set_title(
            f"{n} stocks   ·   {int(good.sum())} valued windows",
            loc="left",
            fontsize=11,
        )
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.55, 11.55)
    lo, hi = axes[0].get_ylim()
    ticks = np.arange(5 * np.floor(lo / 5), 5 * np.ceil(hi / 5) + 1, 5)
    axes[0].set_yticks(ticks[(ticks >= lo - 1.0) & (ticks <= hi + 1.0)])
    axes[-1].set_xticks(
        range(12),
        [date.fromisoformat(d).strftime("%b %d") for d in dates],
        fontsize=8.5,
    )
    axes[-1].set_xlabel("Opening date in 2023   ·   10 subsequent trading sessions")
    figura.supylabel("Basis points of opening stock notional", x=0.018, fontsize=10)
    figura.suptitle(
        "Short-call portfolios: deferring small hedge orders",
        x=0.09,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    legend = [
        Line2D(
            [],
            [],
            marker="s",
            markerfacecolor="white",
            markeredgecolor=orange,
            linestyle="None",
            label="Costs saved",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=blue,
            linestyle="None",
            label="Net P&L gain versus daily hedge",
        ),
    ]
    figura.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.08, 0.93),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    figura.text(
        0.09,
        0.015,
        "The vertical gap is relative holding P&L. Unvalued windows have no assigned outcome.",
        fontsize=9,
        color="#434953",
    )
    figura.subplots_adjust(top=0.81, bottom=0.17, hspace=0.39, left=0.09, right=0.98)
    figura.savefig(
        HERE / "delta_bands/us_structural_2023_windows.png", dpi=160, facecolor="white"
    )
    plt.close(figura)


if __name__ == "__main__":
    plot()
