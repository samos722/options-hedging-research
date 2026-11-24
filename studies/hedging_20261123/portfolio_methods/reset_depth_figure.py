"""Plot comparable after-fee gain and whole-book tail changes versus the daily hedge."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from delta_bands import DATA
from split_policy import HERE

LABELS = {
    "band02": "Center",
    "half02": "Halfway",
    "edge02": "Edge",
    "reset": "Adaptive",
}
COLORS = ["#4f6b79", "#d09436", "#b04b37", "#175b58"]


def main():
    us = pd.read_csv(DATA / "us_reset_complement_summary.csv").query(
        "scope=='verified' and reference=='daily'"
    )
    cn = pd.read_csv(HERE / "china_reset_summary.csv").query(
        "period=='pooled' and reference=='daily'"
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.9), layout="constrained")
    for col, (us_field, cn_field, title) in enumerate(
        (
            ("mean_net_bp", "net_gain_bp", "After-fee gain"),
            ("es_diff_bp", "es_change_bp", "Change in whole-book ES95"),
        )
    ):
        for i, (name, label) in enumerate(LABELS.items()):
            u = us[us.method.eq(name)].sort_values("names")
            for ix, r in enumerate(u.itertuples()):
                axes[0, col].plot(
                    i + (ix - 0.5) * 0.12,
                    getattr(r, us_field),
                    marker=("o", "s")[ix],
                    mfc=COLORS[i] if ix == 0 else "white",
                    mec=COLORS[i],
                    markersize=8,
                    linestyle="none",
                )
            c = cn[cn.method.eq(name)].sort_values(["names", "adv_band", "cap_band"])
            for ix, (_, r) in enumerate(c.iterrows()):
                axes[1, col].plot(
                    i + (ix - 3.5) * 0.044,
                    r[cn_field],
                    marker="o" if ix < 4 else "s",
                    mfc=COLORS[i] if ix < 4 else "white",
                    mec=COLORS[i],
                    markersize=5.5,
                )
        axes[0, col].set_title(title, color="#263a41", fontsize=13)
    for ax in axes.flat:
        ax.set_xticks(np.arange(4), LABELS.values())
        ax.set_xlim(-0.5, 3.5)
        ax.axhline(0, color="#42525a", linewidth=0.9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)
        ax.set_ylabel("bp of opening notional")
    axes[0, 0].text(
        0,
        1.12,
        "US  •  registered 2023 complement",
        transform=axes[0, 0].transAxes,
        fontsize=10,
        weight="bold",
    )
    axes[1, 0].text(
        0,
        1.04,
        "Shenzhen  •  2024–25 historical books",
        transform=axes[1, 0].transAxes,
        fontsize=10,
        weight="bold",
    )
    fig.suptitle(
        "How far to trade after crossing a 0.02 delta band",
        fontsize=18,
        x=0.02,
        ha="left",
    )
    fig.supxlabel(
        "Filled circles: 50 stocks     Open squares: 100 stocks     •     Each point is one portfolio group",
        fontsize=10,
    )
    fig.savefig(DATA / "reset_depth_markets.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
