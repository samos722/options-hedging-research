"""Show one-sided adverse bounds for the single US center-band candidate."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from delta_bands import DATA


def plot():
    early = pd.read_csv(DATA / "us_band_confirm_summary.csv").query(
        "scope == 'verified'"
    )
    bounds = pd.read_csv(DATA / "us_band_confirm_bounds.csv").query(
        "scope == 'verified'"
    )
    dev = (
        pd.read_csv(DATA / "us_reset_pooled_summary.csv")
        .query("names == 50 and method == 'band02' and exclude_year == 0")
        .iloc[0]
    )
    db = pd.read_csv(DATA / "us_reset_pooled_bounds.csv").query(
        "names == 50 and method == 'band02'"
    )
    rows = [("Development years", dev, db)]
    for label in ("all", "2013", "2014", "2015"):
        rows.append(
            (
                "Earlier years" if label == "all" else label,
                early[early.period == label].iloc[0],
                bounds[bounds.period == label],
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    colors = ["#69788c", "#00776e", "#3a8297", "#3a8297", "#3a8297"]
    y = np.arange(len(rows))[::-1]
    labels = [f"{label}  (n={int(r.windows)})" for label, r, _ in rows]
    for ax, metric, bound, name in zip(
        axes,
        ["net_gain_bp", "es_change_bp"],
        ["net_joint_lo", "es_joint_hi"],
        ["Net P&L gain  ·  higher is better", "ES95 loss change  ·  lower is better"],
    ):
        ax.axvline(0, color="#303b47", lw=0.85)
        for pos, (_, r, b), color in zip(y, rows, colors):
            value = getattr(r, metric)
            limit = b[bound].min() if metric == "net_gain_bp" else b[bound].max()
            ax.hlines(pos, min(value, limit), max(value, limit), color=color, lw=2.3)
            ax.vlines(limit, pos - 0.11, pos + 0.11, color=color, lw=1.1)
            ax.scatter(value, pos, color=color, s=40, zorder=3)
        ax.set_title(name, fontsize=11, pad=10)
        ax.grid(axis="y", color="#e9edef", lw=0.65)
        ax.set_xlabel("bp of opening stock notional")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.45, 4.55)
    axes[0].set_yticks(y, labels)
    fig.suptitle(
        "50-stock US short-call books  |  0.02 center band vs daily hedging",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="semibold",
    )
    fig.subplots_adjust(left=0.23, right=0.98, top=0.79, bottom=0.24, wspace=0.27)
    fig.text(
        0.02,
        0.038,
        "Dots show ten-session paired estimates. Caps show the less favorable of the two one-sided joint bounds.\nDevelopment used eight comparisons. The earlier three-year study had one preselected rule.",
        fontsize=8.5,
        color="#485465",
    )
    fig.savefig(DATA / "us_band_confirm.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
