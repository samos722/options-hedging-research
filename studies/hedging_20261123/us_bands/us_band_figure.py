"""Create a cross-market cost, P&L and absolute-risk figure from published daily comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from delta_bands import DATA


def main():
    all_rows = []
    for year in (2020, 2021, 2022, 2025):
        d = pd.read_csv(DATA / f"us_band_{year}_comparisons.csv")
        pick = d.query(
            "block==6 and names==100 and adv_band=='high' and cap_band=='large' and reference=='daily'"
        )
        all_rows.append(
            pick[pick.method.isin(["band02", "band05"])].assign(label=f"US  {year}")
        )
    cn = pd.read_csv(DATA / "china_band_summary.csv")
    for adv, cap in [
        ("high", "large"),
        ("high", "small"),
        ("low", "large"),
        ("low", "small"),
    ]:
        q = cn.query(
            "scope=='pooled' and names==100 and reference=='daily' and adv_band==@adv and cap_band==@cap"
        )
        all_rows.append(
            q[q.method.isin(["band02", "band05"])].assign(
                label=f"SZ  {adv} ADV, {cap} cap"
            )
        )
    frame = pd.concat(all_rows, ignore_index=True)
    labels = frame.label.unique()
    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharey=True)
    colors = {"band02": "#277790", "band05": "#B45820"}
    for ax, field, title in zip(
        axes,
        ["cost_saved_bp", "net_gain_bp", "es_change_bp"],
        ["Costs saved", "Net P&L change", "Whole-book ES95 change"],
    ):
        ax.axvline(0, color="#253746", linewidth=1.0)
        for i, label in enumerate(labels):
            r = frame[frame.label.eq(label)].set_index("method")
            x = r.loc[["band02", "band05"], field].to_numpy()
            ax.plot(x, [i, i], color="#ACB6BA", lw=1.6, zorder=1)
            for j, m in enumerate(["band02", "band05"]):
                ax.scatter(
                    x[j], i, s=44, color=colors[m], edgecolor="white", lw=0.5, zorder=2
                )
        ax.axhline(3.5, color="#B8C2C5", lw=0.9, ls="--")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=9)
        ax.grid(axis="x", color="#DFE5E6", lw=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel("bp of opening notional", size=9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#B8C2C5")
        ax.tick_params(length=0, pad=4, labelsize=9)
    axes[0].set_yticks(
        np.arange(len(labels)),
        labels=[
            f"{n}   ({int(frame.loc[frame.label.eq(n), 'windows'].iloc[0])})"
            for n in labels
        ],
    )
    axes[0].set_ylim(len(labels) - 0.5, -0.5)
    fig.suptitle(
        "Fixed delta bands on 100-stock short-call books",
        fontsize=16,
        fontweight="bold",
        x=0.04,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.04,
        0.905,
        "Each point compares the band with daily delta hedging. Lower ES means smaller seller tail loss.",
        fontsize=10,
    )
    fig.legend(
        [Line2D([0], [0], color=colors[k], marker="o", lw=0) for k in colors],
        ["0.02 delta band", "0.05 delta band"],
        loc="upper left",
        bbox_to_anchor=(0.03, 0.89),
        frameon=False,
        ncol=2,
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.76, bottom=0.18, wspace=0.19)
    fig.text(
        0.04,
        0.035,
        "US rows use listed calls in the high-turnover, larger-cap group. Shenzhen (SZ) uses model calls and observed stock/ETF prices.\nParentheses count valued ten-session windows. Each column has its own scale; interval estimates are in the paired tables.",
        fontsize=8.5,
        color="#40505B",
        linespacing=1.4,
    )
    fig.savefig(DATA / "band_outcomes.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
