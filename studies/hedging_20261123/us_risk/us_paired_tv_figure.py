"""Plot the exact cost-versus-risk trade-off on the same reweighted US ten-day windows."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from delta_bands import DATA
from us_bands.us_directional_bands import read

STYLES = {
    "band02": ("0.02 / 0.02", "#0a6b5d"),
    "band03": ("0.03 / 0.03", "#29639a"),
    "buy04": ("0.04 / 0.02", "#a15506"),
    "sell04": ("0.02 / 0.04", "#983e64"),
}


def main():
    bounds = read("bounds").query("period=='late' and quote=='mid'")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.22, top=0.77, wspace=0.11)
    for ax, n in zip(axes, (50, 100)):
        g = bounds[bounds.names.eq(n)]
        ax.axvspan(-1.9, 0, color="#f2f7f4", zorder=0)
        ax.axvline(0, color="#68726e", lw=1)
        ax.grid(axis="y", color="#d8dedd", lw=0.7)
        for method, (_, color) in STYLES.items():
            s = g[g.method.eq(method)].set_index("radius")
            x = s.loc[[0.0, 0.01], "worst_es_change_bp"]
            y = s.loc[[0.0, 0.01], "worst_gain_bp"]
            ax.plot(x, y, color=color, lw=1.6, zorder=2)
            ax.scatter(
                x.iloc[0],
                y.iloc[0],
                s=45,
                facecolors="white",
                edgecolors=color,
                linewidths=1.5,
                zorder=3,
            )
            ax.scatter(x.iloc[1], y.iloc[1], s=46, color=color, zorder=3)
        ax.set_title(
            f"{n} stocks  ·  {int(g.windows.iloc[0])} windows",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        ax.set(xlim=(-1.9, 2.35), ylim=(0, 0.64), xlabel="Whole-book ES95 change (bp)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=4)
    axes[0].set_ylabel("Mean net gain vs daily hedging (bp)")
    fig.text(
        0.095,
        0.94,
        "How much improvement survives a shift in window weights?",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.095,
        0.865,
        "Open circles use equal weights. Filled circles show adverse bounds after shifting 1% probability.",
        fontsize=10,
    )
    handles = [Line2D([], [], color=v[1], lw=2.5, label=v[0]) for v in STYLES.values()]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        title="Buy / sell delta half-width",
        fontsize=9,
    )
    fig.savefig(DATA / "us_paired_tv_frontier.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
