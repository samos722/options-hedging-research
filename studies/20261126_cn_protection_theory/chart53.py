# Small multiples: average gain against the same-book worst 5% for the nine settings, training years and holdout years.

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"
# label offsets in points; some settings usually sit close together
PLACE = dict(W=(-6, 3, "right"), W2=(6, -3, "left"), E=(0, -13, "center"), U=(0, 6, "center"), WED=(0, 6, "center"), J=(0, 6, "center"), D=(0, 6, "center"), SM=(0, 6, "center"),
             SB=(0, -13, "center"))
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": True, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def main():
    t = pd.read_csv(HERE / "metrics.csv")
    fig, axes = plt.subplots(2, 5, figsize=(13, 6.6), sharex=True, sharey=True)
    fig.suptitle("周末检查之上再加一种保护：平均净增与同账最差 5%（整本名义 bp）。越靠右上越好", x=0.045, y=0.985, ha="left", fontsize=13, fontweight="bold")
    legend = [Line2D([], [], color=BLUE, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label="训练期 2013–2020 年起息"),
              Line2D([], [], color=ORANGE, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label="留出期 2021–2025 年起息")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.04, 0.945), ncol=2, frameon=False, columnspacing=1.8, fontsize=9.5)
    for ax, g in zip(axes.ravel(), CN):
        a, b = (t[(t.group == g) & (t.span == span)].set_index("setting") for span in ("train", "holdout"))
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=MUTED, linewidth=0.8)
        ax.axvline(0.0, color=MUTED, linewidth=0.8)
        for s in a.index:
            ax.plot([a.paired_es[s], b.paired_es[s]], [a.gain[s], b.gain[s]], color=GRID, linewidth=1.2, zorder=1)
        ax.plot(a.paired_es, a.gain, color=BLUE, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.plot(b.paired_es, b.gain, color=ORANGE, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        for s in a.index:
            dx, dy, ha = PLACE[s]
            ax.annotate(s, (a.paired_es[s], a.gain[s]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.5, color=INK)
        ax.set_title(CN[g], loc="left", fontsize=10, color=INK)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("同账差额最差 5%")
    for ax in axes[:, 0]:
        ax.set_ylabel("平均净增")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.08, wspace=0.08, hspace=0.24)
    fig.savefig(HERE / "frontier.png", dpi=200)


if __name__ == "__main__":
    main()
