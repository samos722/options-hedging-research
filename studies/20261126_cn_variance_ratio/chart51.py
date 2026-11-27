# Two small-multiple figures: variance ratios, and predicted against backtested gain by hedge interval.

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
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # first three categorical slots; validated for all pairs on the light surface
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def frame(title, legend):
    fig, axes = plt.subplots(2, 5, figsize=(13, 6.2), sharex=True, sharey=True)
    fig.suptitle(title, x=0.045, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.04, 0.945), ncol=len(legend), frameon=False, handlelength=1.6, columnspacing=1.8, fontsize=9.5)
    for ax in axes.ravel():
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    for ax in axes[1]:
        ax.set_xlabel("对冲间隔（个股报价日）")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.085, wspace=0.08, hspace=0.24)
    return fig, axes


def ratios(curves):
    legend = [Line2D([], [], color=BLUE, lw=2, label="全部报价日"), Line2D([], [], color=ORANGE, lw=2, label="涨跌停日不可成交"),
              Line2D([], [], color=AQUA, lw=2, label="涨跌停日不可成交，个股减大盘")]
    fig, axes = frame("十个组合的方差比：低于 1 表示放慢对冲有利", legend)
    for ax, g in zip(axes.ravel(), CN):
        a, b = curves[(curves.group == g) & (curves.variant == "registered")], curves[(curves.group == g) & (curves.variant == "tradable")]
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        ax.plot(a.k, a.vr_total, color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(b.k, b.vr_total, color=ORANGE, lw=2, solid_capstyle="round")
        ax.plot(b.k, b.vr_specific, color=AQUA, lw=2, solid_capstyle="round")
        ax.set_title(CN[g], loc="left", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("方差比")
    fig.savefig(HERE / "variance_ratio.png", dpi=200)
    plt.close(fig)


def gains(curves, checks, best):
    legend = [Line2D([], [], color=BLUE, lw=2, label="预测：逐日 Delta 路径加省费"), Line2D([], [], color=ORANGE, lw=2, label="预测：Gamma 一阶公式加省费"),
              Line2D([], [], color=AQUA, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label="回测：股票损益差加费税节省")]
    fig, axes = frame("放慢对冲相对每日的净收益（整本名义 bp）：预测与回测，涨跌停日不可成交", legend)
    for ax, g in zip(axes.ravel(), CN):
        b = curves[(curves.group == g) & (curves.variant == "tradable")]
        c = checks[(checks.group == g) & (checks.variant == "tradable")]
        pick = int(best[(best.group == g) & (best.variant == "tradable") & (best.basis == "net_path_bp")].k_90.iloc[0])
        ax.axhline(0.0, color=MUTED, linewidth=0.8)
        ax.plot(b.k, b.net_first_bp, color=ORANGE, lw=2, solid_capstyle="round")
        ax.plot(b.k, b.net_path_bp, color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(c.k, c.real_stock_bp + c.real_linear_saved_bp, color=AQUA, lw=0, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        ax.set_title(f"{CN[g]} · 九成间隔 {pick} 日", loc="left", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("bp")
    fig.savefig(HERE / "net_gain.png", dpi=200)
    plt.close(fig)


def main():
    curves = pd.read_csv(HERE / "curves.csv")
    ratios(curves)
    gains(curves, pd.read_csv(HERE / "validation.csv"), pd.read_csv(HERE / "optimum.csv"))


if __name__ == "__main__":
    main()
