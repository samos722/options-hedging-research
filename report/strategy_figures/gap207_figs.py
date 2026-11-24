"""第 207 步的图（隔夜大跳空的上限检查）：雪球 → outputs/report_sb30/figs/gap207.png，call → outputs/report_call30c/figs/gap207.png。
数字读 p3/final_gap207/table_{prod}.csv（711 只三组合起来，2021 年以后）。
    python -m report.gap207_figs
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stop204_figs import NAVY, ORANGE, TEAL, GREY, MUTED, P3, ROOT, _font

G = "711 只三组合起来"
FIGS = {"sb": ROOT / "outputs" / "report_sb30" / "figs", "call": ROOT / "outputs" / "report_call30c" / "figs"}
NAMES = {"sb": {"盘中推荐": "盘中推荐", "收盘推荐": "收盘推荐"}, "call": {"盘中规则": "盘中规则", "收盘规则": "收盘规则"}}
BASE = "每日 delta｜收盘"
ORACLE = ["基础", "上帝视角 1%", "上帝视角 5%", "上帝视角 10%", "上帝视角 20%", "每晚调回 δ"]
ROUGH = ["基础", "粗上限 1%", "粗上限 5%", "粗上限 10%", "粗上限 20%"]


def fig(prod):
    t = pd.read_csv(P3 / "final_gap207" / f"table_{prod}.csv")
    t = t[t.group == G].set_index(["rule", "version"])
    m0, s0 = t.loc[(BASE, "基础"), "mean"], t.loc[(BASE, "基础"), "sd"]
    rules = list(NAMES[prod])
    col = {rules[0]: TEAL, rules[1]: ORANGE, BASE: NAVY}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5))
    # 左：跟同一条规则不加标记比（标准差变化、均值变化），每日对冲加不加都一样，在原点
    ax = axs[0]
    allx, ally = [0.0], [0.0]
    for r in rules:
        x = np.array([t.loc[(r, v), "sd"] - t.loc[(r, "基础"), "sd"] for v in ORACLE])
        y = np.array([t.loc[(r, v), "mean"] - t.loc[(r, "基础"), "mean"] for v in ORACLE])
        allx += list(x); ally += list(y)
        ax.plot(x, y, "-", color=col[r], lw=1.0, zorder=2)
        ax.scatter(x[1:], y[1:], s=18, color=col[r], zorder=3, label=NAMES[prod][r])
        for k, v in enumerate(ORACLE[1:], 1):
            if v.endswith("1%") or v.endswith("20%") or v.startswith("每晚"):
                ax.annotate("每晚" if v.startswith("每晚") else v.split(" ")[1], (x[k], y[k]), xytext=(3, -9 if r == rules[1] else 4),
                            textcoords="offset points", fontsize=7, color=col[r])
    ax.scatter([0], [0], s=130, marker="*", color=NAVY, zorder=5, label="不加标记（每日对冲加不加都在这里）")
    xl = np.array([min(allx) - 1.5, max(allx) + 1.5])
    ax.plot(xl, 1.5 * xl, color=MUTED, lw=0.8, ls=":", zorder=1, label="得分不变（线上方得分变好）")
    ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
    ax.set_xlim(xl)
    ax.set_ylim(min(ally) - 2, max(ally) + 3)
    ax.set_title("收盘调回 δ（上帝视角：事先知道哪几晚大跳空）", fontsize=8.5)
    ax.set_xlabel("标准差变化（bp / 份，比同一条规则不加标记）", fontsize=7.5)
    ax.set_ylabel("均值变化（bp / 份）", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="best")
    # 右：粗上限，跟每日对冲比
    ax = axs[1]
    allx = []
    for r in [BASE] + rules:
        x = t.loc[[(r, v) for v in ROUGH], "sd"].values
        y = t.loc[[(r, v) for v in ROUGH], "mean"].values - m0
        allx += list(x)
        nm = "每日对冲" if r == BASE else NAMES[prod][r]
        ax.plot(x, y, "-", color=col[r], lw=1.0, zorder=2)
        ax.scatter(x[1:], y[1:], s=18, color=col[r], zorder=3)
        ax.scatter(x[:1], y[:1], s=60 if r != BASE else 130, marker="*" if r == BASE else "o", facecolor="white" if r != BASE else NAVY,
                   edgecolor=col[r], lw=1.2, zorder=4, label=f"{nm}（空心 = 不清零）" if r != BASE else "每日对冲（基准，不清零）")
        for k, v in enumerate(ROUGH[1:], 1):
            if v.endswith(" 1%") or v.endswith("20%"):
                off = (-24, 2) if (r == BASE and v.endswith("20%")) else (3, -9 if r == rules[1] else 4)
                ax.annotate(v.split(" ")[1], (x[k], y[k]), xytext=off, textcoords="offset points", fontsize=7, color=col[r])
    xl = np.array([min(allx) - 4, max(allx) + 4])
    ax.plot(xl, 1.5 * (xl - s0), color=MUTED, lw=0.8, ls=":", zorder=1, label="得分跟每日对冲相等")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xlim(xl)
    ys = [t.loc[(r, v), "mean"] - m0 for r in rules + [BASE] for v in ROUGH]
    ax.set_ylim(min(ys) - 0.12 * (max(ys) - min(ys) + 1), max(ys) + 0.15 * (max(ys) - min(ys) + 1))
    ax.set_title("粗上限：大跳空之后那一天的损益直接记 0", fontsize=8.5)
    ax.set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份）", fontsize=7.5)
    ax.set_ylabel("平均多赚（bp / 份，比每日对冲）", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="best")
    fig.suptitle("711 只三组合起来，2021 年以后；左图的点 = 最大的 1% / 5% / 10% / 20% / 每晚，右图 = 1% / 5% / 10% / 20%", fontsize=8, y=1.01)
    fig.tight_layout()
    FIGS[prod].mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS[prod] / "gap207.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGS[prod] / "gap207.png")


if __name__ == "__main__":
    _font()
    for p in ("sb", "call"):
        fig(p)
