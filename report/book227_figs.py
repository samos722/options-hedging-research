"""第 227 步的图：打平概率随账的大小 n 变化（早期 / 2021 年以后两栏），n = 50 的均值–标准差前沿。数据 = p3/final_book227/book_same.csv。
    /Users/yrx/opt/anaconda3/bin/python report/book227_figs.py   → outputs/report_book227/p_even.png、frontier_n50.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book227"
OUT = ROOT / "outputs" / "report_book227"
SHOW = [("每 3 天（随机相位）｜收盘", "每 3 天", "#f2a37b", "-"), ("每 5 天（随机相位）｜收盘", "每 5 天", "#e07a3f", "-"),
        ("每 10 天（随机相位）｜收盘", "每 10 天", "#b3261e", "-"), ("每 20 天（随机相位）｜收盘", "每 20 天", "#6d1a14", "-"),
        ("WW γ1000｜收盘", "WW 带｜收盘", "#2f6db5", "--"), ("LMKW η1000｜收盘", "有限速度｜收盘", "#2a9d8f", "--"),
        ("WW γ1000｜盘中", "WW 带｜每 30 分钟", "#2f6db5", "-"), ("LMKW η1000｜盘中", "有限速度｜每 30 分钟", "#2a9d8f", "-"),
        ("期初对冲后不动｜收盘", "期初对冲后不动", "#7a7974", ":"), ("完全不对冲", "完全不对冲", "#1b2a3a", ":")]
PART = {"early": "早期（2018-02～2020-12 起息，30 批）", "late": "2021 年以后（60 批）"}


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def main():
    _font()
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(P / "book_same.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, part in zip(axs, ("early", "late")):
        for h, lab, col, ls in SHOW:
            t = R[(R.part == part) & (R.rule == h)].sort_values("n")
            ax.plot(t.n, t.p_even * 100, color=col, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
        for y in (90, 95):
            ax.axhline(y, color="#9aa5b1", lw=0.8, ls="--")
            ax.text(712, y, f"{y}%", va="center", ha="left", fontsize=7, color="#52514e")
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 30, 50, 100, 200, 300, 711])
        ax.set_xticklabels(["10", "20", "30", "50", "100", "200", "300", "711"])
        ax.set_xlabel("账上的股票只数 n（同一个起息月随机抽，每月 500 次）")
        ax.set_title(PART[part], fontsize=9)
        ax.grid(axis="y", color="#e3e6ea", lw=0.6)
    axs[0].set_ylabel("打平概率：账的 d ≥ 0 的比例（%）")
    axs[0].set_ylim(0, 101)
    axs[1].legend(loc="lower right", fontsize=7, ncol=2)
    fig.suptitle("call：一本 n 只的账，跟每日对冲比能打平的把握（d = 省下的交易成本 + delta 盈亏差）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "p_even.png", dpi=200)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    OFF = {"每 3 天": (4, -10), "每 5 天": (4, 2), "每 10 天": (4, 4), "每 20 天": (4, -10), "WW 带｜收盘": (4, 6),
           "有限速度｜收盘": (4, -10), "WW 带｜每 30 分钟": (4, -10), "有限速度｜每 30 分钟": (-60, 6)}
    for ax, part in zip(axs, ("early", "late")):
        for h, lab, col, ls in SHOW:
            if "参照" in lab or h in ("期初对冲后不动｜收盘", "完全不对冲"):      # 两条参照标准差几百到几千 bp，画进来别的点都挤在一起
                continue
            t = R[(R.part == part) & (R.rule == h) & (R.n == 50)]
            ax.scatter(t["sd"], t["mean"], color=col, s=22, zorder=3)
            ax.annotate(lab, (t["sd"].iloc[0], t["mean"].iloc[0]), fontsize=6.5, xytext=OFF.get(lab, (3, 3)), textcoords="offset points", color="#52514e")
        ax.scatter([0], [0], marker="s", color="#1b2a3a", s=22)
        ax.annotate("每日对冲", (0, 0), fontsize=6.5, xytext=(4, -10), textcoords="offset points")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(left=0)
        ax.margins(y=0.1)                                                     # 贴着横轴的标签不被裁掉
        ax.set_xlabel("账与账之间 d 的标准差（bp / 份，n = 50）")
        ax.set_title(PART[part], fontsize=9)
        ax.grid(color="#e3e6ea", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    fig.suptitle("call：n = 50 的账，均值–标准差前沿（都跟每日对冲比）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "frontier_n50.png", dpi=200)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
