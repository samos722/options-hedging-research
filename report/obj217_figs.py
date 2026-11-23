"""第 217 步：call 按新目标（平均多赚）的前沿图。横轴 = 组合层面（每个起息日 711 只）规则的标准差 − 每日对冲的标准差，纵轴 = 平均多赚（711 只三组合起来，2021 年以后），都跟每日对冲比。
每族一条线（参数从小到大），选出的画黑圈，新判定过的画实心。数据 = p3/final_obj217/grid_late.csv、judge.csv。
    /Users/yrx/opt/anaconda3/bin/python report/obj217_figs.py   → outputs/report_obj217/frontier_obj.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_obj217"
OUT = ROOT / "outputs" / "report_obj217"
COL = {"WW 带": "#e07a3f", "Zakamouline 带": "#7b5ea7", "LMKW 带 + 有限速度": "#2a9d8f", "delta 容忍带": "#2f6db5", "固定带宽": "#8c6d31",
       "股价容忍带": "#52514e", "每 N 天（随机相位）": "#b3261e", "止损线": "#3d7a3d", "回撤止损": "#9aa5b1", "LASSO 带": "#c2185b"}


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def _param(rule):
    import re
    m = re.search(r"(?:γ|η|H|h|α|每 |止损线 |回撤止损 )([\d.]+)", rule.split("｜")[0].replace("0⁺", "0"))
    return float(m.group(1)) if m else 0.0


def main():
    _font()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(P / "grid_late.csv")
    J = pd.read_csv(P / "judge.csv").set_index("rule")
    for t_ in (A, J):
        t_["x"] = t_.book_sd_rule - t_.book_sd_base                      # 组合层面：规则的标准差 − 每日对冲的标准差
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, ver in zip(axes, ("收盘", "盘中")):
        for fam, col in COL.items():
            h = A[(A.family == fam) & (A.version == ver)].copy()
            if not len(h):
                continue
            h["p"] = h.rule.map(_param)
            h = h.sort_values("p")
            ax.plot(h.x, h.mean711, color=col, lw=0.9, marker="o", ms=3, label=fam)
            for r in h.rule:
                if r in J.index:
                    x = J.loc[r]
                    ax.scatter([x.x], [x.mean711], s=70, facecolor=col if x.new else "none", edgecolor="black", lw=0.8, zorder=5)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.axvline(0, color="#9aa5b1", lw=0.6)
        ax.scatter([0], [0], marker="*", s=110, color="#1b2a3a", zorder=6)
        ax.set_title("只在收盘" if ver == "收盘" else "每 30 分钟", fontsize=9)
        ax.set_xlabel("组合的标准差 - 每日对冲的（每个起息日 711 只当一个组合，bp / 份）")
        ax.set_ylabel("平均多赚（bp / 份，711 只三组合起来）")
    axes[1].legend(fontsize=6.5, loc="lower right", ncol=2)
    fig.suptitle("call：新目标（平均多赚）的前沿，2021 年以后，都跟每日对冲（★）比；黑圈 = 判定的规则（早期样本选出的，或事先定的 WW γ1000、LMKW η1000、每 30 分钟调到 δ），实心 = 新判定过", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "frontier_obj.png", dpi=170, bbox_inches="tight")
    print("saved", OUT / "frontier_obj.png")


if __name__ == "__main__":
    main()
