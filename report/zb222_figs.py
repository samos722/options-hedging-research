"""第 222 步："冲高没封住少追"在新目标前沿上的位置（同 report/obj217_figs.py 的坐标）。
横轴 = 组合层面（每个起息日 711 只）规则的标准差 − 每日对冲的标准差，纵轴 = 平均多赚（711 只三组合起来，2021 年以后），都跟每日对冲比。
灰线 = 第 217 步的各族（参照）；彩色线 = 偏移版（γ_s 从小到大），菱形 = 不追；黑圈 = 判定的规则，实心 = 新判定过。
    /Users/yrx/opt/anaconda3/bin/python report/zb222_figs.py   → outputs/report_zb222/frontier_zb.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import obj217_figs as F17

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_zb222"
P17 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_obj217"
OUT = ROOT / "outputs" / "report_zb222"
COL = {"每日 delta + 偏移": "#c2185b", "WW γ1000 + 偏移": "#e07a3f"}


def main():
    F17._font()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(P / "grid_late.csv")
    J = pd.read_csv(P / "judge.csv").set_index("rule")
    A17 = pd.read_csv(P17 / "grid_late.csv")
    for t_ in (A, J, A17):
        t_["x"] = t_.book_sd_rule - t_.book_sd_base
    A["version"] = A.rule.str.split("｜").str[1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, ver in zip(axes, ("收盘", "盘中")):
        first = True
        for fam in F17.COL:
            h = A17[(A17.family == fam) & (A17.version == ver)].copy()
            if not len(h):
                continue
            h["p"] = h.rule.map(F17._param)
            h = h.sort_values("p")
            ax.plot(h.x, h.mean711, color="#c9ced4", lw=0.7, marker="o", ms=2, label="第 217 步的各族（参照）" if first else None, zorder=1)
            first = False
        for fam, col in COL.items():
            h = A[(A.family == fam) & (A.version == ver)].copy()
            if not len(h):
                continue
            h["p"] = h.rule.str.extract(r"γs([\d.]+)")[0].astype(float)
            h = h.sort_values("p")
            ax.plot(h.x, h.mean711, color=col, lw=1.0, marker="o", ms=3.5, label=f"{fam}（γ_s 1 → 1000）", zorder=3)
            for _, r in h.iterrows():
                if r.p in (1, 1000):
                    ax.annotate(f"γ_s {int(r.p)}", (r.x, r.mean711), fontsize=6, xytext=(3, 3), textcoords="offset points", color="#52514e")
        nc = A[(A.family.str.endswith("不追")) & (A.version == ver)]
        ax.scatter(nc.x, nc.mean711, marker="D", s=22, color="#1b2a3a", label="不追", zorder=4)
        for r in J.index:
            if r.endswith(ver):
                x = J.loc[r]
                ax.scatter([x.x], [x.mean711], s=80, facecolor="none", edgecolor="black", lw=0.9 if not x.new else 2.0, zorder=5)
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.axvline(0, color="#9aa5b1", lw=0.6)
        ax.scatter([0], [0], marker="*", s=110, color="#1b2a3a", zorder=6)
        ax.set_title("只在收盘" if ver == "收盘" else "每 30 分钟", fontsize=9)
        ax.set_xlabel("组合的标准差 - 每日对冲的（每个起息日 711 只当一个组合，bp / 份）")
        ax.set_ylabel("平均多赚（bp / 份，711 只三组合起来）")
        ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle("call：冲高没封住少追（押方向），2021 年以后，都跟每日对冲（★）比；黑圈 = 判定的规则，粗圈 = 新判定过", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "frontier_zb.png", dpi=170, bbox_inches="tight")
    print("saved", OUT / "frontier_zb.png")


if __name__ == "__main__":
    main()
