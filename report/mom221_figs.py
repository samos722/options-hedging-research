"""第 221 步（动量对冲，押方向）的图。左：均值–标准差前沿（横轴 = 组合层面规则的标准差 − 每日对冲的，纵轴 = 平均多赚，711 只三组合起来、2021 年以后，
都跟"每日 delta｜收盘"比），每族一条线（γ_t 从小到大），偏移为 0（WW γ1000）画方块，早期样本选出的画黑圈，新判定过的画实心。
右：日内动量 γt1000｜每 30 分钟 和 偏移为 0 的每 30 分钟 WW γ1000，按起息年的平均多赚。数据 = p3/final_mom221/grid_late.csv、judge.csv。
    /Users/yrx/opt/anaconda3/bin/python report/mom221_figs.py   → outputs/report_mom221/frontier_mom.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_mom221"
OUT = ROOT / "outputs" / "report_mom221"
COL = {"日间动量｜收盘": "#2f6db5", "日间动量｜盘中": "#7b5ea7", "日内动量｜盘中": "#e07a3f", "日间 + 日内动量｜盘中": "#2a9d8f"}
LAB = {"日间动量｜收盘": ("1", "10"), "日间动量｜盘中": ("1", "10"), "日内动量｜盘中": ("1", "100", "1000"), "日间 + 日内动量｜盘中": ()}     # 只给几个点标 γt，免得重叠
YB = ["2021", "2022", "2023", "2024", "2025", "近 1 年"]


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
    G = pd.read_csv(P / "grid_late.csv").set_index("rule")
    J = pd.read_csv(P / "judge.csv").set_index("rule")
    sel = set(J[J.selected].index)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw=dict(width_ratios=[1.45, 1]))
    for key, c in COL.items():
        fam, ver = key.split("｜")
        rs = sorted([r for r in G.index if r.startswith(fam + " γt") and r.endswith("｜" + ver)], key=lambda r: float(r.split("γt")[1].split("｜")[0]))
        x, y = G.loc[rs, "book_sd_d"].values, G.loc[rs, "mean711"].values
        ax.plot(x, y, "-", color=c, lw=1.2, label=key.replace("｜盘中", "｜每 30 分钟").replace("｜收盘", "｜只在收盘"))
        for r, xi, yi in zip(rs, x, y):
            ok = bool(G.loc[r, "new"])
            ax.plot(xi, yi, "o", ms=4.5, color=c, mfc=c if ok else "white", mew=1.1)
            g = r.split("γt")[1].split("｜")[0]
            if g in LAB[key]:
                ax.annotate(f"γt{g}", (xi, yi), xytext=(3, -8 if key.startswith("日内") else 3), textcoords="offset points", fontsize=6.5, color=c)
            if r in sel:
                ax.plot(xi, yi, "o", ms=9, mfc="none", mec="black", mew=1.0)
    for r, lab in (("WW γ1000｜收盘", "偏移为 0（WW γ1000｜只在收盘）"), ("WW γ1000｜盘中", "偏移为 0（WW γ1000｜每 30 分钟）")):
        ax.plot(G.loc[r, "book_sd_d"], G.loc[r, "mean711"], "s", ms=6, color="black", mfc="black" if G.loc[r, "new"] else "white")
        ax.annotate(lab, (G.loc[r, "book_sd_d"], G.loc[r, "mean711"]), xytext=(6, 9), textcoords="offset points", fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", color="#666", lw=0.5))
    ax.axhline(0, color="#999", lw=0.6)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("组合层面标准差 减 每日对冲的（bp；越往左风险越小）")
    ax.set_ylabel("平均多赚（bp / 份，比每日对冲）")
    ax.set_title("2021 年以后：动量偏移加在 WW γ1000 带上（实心 = 新判定过；黑圈 = 早期样本选出的）", fontsize=7.5)
    ax.legend(fontsize=6.8, loc="lower left")
    a = G.loc["日内动量 γt1000｜盘中", [f"year|{y}" for y in YB]].values.astype(float)
    b = G.loc["WW γ1000｜盘中", [f"year|{y}" for y in YB]].values.astype(float)
    xs = np.arange(len(YB))
    bx.bar(xs - 0.2, b, 0.38, color="#bbbbbb", label="偏移为 0（WW γ1000｜每 30 分钟）")
    bx.bar(xs + 0.2, a, 0.38, color=COL["日内动量｜盘中"], label="日内动量 γt1000｜每 30 分钟")
    for i, (u, v) in enumerate(zip(a, b)):
        bx.annotate(f"{u - v:+.1f}", (i + 0.2, max(u, 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
    bx.set_xticks(xs)
    bx.set_xticklabels(YB)
    bx.set_xlabel("起息年（711 只三组）")
    bx.set_ylabel("平均多赚（bp / 份，比每日对冲）")
    bx.set_title("按起息年（柱上的数 = 两者之差）", fontsize=7.5)
    bx.set_ylim(0, max(a.max(), b.max()) * 1.32)
    bx.legend(fontsize=6.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "frontier_mom.png", dpi=200)
    print(OUT / "frontier_mom.png")


if __name__ == "__main__":
    main()
