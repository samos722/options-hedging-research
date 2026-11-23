"""第 226 步（大涨大跌之后敞口拿几天，押方向）的图。
左：均值–标准差前沿（横轴 = 组合层面规则的标准差 − 每日对冲的，纵轴 = 平均多赚，711 只三组合起来、2021 年以后，都跟"每日 delta｜收盘"比）。
    每族一条线（选出的 K 下 γ_t 从小到大），偏移为 0 的底子画方块，早期样本选出的画黑圈，新判定过的画实心。
右：拿几天——每族每个 K 单独在早期样本上选 γ_t，2021 年以后的平均多赚（kbest226.csv）。
    /Users/yrx/opt/anaconda3/bin/python report/ev226_figs.py   → outputs/report_ev226/frontier_ev.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_ev226"
OUT = ROOT / "outputs" / "report_ev226"
COL = {"原始｜每日 delta 收盘": "#9ecae1", "原始｜WW γ1000 收盘": "#3182bd", "原始｜LMKW η1000 盘中": "#08519c",
       "去大盘｜每日 delta 收盘": "#fdae6b", "去大盘｜WW γ1000 收盘": "#e6550d", "去大盘｜LMKW η1000 盘中": "#a63603",
       "盘中跳空 + 日内动量｜LMKW η1000 盘中": "#2a9d8f"}
BASE0 = {"每日 delta 收盘": None, "WW γ1000 收盘": "WW γ1000｜收盘", "LMKW η1000 盘中": "LMKW η1000｜盘中"}


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def lab(fam):
    return fam.replace(" 收盘", "｜只在收盘").replace(" 盘中", "｜每 30 分钟")


def main():
    _font()
    OUT.mkdir(parents=True, exist_ok=True)
    G = pd.read_csv(P / "grid_late226.csv").set_index("rule")
    S = pd.read_csv(P / "select226.csv").set_index("rule")
    KB = pd.read_csv(P / "kbest226.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for fam, c in COL.items():
        g = S[(S.family == fam)]
        if not len(g):
            continue
        sel = g[g.selected]
        K = int(sel.K.iloc[0]) if len(sel) else int(KB[KB.family == fam].dropna(subset=["rule"]).K.iloc[0]) if len(KB[KB.family == fam].dropna(subset=["rule"])) else None
        rs = g[g.K == K].sort_values("gamma_t").index if K is not None else g.sort_values("gamma_t").index
        x, y = G.loc[rs, "book_sd_d"].values, G.loc[rs, "mean711"].values
        ax.plot(x, y, "-", color=c, lw=1.1, label=lab(fam) + (f"（K{K}）" if K else ""))
        for r, xi, yi in zip(rs, x, y):
            ax.plot(xi, yi, "o", ms=4, color=c, mfc=c if bool(G.loc[r, "new"]) else "white", mew=1.0)
            if r in sel.index:
                ax.plot(xi, yi, "o", ms=9, mfc="none", mec="black", mew=1.0)
    for b, r in BASE0.items():
        if r is None or r not in G.index:
            continue
        ax.plot(G.loc[r, "book_sd_d"], G.loc[r, "mean711"], "s", ms=6, color="black", mfc="black" if G.loc[r, "new"] else "white")
        ax.annotate("偏移为 0（" + lab(b) + "）", (G.loc[r, "book_sd_d"], G.loc[r, "mean711"]), xytext=(6, 8), textcoords="offset points", fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", color="#666", lw=0.5))
    ax.plot(0, 0, "s", ms=6, color="black")
    ax.annotate("每日 delta｜只在收盘", (0, 0), xytext=(6, -10), textcoords="offset points", fontsize=6.5)
    ax.axhline(0, color="#999", lw=0.6)
    ax.axvline(0, color="#999", lw=0.6)
    ax.set_xlabel("组合层面标准差 减 每日对冲的（bp；越往左风险越小）")
    ax.set_ylabel("平均多赚（bp / 份，比每日对冲）")
    ax.set_title("2021 年以后：事件预测的偏移（实心 = 新判定过；黑圈 = 早期样本选出的）", fontsize=7.5)
    ax.legend(fontsize=6.2, loc="lower right")
    fams = [f for f in COL if f in set(KB.family)]
    Ks = sorted(KB.K.unique())
    w = 0.8 / max(len(fams), 1)
    for j, fam in enumerate(fams):
        h = KB[KB.family == fam].set_index("K").reindex(Ks)
        xs = np.arange(len(Ks)) + (j - (len(fams) - 1) / 2) * w
        bx.bar(xs, h.mean711.values, w * 0.92, color=COL[fam], label=lab(fam))
    for b, r in BASE0.items():
        if r is not None and r in G.index:
            bx.axhline(G.loc[r, "mean711"], color="#555", lw=0.6, ls="--")
            bx.annotate("偏移为 0：" + lab(b), (len(Ks) - 0.5, G.loc[r, "mean711"]), xytext=(0, 2), textcoords="offset points", fontsize=6, ha="right")
    bx.set_xticks(np.arange(len(Ks)))
    bx.set_xticklabels([f"拿 {int(k)} 天" for k in Ks])
    bx.set_ylabel("平均多赚（bp / 份，比每日对冲）")
    bx.set_title("拿几天：每个 K 各自在早期样本上选 γt，2021 年以后", fontsize=7.5)
    bx.axhline(0, color="#999", lw=0.6)
    bx.set_ylim(top=float(np.nanmax(KB.mean711.values)) * 1.45)
    bx.legend(fontsize=5.8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "frontier_ev.png", dpi=200)
    print(OUT / "frontier_ev.png")


if __name__ == "__main__":
    main()
