"""报告第四节的前沿图、第五节的好处拆分图（最终方案第六节第 2、3 条）。

python -m src.final_figs        # → outputs/stocks/grid711/final/figs/{frontier,gain_split}.png

数据全部来自 final/table_main.csv（src/final_table.py；711 只、2021-01 到 2025-12 起息三组合起来，同第 152 步）。
- 前沿图：横轴每份合约损益的标准差，纵轴均值（bp）；每个条带族按参数连一条线，网络、回归是点；
  虚线是"均值 − 1.5 × 标准差"的等值线（得分相同）。DDPG 不画（差 1,300bp 以上，远在图外），其余判定过的方法都画。
- 拆分图：得分差 = 省下的成本 + 不含成本的均值差 − 1.5 × 标准差差（恒等式，报告第五节的表）。
颜色用 Okabe–Ito 2008 的色盲友好配色（另加一个灰色 #8c8c8c）；同一族颜色固定，另用记号区分。
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from .final_eval import OUT

FIG = OUT / "figs"
C_SD = 1.5
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
# Okabe & Ito (2008) "Color Universal Design"
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#8c8c8c")
FAMS = [  # (标签, 方法名的正则, 参数, 颜色, 记号)
    ("每 N 天（N = 2…7）", r"^每 (\d) 天$", None, OI["grey"], "o"),
    ("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", None, OI["sky"], "v"),
    ("固定带宽", r"^固定带宽 H([\d.]+)$", None, OI["green"], "s"),
    ("股价容忍带", r"^股价容忍带 h([\d.]+)$", None, OI["purple"], "D"),
    ("WW 带（不同 γ）", r"^WW γ([\d.]+)$", ("对称 WW 带", 1000.0), OI["blue"], "^"),
    ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", None, OI["orange"], "<"),
    ("LMKW 带（不同 η）", r"^LMKW η([\d.]+)$", ("LMKW 带 + 有限速度", 1000.0), OI["verm"], ">"),
]


def _font():
    for f in ("Noto Sans CJK SC", "PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9})


def load():
    T = pd.read_csv(OUT / "table_main.csv")
    J = pd.concat([pd.read_csv(OUT / f) for f in ("judge_late.csv", "lmkw/judge_lmkw.csv", "rules/judge_rules.csv", "macro/judge_har_late_main.csv",
                                                  "bs/judge_bs_late.csv", "b/judge_b.csv")], ignore_index=True).drop_duplicates("rule").set_index("rule")
    return T.set_index("method"), J


def family_lines(T):
    out = []
    for lab, pat, extra, col, mk in FAMS:
        pts = []
        for h in T.index:
            m = re.match(pat, h)
            if m:
                pts.append((float(m.group(1)), h))
        if extra and extra[0] in T.index:
            pts.append((extra[1], extra[0]))
        pts.sort()
        out.append((lab, [h for _, h in pts], col, mk))
    return out


def frontier(T, J):
    base = T.loc["每日 delta"]
    nets = [h for h in J.index if J.loc[h, "both"] and re.match(r"^(ffn|ntb|lstm)_", h) and h in T.index]
    ens = [h for h in ("ntb_cao_ens5_v5", "ffn_cao_ens5_v5") if h in T.index]
    regs = [h for h in T.index if h.startswith("B ") and "WW" not in h]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    views = [("（a）全部（DDPG 不在图内）", (575, 865), (-25, 70)), ("（b）每日 delta 附近放大", (579, 612), (-14, 32))]
    for ax, (title, xl, yl) in zip(axes, views):
        xs = np.linspace(*xl, 50)
        lv = np.arange(-1200, -820, 10.0) if ax is axes[1] else np.arange(-1300, -800, 50.0)
        for k in lv:                                                   # 等分数线：均值 = k + 1.5 × 标准差
            ax.plot(xs, k + C_SD * xs, color=GRID, lw=0.8, zorder=0)
        ax.plot(xs, base.score + C_SD * xs, color=MUTED, lw=1.0, ls="--", zorder=1)
        for lab, hs, col, mk in family_lines(T):
            r = T.loc[hs]
            ax.plot(r.sd, r["mean"], color=col, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.5, label=lab, zorder=3)
        r = T.loc[regs]
        ax.scatter(r.sd, r["mean"], marker="s", s=26, facecolors="none", edgecolors=INK, linewidths=1.0, label="C 族：回归、HedgeNet", zorder=4)
        r = T.loc[[h for h in nets if h not in ens]]
        ax.scatter(r.sd, r["mean"], marker="o", s=14, color="#9a9a9a", edgecolors="white", linewidths=0.4, label="判定 1、2 都过的单个网络（22 个）", zorder=4)
        r = T.loc[ens]
        ax.scatter(r.sd, r["mean"], marker="*", s=120, color=INK, edgecolors="white", linewidths=0.6, label="5 种子集成（不交易带、前馈）", zorder=6)
        for h in ("每日 BS delta", "HAR 波动 delta", "HAR 波动 delta + WW 带"):
            ax.scatter(T.loc[h, "sd"], T.loc[h, "mean"], marker="x", s=28, color=INK, linewidths=1.0, zorder=5)
        ax.scatter(base.sd, base["mean"], marker="o", s=60, facecolors="white", edgecolors=INK, linewidths=1.6, zorder=7)
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_xlabel("每份合约损益的标准差（bp）")
        ax.set_ylabel("每份合约损益的均值（bp）")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax = axes[1]
    lab = {"每日 delta": "每日 delta", "ntb_cao_ens5_v5": "不交易带集成", "ffn_cao_ens5_v5": "前馈集成", "对称 WW 带": "对称 WW 带（γ = 1000）",
           "LMKW 带 + 有限速度": "LMKW（η = 1000）", "每日 BS delta": "BS delta", "HAR 波动 delta": "HAR", "HAR 波动 delta + WW 带": "HAR + WW 带"}
    off = {"ntb_cao_ens5_v5": (6, 4), "ffn_cao_ens5_v5": (6, -10), "HAR 波动 delta": (5, -9), "HAR 波动 delta + WW 带": (5, 3)}
    far = {"每日 delta": (590.6, -12.8), "对称 WW 带": (603.0, 4.0), "LMKW 带 + 有限速度": (598.2, -8.5), "每日 BS delta": (600.6, -1.8)}   # 放到空白处，用引线连
    for h, t in lab.items():
        xy = (T.loc[h, "sd"], T.loc[h, "mean"])
        if h in far:
            ax.annotate(t, xy, xytext=far[h], textcoords="data", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=1, shrinkB=3))
        else:
            ax.annotate(t, xy, xytext=off[h], textcoords="offset points", fontsize=8, color=INK)
    ax.annotate(f"虚线：得分 = 每日 delta 的 {base.score:.1f}；\n左上方得分更高；灰线间隔 10bp", (0.02, 0.98), xycoords="axes fraction", ha="left", va="top", fontsize=7.5, color=MUTED)
    axes[0].annotate("× = BS delta、HAR\n灰线间隔 50bp", (0.98, 0.03), xycoords="axes fraction", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("前沿：每份合约损益的均值和标准差（A + B + D 三组合起来，42,657 份；主口径）。同一条斜线（斜率 1.5）上的点得分一样，越往左上越好", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(FIG / "frontier.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


SPLIT = ["对称 WW 带", "LMKW 带 + 有限速度", "WW γ300", "ntb_cao_ens5_v5", "ffn_cao_ens5_v5", "ntb_cao_s1_ft", "ntb_cao_s2_v5", "B Delta-Vega-Gamma-Vanna", "每日 BS delta"]
SPLIT_LAB = {"WW γ300": "WW γ300（早期样本选出）", "ntb_cao_ens5_v5": "不交易带集成", "ffn_cao_ens5_v5": "前馈集成",
             "ntb_cao_s1_ft": "不交易带（预训练 + 微调，种子 1）", "ntb_cao_s2_v5": "不交易带（种子 2）",
             "B Delta-Vega-Gamma-Vanna": "回归 Delta-Vega-Gamma-Vanna", "每日 BS delta": "BS delta"}


def split_table(T):
    b = T.loc["每日 delta"]
    rows = []
    for h in SPLIT:
        r = T.loc[h]
        sav = b.cost - r.cost
        rows.append(dict(method=h, saving=sav, gross=r.d_mean - sav, vol=-C_SD * r.d_sd, total=r.d_score))
    D = pd.DataFrame(rows).set_index("method")
    assert np.allclose(D[["saving", "gross", "vol"]].sum(1), D.total)
    return D


def gain_split(T):
    D = split_table(T)
    comps = [("saving", "省下的成本", OI["blue"]), ("gross", "不含成本的均值差", OI["orange"]), ("vol", "-1.5 × 标准差差", OI["green"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    y = np.arange(len(D))[::-1]
    for i, (h, r) in enumerate(D.iterrows()):
        pos, neg = 0.0, 0.0
        for k, lab, col in comps:
            v = r[k]
            left = pos if v >= 0 else neg + v
            ax.barh(y[i], abs(v), left=left, height=0.62, color=col, edgecolor="white", linewidth=1.0, label=lab if i == 0 else None)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.scatter(r.total, y[i], marker="D", s=30, color=INK, zorder=5, label="得分差（合计）" if i == 0 else None)
        ax.annotate(f"{r.total:+.1f}", (max(pos, r.total), y[i]), xytext=(5, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([SPLIT_LAB.get(h, h) for h in D.index], fontsize=8.5, color=INK)
    ax.set_xlabel("相对每日 delta 的差（bp / 份）")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.set_title("好处从哪来：得分差 = 省下的成本 + 不含成本的均值差 - 1.5 × 标准差差（A + B + D 三组合起来）", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "gain_split.png", dpi=200)
    plt.close(fig)
    return D


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    _font()
    T, J = load()
    frontier(T, J)
    D = gain_split(T)
    print(D.round(1).to_string())
    print("写到", FIG)
