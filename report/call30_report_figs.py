"""call 每 30 分钟版 PDF 的图（研究日志"call 每 30 分钟版 PDF 登记"，11-13 01:13）。只读已有结果，不新算判定。
    /Users/yrx/opt/anaconda3/bin/python report/call30_report_figs.py   → outputs/stocks/grid711/p3/final_callrep/figs/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
FIG = P3 / "final_callrep" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
G = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份（2021 起）")]
GL = ["711 只 1 月起息", "711 只 7 月起息", "另外 249 只 1 月起息", "711 只其余月份（2021 起）"]
C_CLOSE, C_INTRA = "#56B4E9", "#0072B2"          # Okabe–Ito 天蓝 / 蓝
INK, MUTED = "#1b2a3a", "#52514e"


def _font():
    for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def combined():
    """711 只三组合起来的得分差（比每日 delta｜收盘），每个方法族一对（只在收盘、每 30 分钟）。"""
    J8 = pd.read_csv(P3 / "final_intraday178b" / "judge_call.csv").set_index("rule")
    J0 = pd.read_csv(P3 / "final_callb180" / "judge.csv").set_index("rule")
    S4 = pd.read_csv(P3 / "final_calli184" / "summary.csv").set_index("rule")
    rows = [("BS delta（收盘 = 基准；每 30 分钟都调到 delta）", 0.0, J8.loc["每 30 分钟调到 delta｜盘中", "d_score_711"]),
            ("WW 带 γ1000", J8.loc["WW γ1000｜收盘", "d_score_711"], J8.loc["WW γ1000｜盘中", "d_score_711"]),
            ("Zakamouline 带（收盘 γ3000 / 盘中 γ100）", J8.loc["Zakamouline γ3000｜收盘", "d_score_711"], J8.loc["Zakamouline γ100｜盘中", "d_score_711"]),
            ("LMKW 带 η1000", J8.loc["LMKW η1000｜收盘", "d_score_711"], J8.loc["LMKW η1000｜盘中", "d_score_711"]),
            ("回归：Hull–White + WW 带", J0.loc["B Hull-White + WW 带｜收盘", "d_score_711"], J0.loc["B Hull-White + WW 带｜盘中", "d_score_711"]),
            ("网络：不交易带 _c2 种子 0", S4.loc["ntb_cao_s0_c2｜收盘", "d_score_711"], S4.loc["ntb_cao_s0_c2｜盘中", "d_score_711"]),
            ("网络：不交易带 _c2 种子 1", S4.loc["ntb_cao_s1_c2｜收盘", "d_score_711"], S4.loc["ntb_cao_s1_c2｜盘中", "d_score_711"])]
    return rows


def fig_combined():
    rows = combined()
    fig, a = plt.subplots(figsize=(10, 4.2))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    for k, (lab, vc, vi) in enumerate(rows):
        if k > 0:
            a.barh(y[k] + h / 2, vc, h, color=C_CLOSE, label="只在收盘调" if k == 1 else None)
            a.text(vc + (3 if vc >= 0 else -3), y[k] + h / 2, f"{vc:+.1f}", va="center", ha="left" if vc >= 0 else "right", fontsize=7.5, color=INK)
        a.barh(y[k] - h / 2, vi, h, color=C_INTRA, label="每 30 分钟可以调" if k == 0 else None)
        a.text(vi + 3, y[k] - h / 2, f"{vi:+.1f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in rows])
    a.axvline(0, color="0.4", lw=0.8)
    a.set_xlabel("得分差（比每日 delta 只在收盘调，bp / 份，711 只三组合起来）")
    a.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    a.set_xlim(min(-20, min(r[1] for r in rows) - 20), max(r[2] for r in rows) * 1.12)
    fig.tight_layout()
    fig.savefig(FIG / "combined.png", dpi=150)
    plt.close(fig)


def sens_table():
    """WW γ1000｜盘中、每 30 分钟调到 delta 在各口径下四组的得分差（比同一口径下的每日 delta｜收盘）。数据：第 180 步 sens（同一个引擎），主口径读第 178b 步。"""
    S = pd.concat([pd.read_csv(P3 / "final_callb180" / f"sens_call172_{s}.csv", dtype={"sample": str}) for s in ("real", "fresh")], ignore_index=True)
    B = pd.read_csv(P3 / "final_intraday178b" / "sens_call.csv", dtype={"sample": str})
    base = B[(B.rule == "每日 delta｜收盘") & (B.variant == "主口径")].set_index(["sample", "kind"]).score
    main = B[B.variant == "主口径"].set_index(["rule", "sample", "kind"]).score
    out = {}
    for r in ("WW γ1000｜盘中", "每 30 分钟调到 delta｜盘中"):
        d = {"主口径": [main.loc[(r, s, k)] - base.loc[(s, k)] for s, k in G]}
        for v in ("滑点 +10bp", "滑点 +20bp", "去掉涨跌停", "只算手续费"):   # 比同一口径下的每日 delta｜收盘（去掉涨跌停、只算手续费时基准也变；滑点只加在盘中，基准不变）
            x = S[(S.rule == r) & (S.variant == v)].set_index(["sample", "kind"]).score
            b = S[(S.rule == "每日 delta｜收盘") & (S.variant == v)].set_index(["sample", "kind"]).score
            d[v] = [x.loc[(s, k)] - b.loc[(s, k)] for s, k in G]
        out[r] = d
    return out


def fig_sens():
    out = sens_table()
    var = ["主口径", "滑点 +10bp", "滑点 +20bp", "去掉涨跌停", "只算手续费"]
    lab = ["主口径", "盘中每笔另加 10bp", "盘中每笔另加 20bp", "去掉涨跌停限制", "只算手续费（去掉冲击和涨跌停）"]
    cols = ["#0072B2", "#56B4E9", "#9ecae1", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), sharey=True)
    for a, (r, d) in zip(axes, out.items()):
        x = np.arange(len(G))
        w = 0.16
        for k, v in enumerate(var):
            xs = x + (k - 2) * w
            a.bar(xs, d[v], w, color=cols[k], label=lab[k])
            for i, yv in enumerate(d[v]):
                a.text(xs[i], yv + (4 if yv >= 0 else -4), f"{yv:+.0f}", ha="center", va="bottom" if yv >= 0 else "top", fontsize=6.5, color=INK)
        a.axhline(0, color="0.4", lw=0.8)
        a.set_xticks(x)
        a.set_xticklabels(GL, fontsize=8)
        a.set_title({"WW γ1000｜盘中": "WW 带 γ1000（每 30 分钟）", "每 30 分钟调到 delta｜盘中": "每 30 分钟都调到 BS delta"}[r], fontsize=9.5)
    axes[0].set_ylabel("得分差（比同一口径下的每日 delta 只在收盘调，bp / 份）")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "sens.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    _font()
    fig_combined()
    fig_sens()
    print("ok", FIG)
