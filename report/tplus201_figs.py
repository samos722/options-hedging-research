"""第 201 步：t+几。图 1 = 每 N 天调一次的均值–标准差前沿（711 只三组合起来）；图 2 = 从每日对冲停 k 天的省下成本和多出来的盈亏。
灰点 = 两份每 30 分钟版报告里的全部方法（p3/final_report30/frontier.csv、p3/final_report30c/frontier.csv）。
    python report/tplus201_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D = P3 / "final_tplus201"
OUT = ROOT / "outputs" / "report_tplus201"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GREY = "#1f2328", "#59636e", "#c4c9cf"
BLUE, RED, PURPLE = "#1f6feb", "#d1242f", "#8250df"
G = "711 只三组合起来"
NS = (1, 2, 3, 4, 5, 7, 10, 15, 20)
LAB_N = (2, 3, 5, 7, 10, 20)
PRODS = (("sb", "final_report30", "卖出雪球"), ("call", "final_report30c", "卖出 call"))


def _font():
    for f in ("Hiragino Sans GB", "PingFang SC", "Heiti SC", "Arial Unicode MS"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


def fig_everyN():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(wspace=0.22))
    rows = []
    for ax, (prod, rep, title) in zip(axes, PRODS):
        F = pd.read_csv(P3 / rep / "frontier.csv")
        F = F[~F.rule.str.startswith("DDPG") & (F.group == G)]
        T = pd.read_csv(D / f"table_{prod}.csv")
        t = T[T.group == G].set_index("rule")
        T2 = pd.read_csv(D / f"table2_{prod}.csv")                     # 11-17 按独立核对改：挡住就接着调、每份合约随机相位
        t2 = T2[(T2.group == G) & (T2.version == "随机相位")].set_index("N")
        b = F[F.rule == "每日 delta（基准）｜收盘"].iloc[0]
        rows.append(dict(prod=prod, d_mean=float(t.loc["每日 delta｜收盘", "mean"] - b["mean"]), d_sd=float(t.loc["每日 delta｜收盘", "sd"] - b.sd)))   # 核对：重算的基准 = 报告里的
        intra = F.rule.str.contains("每 30 分钟|盘中")
        ax.scatter(F.sd[~intra], F["mean"][~intra], s=16, facecolor="white", edgecolor=GREY, lw=0.8, zorder=2, label="报告里的其余方法（只在收盘）")
        ax.scatter(F.sd[intra], F["mean"][intra], s=16, facecolor=GREY, edgecolor=GREY, lw=0.8, zorder=2, label="报告里的其余方法（每 30 分钟）")
        r0 = t.loc[[f"每 {n} 天｜收盘" for n in NS]]                   # 第一版：挡住不补调、所有合约同一天开始数
        r = pd.DataFrame({"sd": b.sd + t2.loc[list(NS), "d_sd"].values, "mean": b["mean"] + t2.loc[list(NS), "d_mean"].values}, index=list(NS))
        xs = np.linspace(min(F.sd.min(), r.sd.min(), r0.sd.min()) - 40, max(F.sd.max(), r.sd.max(), r0.sd.max()) + 40, 50)
        ax.plot(xs, b.score + 1.5 * xs, color=MUTED, lw=0.7, ls="--", zorder=1, label="跟每日对冲得分相同（均值 - 1.5 × 标准差）")
        ax.plot(r0.sd, r0["mean"], color=MUTED, lw=0.8, ls=":", marker="o", ms=2.5, zorder=3, label="第一版（涨跌停挡住不补调、所有合约同一天开始数）")
        ax.plot(r.sd, r["mean"], color=BLUE, lw=1.2, zorder=3)
        ax.scatter(r.sd, r["mean"], s=26, color=BLUE, zorder=4, label="每 N 天调一次（挡住就接着调、每份合约随机起点；N = 1～20，只在收盘）")
        for n in NS[1:]:
            rr = r.loc[n]
            ax.annotate(f"{n}", (rr.sd, rr["mean"]), xytext=(0, 7), textcoords="offset points", fontsize=7, color=INK, ha="center")
        ax.scatter([b.sd], [b["mean"]], s=110, marker="*", color=INK, zorder=6)
        ax.annotate("每日对冲（N = 1，基准）", (b.sd, b["mean"]), xytext=(10, -22), textcoords="offset points", fontsize=7.5, color=INK, ha="left",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=5))
        ax.set_title(f"{title}（{G}）", fontsize=9)
        ax.set_xlabel("对冲后损益的标准差（bp / 份）", fontsize=8)
        ax.set_ylabel("对冲后损益的均值（bp / 份）", fontsize=8)
        rr_ = pd.concat([r[["sd", "mean"]], r0[["sd", "mean"]]])
        ax.set_xlim(min(F.sd.min(), rr_.sd.min()) - 30, max(F.sd.max(), rr_.sd.max()) + 30)
        ax.set_ylim(min(F["mean"].min(), rr_["mean"].min()) - 60, max(F["mean"].max(), rr_["mean"].max()) + 80)   # 纵轴只到点的范围，不跟着虚线走
    axes[1].legend(fontsize=6.3, frameon=False, loc="upper right")
    fig.text(0.5, -0.04, "点旁的数字 = N。关掉 7 天规则（N > 7 才能测）。往左上更好；虚线以上的点得分比每日对冲高。", ha="center", fontsize=7.5, color=MUTED)
    fig.suptitle("t+几：每 N 天调一次到 δ，跟每日对冲比", fontsize=10)
    fig.savefig(OUT / "frontier_everyN.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rows


def fig_windows():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), gridspec_kw=dict(wspace=0.22, hspace=0.45))
    for j, (prod, _, title) in enumerate(PRODS):
        W = pd.read_csv(D / f"windows2_{prod}.csv")
        w = W[(W.dim == "全部")].sort_values("k")
        Yb = pd.read_csv(D / f"windows2_by_year_{prod}.csv", dtype={"year": str})
        yb = Yb.groupby("k").dP_mean.agg(["min", "max"]).loc[w.k]
        ax = axes[0, j]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.plot(w.k, w.saved_cost, color=BLUE, lw=1.6, marker="o", ms=4, label="省下的成本（均值）")
        ax.plot(w.k, w.exposure_mean, color=RED, lw=1.6, marker="s", ms=4, label="没调仓的盈亏（均值）")
        ax.fill_between(w.k, yb["min"], yb["max"], color=GREY, alpha=0.5, lw=0, label="合计均值：各起息年里最低到最高")
        ax.plot(w.k, w.dP_mean, color=INK, lw=1.0, ls="--", marker="^", ms=4, label="两者合计（均值）")
        ax.set_title(f"{title}：均值（bp / 份）", fontsize=9)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("连续不对冲的天数 k", fontsize=8)
        ax.legend(fontsize=6.8, frameon=False)
        ax = axes[1, j]
        ax.fill_between(w.k, w.dP_q05, w.dP_q95, color=GREY, alpha=0.6, lw=0, label="合计的 5%～95% 分位")
        ax.plot(w.k, w.dP_sd, color=RED, lw=1.6, marker="s", ms=4, label="合计的标准差")
        ax.plot(w.k, w.saved_cost, color=BLUE, lw=1.6, marker="o", ms=4, label="省下的成本（均值）")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(f"{title}：风险（bp / 份）", fontsize=9)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("连续不对冲的天数 k", fontsize=8)
        ax.legend(fontsize=6.8, frameon=False, loc="lower left")
    fig.text(0.5, 0.01, "从每日对冲者在第 t 天收盘的持仓出发，接下来 k 天不调、第 t + k + 1 天收盘调回去（碰到合约结束就在结束那天；涨跌停调不过去就接着追）；跟照常每天调比。711 只三组合起来，2021 年以后起息。",
             ha="center", fontsize=7.5, color=MUTED)
    fig.suptitle("t+几：停 k 天，省下的成本 vs 多出来的盈亏", fontsize=10)
    fig.savefig(OUT / "windows_k.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    _font()
    rows = fig_everyN()
    if all((D / f"windows2_{p}.csv").exists() for p, _, _ in PRODS):
        fig_windows()
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_frontier.csv", index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
