# -*- coding: utf-8 -*-
"""第 236～240 步报告的图：临界点（q05 随 N）、成本随次数、100 只的账的均值–标准差前沿。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/etf236_figs.py → outputs/report_etf236/*.png、frontier_sd.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from src import final_etf236 as X
from src.p3 import OUTD

OUT = ROOT / "outputs" / "report_etf236"
PC = {"h1617": ("2016–2017", "#2f6db5"), "early": ("2018–2020", "#2a9d8f"), "late": ("2021 年以后", "#b3261e")}
NS = (2, 3, 5, 7, 10, 15, 20, 30, 40, 60)


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def fig_critical():
    G = pd.read_csv(X.OUT / "curve.csv", dtype={"etf": str})
    Ph = pd.read_csv(OUTD / "final_robust238" / "phase.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, n in zip(axs, (50, 100)):
        for part, (lab, col) in PC.items():
            g = G[(G.etf == "无") & (G.n == n) & (G.part == part) & G.rule.str.startswith("每")].copy()
            g["N"] = g.rule.str.extract(r"每 (\d+) 天").astype(int)
            g = g.sort_values("N")
            ax.plot(g.N, g.q05, color=col, lw=1.6, marker="o", ms=3, label=lab)
            ph = Ph[(Ph.part == part) & (Ph.n == n)].groupby("N").q05.agg(["min", "max"])
            ax.fill_between(ph.index, ph["min"], ph["max"], color=col, alpha=0.18, lw=0)
        ax.axhline(-41.5, color="#1b2a3a", lw=0.9, ls="--")
        ax.text(61, -41.5, "-41.5", va="center", ha="left", fontsize=7, color="#1b2a3a")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(k) for k in NS])
        ax.set_xlabel("个股每 N 天调一次（N）")
        ax.set_title(f"同月起息的 {n} 只的账", fontsize=9)
        ax.grid(axis="y", color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("最差 5% 的账比每日对冲多赚（bp / 份）")
    axs[0].set_ylim(-240, 30)
    axs[1].legend(loc="lower left", fontsize=7)
    fig.suptitle("临界点：最差 5% 的账随 N 变化（不用 ETF；阴影 = 6 组相位的范围，只算了 N = 5～20）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "critical.png", dpi=200)
    plt.close(fig)


def fig_cost():
    Fq = pd.read_csv(X.OUT / "freq.csv")
    T7 = pd.read_csv(OUTD / "final_tol237" / "curve.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    f = Fq[(Fq.part == "late") & Fq.rule.str.startswith(("每", "期初"))].copy()
    ax.plot(f.trades_per_year.clip(lower=0.8), f.cost_pct_daily, color="#b3261e", marker="o", ms=3, lw=1.6, label="每 N 天（含期初对冲后不动）")
    for _, r in f.iterrows():
        lab = r.rule.replace("每 ", "").replace(" 天", "") if r.rule.startswith("每") else "不动"
        if lab in ("2", "5", "10", "20", "60", "不动"):
            ax.annotate(lab, (max(r.trades_per_year, 0.8), r.cost_pct_daily), xytext=(3, 3), textcoords="offset points", fontsize=7, color="#52514e")
    t = T7[(T7.part == "late") & (T7.family == "delta 容忍带") & (T7.N == 20) & (T7.n == 100)].sort_values("trades")
    ax.plot(t.trades, t.cost_pct, color="#2f6db5", marker="s", ms=3, lw=1.6, label="delta 容忍带｜最多 20 天（H = 0.05～0.30）")
    ax.scatter([236.9], [100], color="#1b2a3a", marker="*", s=60, zorder=3)
    ax.annotate("每日对冲", (236.9, 100), xytext=(-40, -12), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("每只股票一年成交几次（不算起息建仓；对数坐标）")
    ax.set_ylabel("成本占每日对冲的 %")
    ax.set_ylim(0, 105)
    ax.grid(color="#eef0f3", lw=0.6)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("交易次数降一个数量级，成本只降三四成（2021 年以后）", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "cost.png", dpi=200)
    plt.close(fig)


def frontier_sd():
    """100 只同月账：每 N 天（不用 ETF）、每 N 天 + 510500 每天调、delta 容忍带 0.05｜最多 20 天，账与账之间 d 的标准差（同第 236 步的随机数）。"""
    EF = X._etf()["510500"]
    rows = []
    for part in X.PARTS:
        meta, R, base, dates = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        codes = meta.code.astype(str).values
        rng = np.random.default_rng({"h1617": 2361, "early": 2362, "late": 2363}[part])
        perm = {wv: np.argsort(rng.random((X.DRAWS, (w == wv).sum())), axis=1) for wv in wins}
        cal = EF["px"].index[EF["px"].notna()]
        cal_int = cal.strftime("%Y%m%d").astype(int).values
        beta = np.nan_to_num(X._beta_mat(codes, dates, EF["px"]), nan=1.0)
        r_all = EF["r"].reindex(cal).fillna(0.0).values
        adv_all = EF["adv"].reindex(cal).bfill().values
        sd_all = EF["sd"].reindex(cal).bfill().values
        z7 = np.load(OUTD / "final_tol237" / f"runs_{part}.npz", allow_pickle=True)
        dtol = (z7["p|delta 容忍带 0.05｜最多 20 天"] - z7["p|每日对冲"]) * 1e4
        V = {}
        for wv in wins:
            ii = np.where(w == wv)[0]
            pl = perm[wv][:, :100]
            V.setdefault("delta 容忍带 0.05", []).append(dtol[ii][pl].mean(1))
            dw = dates[ii]
            kk = np.searchsorted(cal_int, dw.clip(min=0))
            lo = int(kk[dw > 0].min())
            hi = min(int(kk[dw > 0].max()) + 2, len(cal_int))
            for n_ in (5, 10, 20, 60):
                h = f"每 {n_} 天"
                d, x = R[h]["d"], R[h]["x"]
                V.setdefault(h, []).append(d[ii][pl].mean(1))
                Eb = np.zeros((len(ii), hi - lo))
                ex = beta[ii] * x[ii]
                for j in range(len(ii)):
                    ok = np.where(dw[j] > 0)[0]
                    if not len(ok):
                        continue
                    kj = kk[j, ok] - lo
                    seg = np.diff(np.append(kj, kj[-1] + 1))
                    Eb[j, kj[0]:kj[-1] + 1] = np.repeat(ex[j, ok], seg)[: hi - lo - kj[0]]
                o, _ = X._overlay(Eb, pl, r_all[lo:hi], sd_all[lo:hi], adv_all[lo:hi])
                V.setdefault(h + " + 中证500 ETF", []).append(d[ii][pl].mean(1) + o)
        for k, v in V.items():
            A = np.concatenate(v)
            rows.append(dict(part=part, rule=k, mean=float(A.mean()), sd=float(A.std()), q05=float(np.quantile(A, 0.05))))
        print(part, flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "frontier_sd.csv", index=False, encoding="utf-8-sig")
    return F


def fig_frontier(F):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0))
    sty = {"每 5 天": ("#f2a37b", "o"), "每 10 天": ("#b3261e", "o"), "每 20 天": ("#6d1a14", "o"), "每 60 天": ("#3d0d0a", "o"),
           "delta 容忍带 0.05": ("#2f6db5", "s")}
    for ax, part in zip(axs, ("h1617", "early", "late")):
        g = F[F.part == part]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=60, zorder=3)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7)
        for _, r in g.iterrows():
            base = r.rule.replace(" + 中证500 ETF", "")
            col, mk = sty[base]
            etf = "ETF" in r.rule
            ax.scatter([r.sd], [r["mean"]], color="white" if etf else col, edgecolor=col, marker=mk, s=30, lw=1.2, zorder=3)
            ax.annotate(base.replace("delta 容忍带 0.05", "容忍带") .replace("每 ", "").replace(" 天", "天"), (r.sd, r["mean"]), xytext=(4, 2), textcoords="offset points", fontsize=6.5, color="#52514e")
        ax.axhline(0, color="#9aa5b1", lw=0.6)
        ax.set_xlim(left=0)
        ax.set_title(PC[part][0], fontsize=9)
        ax.set_xlabel("账与账之间 d 的标准差（bp）")
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color="#b3261e", marker="o", ls="", ms=6, label="每 N 天（实心 = 不用 ETF）"),
          plt.Line2D([], [], color="#b3261e", marker="o", mfc="white", ls="", ms=6, label="空心 = 加中证 500 ETF 每天调"),
          plt.Line2D([], [], color="#2f6db5", marker="s", ls="", ms=6, label="delta 容忍带 0.05｜最多 20 天")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("100 只同月账的均值–标准差前沿（跟每日对冲比）", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "frontier.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    _font()
    fig_critical()
    fig_cost()
    F = frontier_sd() if not (OUT / "frontier_sd.csv").exists() else pd.read_csv(OUT / "frontier_sd.csv")
    fig_frontier(F)
    print("saved")
