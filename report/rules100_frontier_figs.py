# -*- coding: utf-8 -*-
"""第 311～332 步试过的所有 100 只规则放在一张图上：横轴 = 压力段尾部平均（左 2021 年以后去掉大行情，右 2013–2015 去掉股灾），纵轴 = 选规则用的目标（2016–2017 平均 + 2018–2020 去掉大行情的平均，除以 2）。
每个点一条规则（每个起息月前 200 本）；竖线 = −额度、−0.8 × 额度。用来说明"多赚的规则都卡在压力段尾部"。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/rules100_frontier_figs.py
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

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book311 as F311  # noqa: E402
from src import final_book315 as F315  # noqa: E402
from src import final_book316 as F316  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = ("h1617", "early", "late", "h1315")


def _collect():
    """{(族, 标签): {part: (V, Vx, Tr)}}"""
    R = {}
    for part in PARTS:
        bk, _ = F311._books(part, 100)
        for lb, (fam, V, Vx, Tr) in bk.items():
            f = "对照" if fam == "对照" else "G + 定期清零（第 311 步）"
            R.setdefault((f, lb), {})[part] = (V, Vx, Tr)
        for fp in sorted((OUTD / "final_book315").glob(f"book_{part}_100_*.npz")):
            lb = fp.stem.replace(f"book_{part}_100_", "")
            z = np.load(fp)
            R.setdefault(("清零超阈值 / 假期 / HAR（第 315 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for fp in sorted(F316.OUT.glob(f"exact_{part}_100_*.npz")):
            lb = fp.stem.replace(f"exact_{part}_100_", "")
            z = np.load(fp)
            R.setdefault(("按特征分组（第 316 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for b in (0.0, 0.02, 0.04):
            z = np.load(F317.OUT / f"book_{part}_100_b{b:g}.npz")
            R.setdefault(("波动三档 + 超阈值（第 317 步）", f"b{b:g}"), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for fp in sorted((OUTD / "final_book319").glob(f"book_{part}_*_m*.npz")):
            lb = fp.stem.replace(f"book_{part}_", "")
            z = np.load(fp)
            R.setdefault(("股价变动触发（第 319 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for fp in sorted((OUTD / "final_book330").glob(f"book_{part}_100_vol_k*.npz")):
            lb = fp.stem.replace(f"book_{part}_100_", "")
            z = np.load(fp)
            R.setdefault(("清零拆成 k 天（第 330 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for fp in sorted((OUTD / "final_book335").glob(f"book_{part}_lam*.npz")):
            lb = fp.stem.replace(f"book_{part}_", "")
            z = np.load(fp)
            R.setdefault(("G 用指数加权协方差（第 335 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
        for fp in sorted((OUTD / "final_book332").glob(f"book_{part}_*.npz")):
            lb = fp.stem.replace(f"book_{part}_", "")
            z = np.load(fp)
            R.setdefault(("最后的规则的参数邻域（第 332 步）", lb), {})[part] = (z["V"], z["Vx"], z["Tr"])
    return {k: v for k, v in R.items() if len(v) == 4}


def table():
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for (fam, lb), d in _collect().items():
        r = dict(fam=fam, rule=lb)
        for part, (V, Vx, Tr) in d.items():
            r[f"{part}_mean"] = V.mean(); r[f"{part}_mx"] = Vx.mean(); r[f"{part}_cv"] = cv(V.ravel()); r[f"{part}_cvx"] = cv(Vx.ravel()); r[f"{part}_tr"] = Tr.mean()
        r["obj"] = (r["h1617_mean"] + r["early_mx"]) / 2
        r["tr"] = np.mean([r[f"{p}_tr"] for p in PARTS])
        r["pass4"] = all((r[f"{p}_mean"] >= 0) and (r[f"{p}_cv"] >= -B[p]) for p in PARTS) and all((r[f"{p}_mx"] >= 0) and (r[f"{p}_cvx"] >= -B[p]) for p in ("early", "late", "h1315"))
        rows.append(r)
    return pd.DataFrame(rows), B


def main():
    _font()
    S, B = table()
    S.to_csv(OUT / "rules100_frontier.csv", index=False, encoding="utf-8-sig")
    fams = list(dict.fromkeys(S.fam))
    pal = ["#9aa5b1", "#2a6f97", "#52a675", "#6a4c93", "#e09f3e", "#b3261e", "#1b998b", "#8d6346"]
    col = {f: pal[i % len(pal)] for i, f in enumerate(fams)}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for ax, part, nm in ((axs[0], "late", "2021 年以后去掉大行情"), (axs[1], "h1315", "2013–2015 去掉股灾")):
        for f in fams:
            T = S[S.fam == f]
            ax.scatter(T[f"{part}_cvx"], T.obj, s=26, color=col[f], alpha=0.85, label=f, zorder=4, edgecolor="white", lw=0.4)
        fin = S[(S.fam == "波动三档 + 超阈值（第 317 步）") & (S.rule == "b0")]
        ax.scatter(fin[f"{part}_cvx"], fin.obj, s=150, marker="s", facecolor="none", edgecolor="#111111", lw=1.6, zorder=6, label="最后的规则")
        ax.axvline(-B[part], color="#b3261e", lw=1.0, ls="--")
        ax.axvline(-0.8 * B[part], color="#b3261e", lw=0.8, ls=":")
        lo = max(S[f"{part}_cvx"].min(), -2.6 * B[part])
        ax.set_xlim(lo - 3, max(0, S[f"{part}_cvx"].max()) + 3)
        ax.text(-B[part], ax.get_ylim()[1], " 额度线", color="#b3261e", fontsize=8, va="top")
        ax.text(-0.8 * B[part], ax.get_ylim()[0], " 额度的 80%", color="#b3261e", fontsize=8, va="bottom")
        nout = int((S[f"{part}_cvx"] < lo - 3).sum())
        if nout:
            ax.text(lo - 2, ax.get_ylim()[0] + 1, f"另有 {nout} 条在图左边外面", fontsize=7.5, color="#555555")
        ax.set_xlabel(f"{nm}的尾部平均（bp，越靠右越好）", fontsize=9)
        ax.set_title(f"横轴：{nm}（额度 {B[part]:.1f}）", fontsize=9.5)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("2016–2020 两段平均多赚（bp / 份）", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.6, frameon=False)
    fig.suptitle("100 只：试过的规则，平均越高的，压力段的尾部越差（每点一条规则，每个起息月前 200 本，相对每日对冲）", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(OUT / "rules100_frontier.png", dpi=160)
    print("saved", len(S), "条规则")


if __name__ == "__main__":
    main()
