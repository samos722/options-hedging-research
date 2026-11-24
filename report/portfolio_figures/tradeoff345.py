# -*- coding: utf-8 -*-
"""第 345 步（描述）：随机 50 / 100 只（711 只、每个起息月前 200 本）上试过的所有规则，一年次数 – 四段平均 – 是否稳过，画出过线规则里的次数–平均边界。只读已存的账。
→ outputs/report_etf236/tradeoff345.csv、tradeoff345_frontier.csv、tradeoff345.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.tradeoff345
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402
from src import final_book311 as F311  # noqa: E402
from src import final_book315 as F315  # noqa: E402
from src.p3 import OUTD  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = ("h1617", "early", "late", "h1315")
NBK = 200


def _np(f):
    z = np.load(f)
    return z["V"][:, :NBK], z["Vx"][:, :NBK], z["Tr"][:, :NBK]


def collect(nb):
    R = {}

    def add(fam, lab, part, trip):
        R.setdefault((fam, lab), {})[part] = trip
    for part in PARTS:
        z = np.load(OUTD / "final_book308" / f"book_{part}_{nb}.npz")
        for k in z.files:
            if k.startswith("V|") and k != "V|每日对冲":
                lb = k[2:]
                add("每 N 天 / 带 / 挑偏离大的（第 308 步）", lb, part, (z[f"V|{lb}"][:, :NBK], z[f"Vx|{lb}"][:, :NBK], z[f"Tr|{lb}"][:, :NBK]))
        z = np.load(OUTD / "final_book305" / f"book_{part}_{nb}_G_0.25.npz")
        add("单独的 G（第 305 步）", "G h0×0.25", part, (z["V"][:, :NBK], z["Vx"][:, :NBK], z["Tr"][:, :NBK]))
        for n, mt, hb in F311.cells():
            f = F311.OUT / f"book_{part}_{nb}_N{n}_m{mt:g}_H{int(hb)}.npz"
            if f.exists():
                add("G + 定期清零（第 311 步）", F311.lab(n, mt, hb), part, _np(f))
        for f in sorted((OUTD / "final_book315").glob(f"book_{part}_{nb}_*.npz")):
            lb = f.stem.replace(f"book_{part}_{nb}_", "")
            if lb in ("N15_b0_h00", "N20_b0_h00"):          # 跟第 311 步的 G×0.5 + E15 / E20 + 0.075 逐本一样（第四十六轮核对），不重复收
                continue
            add("清零超阈值 / 假期 / HAR（第 315 步）", lb, part, _np(f))
        for f in sorted((OUTD / "final_book317").glob(f"book_{part}_{nb}_b*.npz")):
            add("波动三档 + 超阈值（第 317 步）", f.stem.replace(f"book_{part}_{nb}_", ""), part, _np(f))
        if nb == 100:
            for f in sorted((OUTD / "final_book316").glob(f"exact_{part}_100_*.npz")):
                lb = f.stem.replace(f"exact_{part}_100_", "")
                if lb == "波动×β_10-10-10-20-20-20-40-40-40":     # 就是最后的规则（第四十六轮核对）
                    continue
                add("按特征分组（第 316 步）", lb, part, _np(f))
            for d, fam in (("final_book299", "G h0×0.5 换窗口 / 每轮比例（第 299 步）"), ("final_book307/wf", "G h0×0.25 换窗口 / 每轮比例（第 307f 步）")):
                for f in sorted((OUTD / d).glob(f"book_W*_{part}.npz")):
                    add(fam, f.stem.replace("book_", "").replace(f"_{part}", ""), part, _np(f))
            for d, fam in (("final_book319", "股价变动触发（第 319 步）"), ("final_book332", "参数邻域（第 332、337 步）"), ("final_book335", "指数加权协方差（第 335 步）"), ("final_book344", "跟踪损失止损（第 344 步）")):
                for f in sorted((OUTD / d).glob(f"book_{part}_*.npz")):
                    add(fam, f.stem.replace(f"book_{part}_", ""), part, _np(f))
            for f in sorted((OUTD / "final_book330").glob(f"book_{part}_100_vol_k*.npz")):
                add("清零拆成 k 天（第 330 步）", f.stem.replace(f"book_{part}_100_", ""), part, _np(f))
        else:
            for f in sorted((OUTD / "final_book318").glob(f"book_{part}_*_m*.npz")):
                add("更勤的清零（第 318 步）", f.stem.replace(f"book_{part}_", ""), part, _np(f))
            for f in sorted((OUTD / "final_book330").glob(f"book_{part}_50_u*_k*.npz")):
                add("清零 + 拆单（第 330、334 步）", f.stem.replace(f"book_{part}_50_", ""), part, _np(f))
        for tag, lab in (("pair", "两条搭配"), ("mix", "多条搭配")):
            f = OUTD / "final_book312c" / f"{tag}_{part}_{nb}_w000.npz"
            if f.exists():
                add("规则搭配（另一会话第 312c 步；权重在四段上定，样本内）", lab, part, _np(f))
        for f in sorted((OUTD / "final_book328").glob(f"{part}_{nb}_N*_H0.05_k0.npz")):
            add("每 N 天 + 末日 0.05（另一会话第 328 步）", f.stem.replace(f"{part}_{nb}_", ""), part, _np(f))
        for f in sorted((OUTD / "final_book357").glob(f"{part}_r{nb}_N*_H*.npz")):
            add("每 N 天 + 末日带的邻域（另一会话第 357 步）", f.stem.replace(f"{part}_r{nb}_", ""), part, _np(f))
    return {k: v for k, v in R.items() if len(v) == 4}


def table(nb):
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for (fam, lab), d in collect(nb).items():
        r = dict(nb=nb, fam=fam, rule=lab)
        ok = True; mar = True
        for part in PARTS:
            V, Vx, Tr = d[part]
            v, vx = V.ravel(), Vx.ravel()
            r[f"{part}_mean"] = v.mean(); r[f"{part}_cv"] = cv(v); r[f"{part}_cvx"] = cv(vx); r[f"{part}_tr"] = Tr.mean()
            ok &= (v.mean() >= 0) and (cv(v) >= -B[part]) and (part == "h1617" or ((vx.mean() >= 0) and (cv(vx) >= -B[part])))
            if part in ("late", "h1315"):
                mar &= (cv(v) >= -0.8 * B[part]) and (cv(vx) >= -0.8 * B[part])
            if part == "late":
                rb = np.random.default_rng(3080)
                okf = lambda a: (a.mean() >= 0) and (cv(a) >= -B["late"])
                r["p_batch"] = np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(500)])
        r["stable"] = bool(ok and r["p_batch"] >= 0.9)
        r["margin20"] = bool(mar)
        r["mean4"] = np.mean([r[f"{p}_mean"] for p in PARTS])
        r["mean3"] = np.mean([r[f"{p}_mean"] for p in ("h1617", "early", "late")])
        r["tr"] = np.mean([r[f"{p}_tr"] for p in PARTS])
        rows.append(r)
    return pd.DataFrame(rows)


def frontier(S, ycol):
    S = S[~S.fam.str.contains("搭配")]
    P = S[S.stable].sort_values(["tr", ycol], ascending=[True, False])
    out, best = [], -np.inf
    for _, r in P.iterrows():
        if r[ycol] > best + 1e-9:
            out.append(r); best = r[ycol]
    return pd.DataFrame(out)


def main():
    _font()
    S = pd.concat([table(50), table(100)], ignore_index=True)
    S.to_csv(OUT / "tradeoff345.csv", index=False, encoding="utf-8-sig")
    fr = pd.concat([frontier(S[S.nb == nb], "mean4").assign(y="mean4") for nb in (50, 100)] + [frontier(S[S.nb == nb], "mean3").assign(y="mean3") for nb in (50, 100)], ignore_index=True)
    fr.to_csv(OUT / "tradeoff345_frontier.csv", index=False, encoding="utf-8-sig")
    KEY = {(100, "波动三档 + 超阈值（第 317 步）", "b0"): "最后的规则", (100, "G + 定期清零（第 311 步）", "G×0.5 + E20 + 0.075"): "G + 每 20 天",
           (100, "波动三档 + 超阈值（第 317 步）", "b0.04"): "最后的规则（少调版）", (100, "单独的 G（第 305 步）", "G h0×0.25"): "单独的 G",
           (100, "每 N 天 / 带 / 挑偏离大的（第 308 步）", "最后交易日 0.05 带"): "0.05 带", (100, "参数邻域（第 332、337 步）", "N1.4"): "清零 ×1.4", (100, "G h0×0.25 换窗口 / 每轮比例（第 307f 步）", "W60_F0.05"): "单独的 G、每轮只调 5%",
           (50, "清零 + 拆单（第 330、334 步）", "u5_k2"): "候选：每 5 天分 2 天", (50, "清零 + 拆单（第 330、334 步）", "u7_k2"): "每 7 天分 2 天",
           (50, "每 N 天 + 末日 0.05（另一会话第 328 步）", "N5_H0.05_k0"): "每 5 天 + 0.05", (50, "每 N 天 + 末日 0.05（另一会话第 328 步）", "N7_H0.05_k0"): "每 7 天 + 0.05",
           (50, "更勤的清零（第 318 步）", "u7_m0.25"): "G + 每 7 天", (50, "单独的 G（第 305 步）", "G h0×0.25"): "单独的 G",
           (50, "每 N 天 / 带 / 挑偏离大的（第 308 步）", "最后交易日 0.05 带"): "0.05 带"}
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, nb, xmax in ((axs[0], 50, 112), (axs[1], 100, 75)):
        T = S[(S.nb == nb) & (S.tr < xmax)]
        ax.scatter(T[~T.stable].tr, T[~T.stable].mean4, s=18, facecolor="none", edgecolor="#9aa5b1", lw=0.8, label="不稳过（现行判定）", zorder=3)
        ax.scatter(T[T.stable & ~T.margin20].tr, T[T.stable & ~T.margin20].mean4, s=22, color="#2a6f97", alpha=0.75, label="稳过、但压力段没留够 20% 余量", zorder=4)
        ax.scatter(T[T.stable & T.margin20].tr, T[T.stable & T.margin20].mean4, s=26, color="#e09f3e", edgecolor="#111111", lw=0.4, label="稳过、留够 20% 余量", zorder=5)
        M = T[T.fam.str.contains("搭配")]
        ax.scatter(M.tr, M.mean4, s=80, marker="D", color="#6a4c93", edgecolor="#111111", lw=0.8, zorder=7, label="规则搭配（另一会话第 312c 步，权重在四段上定、样本内；不算进边界）")
        for _, r in M.iterrows():
            ax.annotate(r["rule"], (r.tr, r.mean4), fontsize=7.5, xytext=(6, 4), textcoords="offset points", color="#6a4c93", zorder=8)
        F1 = frontier(S[S.nb == nb], "mean4")
        F2 = frontier(S[(S.nb == nb) & S.margin20], "mean4")
        ax.step(F1.tr, F1.mean4, where="post", color="#2a6f97", lw=1.0, ls="--", zorder=6, label="边界：稳过的规则里，次数不多于它、平均最高")
        ax.step(F2.tr, F2.mean4, where="post", color="#b3261e", lw=1.4, zorder=6, label="边界：还要留够 20% 余量")
        for (k_nb, fam, rule), lab in KEY.items():
            if k_nb != nb:
                continue
            x = S[(S.nb == nb) & (S.fam == fam) & (S.rule == rule)]
            if len(x):
                r = x.iloc[0]
                ax.scatter(r.tr, r.mean4, s=70, facecolor="none", edgecolor="#111111", lw=1.2, zorder=7)
                off = {"最后的规则": (6, 12), "最后的规则（少调版）": (-95, -22), "G + 每 20 天": (4, -16), "每 7 天 + 0.05": (-70, 10), "G + 每 7 天": (6, -16),
                       "每 5 天 + 0.05": (6, -12), "清零 ×1.4": (6, 4), "单独的 G、每轮只调 5%": (-30, -24)}.get(lab, (5, 5))
                ax.annotate(lab, (r.tr, r.mean4), fontsize=7.5, xytext=off, textcoords="offset points", color="#111111", zorder=8,
                            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5) if abs(off[1]) > 10 else None)
        nout = int((S[S.nb == nb].tr >= xmax).sum())
        ax.set_xlim(10, xmax)
        ax.text(xmax - 1, ax.get_ylim()[1] - 1, f"另有 {nout} 条一年 {xmax} 次以上，在图外", fontsize=7, ha="right", va="top", color="#555555")
        ax.set_xlabel("一年调仓次数（四段平均，每份合约）", fontsize=9)
        ax.set_title(f"随机 {nb} 只", fontsize=10)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("四段平均多赚 d 的平均（bp / 份，相对每日对冲）", fontsize=9)
    axs[1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("第 299、305 步和第 308 步以后在随机账上跑过的规则：一年调几次 vs 平均多赚多少（711 只、每个起息月前 200 本；黑圈 = 标了名字的；每日对冲一年约 235 次、d = 0）", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "tradeoff345.png", dpi=160)
    pd.set_option("display.width", 250)
    print(S.groupby("nb").agg(n=("rule", "size"), stable=("stable", "sum"), margin=("margin20", "sum")))
    print(fr[["nb", "y", "fam", "rule", "tr", "mean4", "mean3", "late_cvx", "h1315_cvx", "margin20"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
