# -*- coding: utf-8 -*-
"""报告"50～100 只怎么做"那一节的表和前沿：用第 233 步同一组随机排列（种子 233 / 2330 / 2331，同 final_fix232.run2），
n = 50、60、80、100，每条规则的打平比例、精确平均、账与账之间 d 的标准差、5% 分位。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/mid50_100.py
→ outputs/report_book227/mid50_100.csv、frontier_mid.png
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

from src import final_fix232 as F

OUT = ROOT / "outputs" / "report_book227"
RULES = [("LMKW η10｜盘中", "有限速度 η10｜30分钟"), ("LMKW η30｜盘中", "有限速度 η30｜30分钟"), ("LMKW η100｜盘中", "有限速度 η100｜30分钟"),
         ("LMKW η300｜盘中", "有限速度 η300｜30分钟"), ("LMKW η1000｜盘中", "有限速度 η1000｜30分钟"), ("WW γ1000｜盘中", "WW 带｜30分钟"),
         ("每 10 天（随机相位）｜收盘", "每 10 天"), ("每 15 天（随机相位）｜收盘", "每 15 天"),
         ("LMKW η1000｜收盘", "有限速度 η1000｜收盘"), ("WW γ1000｜收盘", "WW 带｜收盘")]
NS = (50, 60, 80, 100)
SEED = {"early": 233, "late": 2330, "h1617": 2331}
PART = {"h1617": "2016–2017（20 批）", "early": "2018–2020（30 批）", "late": "2021 年以后（60 批）"}


def books(P, seed):
    """同 final_fix232.grid：每批一组 500 个随机排列（所有规则共用），取前 n 个求平均。"""
    rng = np.random.default_rng(seed)
    X, w = P["X"], P["w"]
    out = {n: [] for n in F.NS2}
    mm = []
    for wv in P["wins"]:
        ii = np.where(w == wv)[0]
        x = X[ii]
        mm.append(x.mean(0))
        perm = np.argsort(rng.random((F.DRAWS, len(ii))), axis=1)
        for n in F.NS2:
            if n >= len(ii):
                out[n].append(np.repeat(x.mean(0, keepdims=True), F.DRAWS, axis=0))
            else:
                out[n].append(x[perm[:, :n]].mean(1))
    return {n: np.concatenate(v) for n, v in out.items()}, np.mean(mm, axis=0), np.array(mm)


def main():
    rows = []
    for part in ("h1617", "early", "late"):
        P = F._part(part, [h for h, _ in RULES])
        assert P["names"][1:] == [h for h, _ in RULES], P["names"]
        V, ex, mm = books(P, SEED[part])
        for j, (h, lab) in enumerate(RULES, start=1):
            for n in NS:
                v = V[n][:, j]
                rows.append(dict(part=part, rule=h, label=lab, n=n, p_even=float((v >= 0).mean()), mean=float(ex[j]), sd=float(v.std()),
                                 q05=float(np.quantile(v, 0.05)), month_neg=int((mm[:, j] < 0).sum()), n_month=len(mm)))
        print(part, "done", flush=True)
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "mid50_100.csv", index=False, encoding="utf-8-sig")
    # 跟第 233 步存的 grid2 对一下（同一组随机数，打平比例应该完全一样）
    for part in ("h1617", "early", "late"):
        g = pd.read_csv(F.OUT / f"grid2_{part}.csv").set_index(["rule", "n"])
        r = R[R.part == part].set_index(["rule", "n"])
        diff = (r.p_even - g.reindex(r.index).p_even).abs().max()
        print(part, "跟 grid2 的打平比例最大差", diff)
        assert diff < 1e-12
    pd.set_option("display.width", 250)
    t = R.pivot_table(index="label", columns=["part", "n"], values="p_even").reindex([l for _, l in RULES])
    print((t * 100).round(1).to_string())
    _fig(R)


def _font():
    for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


STYLE = {"有限速度 η10｜30分钟": ("#9fd6cf", "o"), "有限速度 η30｜30分钟": ("#5fbcb1", "o"), "有限速度 η100｜30分钟": ("#2a9d8f", "o"),
         "有限速度 η300｜30分钟": ("#1d6f65", "o"), "有限速度 η1000｜30分钟": ("#0f4640", "o"), "WW 带｜30分钟": ("#2f6db5", "o"),
         "每 10 天": ("#b3261e", "s"), "每 15 天": ("#6d1a14", "s"), "有限速度 η1000｜收盘": ("#2a9d8f", "^"), "WW 带｜收盘": ("#2f6db5", "^")}


SHORT = {"有限速度 η10｜30分钟": ("η10", (-16, 4)), "有限速度 η30｜30分钟": ("η30", (-18, -9)), "有限速度 η100｜30分钟": ("η100", (5, 3)),
         "有限速度 η300｜30分钟": ("η300", (5, -8)), "有限速度 η1000｜30分钟": ("η1000", (5, -3))}


OFF_PART = {("h1617", "有限速度 η10｜30分钟"): (-4, -11), ("h1617", "有限速度 η30｜30分钟"): (-19, 3)}


def _fig(R):
    _font()
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
    for ax, part in zip(axs, ("h1617", "early", "late")):
        t = R[(R.part == part) & (R.n == 100)]
        ax.scatter([0], [0], color="#1b2a3a", marker="*", s=70, zorder=3)
        ax.annotate("每日对冲", (0, 0), xytext=(4, -10), textcoords="offset points", fontsize=7, color="#1b2a3a")
        for _, r in t.iterrows():
            col, mk = STYLE[r.label]
            ok = r.p_even >= 0.9
            ax.scatter([r.sd], [r["mean"]], color=col, marker=mk, s=34 if ok else 22, edgecolor="#1b2a3a" if ok else "none", lw=0.8, zorder=3)
            if r.label in SHORT:
                txt, off = SHORT[r.label]
                off = OFF_PART.get((part, r.label), off)
                ax.annotate(txt, (r.sd, r["mean"]), xytext=off, textcoords="offset points", fontsize=6.5, color="#52514e")
        ax.axhline(0, color="#9aa5b1", lw=0.7)
        ax.set_xlim(left=0)
        ax.margins(y=0.12)
        ax.set_xlabel("账与账之间 d 的标准差（bp）")
        ax.set_title(PART[part], fontsize=9)
        ax.grid(color="#eef0f3", lw=0.6)
    axs[0].set_ylabel("平均多赚 d（bp / 份）")
    hs = [plt.Line2D([], [], color=STYLE[l][0], marker=STYLE[l][1], ls="", ms=6, label=l) for _, l in RULES]
    hs.append(plt.Line2D([], [], color="#ffffff", marker="o", mec="#1b2a3a", ls="", ms=6, label="描黑边 = 这一段打平比例 ≥ 90%"))
    fig.legend(handles=hs, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("100 只同月的账：平均多赚 vs 账与账之间的波动（跟每日对冲比；d = 省下的交易成本 + delta 盈亏差）", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "frontier_mid.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / "frontier_mid.png")


if __name__ == "__main__":
    main()
