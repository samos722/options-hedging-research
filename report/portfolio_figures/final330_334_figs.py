# -*- coding: utf-8 -*-
"""第 330、334 步：上排 100 只最后的规则的清零拆成 k = 1 / 2 / 3 天（放大看）；下排 50 只统一每 N 天清零 × 拆单（第 334 步 6 格），四段 + 2012 年留出集（50 只，有文件才画）。
相对每日对冲的均值–标准差，每个起息月前 200 本。→ outputs/report_etf236/final330_334.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.final330_334_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(ROOT / "report"))
from etf236_figs import _font  # noqa: E402

from src import final_book315 as F315  # noqa: E402
from src import final_book317 as F317  # noqa: E402
from src import final_book330 as F330  # noqa: E402
from src import final_book334 as F334  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"), ("h1315", "2013–2015"))
CK = {1: ("#1b2a3a", "s", 70), 2: ("#e09f3e", "o", 46), 3: ("#b3261e", "^", 50)}
CN = {(5, 1): ("#b3261e", "o"), (5, 2): ("#b3261e", "*"), (7, 1): ("#e09f3e", "o"), (7, 2): ("#e09f3e", "*"), (10, 1): ("#2a6f97", "o"), (10, 2): ("#2a6f97", "*")}


def main():
    _font()
    B = F315._budgets(); B["h12"] = 69.059
    fig, axs = plt.subplots(2, 5, figsize=(18, 8.4))
    for col, (part, title) in enumerate(PARTS):
        ax = axs[0, col]
        xs, ys = [], []
        for k, (c, mk, s) in CK.items():
            v = (np.load(F317.OUT / f"book_{part}_100_b0.npz") if k == 1 else np.load(F330.OUT / f"book_{part}_100_vol_k{k}.npz"))["V"].ravel()
            ax.scatter(v.std(), v.mean(), color=c, marker=mk, s=s, zorder=5, edgecolor="#111111" if k == 1 else c, lw=0.6, label="不拆（最后的规则）" if k == 1 else f"拆成 {k} 天")
            xs.append(v.std()); ys.append(v.mean())
        ax.set_xlim(min(xs) - 1.5, max(xs) + 1.5); ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
        ax.set_title(f"100 只 · {title}（放大）", fontsize=9)
        ax2 = axs[1, col]
        xs2 = [0.0]
        ax2.scatter([0], [0], color="#9aa5b1", marker="*", s=50, zorder=3)
        for (n, k), (c, mk) in CN.items():
            V = F334._load(part, n, k)[0].ravel()
            ax2.scatter(V.std(), V.mean(), color=c, marker=mk, s=110 if k == 2 else 40, zorder=5, edgecolor="#111111" if (n, k) == (5, 2) else c, lw=1.2 if (n, k) == (5, 2) else 0.5,
                        label=f"每 {n} 天" + ("、拆成 2 天" if k == 2 else "、不拆"))
            xs2.append(V.std())
        xm = max(xs2) * 1.15; xx = np.linspace(0, xm, 50)
        ax2.plot(xx, -B[part] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
        ax2.axhline(0, color="#9aa5b1", lw=0.6); ax2.set_xlim(0, xm)
        ax2.set_title(f"50 只 · {title}（额度 {B[part]:.1f}）", fontsize=9)
        for a in (ax, ax2):
            a.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8); a.grid(color="#eef0f3", lw=0.6)
    # 2012 年留出集（50 只）
    ax = axs[1, 4]
    xs2 = [0.0]
    ax.scatter([0], [0], color="#9aa5b1", marker="*", s=50, zorder=3)
    for (n, k, lab, c, mk) in ((5, 2, "选中：每 5 天、拆成 2 天", "#b3261e", "*"), (5, 1, "每 5 天、不拆", "#b3261e", "o"), (0, 1, "0.05 带", "#6a4c93", "^")):
        f = F334.OUT / f"hold_h12_N{n}_k{k}_0-200.npz"
        if f.exists():
            V = np.load(f)["V"].ravel()
            ax.scatter(V.std(), V.mean(), color=c, marker=mk, s=110 if k == 2 else 45, zorder=5, edgecolor="#111111" if k == 2 else c, label=lab)
            xs2.append(V.std())
    xm = max(xs2) * 1.15 if len(xs2) > 1 else 50; xx = np.linspace(0, xm, 50)
    ax.plot(xx, -B["h12"] + 2.063 * xx, color="#b3261e", lw=0.7, ls="--", alpha=0.6)
    ax.axhline(0, color="#9aa5b1", lw=0.6); ax.set_xlim(0, xm)
    ax.set_title("50 只 · 2012 年起息（留出集，额度 69.1）", fontsize=9); ax.set_xlabel("账与账之间 d 的标准差（bp）", fontsize=8); ax.grid(color="#eef0f3", lw=0.6)
    if len(xs2) > 1:
        ax.legend(fontsize=7, loc="lower right")
    axs[0, 4].axis("off")
    axs[0, 0].legend(fontsize=7.5, loc="lower left")
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h[1:] if len(h) > 6 else h, l[1:] if len(l) > 6 else l, loc="lower center", ncol=6, fontsize=7.6, frameon=False)
    axs[0, 0].set_ylabel("平均多赚 d（bp / 份）"); axs[1, 0].set_ylabel("平均多赚 d（bp / 份）")
    fig.suptitle("第 330 步（上，100 只）：清零拆成几天做没有好处；第 334 步（下，50 只）：每 5～7 天清零拆成 2 天，2016 年以后尾部变好、2016 年以前变差（★ = 拆成 2 天，黑边 = 按登记选中的）", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=2.5, w_pad=2.5)
    fig.savefig(OUT / "final330_334.png", dpi=150)
    print("saved")


if __name__ == "__main__":
    main()
