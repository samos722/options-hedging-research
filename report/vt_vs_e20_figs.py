# -*- coding: utf-8 -*-
"""第 343 步：按波动三档清零（最后的规则）和统一每 20 天，各自相对每日对冲的尾部平均（含大行情 / 去掉大行情），每条证据一行、两个点并列（按用户 11-13 的要求只跟每日对冲比）。
读 outputs/report_etf236/vt_vs_e20.csv → vt_vs_e20.png
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/vt_vs_e20_figs.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf236_figs import _font  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"


def main():
    _font()
    S = pd.read_csv(OUT / "vt_vs_e20.csv")
    n = len(S)
    fig, ax = plt.subplots(figsize=(10, 0.42 * n + 1.8))
    y = np.arange(n)[::-1]
    ax.scatter(S["尾部_波动三档"], y + 0.12, color="#e09f3e", marker="s", s=40, edgecolor="#111111", lw=0.8, label="按波动三档清零（最后的规则）", zorder=5)
    ax.scatter(S["尾部_每20天"], y - 0.12, color="#2a6f97", marker="o", s=36, label="统一每 20 天", zorder=5)
    for i in range(n):
        ax.plot([S["尾部_波动三档"][i], S["尾部_每20天"][i]], [y[i] + 0.12, y[i] - 0.12], color="#9aa5b1", lw=0.8)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(S["证据"], fontsize=8)
    ax.set_xlabel("各自相对每日对冲的尾部平均（最差 5% 账的平均，bp / 份；含大行情）", fontsize=8.5)
    ax.grid(axis="x", color="#eef0f3", lw=0.6)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("按波动三档清零 vs 统一每 20 天（其余相同）：每条证据上各自对每日对冲的尾部平均", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "vt_vs_e20.png", dpi=150)
    print("saved")


if __name__ == "__main__":
    main()
