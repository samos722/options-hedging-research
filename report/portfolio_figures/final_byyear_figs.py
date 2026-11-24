# -*- coding: utf-8 -*-
"""100 只：最后的规则跟对照（G h₀×0.5 + 每 20 天 + 0.075、单独的 G h₀×0.25、0.05 带）按起息年拆：每年的平均和尾部平均（每个起息月前 200 本，去掉大行情 / 股灾的口径另画）。
2011、2012 年 = 两段留出集。只用已有的账，不新跑。→ outputs/report_etf236/final_byyear.png、final_byyear.csv
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.final_byyear_figs
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
from src import final_book317 as F317  # noqa: E402
from src import final_book336 as F336  # noqa: E402

OUT = ROOT / "outputs" / "report_etf236"
PARTS = ("h1315", "h1617", "early", "late")
RULES = {"final": ("最后的规则", "#e09f3e"), "E20": ("G h0×0.5 + 每 20 天 + 0.075", "#2a6f97"), "G0.25": ("单独的 G h0×0.25", "#6a4c93"), "band": ("只在最后交易日查的 0.05 带", "#b3261e")}


def _rows():
    cv = F315._cvar
    rows = []
    for part in PARTS:
        bk, wins = F311._books(part, 100)
        z = np.load(F317.OUT / f"book_{part}_100_b0.npz")
        D = {"final": (z["V"], z["Vx"]), "E20": bk["G×0.5 + E20 + 0.075"][1:3], "G0.25": bk["G×0.25（对照）"][1:3], "band": bk["最后交易日 0.05 带（对照）"][1:3]}
        yr = np.array([F315._year(w) for w in wins])
        for y in np.unique(yr):
            for r, (V, Vx) in D.items():
                v, vx = V[yr == y].ravel(), Vx[yr == y].ravel()
                rows.append(dict(year=int(y), part=part, rule=r, mean=v.mean(), cvar=cv(v), mean_x=vx.mean(), cvar_x=cv(vx), n_batches=int((yr == y).sum())))
    # 留出集
    for part, files in (("h12", {"final": F317.OUT / "hold_h12_100_final_0-200.npz", "E20": F317.OUT / "hold_h12_100_E20_0-200.npz", "G0.25": F317.OUT / "hold_h12_100_G0.25_0-200.npz", "band": F317.OUT / "hold_h12_100_band_0-200.npz"}),
                        ("h11", {"final": F336.OUT / "hold_h11_final100.npz", "E20": F336.OUT / "hold_h11_E20_100.npz", "G0.25": F336.OUT / "hold_h11_G025_100.npz", "band": F336.OUT / "hold_h11_band100.npz"})):
        for r, f in files.items():
            z = np.load(f)
            v, vx = z["V"].ravel(), z["Vx"].ravel()
            rows.append(dict(year=2012 if part == "h12" else 2011, part=part, rule=r, mean=v.mean(), cvar=cv(v), mean_x=vx.mean(), cvar_x=cv(vx), n_batches=z["V"].shape[0]))
    return pd.DataFrame(rows)


def main():
    _font()
    S = _rows()
    S.to_csv(OUT / "final_byyear.csv", index=False, encoding="utf-8-sig")
    yrs = sorted(S.year.unique())
    fig, axs = plt.subplots(2, 1, figsize=(14, 7.6), sharex=True)
    wd = 0.2
    for ax, col, ttl in ((axs[0], "mean", "每个起息年的平均多赚（bp / 份）"), (axs[1], "cvar", "每个起息年的尾部平均（最差 5% 账的平均，bp / 份；含大行情）")):
        for k, (r, (lab, c)) in enumerate(RULES.items()):
            T = S[S.rule == r].set_index("year")
            ys = [T.loc[y, col] if y in T.index else np.nan for y in yrs]
            ys = [float(np.mean(v)) if hasattr(v, "__len__") else v for v in ys]
            ax.bar(np.arange(len(yrs)) + (k - 1.5) * wd, ys, width=wd * 0.92, color=c, label=lab)
        ax.axhline(0, color="#555555", lw=0.6)
        ax.set_title(ttl, fontsize=9.5)
        ax.grid(axis="y", color="#eef0f3", lw=0.6)
    axs[1].set_xticks(np.arange(len(yrs)))
    axs[1].set_xticklabels([f"{y}\n（留出）" if y in (2011, 2012) else str(y) for y in yrs], fontsize=8)
    axs[0].legend(fontsize=8, ncol=4, loc="upper left")
    fig.suptitle("100 只：按起息年拆（2013–2025 = 四段，各起息月前 200 本；2011、2012 = 两段留出集）", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "final_byyear.png", dpi=160)
    print("saved")
    P = S.pivot_table(index="year", columns="rule", values=["mean", "cvar"]).round(1)
    print(P.to_string())


if __name__ == "__main__":
    main()
