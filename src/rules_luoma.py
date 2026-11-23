"""第 151a 步：复现 Luoma 2010（Lund 硕士论文）附录 B，检查规则实现（研究日志第 151a 步）。

python -m src.rules_luoma run      # → outputs/stocks/grid711/final/rules/luoma_{ours,paper,compare}.csv
设定照论文第 4.1 节：GBM S0 = 100、μ = 4%、σ = 30%，r = 4%，126 天，卖出平值看涨，手续费 1%，每天看一次。
规则照式 (16)–(19)：BS 定期、delta 容忍带（调回 delta）、股价容忍带、固定带宽（调到带边）、可变带宽（Whalley–Wilmott 1997）。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .p3 import OUTD

OUT = OUTD.parent / "final" / "rules"
PDF_TXT = None
S0, K, SIG, MU, R, NDAY, DT, KC = 100.0, 100.0, 0.30, 0.04, 0.04, 126, 1 / 252, 0.01
NPATH = 20000
GRIDS = {
    "Black-Scholes": np.arange(1, 51),
    "Delta Tolerance": np.round(np.arange(1, 51) * 0.01, 4),
    "Asset Tolerance": np.linspace(0.005, 0.1, 50),
    "Fixed Bandwidth Delta": np.round(np.arange(1, 51) * 0.01, 4),
    "Variable Bandwidth Delta": np.linspace(0.005, 20, 50),
}


def bs(S, tau):
    tau = np.maximum(tau, 1e-10)
    d1 = (np.log(S / K) + (R + 0.5 * SIG ** 2) * tau) / (SIG * np.sqrt(tau))
    price = S * norm.cdf(d1) - K * np.exp(-R * tau) * norm.cdf(d1 - SIG * np.sqrt(tau))
    return price, norm.cdf(d1), norm.pdf(d1) / (S * SIG * np.sqrt(tau))


def paths(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((NPATH, NDAY))
    lr = (MU - 0.5 * SIG ** 2) * DT + SIG * np.sqrt(DT) * z
    return S0 * np.exp(np.concatenate([np.zeros((NPATH, 1)), np.cumsum(lr, 1)], 1))


def hedge(S, rule, par, settle="value"):
    """卖出看涨的对冲误差（折现到 t0）。settle = value：到期按持仓市值减行权支付（论文原话）；delivery：实物交割，补足 / 卖掉股票也收 1%。"""
    c0, d0, _ = bs(S0, NDAY * DT)
    q = np.full(len(S), d0)
    cash = c0 - q * S0 - KC * q * S0
    s_last = np.full(len(S), S0)
    growth = np.exp(R * DT)
    for t in range(1, NDAY):
        cash = cash * growth
        St = S[:, t]
        tau = (NDAY - t) * DT
        _, dl, gm = bs(St, tau)
        if rule == "Black-Scholes":
            new = dl if t % int(par) == 0 else q
        elif rule == "Delta Tolerance":
            new = np.where(np.abs(q - dl) > par, dl, q)
        elif rule == "Asset Tolerance":
            hit = np.abs(St / s_last - 1) > par
            new = np.where(hit, dl, q)
            s_last = np.where(hit, St, s_last)
        elif rule == "Fixed Bandwidth Delta":
            new = np.clip(q, dl - par, dl + par)
        else:
            h = (1.5 * np.exp(-R * tau) * KC * St * gm ** 2 / par) ** (1 / 3)
            new = np.clip(q, dl - h, dl + h)
        tr = new - q
        cash = cash - tr * St - KC * np.abs(tr) * St
        q = new
    cash = cash * growth
    ST = S[:, -1]
    pay = np.maximum(ST - K, 0)
    if settle == "value":
        v = cash + q * ST - pay
    else:
        target = (ST > K).astype(float)                     # 行权：交 1 股收 K；不行权：卖掉持股
        tr = target - q
        v = cash - tr * ST - KC * np.abs(tr) * ST + np.where(ST > K, K, 0.0)
    return v * np.exp(-R * NDAY * DT)


def paper_table():
    """附录 B（论文第 32–33 页）：每种规则 50 行，均值、标准差、95% VaR。"""
    import pypdf
    r = pypdf.PdfReader(str(Path(__file__).resolve().parents[1] / "docs" / "papers" / "Luoma_2010_Option_Hedging_TC_Lund_MSc_Thesis.pdf"))
    rows = []
    for page, names in ((31, ["Black-Scholes", "Leland", "Delta Tolerance"]), (32, ["Asset Tolerance", "Fixed Bandwidth Delta", "Variable Bandwidth Delta"])):
        for line in (r.pages[page].extract_text() or "").splitlines():
            nums = re.findall(r"-?\d+(?:,\d+)?", line)
            if len(nums) == 12:
                v = [float(x.replace(",", ".")) for x in nums]
                for j, nm in enumerate(names):
                    rows.append(dict(rule=nm, idx=int(v[4 * j]), mean=v[4 * j + 1], sd=v[4 * j + 2], var95=v[4 * j + 3]))
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    print("BS 价（论文 9.39044048）:", round(float(bs(S0, NDAY * DT)[0]), 8))
    S = paths()
    rows = []
    for settle in ("value", "delivery"):
        for rule, grid in GRIDS.items():
            for i, par in enumerate(grid, 1):
                v = hedge(S, rule, par, settle)
                rows.append(dict(settle=settle, rule=rule, idx=i, par=par, mean=v.mean(), sd=v.std(), var95=-np.quantile(v, 0.05)))
    O = pd.DataFrame(rows)
    O.to_csv(OUT / "luoma_ours.csv", index=False)
    P = paper_table()
    P.to_csv(OUT / "luoma_paper.csv", index=False)
    M = O.merge(P, on=["rule", "idx"], suffixes=("", "_paper"))
    M["z_mean"] = (M["mean"] - M["mean_paper"]) / (M["sd_paper"] / np.sqrt(1000))
    M["sd_ratio"] = M["sd"] / M["sd_paper"]
    M["ok"] = (M.z_mean.abs() <= 3) & ((M.sd_ratio - 1).abs() <= 0.10)
    M.to_csv(OUT / "luoma_compare.csv", index=False)
    pd.set_option("display.width", 200)
    print(M.groupby(["settle", "rule"]).agg(过的点=("ok", "sum"), z均值中位数=("z_mean", "median"), 标准差比中位数=("sd_ratio", "median")).round(3).to_string())
    for rule in GRIDS:
        x = M[(M.settle == "value") & (M.rule == rule) & M.idx.isin([1, 5, 10, 25, 50])]
        print(rule, x[["idx", "par", "mean", "mean_paper", "sd", "sd_paper"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
