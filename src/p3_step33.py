"""call 专项第 33 步：Hull–White（2017）最小方差 delta（2026-11-02，事先定，见 docs/第三阶段_研究日志.md）。
Δ_MV = Δ_BS + ν/(S√T)·(a + bΔ_BS + cΔ_BS²)；a、b、c 用 711 只 1 月起息 2016–2020 的逐日数据回归估计：
ΔV − Δ_BS·ΔS = Σ_k coef_k·(ν/√T)·(ΔS/S)·Δ_BS^k（不带截距）。2021 年以后为样本外。

python -m src.p3_step33 fit
python -m src.p3 run src.p3_step33 step33 && python -m src.p3 sum step33
"""
import json
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import stock_pipeline as P
from .backtest import option_path
from .call_compare import _windows
from .data import blended_hv
from .final_rules import RULES
from . import p3
from .p3_step24 import features  # noqa: F401

CAP = 0.05
FIT_WINS = ["2016", "2017", "2018", "2019", "2020"]


def _panel(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    out = []
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w not in FIT_WINS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        if len(widx) < 150 or (w not in ("2016", "2017") and rr.index.searchsorted(widx[0]) < 60):
            continue
        p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        S, V, D, nu = p.S.values, p.value.values, p.delta_x.values, p.vega.values
        tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
        dS, dV = np.diff(S), np.diff(V)
        base = nu[:-1] / np.sqrt(tau[:-1]) * dS / S[:-1]
        out.append(pd.DataFrame(dict(y=dV - D[:-1] * dS, x0=base, x1=base * D[:-1], x2=base * D[:-1] ** 2, ret=dS / S[:-1])))
    return pd.concat(out) if out else None


def fit():
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(12, initializer=p3._initw) as pool:
        d = pd.concat([x for x in pool.map(_panel, codes, chunksize=8) if x is not None], ignore_index=True)
    d = d[np.isfinite(d).all(1) & (d.ret.abs() < 0.25)]
    X = d[["x0", "x1", "x2"]].values
    coef, *_ = np.linalg.lstsq(X, d.y.values, rcond=None)
    res = d.y.values - X @ coef
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * res.var())
    r2 = 1 - res.var() / d.y.var()
    out = dict(a=coef[0], b=coef[1], c=coef[2], se=se.tolist(), n=len(d), r2_gain=r2)
    json.dump(out, open(p3.OUTD / "hw_mv_delta.json", "w"), indent=1)
    print(out)
    # 这组系数在中间 delta 时的修正量（每 1 单位 ν/(S√T)）
    for dl in (0.2, 0.5, 0.8):
        print("Δ_BS", dl, "a + bΔ + cΔ² =", round(coef[0] + coef[1] * dl + coef[2] * dl ** 2, 4))


_CF = None


def prep(p, F):
    global _CF
    if _CF is None:
        _CF = json.load(open(p3.OUTD / "hw_mv_delta.json"))
    x = p.S.values
    tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
    D = p.delta_x.values
    adj = p.vega.values / (x * np.sqrt(tau)) * (_CF["a"] + _CF["b"] * D + _CF["c"] * D ** 2)
    p["tilt_x"] = np.clip(adj, -CAP / x, CAP / x)


def specs():
    inc = RULES["call"][2]
    return [("现任 + Hull–White 最小方差 delta", "call", replace(inc, name="inc_mv", tilt_col="tilt_x"), prep)]


if __name__ == "__main__":
    {"fit": fit}[sys.argv[1]]()
