"""诊断（2026-11-04，不改规则）：雪球 2 倍 delta cap 在哪些路径上赚、哪些路径上亏。
每日调到目标、不算成本、不管涨跌停时，cap 的损益 = Σ (clip(δ, ±2) − δ)_{t−1} · Δx_t（卖方，S0 = 1）。不续作口径，711 只 1 月起息 2018 起。
python -m src.p3_cap_diag
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .p3 import OUTD
from . import report_snowball as RS


def one(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    out = []
    for w, widx in _windows(close, "711", "1 月起息").items():
        if w in ("2016", "2017"):
            continue
        widx = RS._ok_window(w, widx, "711", "1 月起息", vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        dx = p.delta_x.values[:e]
        gap = np.clip(dx, -C.DELTA_CAP, C.DELTA_CAP) - dx
        dS = np.diff(p.S.values[:e + 1])
        cap_pnl = float((gap * dS).sum()) * 1e4
        kis = p.ki.values[:e + 1].astype(bool)
        near = bool((p.x.values[:e] < 0.85).any())
        out.append(dict(code=code, window=w, end=end, ki=bool(kis.any()), near85=near, cap_days=int((np.abs(dx) > C.DELTA_CAP).sum()),
                        cap_pnl=cap_pnl, max_delta=float(np.abs(dx).max()) if e > 0 else 0.0))
    return out


def main():
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(12, initializer=RS._init) as pool:
        d = pd.DataFrame([r for rr in pool.imap_unordered(one, codes, chunksize=4) for r in rr])
    d.to_parquet(OUTD / "cap_diag.parquet")
    c48 = pd.read_parquet(C.OUT_DIR / "report_snowball" / "contracts.parquet")
    c48 = c48[(c48.rule == RS.C48) & (c48.scenario == "主口径") & (c48["sample"] == "711") & (c48.kind == "1 月起息")][["code", "window", "pnl"]]
    d = d.merge(c48, on=["code", "window"], how="left")
    pd.set_option("display.width", 220)
    print("合约", len(d), "有 cap 生效的", int((d.cap_days > 0).sum()), "；cap 损益平均 %+.1fbp / 份" % d.cap_pnl.mean())
    d["type"] = np.select([d.ki, d.near85], ["敲入了", "跌到 85% 以下但没敲入"], "没跌到 85%")
    g = d.groupby(["type", "end"]).agg(n=("cap_pnl", "size"), cap_days=("cap_days", "mean"), cap_pnl=("cap_pnl", "mean"), pnl_48c=("pnl", "mean"))
    print(g.round(1).to_string())
    w = d.nsmallest(len(d) // 20, "pnl")
    print("48c 最差 5%% 的合约：cap 损益平均 %+.0fbp（全部 %+.1f）；其中 %d 份有 cap 生效" % (w.cap_pnl.mean(), d.cap_pnl.mean(), (w.cap_days > 0).sum()))


if __name__ == "__main__":
    main()
