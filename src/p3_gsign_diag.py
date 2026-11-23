"""诊断：卖出雪球上卖方 short gamma 的日子占多少、48c 相对每日对冲的差有多少落在这些日子（不改规则，不计入试验次数）。
python -m src.p3_gsign_diag run [进程数]
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule
from .data import blended_hv
from . import stock_pipeline as P
from .p3 import OUTD
from . import p3_dl4 as D4
from . import p3_step48 as S48
from . import report_snowball as RS
from . import p3_step55 as S55

SPECS = [("每日对冲", Rule("daily"), None), ("48c", S48.rule(1000), D4.rec_prep)]


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    out = []
    for w, widx in RS._windows(close, "711", "1 月起息").items():
        widx = RS._ok_window(w, widx, "711", "1 月起息", vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        C.IMPACT.update(C.IMPACT_CAL)
        res = {}
        for nm, rule, prep in SPECS:
            p["dir"] = Fe["dir_snowball"].fillna(0.0).values
            if prep is not None:
                prep(p, Fe)
            res[nm] = run_rule(p, rule, C.IMPACT_LAM)
        S = p.S.values
        dS = np.r_[np.diff(S), 0.0]                       # t → t+1 的涨跌（t 收盘的持仓承担）
        gc = p.gamma_cash.values
        qd, qc = res["每日对冲"].q.values, res["48c"].q.values
        cd, cc = res["每日对冲"].cost.values, res["48c"].cost.values
        n = e + 1
        out.append(pd.DataFrame(dict(code=code, window=w, t=np.arange(n), x=p.x.values[:n], ki=p.ki.values[:n].astype(bool),
                                     gneg=gc[:n] < 0, gc=gc[:n] * S[:n] ** 2, expo=((qc - qd) * dS)[:n], dcost=(cc - cd)[:n],
                                     tr_c=res["48c"].traded.values[:n], ret=p.ret.values[:n])))
    return out


def run(procs=12):
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(procs, initializer=S55._init) as pool:
        parts = [r for rr in pool.imap_unordered(process, codes, chunksize=4) for r in rr]
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(OUTD / "gsign_diag.parquet")
    nc = d.groupby(["code", "window"]).ngroups
    print("合约", nc, "天", len(d))
    g = d.groupby("gneg").agg(days=("t", "size"), trades=("tr_c", "sum"), expo=("expo", "sum"), dcost=("dcost", "sum"))
    g["days_share"] = g.days / g.days.sum()
    g["expo_bp_per_contract"] = g.expo / nc * 1e4
    g["saved_cost_bp_per_contract"] = -g.dcost / nc * 1e4
    print(g.to_string())
    # short gamma 日子在哪：敲入与否、离敲出线多远
    d["xb"] = pd.cut(d.x, [0, 0.75, 0.85, 0.95, 1.0, 1.05, 10])
    h = d[d.gneg].groupby(["ki", "xb"], observed=True).agg(days=("t", "size"), expo=("expo", "sum"), dcost=("dcost", "sum"))
    h["expo_bp"] = h.expo / nc * 1e4
    h["saved_bp"] = -h.dcost / nc * 1e4
    print(h.drop(columns=["expo", "dcost"]).to_string())
    # 逐年
    y = d.groupby(["window", "gneg"]).apply(lambda q: pd.Series(dict(expo=q.expo.sum(), saved=-q.dcost.sum(), n=q.groupby("code").ngroups))).reset_index()
    y["expo_bp"], y["saved_bp"] = y.expo / y.n * 1e4, y.saved / y.n * 1e4
    print(y.pivot(index="window", columns="gneg", values=["expo_bp", "saved_bp"]).round(2).to_string())


if __name__ == "__main__":
    run(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
