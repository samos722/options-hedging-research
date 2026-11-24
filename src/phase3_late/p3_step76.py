"""第 76 步：Bates（Heston + 跳）对冲目标 vs BS（见 docs/第三阶段_研究日志.md）。

对冲目标：BS 表 delta / Bates ∂V/∂S / Bates 二次对冲 delta（表见 src/p3_bates.py）。
√θ（总）= blended HV，√v/√θ_d = 20 日 HV / blended HV（同第 74 步）。其余同第 74、75 步。

python -m src.p3_step76 run [进程数]
python -m src.p3_step76 sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .p3 import OUTD
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step64 as S64
from . import p3_step74 as S74
from . import report_snowball as RS
from .p3_timing import transform

BS, BD, BM = S74.BS, "Bates ∂V/∂S", "Bates 二次对冲"
TARGETS = [BS, BD, BM]
_T = {}


def _init():
    from .p3_bates import BatesTable
    S55._init()
    _T["b"] = BatesTable()


def bates_targets(p, e, hv20):
    q = p.q_target.values
    out = {BD: q.copy(), BM: q.copy()}
    x, d, ki, vol, cp, s0 = (p[c].values for c in ("x", "d", "ki", "vol", "coupon", "s0"))
    nd = len(_T["b"].t0["days"])
    for t in range(min(e, len(p))):
        r = hv20[t] / vol[t] if (np.isfinite(hv20[t]) and vol[t] > 0) else 1.0
        tag = "post" if ki[t] else "pre"
        day = int(min(d[t], nd - 1))
        for name, key in ((BD, "delta"), (BM, "mvdelta")):
            dl = _T["b"].lookup(f"{tag}_{key}", vol[t], day, r, x[t], cp[t])
            out[name][t] = float(np.clip(dl, -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
    return out


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RS._features(code, close, amount), code, close, amount, "none")
    hv20 = np.log(close).diff().rolling(20, min_periods=20).std() * np.sqrt(C.DAYS)
    if kind == "新样本":
        sets = [("其余月份", S60.issue_dates(close, vol, rr)), ("2016–2017", S64._issue(close, vol, rr, 22))]
        jobs = [(kd, mth, t0) for kd, ds in sets for mth, t0 in ds.items()]
        scen = S74.SCEN[:1]
    else:
        jobs = []
        for w, widx in _windows(close, sample, kind).items():
            widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
            if widx is not None:
                jobs.append((kind, w, widx[0]))
        scen = S74.SCEN
    rows = []
    for kd, w, t0 in jobs:
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        q_tab = p.q_target.values.copy()
        tg = {BS: q_tab}
        tg.update(bates_targets(p, e, hv20.reindex(p.index).values))
        S = p.S.values
        own = float(np.log(S[min(e, len(S) - 1)] / S[0]))
        for sc, lam, prm in scen:
            for tname in TARGETS:
                for hname, rule, prep in S74.HEDGERS:
                    if prm is not None:
                        C.IMPACT.update(prm)
                    p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                    if prep is not None:
                        prep(p, Fe)
                    p["q_target"] = tg[tname]
                    b = run_rule(p, rule, lam)
                    C.IMPACT.update(C.IMPACT_CAL)
                    rows.append(S55._row("snowball", sample, kd, code, w, sc, f"{tname} | {hname}", b.pnl.values, b, S,
                                         RS._fees_daily(b.q.values, S).sum(), e=e, end=end, life=int(e), target=tname, hedger=hname, own=own,
                                         q_mean=float(np.mean(tg[tname][:max(e, 1)] - q_tab[:max(e, 1)]) * 100)))
        p["q_target"] = q_tab
    return rows


def run(procs=8):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()] + [(c, "711", "新样本") for c in main]
    rows = []
    with Pool(procs, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 200 == 0:
                print("job", i, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step76_contracts.parquet")
    print("contracts", len(d))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        S74.summ("step76")
