"""第 107 步：雪球的对照——BS delta 减常数（−4%、−2%），跟局部波动比（见 docs/第三阶段_研究日志.md）。

合约、规则、样本同第 82 步；对冲目标：BS / 局部波动 / BS − 4% / BS − 2%（delta 单位，截在 2 倍上限以内）。
python -m src.p3_step107 run [进程数]
python -m src.p3_step107 sum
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
from . import p3_lv as L
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step64 as S64
from . import p3_step74 as S74
from . import p3_step82 as S82
from . import report_snowball as RS
from .p3_timing import transform

BS, LV, M4, M2 = S82.BS, S82.LV, "BS − 4%", "BS − 2%"
P4, P2 = "局部波动 + 4%", "局部波动 + 2%"                    # 第 108 步
VOLK = [("BS × 0.9", "bs", 0.9), ("局部波动 × 0.9", "lv", 0.9), ("BS × 1.1", "bs", 1.1), ("局部波动 × 1.1", "lv", 1.1)]   # 第 110 步


KGRID = [("BS × 0.8", "bs", 0.8), ("BS × 0.85", "bs", 0.85), ("BS × 0.9", "bs", 0.9), ("BS × 0.95", "bs", 0.95)]   # 第 111 步


def _tg_for(tag):
    if tag == "step107":
        return [BS, LV, M4, M2]
    if tag == "step108":
        return [BS, LV, P4, P2]
    if tag == "step111":
        return [BS, LV] + [n for n, _, _ in KGRID]
    if tag == "step114":
        return [BS, LV]
    return [BS, LV] + [n for n, _, _ in VOLK]


def _scaled(p, e, tab, k):
    q = p.q_target.values.copy()
    x, d, ki, vol, cp, s0 = (p[c].values for c in ("x", "d", "ki", "vol", "coupon", "s0"))
    for t in range(min(e, len(p))):
        tag = "post" if ki[t] else "pre"
        dl = tab.lookup(f"{tag}_delta", vol[t] * k, int(min(d[t], 251)), x[t], cp[t])
        q[t] = float(np.clip(dl, -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
    return q
TARGETS = [BS, LV, M4, M2]
TAG = "step107"
_TG_FN = None


def _shift(p, e, c):
    q = p.q_target.values.copy()
    s0 = p.s0.values
    n = min(e, len(p))
    q[:n] = np.clip(q[:n] * s0[:n] - c, -C.DELTA_CAP, C.DELTA_CAP) / s0[:n]
    return q


def _init(tag="step107"):
    global TAG, TARGETS
    TAG = tag
    TARGETS = _tg_for(tag)
    S55._init()
    S82._T["lv"] = L.LVTable()


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RS._features(code, close, amount), code, close, amount, "none")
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
        scen = S74.SCEN[:1]
    rows = []
    for kd, w, t0 in jobs:
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        q_tab = p.q_target.values.copy()
        if _TG_FN is not None:                                  # 第 116 步：外部给对冲目标
            tg = _TG_FN(p, e, q_tab)
            q_lv = None
        else:
            q_lv = S82.lv_targets(p, e)
        if _TG_FN is not None:
            pass
        elif TAG == "step107":
            tg = {BS: q_tab, LV: q_lv, M4: _shift(p, e, 0.04), M2: _shift(p, e, 0.02)}
        elif TAG == "step114":
            tg = {BS: q_tab, LV: q_lv}
        elif TAG in ("step110", "step111"):
            tabs = {"bs": P._G["tables"]["snowball"], "lv": S82._T["lv"]}
            tg = {BS: q_tab, LV: q_lv}
            for n_, m_, k_ in (VOLK if TAG == "step110" else KGRID):
                tg[n_] = _scaled(p, e, tabs[m_], k_)
        else:
            p["q_target"] = q_lv
            tg = {BS: q_tab, LV: q_lv, P4: _shift(p, e, -0.04), P2: _shift(p, e, -0.02)}
            p["q_target"] = q_tab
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


def run(procs=6, tag="step107"):
    global TAG, TARGETS
    TAG = tag
    TARGETS = _tg_for(tag)
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()] + [(c, "711", "新样本") for c in main]
    if tag == "step114":
        jobs = [(c, "另外249", "新样本") for c in RS.holdout_codes()]
    rows = []
    with Pool(procs, initializer=_init, initargs=(tag,)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 300 == 0:
                print("job", i, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / f"{TAG}_contracts.parquet")
    print("contracts", len(d))


def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


def updown():
    d = pd.read_parquet(OUTD / f"{TAG}_contracts.parquet")
    d = d[d.hedger.str.startswith("48c")]
    bm = d[d.target == BS].groupby(["sample", "kind", "window"]).own.mean().rename("bown")
    d = d.join(bm, on=["sample", "kind", "window"])
    rows = []
    for t in [x for x in TARGETS if x != BS]:
        for lab, m in (("下跌批次", d.bown < 0), ("上涨批次", d.bown >= 0)):
            b = d[m & (d.target == BS)].set_index(["sample", "kind", "code", "window"]).pnl
            h = d[m & (d.target == t)].set_index(["sample", "kind", "code", "window"]).pnl.reindex(b.index)
            rows.append(dict(目标=t, 批次=lab, 份数=len(b), sd差=h.std() - b.std(), 尾部差=_cvar(h) - _cvar(b), 均值差=(h - b).mean()))
    print(pd.DataFrame(rows).round(1).to_string(index=False))


def _sum(tag):
    global TAG, TARGETS
    TAG = tag
    TARGETS = _tg_for(tag)
    S74.summ(tag)
    updown()


if __name__ == "__main__":
    tag = sys.argv[3] if len(sys.argv) > 3 else "step107"
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 6, tag), "sum": lambda: _sum(tag)}[sys.argv[1]]()
