"""第 63 步：不续作口径下 48c 去掉强收 / 炸板条件（卖出雪球；2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。
新样本 = 第 60 步的其余 10 个起息月份（80 批）；另报原来三组的检验批次。
python -m src.p3_step63 run [进程数]
python -m src.p3_step63 sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule
from .call_compare import _windows
from .data import blended_hv
from . import stock_pipeline as P
from .p3 import OUTD
from .p3_step10 import mk
from .p3_step3 import sb_zb
from . import p3_step48 as S48
from . import report_snowball as RS
from . import p3_step55 as S55
from . import p3_step60 as S60

C48 = RS.C48
NA, NZB, NSC = "63a 48c 去掉强收和炸板", "对照：48c 只去掉炸板", "对照：48c 只去掉强收"
SCEN = S55.SCEN


def _prep(name, p, Fe):
    strong = Fe["dir_snowball"].fillna(0.0).values
    mk(6)(p, None)
    if name == C48:
        p["dir"] = strong
        sb_zb(p, Fe)
    elif name == NA:
        p["dir"] = 0.0
    elif name == NZB:
        p["dir"] = strong
    else:
        p["dir"] = 0.0
        sb_zb(p, Fe)


def _contracts(code, close, vol, rr, sample, kind):
    if kind == "其余月份":
        return list(S60.issue_dates(close, vol, rr).items())
    out = []
    for w, widx in _windows(close, sample, kind).items():
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is not None and w in S55.TEST[(sample, kind)]:
            out.append((w, widx[0]))
    return out


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    rows = []
    for w, t0 in _contracts(code, close, vol, rr, sample, kind):
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        S = p.S.values
        for sc, lam, prm in SCEN:
            for nm in (C48, NA, NZB, NSC):
                if prm is not None:
                    C.IMPACT.update(prm)
                _prep(nm, p, Fe)
                b = run_rule(p, S48.rule(1000), lam)
                C.IMPACT.update(C.IMPACT_CAL)
                rows.append(S55._row("snowball", sample, kind, code, w, sc, nm, b.pnl.values, b, S, RS._fees_daily(b.q.values, S).sum(), e=e, end=end, life=int(e)))
    return rows


def run(procs=12):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "其余月份") for c in main] + [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()]
    with Pool(procs, initializer=S55._init) as pool:
        rows = [r for rr in pool.imap_unordered(process, jobs, chunksize=2) for r in rr]
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step63_contracts.parquet")
    print("rows", len(d))


def summ():
    from .p3_step60 import _batch, _agg
    d = pd.read_parquet(OUTD / "step63_contracts.parquet")
    pd.set_option("display.width", 250)
    rows = []
    for (smp, kd), g in d.groupby(["sample", "kind"]):
        for sc in [s[0] for s in SCEN]:
            q = g[g.scenario == sc]
            for nm in (NA, NZB, NSC):
                a = _agg(_batch(q, nm, C48))
                rows.append(dict(sample=smp, kind=kd, scenario=sc, rule=nm, **a))
    t = pd.DataFrame(rows)
    fresh = t[t.kind == "其余月份"]
    for nm in (NA,):
        h = fresh[fresh.rule == nm]
        ok = bool((h.vs >= -0.5).all() and (h.d_cvar5 >= -3).all() and (h.err <= 0.005).all())
        print(f"== 事先定的标准（新样本，两种口径都要满足）：{nm} → {'过' if ok else '不过'}")
    t.to_csv(OUTD / "step63_summary.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))
    q = d[(d.kind == "其余月份") & (d.scenario == "主口径")]
    wm = _batch(q, NA, C48)
    wm["year"] = wm.window.str[:4]
    print("63a 相对 48c，新样本按起息年份（主口径）"); print(wm.groupby("year")[["gain", "dcvar5", "err_rel", "trades_rel"]].mean().round(3).T.to_string())


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
