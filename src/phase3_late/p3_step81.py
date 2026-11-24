"""第 81 步：局部波动下重比雪球的规则（见 docs/第三阶段_研究日志.md）。

同样的合约、同样的引擎（按手取整、涨跌停），BS 表和局部波动表各跑一遍；所有规则加 7 天上限、信号全关。
python -m src.p3_step81 run [进程数]
python -m src.p3_step81 sum
"""
import sys
from dataclasses import replace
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
from . import report_snowball as RS
from .p3_timing import transform

KEY = ["每日对冲", RS.R_NAME, RS.C48, RS.D48]
SPECS = []
for name, fam, rule, prep, key in RS.SPECS:
    r2 = rule if rule.kind == "every_k" else replace(rule, name=rule.name + "_m7", max_days=7)
    SPECS.append((name, fam, r2, prep, name in KEY))
SCEN = S55.SCEN
_TAB = {}


def _init():
    from .p3_lv import LVTable
    S55._init()
    _TAB["bs"] = P._G["tables"]["snowball"]
    _TAB["lv"] = LVTable()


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
        scen, specs = SCEN[:1], [s for s in SPECS if s[4]]
    else:
        jobs = []
        for w, widx in _windows(close, sample, kind).items():
            widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
            if widx is not None:
                jobs.append((kind, w, widx[0]))
        scen = SCEN
        specs = SPECS if (sample == "711" and kind == "1 月起息") else [s for s in SPECS if s[4]]
    rows = []
    for model in ("bs", "lv"):
        P._G["tables"]["snowball"] = _TAB[model]
        for kd, w, t0 in jobs:
            p, Fe, e, end = RS._contract_path(close, vol, F, t0)
            S = p.S.values
            own = float(np.log(S[min(e, len(S) - 1)] / S[0]))
            for sc, lam, prm in scen:
                for name, fam, rule, prep, key in specs:
                    if prm is not None:
                        C.IMPACT.update(prm)
                    p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                    if prep is not None:
                        prep(p, Fe)
                    b = run_rule(p, rule, lam)
                    C.IMPACT.update(C.IMPACT_CAL)
                    rows.append(S55._row("snowball", sample, kd, code, w, sc, name, b.pnl.values, b, S, RS._fees_daily(b.q.values, S).sum(),
                                         e=e, end=end, life=int(e), model=model, family=fam, own=own, coupon0=float(p.coupon.values[0])))
    P._G["tables"]["snowball"] = _TAB["bs"]
    return rows


def run(procs=6):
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
    d.to_parquet(OUTD / "step81_contracts.parquet")
    print("contracts", len(d))


def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


def summ():
    from . import p3_step54 as S54
    d = pd.read_parquet(OUTD / "step81_contracts.parquet")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    # 1) 711 只 1 月起息、全部批次：每条规则（两个模型）相对每日对冲
    g = d[(d["sample"] == "711") & (d.kind == "1 月起息")]
    rows = []
    for (mdl, sc, r), h in g.groupby(["model", "scenario", "rule"]):
        b = g[(g.model == mdl) & (g.scenario == sc) & (g.rule == "每日对冲")].set_index(["code", "window"])
        hh = h.set_index(["code", "window"])
        gain = hh.pnl - b.pnl.reindex(hh.index)
        bw = gain.groupby(level="window").mean()
        rows.append(dict(model=mdl, scenario=sc, rule=r, cost=hh.cost.mean(), err=hh.err.mean(), cvar5=_cvar(hh.pnl), mean=hh.pnl.mean(),
                         gain=gain.mean(), saved=(b.cost.reindex(hh.index) - hh.cost).mean(), dcvar=_cvar(hh.pnl) - _cvar(b.pnl),
                         err_rel=(hh.err.mean() / b.err.mean() - 1) * 100, pos=f"{int((bw > 0).sum())}/{len(bw)}"))
    T = pd.DataFrame(rows)
    for (mdl, sc), t in T.groupby(["model", "scenario"]):
        ns = t[~t.rule.str.contains("强收|炸板|VWAP")]
        fr = []
        for i, r in ns.iterrows():
            fr.append(not ((ns.cost <= r.cost) & (ns.err <= r.err) & ((ns.cost < r.cost) | (ns.err < r.err))).any())
        T.loc[ns.index, "frontier"] = fr
    T.to_csv(OUTD / "step81_grid.csv", index=False, encoding="utf-8-sig")
    print("== 711 只 1 月起息（全部批次）：相对每日对冲；frontier = 成本 vs 误差前沿")
    print(T.sort_values(["model", "scenario", "err"]).round(2).to_string(index=False))
    # 2) 检验批次的标准 A：48c 相对 R、48d 相对 48c、R 相对每日对冲
    out = []
    for mdl in ("bs", "lv"):
        q = d[(d.model == mdl) & d.kind.isin(["1 月起息", "7 月起息"])]
        for r, ref in ((RS.C48, RS.R_NAME), (RS.D48, RS.C48), (RS.R_NAME, "每日对冲"), (RS.C48, "每日对冲")):
            c = S54.criteria(q, [r], ref)
            c["model"], c["ref"] = mdl, ref
            out.append(c)
    c = pd.concat(out, ignore_index=True)
    c.to_csv(OUTD / "step81_criteria.csv", index=False, encoding="utf-8-sig")
    print("\n== 检验批次（2021 以后起息）")
    print(c[["model", "scenario", "sample", "kind", "rule", "ref", "vs", "lo", "win_pos", "d_cvar5", "err", "better"]].round(3).to_string(index=False))
    # 3) 其余月份、2016–2017
    rows = []
    for mdl in ("bs", "lv"):
        for kind in ("其余月份", "2016–2017"):
            q = d[(d.model == mdl) & (d.kind == kind) & (d.scenario == "主口径")]
            for r, ref in ((RS.C48, RS.R_NAME), (RS.D48, RS.C48), (RS.C48, "每日对冲")):
                rows.append(dict(model=mdl, kind=kind, rule=r, ref=ref, **S60._agg(S60._batch(q, r, ref))))
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "step81_fresh.csv", index=False, encoding="utf-8-sig")
    print("\n== 其余月份、2016–2017（主口径）"); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 6), "sum": summ}[sys.argv[1]]()
