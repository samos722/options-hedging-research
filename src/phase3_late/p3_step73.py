"""第 73 步：最多 7 天不对冲（带教 2026-11-05 第 6 条；2026-11-05，事先定，见 docs/第三阶段_研究日志.md）。

两份报告的关键规则（雪球 R、48c；call A、B）先查有没有"离上一次调仓 ≥ 7 天、离目标至少一手、当天还没调"的日子，
再加上限：引擎已有的 max_days（到第 k 天收盘还没调过就调到目标）。雪球 48c、call B 另加 5 天、3 天。

python -m src.p3_step73 run [进程数] [close|none]   # none = 强收 / VWAP / 炸板全关（同 p3_timing），只跑报告的三组
python -m src.p3_step73 sum [close|none]
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, Rule, impact_rate
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .final_rules import RULES
from .p3 import OUTD, zak_cols, COND_F, LAM_AVG, W18
from .p3_base import zak
from . import p3_dl4 as D4
from . import p3_step12 as S12
from . import p3_step48 as S48
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step64 as S64
from . import report_call as RC
from . import report_snowball as RS
from .p3_timing import transform

SCEN = S55.SCEN
R_NAME, C48 = RS.R_NAME, RS.C48
CA, CB = "现任：每日 + 强收不追", "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追"
KMIN = 7
VAR = "close"


def nm(base, k):
    return f"{base} + 最多 {k} 天"


SB_SPECS = [("每日对冲", Rule("daily"), None), (R_NAME, D4.REC_RULE, D4.rec_prep),
            (nm(R_NAME, 7), replace(D4.REC_RULE, name="rec_m7", max_days=7), D4.rec_prep),
            (C48, S48.rule(1000), D4.rec_prep)]
SB_SPECS += [(nm(C48, k), replace(S48.rule(1000), name=f"fb1000_m{k}", max_days=k), D4.rec_prep) for k in (7, 5, 3)]
RB = zak(1000, risk_limit=RC.CAP, **COND_F)
CALL_SPECS = [("每日对冲", Rule("daily"), None), (CA, RULES["call"][2], None),
              (nm(CA, 7), replace(RULES["call"][2], name="inc_m7", max_days=7), None), (CB, RB, S12.call_vw_zb_elig)]
CALL_SPECS += [(nm(CB, k), replace(RB, name=f"zak1000_m{k}", max_days=k), S12.call_vw_zb_elig) for k in (7, 5, 3)]
SB_FRESH = [s for s in SB_SPECS if s[0] != "每日对冲"]


def idle(b, qt, lot, lo, hi):
    """[lo, hi) 内"离上一次成交 ≥ 7 天、持仓离（按手取整后的）目标至少一手、当天没成交"的天数，这些天的 |净 delta|（名义本金 %），
    以及离目标时"离上一次成交"的最长天数。"""
    tr, q = b.traded.values, b.q.values
    n = len(q)
    tq = np.round(qt / lot) * lot if lot else qt
    off = np.abs(q - tq) > 1e-9
    age = np.zeros(n, int)
    last = 0
    for t in range(n):
        if tr[t]:
            last = t
        age[t] = t - last
    ix = np.arange(n)
    alive = (ix >= lo) & (ix < hi)
    m = alive & (age >= KMIN) & off & ~tr
    mx = int(age[alive & off].max()) if (alive & off).any() else 0
    return int(m.sum()), float(np.abs(b.net_delta.values[m]).mean() * 100) if m.any() else 0.0, mx


def process_sb(code, sample, kind):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RS._features(code, close, amount), code, close, amount, VAR)
    if kind == "新样本":
        sets = [("其余月份", S60.issue_dates(close, vol, rr)), ("2016–2017", S64._issue(close, vol, rr, 22))]
        jobs = [(kd, mth, t0) for kd, ds in sets for mth, t0 in ds.items()]
        scen, specs = SCEN[:1], SB_FRESH
    else:
        jobs = []
        for w, widx in _windows(close, sample, kind).items():
            widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
            if widx is not None:
                jobs.append((kind, w, widx[0]))
        scen, specs = SCEN, SB_SPECS
    rows = []
    for kd, w, t0 in jobs:
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        S = p.S.values
        lot = float(p.lot_q.iloc[0]) if "lot_q" in p else None
        for sc, lam, prm in scen:
            for name, rule, prep in specs:
                if prm is not None:
                    C.IMPACT.update(prm)
                p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                if prep is not None:
                    prep(p, Fe)
                b = run_rule(p, rule, lam)
                C.IMPACT.update(C.IMPACT_CAL)
                nb, gap, mx = idle(b, p.q_target.values, lot, 1, e)
                rows.append(S55._row("snowball", sample, kd, code, w, sc, name, b.pnl.values, b, S, RS._fees_daily(b.q.values, S).sum(),
                                     e=e, life=int(e), end=end, n_bind=nb, gap_bind=gap, max_age=mx))
    return rows


def process_call(code, sample, kind):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = transform(RC._features(code, close, amount), code, close, amount, VAR)
    rows = []
    for w, widx in _windows(close, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in ["2016", "2017"] + W18:
            continue
        if w in ("2016", "2017") and sample == "711" and kind == "1 月起息":
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 150 or close.index.searchsorted(widx[0]) < 20:
                continue
        else:
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
        Fw = {k: v.reindex(widx) for k, v in F.items()}
        p = RC._path(code, close, vol, widx, Fw)
        pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
        S = p.S.values
        lot = float(p.lot_q.iloc[0]) if "lot_q" in p else None
        for sc, lam, prm in SCEN:
            if prm is not None:
                C.IMPACT.update(prm)
            lam_x = LAM_AVG + (impact_rate(0.02 * C.IMPACT["notional"] / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
                               if prm is not None else 0.0)
            zak_cols(p, lam_x)
            for name, rule, prep in CALL_SPECS:
                p["dir"] = Fw["dir_call"].fillna(0.0).values
                if prep is not None:
                    prep(p, Fw)
                b = run_rule(p, rule, lam)
                pb = b.pnl.values + pi
                nb, gap, mx = idle(b, p.q_target.values, lot, 1, len(p))
                rows.append(S55._row("call", sample, kind, code, w, sc, name, pb, b, S, RC._fees(b.q.values, S),
                                     n_bind=nb, gap_bind=gap, max_age=mx))
            C.IMPACT.update(C.IMPACT_CAL)
    return rows


def _initv(var):
    global VAR
    VAR = var
    S55._init()


def _out(var):
    return OUTD / ("step73_contracts.parquet" if var == "close" else f"step73_{var}_contracts.parquet")


def process(args):
    code, sample, kind = args
    if kind == "新样本":
        return process_sb(code, sample, kind)
    return process_sb(code, sample, kind) + process_call(code, sample, kind)


def run(procs=4, var="close"):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()] + ([(c, "711", "新样本") for c in main] if var == "close" else [])
    rows = []
    with Pool(procs, initializer=_initv, initargs=(var,)) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            if i % 200 == 0:
                print("job", i, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(_out(var))
    print("contracts", len(d))


def summ(var="close"):
    from . import p3_step54 as S54
    d = pd.read_parquet(_out(var))
    tag = "" if var == "close" else f"_{var}"
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    main = d[d.scenario == "主口径"]
    # 诊断：原规则有多少"超过 7 天不动"
    rows = []
    for (st, smp, kd, r), h in main.groupby(["structure", "sample", "kind", "rule"]):
        if "最多" in r:
            continue
        rows.append(dict(structure=st, sample=smp, kind=kd, rule=r, n=len(h), share=(h.n_bind > 0).mean() * 100, days=h.n_bind.mean(),
                         days_if=h.n_bind[h.n_bind > 0].mean(), gap=h.gap_bind[h.n_bind > 0].mean(), max_age_med=h.max_age.median(),
                         max_age_p90=h.max_age.quantile(0.9)))
    dg = pd.DataFrame(rows)
    dg.to_csv(OUTD / f"step73_idle{tag}.csv", index=False, encoding="utf-8-sig")
    print("== 诊断（主口径，全部批次）：share = 有'≥ 7 天没调、离目标 ≥ 1 手'日子的合约占比 %；days = 每份平均天数；gap = 那些天的 |净 delta| %")
    print(dg.round(2).to_string(index=False))
    chk = main[main.rule.str.contains("最多")].groupby(["structure", "rule"]).n_bind.sum()
    print("== 加了上限以后仍然 ≥ 7 天没调的天数（应只来自涨跌停买卖不了）"); print(chk.to_string())
    out = []
    for st, pairs in (("snowball", [(nm(R_NAME, 7), R_NAME), (nm(C48, 7), C48), (nm(C48, 5), nm(C48, 7)), (nm(C48, 3), nm(C48, 7)),
                                    (C48, "每日对冲"), (nm(C48, 7), "每日对冲")]),
                      ("call", [(nm(CA, 7), CA), (nm(CB, 7), CB), (nm(CB, 5), nm(CB, 7)), (nm(CB, 3), nm(CB, 7)),
                                (CB, "每日对冲"), (nm(CB, 7), "每日对冲")])):
        for r, ref in pairs:
            c = S54.criteria(d[d.structure == st], [r], ref)
            c["structure"], c["ref"] = st, ref
            out.append(c)
    c = pd.concat(out, ignore_index=True)
    c.to_csv(OUTD / f"step73_summary{tag}.csv", index=False, encoding="utf-8-sig")
    print("== 检验批次（2021 以后起息；bp / 份）")
    print(c[["structure", "scenario", "sample", "kind", "rule", "ref", "vs", "lo", "win_pos", "d_cvar5", "err", "trades", "d_cost", "better"]]
          .round(3).to_string(index=False))
    if var != "close":
        return
    rows = []
    for kind in ("其余月份", "2016–2017"):
        q = main[(main.structure == "snowball") & (main.kind == kind)]
        for r, ref in ((nm(R_NAME, 7), R_NAME), (nm(C48, 7), C48), (nm(C48, 5), nm(C48, 7)), (nm(C48, 3), nm(C48, 7))):
            rows.append(dict(kind=kind, rule=r, ref=ref, **S60._agg(S60._batch(q, r, ref))))
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / f"step73_fresh{tag}.csv", index=False, encoding="utf-8-sig")
    print("== 雪球：没用来挑规则的样本（主口径；每批先算再平均）"); print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    v = sys.argv[3] if len(sys.argv) > 3 else "close"
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, v)
    else:
        summ(sys.argv[2] if len(sys.argv) > 2 else "close")
