"""第 57 步：雪球上的 Zakamouline 带（卖出雪球，不续作口径；2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。

57a 只换带宽：半宽 = 1.08 λ^0.31 σ^−0.25 (|Γ|/γ)^0.5 + λ/(γ S σ² τ)；57b 再把中心换成按 σ√(1 ∓ K) 查表的 delta。
γ = 1000，λ = 手续费两侧平均（万 4.5），其余照 48c。

python -m src.p3_step57 run [进程数]
python -m src.p3_step57 sum
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule
from .data import blended_hv
from . import stock_pipeline as P
from .call_compare import _windows
from .p3 import OUTD
from . import p3_dl4 as D4
from . import p3_step48 as S48
from . import report_snowball as RS
from . import p3_step55 as S55

G = 1000.0
LAM = (C.FEE_BUY + C.FEE_SELL) / 2
C48, SYM = RS.C48, S48.name(1000, True)
NA, NB = "57a Zakamouline 带宽 + 表 delta 中心", "57b Zakamouline 带宽 + 调整波动的 delta 中心"
SPECS = [("每日对冲", Rule("daily"), None), (C48, S48.rule(1000), D4.rec_prep), (SYM, S48.rule(1000, True), D4.rec_prep),
         (NA, replace(S48.rule(1000), name="zk57a", hw_col="zh57"), D4.rec_prep),
         (NB, replace(S48.rule(1000), name="zk57b", hw_col="zh57", tilt_col="zc57"), D4.rec_prep)]
SCEN = S55.SCEN
TEST = S55.TEST


def _sb_delta(tab, ki, vol, day, x, c):
    pre = "post" if ki else "pre"
    a = S55._lk(tab.t0, f"{pre}_delta", vol, day, np.array([x]))[0]
    b = S55._lk(tab.t1, f"{pre}_delta", vol, day, np.array([x]))[0]
    return a + c / tab.c_ref * (b - a)


def zak_cols(p, e, tab):
    n = len(p)
    x, d, ki, vol, cp, s0, gx = (p[c].values for c in ("x", "d", "ki", "vol", "coupon", "s0", "gamma_x"))
    S = p.S.values
    gc = p.gamma_cash.values
    hw = np.zeros(n)
    tilt = np.zeros(n)
    for t in range(min(e, n)):
        g = abs(gx[t]) / s0[t] ** 2
        sg = max(vol[t], 0.05)
        tau = max((C.SB_T * C.DAYS - d[t]) / C.DAYS, 1.0 / C.DAYS)
        hw[t] = 1.08 * LAM ** 0.31 / sg ** 0.25 * (g / G) ** 0.5 + LAM / (G * S[t] * sg ** 2 * tau)
        k = 6.85 * LAM ** 0.78 / sg ** 0.25 * (G * S[t] ** 2 * g) ** 0.15
        vm = sg * np.sqrt(max(1 - k, 0.25)) if gc[t] > 0 else sg * np.sqrt(1 + k)
        dm = _sb_delta(tab, bool(ki[t]), vm, int(d[t]), x[t], cp[t])
        tilt[t] = np.clip(dm, -C.DELTA_CAP, C.DELTA_CAP) / s0[t] - p.q_target.values[t]
    hw[e:] = hw[max(e - 1, 0)]
    p["zh57"] = hw
    p["zc57"] = tilt
    return k


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return [], []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    tab = P._G["tables"]["snowball"]
    rows, daily = [], []
    for w, widx in _windows(close, sample, kind).items():
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        zak_cols(p, e, tab)
        S = p.S.values
        ret = np.r_[0.0, S[1:] / S[:-1] - 1]
        extra = dict(zh=float(np.mean(p.zh57.values[:max(e, 1)] * S[:max(e, 1)])), zc=float(np.mean(p.zc57.values[:max(e, 1)] * S[:max(e, 1)])))
        for sc, lam, prm in SCEN:
            for nm, rule, prep in SPECS:
                if prm is not None:
                    C.IMPACT.update(prm)
                p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                if prep is not None:
                    prep(p, Fe)
                b = run_rule(p, rule, lam)
                C.IMPACT.update(C.IMPACT_CAL)
                pb = b.pnl.values
                rows.append(S55._row("snowball", sample, kind, code, w, sc, nm, pb, b, S, RS._fees_daily(b.q.values, S).sum(),
                                     e=e, end=end, life=int(e), **extra))
                if sc == "主口径" and sample == "711" and kind == "1 月起息" and w in TEST[("711", "1 月起息")] and nm in (C48, NA, NB):
                    m = slice(1, min(len(p), e + 1))
                    daily.append(pd.DataFrame(dict(structure="snowball", code=code, window=w, rule=nm, date=p.index[m], pnl=pb[m], ret=ret[m])))
    return rows, daily


def run(procs=12):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()]
    rows, daily = [], []
    with Pool(procs, initializer=S55._init) as pool:
        for i, (r, dl) in enumerate(pool.imap_unordered(process, jobs, chunksize=2)):
            rows += r
            daily += dl
            if i % 400 == 0:
                print("job", i, flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step57_contracts.parquet")
    dl = pd.concat(daily, ignore_index=True)
    dl["pnl"] = (dl.pnl * 1e4).astype("float32")
    dl["ret"] = dl.ret.astype("float32")
    dl.to_parquet(OUTD / "step57_daily.parquet")
    print("contracts", len(d), "daily", len(dl))


def summ():
    import statsmodels.api as sm
    from . import p3_step54 as S54
    from .p3_step37 import FAC
    d = pd.read_parquet(OUTD / "step57_contracts.parquet")
    pd.set_option("display.width", 260)
    one = d[(d.rule == C48) & (d.scenario == "主口径")]
    print("Zak 半宽 / 中心偏移的平均（% 名义本金，结束前）：", (one.zh * 100).mean().round(2), (one.zc * 100).mean().round(3))
    for ref in (C48, SYM):
        c = S54.criteria(d, [NA, NB] + ([SYM] if ref == C48 else []), ref)
        print("== 相对", ref, "（检验批次；bp / 份）")
        print(c[["scenario", "sample", "kind", "rule", "vs", "lo", "win_pos", "d_cvar5", "err", "trades", "d_cost", "better"]].round(3).to_string(index=False))
        if ref == C48:
            c.to_csv(OUTD / "step57_summary.csv", index=False, encoding="utf-8-sig")
    a = pd.read_parquet(OUTD / "step57_daily.parquet")
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    a["mkt"] = a.date.map(f["大盘"]) * 100
    a = a.dropna(subset=["mkt"])
    rows = []
    for r, h in a.groupby("rule"):
        g = h.date.factorize()[0]
        b1 = sm.OLS(h.pnl.astype(float), sm.add_constant(h.ret.astype(float) * 100)).fit(cov_type="cluster", cov_kwds={"groups": g})
        b2 = sm.OLS(h.pnl.astype(float), sm.add_constant(h.mkt)).fit(cov_type="cluster", cov_kwds={"groups": g})
        rows.append(dict(rule=r, sd=h.pnl.std(), beta_own=b1.params.iloc[1], t_own=b1.tvalues.iloc[1], beta_mkt=b2.params.iloc[1], t_mkt=b2.tvalues.iloc[1]))
    print("== 方向检查（2021 以后，711 只 1 月起息，主口径）")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    a["n"] = a.groupby(["window", "rule"]).code.transform("nunique")
    a["pw"] = a.pnl / a.n
    y = a.pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
    rel = []
    for r in (NA, NB):
        zz = pd.concat([(y[r] - y[C48]).rename("y"), f[FAC] * 100], axis=1, join="inner")
        o = sm.OLS(zz.y, sm.add_constant(zz[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
        rel.append(dict(rule=r, total=zz.y.sum(), t_total=zz.y.mean() / (zz.y.std() / np.sqrt(len(zz))), beta_mkt=o.params["大盘"], t_mkt=o.tvalues["大盘"], r2=o.rsquared))
    print("== 相对 48c 的逐日序列"); print(pd.DataFrame(rel).round(3).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUTD / "step57_direction.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
