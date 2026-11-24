"""第 56 步：最小方差 delta 的风险—收益前沿（卖出雪球，不续作口径；2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。

两种目标（表 delta / 最小方差 delta·经验，同 src/p3_step55）× 带宽 γ_b = 100 / 300 / 1000 / 3000（同第 48 步的手续费带）。
事先定的主选：最小方差 delta 四个带宽里，711 只 1 月起息 2018–2020、主口径下平均对冲误差相对 48c 最接近 0 的那个。

python -m src.p3_step56 run [进程数]
python -m src.p3_step56 sum
"""
import sys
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

GAMMAS = (100, 300, 1000, 3000)
SCEN = S55.SCEN
C48 = RS.C48


def name(g, mv):
    if not mv and g == 1000:
        return C48
    return f"{'最小方差 delta·经验' if mv else '表 delta'} + 手续费带 γ_b{g}"


SPECS = [("每日对冲", Rule("daily"), None, False)]
SPECS += [(name(g, mv), S48.rule(g), D4.rec_prep, mv) for mv in (False, True) for g in GAMMAS]
MV_NAMES = [name(g, True) for g in GAMMAS]
TEST = S55.TEST


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return [], []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    z = S55.zhist(close)
    F = RS._features(code, close, amount)
    tab = P._G["tables"]["snowball"]
    rows, daily = [], []
    keep = {C48} | set(MV_NAMES)
    for w, widx in _windows(close, sample, kind).items():
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        q_mv = S55.mv_targets_sb(p, e, code, z, tab, kinds=("emp",))["emp"]
        q_tab = p.q_target.values.copy()
        S = p.S.values
        ret = np.r_[0.0, S[1:] / S[:-1] - 1]
        for sc, lam, prm in SCEN:
            for nm, rule, prep, mv in SPECS:
                if prm is not None:
                    C.IMPACT.update(prm)
                p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                if prep is not None:
                    prep(p, Fe)
                p["q_target"] = q_mv if mv else q_tab
                b = run_rule(p, rule, lam)
                C.IMPACT.update(C.IMPACT_CAL)
                pb = b.pnl.values
                rows.append(S55._row("snowball", sample, kind, code, w, sc, nm, pb, b, S, RS._fees_daily(b.q.values, S).sum(),
                                     e=e, end=end, life=int(e)))
                if sc == "主口径" and sample == "711" and kind == "1 月起息" and w in TEST[("711", "1 月起息")] and nm in keep:
                    m = slice(1, min(len(p), e + 1))
                    daily.append(pd.DataFrame(dict(structure="snowball", code=code, window=w, rule=nm, date=p.index[m], pnl=pb[m], ret=ret[m])))
        p["q_target"] = q_tab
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
            if i % 200 == 0:
                print("job", i, flush=True)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step56_contracts.parquet")
    dl = pd.concat(daily, ignore_index=True)
    dl["pnl"] = (dl.pnl * 1e4).astype("float32")
    dl["ret"] = dl.ret.astype("float32")
    dl.to_parquet(OUTD / "step56_daily.parquet")
    print("contracts", len(d), "daily", len(dl))


def pick(d):
    q = d[(d["sample"] == "711") & (d.kind == "1 月起息") & (d.scenario == "主口径") & d.window.isin(["2018", "2019", "2020"])]
    b = q[q.rule == C48].set_index(["code", "window"]).err
    out = {}
    for r in MV_NAMES:
        h = q[q.rule == r].set_index(["code", "window"]).err
        out[r] = (h.groupby(level="window").mean() / b.groupby(level="window").mean() - 1).mean()
    return out


def summ():
    import statsmodels.api as sm
    from . import p3_step54 as S54
    from .p3_step37 import FAC
    d = pd.read_parquet(OUTD / "step56_contracts.parquet")
    pd.set_option("display.width", 260)
    pk = pick(d)
    main = min(pk, key=lambda r: abs(pk[r]))
    print("== 事先定的主选（2018–2020 对冲误差相对 48c）：", {k: round(v, 4) for k, v in pk.items()}, "→", main)
    rules = [r for r, *_ in SPECS if r not in ("每日对冲", C48)]
    c = S54.criteria(d, rules, C48)
    c.to_csv(OUTD / "step56_summary.csv", index=False, encoding="utf-8-sig")
    print("== 相对 48c（检验批次 = 2021 以后起息；bp / 份）")
    print(c[["scenario", "sample", "kind", "rule", "vs", "lo", "win_pos", "d_cvar5", "err", "trades", "d_cost", "better"]].round(3).to_string(index=False))
    # 前沿：相对每日对冲的均值、误差、尾部（检验批次，主口径）
    v = S54.criteria(d, [r for r, *_ in SPECS if r != "每日对冲"], "每日对冲")
    v = v[v.scenario == "主口径"]
    print("== 前沿（相对每日对冲；检验批次，主口径）")
    print(v.pivot_table(index="rule", columns=["sample", "kind"], values=["vs", "err", "d_cvar5"]).round(3).to_string())
    # 方向检查
    a = pd.read_parquet(OUTD / "step56_daily.parquet")
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    a["mkt"] = a.date.map(f["大盘"]) * 100
    a = a.dropna(subset=["mkt"])
    rows = []
    for r, h in a.groupby("rule"):
        g = h.date.factorize()[0]
        b1 = sm.OLS(h.pnl.astype(float), sm.add_constant(h.ret.astype(float) * 100)).fit(cov_type="cluster", cov_kwds={"groups": g})
        b2 = sm.OLS(h.pnl.astype(float), sm.add_constant(h.mkt)).fit(cov_type="cluster", cov_kwds={"groups": g})
        rows.append(dict(rule=r, sd=h.pnl.std(), beta_own=b1.params.iloc[1], t_own=b1.tvalues.iloc[1], beta_mkt=b2.params.iloc[1], t_mkt=b2.tvalues.iloc[1]))
    bt = pd.DataFrame(rows)
    print("== 方向检查（2021 以后，711 只 1 月起息，主口径；对冲后逐日损益 bp / 份 对 涨跌 %）")
    print(bt.round(3).to_string(index=False))
    a["n"] = a.groupby(["window", "rule"]).code.transform("nunique")
    a["pw"] = a.pnl / a.n
    y = a.pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
    rel = []
    for r in MV_NAMES:
        zz = pd.concat([(y[r] - y[C48]).rename("y"), f[FAC] * 100], axis=1, join="inner")
        o = sm.OLS(zz.y, sm.add_constant(zz[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
        yy = zz.y
        rel.append(dict(rule=r, total=yy.sum(), t_total=yy.mean() / (yy.std() / np.sqrt(len(yy))), beta_mkt=o.params["大盘"],
                        t_mkt=o.tvalues["大盘"], r2=o.rsquared, alpha_t=o.tvalues["const"], **{"t_" + k: o.tvalues[k] for k in FAC[1:]}))
    rel = pd.DataFrame(rel)
    print("== 相对 48c 的逐日序列（合计 bp / 份；四因子，HAC 20）")
    print(rel.round(3).to_string(index=False))
    print("逐年（bp / 份）")
    print(pd.DataFrame({r: (y[r] - y[C48]) for r in MV_NAMES}).groupby(y.index.year).sum().T.round(2).to_string())
    bt.to_csv(OUTD / "step56_direction.csv", index=False, encoding="utf-8-sig")
    rel.to_csv(OUTD / "factor_attr_s56.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
