"""第 62 步（诊断）：在没用过的起息月份上看带宽的单份合约尾部和整本账风险（卖出雪球，不续作；2026-11-04，见 docs/第三阶段_研究日志.md）。

起息日同第 60 步（2018-02 到 2025-12 每月，去掉 1 月 / 7 月）；表 delta × γ_b = 100 / 300 / 1000（= 48c）/ 3000，其余同 48c。
整本账 = 每月一批、每批按份数等权，所有批次加在一起（每天 = Σ_批次 当天还在的合约损益之和 / 该批份数）。
python -m src.p3_step62 run [进程数]
python -m src.p3_step62 sum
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
from .p3 import OUTD
from . import p3_dl4 as D4
from . import p3_step48 as S48
from . import report_snowball as RS
from . import p3_step55 as S55
from . import p3_step60 as S60

GS = (100, 300, 1000, 3000)
NAME = {g: (RS.C48 if g == 1000 else f"表 delta + 手续费带 γ_b{g}") for g in GS}
SPECS = [("每日对冲", Rule("daily"), None)] + [(NAME[g], replace(S48.rule(1000), name=f"fb{g}", gamma_ra=float(g)), D4.rec_prep) for g in GS]
SCEN = S55.SCEN


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return [], None
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    rows, daily = [], []
    for mth, t0 in S60.issue_dates(close, vol, rr).items():
        p, Fe, e, end = RS._contract_path(close, vol, F, t0)
        S = p.S.values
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
                rows.append(S55._row("snowball", "711", "其余月份", code, mth, sc, nm, pb, b, S, RS._fees_daily(b.q.values, S).sum(), e=e, end=end, life=int(e)))
                if sc == "主口径":
                    sl = slice(1, min(len(p), e + 1))
                    daily.append(pd.DataFrame(dict(window=mth, rule=nm, date=p.index[sl], pnl=pb[sl] * 1e4)))
    agg = pd.concat(daily).groupby(["window", "rule", "date"]).pnl.sum() if daily else None
    return rows, agg


def run(procs=12):
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    rows, agg = [], None
    with Pool(procs, initializer=S55._init) as pool:
        for r, a in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
            if a is not None:
                agg = a if agg is None else agg.add(a, fill_value=0.0)
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / "step62_contracts.parquet")
    agg.rename("pnl").reset_index().to_parquet(OUTD / "step62_daily.parquet")
    print("contracts", len(d) // (len(SPECS) * len(SCEN)))


def summ():
    from .p3_step60 import _batch, _agg
    d = pd.read_parquet(OUTD / "step62_contracts.parquet")
    pd.set_option("display.width", 250)
    rows = []
    for sc in [s[0] for s in SCEN]:
        q = d[d.scenario == sc]
        for g in GS:
            if g == 1000:
                continue
            rows.append(dict(scenario=sc, rule=NAME[g], **_agg(_batch(q, NAME[g], RS.C48))))
    t = pd.DataFrame(rows)
    print("== 单份合约，相对 48c（80 批平均，bp / 份）"); print(t.round(3).to_string(index=False))
    a = pd.read_parquet(OUTD / "step62_daily.parquet")
    n = d[(d.rule == RS.C48) & (d.scenario == "主口径")].groupby("window").code.nunique()
    a["pw"] = a.pnl / a.window.map(n)
    y = a.pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
    cum = y.cumsum()
    st = pd.DataFrame({"合计": y.sum(), "日标准差": y.std(), "最大回撤": (cum - cum.cummax()).min(),
                       "最差 1% 日均": y.apply(lambda s: np.sort(s.values)[: max(1, len(s) // 100)].mean())})
    st["合计 / 日标准差"] = st["合计"] / st["日标准差"]
    print("== 整本账（80 批合在一起，每批等权；bp / 份）"); print(st.round(2).to_string())
    yr = y.groupby(y.index.year).agg(["sum", "std"])
    print("逐年合计"); print(y.groupby(y.index.year).sum().round(1).T.to_string())
    t.to_csv(OUTD / "step62_summary.csv", index=False, encoding="utf-8-sig")
    st.to_csv(OUTD / "step62_book.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
