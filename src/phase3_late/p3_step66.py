"""第 66 步（诊断）：整本账上的 R、48c、48d（卖出雪球，不续作；2026-11-04，见 docs/第三阶段_研究日志.md）。
python -m src.p3_step66 run [进程数]
python -m src.p3_step66 sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule
from .data import blended_hv
from . import stock_pipeline as P
from .p3 import OUTD
from . import report_snowball as RS
from . import p3_step55 as S55
from . import p3_step60 as S60
from . import p3_step64 as S64
from . import p3_step65 as S65

SPECS = [s for s in S65.SPECS if s[0] != S65.G12]


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    parts = []
    for kind, dates in (("其余月份", S60.issue_dates(close, vol, rr)), ("2016–2017", S64._issue(close, vol, rr, 22))):
        for mth, t0 in dates.items():
            p, Fe, e, end = RS._contract_path(close, vol, F, t0)
            sl = slice(1, min(len(p), e + 1))
            for nm, rule, prep in SPECS:
                p["dir"] = Fe["dir_snowball"].fillna(0.0).values
                if prep is not None:
                    prep(p, Fe)
                b = run_rule(p, rule, C.IMPACT_LAM)
                parts.append(pd.DataFrame(dict(kind=kind, window=mth, rule=nm, date=p.index[sl], pnl=b.pnl.values[sl] * 1e4, n=0.0)))
            parts.append(pd.DataFrame(dict(kind=[kind], window=[mth], rule=["_count"], date=[p.index[0]], pnl=[0.0], n=[1.0])))
    if not parts:
        return None
    return pd.concat(parts).groupby(["kind", "window", "rule", "date"])[["pnl", "n"]].sum()


def run(procs=12):
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    agg = None
    with Pool(procs, initializer=S55._init) as pool:
        for a in pool.imap_unordered(process, codes, chunksize=2):
            if a is not None:
                agg = a if agg is None else agg.add(a, fill_value=0.0)
    agg.reset_index().to_parquet(OUTD / "step66_daily.parquet")
    print("rows", len(agg))


def summ():
    a = pd.read_parquet(OUTD / "step66_daily.parquet")
    n = a[a.rule == "_count"].groupby(["kind", "window"]).n.sum()
    a = a[a.rule != "_count"].copy()
    a["pw"] = a.pnl / a.set_index(["kind", "window"]).index.map(n).values
    pd.set_option("display.width", 220)
    for kind in ("其余月份", "2016–2017"):
        y = a[a.kind == kind].pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
        cum = y.cumsum()
        st = pd.DataFrame({"合计": y.sum(), "日标准差": y.std(), "最大回撤": (cum - cum.cummax()).min(),
                           "最差 1% 日均": y.apply(lambda s: np.sort(s.values)[: max(1, len(s) // 100)].mean())})
        print(f"== 整本账：{kind}（每批等权，所有批次加在一起，bp / 份）"); print(st.round(1).to_string())
        print("逐年合计"); print(y.groupby(y.index.year).sum().round(1).T.to_string())
        st.to_csv(OUTD / f"step66_book_{kind}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
