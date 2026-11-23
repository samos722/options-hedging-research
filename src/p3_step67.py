"""第 67 步（诊断）：卖出 call 的整本账，新样本和 2016–2017（2026-11-04，见 docs/第三阶段_研究日志.md）。
python -m src.p3_step67 run [进程数]
python -m src.p3_step67 sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import stock_pipeline as P
from .backtest import run_rule, impact_rate
from .data import blended_hv
from .p3 import OUTD, LAM_AVG, zak_cols
from . import report_call as RC
from . import p3_step61 as S61

SETS = {"其余月份": S61.MONTHS, "2016–2017": [f"{y}-{m:02d}" for y in (2016, 2017) for m in range(1, 13)]}


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RC._features(code, close, amount)
    idx = close.index
    parts = []
    for kind, months in SETS.items():
        for mth in months:
            y, m = int(mth[:4]), int(mth[5:])
            start = pd.Timestamp(y, m, 1)
            widx = idx[(idx >= start) & (idx < start + pd.DateOffset(years=1))]
            if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
            if len(widx) < 200:
                continue
            Fw = {k: v.reindex(widx) for k, v in F.items()}
            p = RC._path(code, close, vol, widx, Fw)
            pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
            lam_x = LAM_AVG + impact_rate(0.02 * C.IMPACT["notional"] / np.maximum(p.adv.values, 1e6), p.sd_daily.values)
            zak_cols(p, lam_x)
            for name, rule in S61.SPECS[:3]:
                p["dir"] = Fw["dir_call"].fillna(0.0).values
                b = run_rule(p, rule, C.IMPACT_LAM)
                parts.append(pd.DataFrame(dict(kind=kind, window=mth, rule=name, date=p.index[1:], pnl=(b.pnl.values + pi)[1:] * 1e4, n=0.0)))
            parts.append(pd.DataFrame(dict(kind=[kind], window=[mth], rule=["_count"], date=[p.index[0]], pnl=[0.0], n=[1.0])))
    if not parts:
        return None
    return pd.concat(parts).groupby(["kind", "window", "rule", "date"])[["pnl", "n"]].sum()


def _init():
    from . import p3
    p3._initw()


def run(procs=12):
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    agg = None
    with Pool(procs, initializer=_init) as pool:
        for a in pool.imap_unordered(process, codes, chunksize=2):
            if a is not None:
                agg = a if agg is None else agg.add(a, fill_value=0.0)
    agg.reset_index().to_parquet(OUTD / "step67_daily.parquet")
    print("rows", len(agg))


def summ():
    a = pd.read_parquet(OUTD / "step67_daily.parquet")
    n = a[a.rule == "_count"].groupby(["kind", "window"]).n.sum()
    a = a[a.rule != "_count"].copy()
    a["pw"] = a.pnl / a.set_index(["kind", "window"]).index.map(n).values
    pd.set_option("display.width", 220)
    for kind in SETS:
        y = a[a.kind == kind].pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
        cum = y.cumsum()
        st = pd.DataFrame({"合计": y.sum(), "日标准差": y.std(), "最大回撤": (cum - cum.cummax()).min(),
                           "最差 1% 日均": y.apply(lambda s: np.sort(s.values)[: max(1, len(s) // 100)].mean())})
        print(f"== call 整本账：{kind}（每批等权，所有批次加在一起，bp / 份·年）"); print(st.round(1).to_string())
        print("逐年合计"); print(y.groupby(y.index.year).sum().round(1).T.to_string())
        st.to_csv(OUTD / f"step67_book_{kind}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 12), "sum": summ}[sys.argv[1]]()
