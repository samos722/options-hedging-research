"""诊断（2026-11-04）：整本账上的风险—收益前沿。表 delta × γ_b = 100 / 300 / 1000 / 3000 / 10000（同 48c 其余设置），
看第 55 步的 55a（最小方差 delta·正态）在整本账上是不是在这条线上面。不续作，711 只 1 月起息，主口径，检验批次 2021 以后。
python -m src.p3_book_frontier
"""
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
from . import p3_dl4 as D4
from . import p3_step48 as S48
from . import report_snowball as RS
from . import p3_step55 as S55

GS = (100, 300, 1000, 3000, 10000)
WINS = S55.TEST[("711", "1 月起息")]


def one(args):
    code, sample, kind = args if isinstance(args, tuple) else (args, "711", "1 月起息")
    wins = S55.TEST[(sample, kind)]
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    F = RS._features(code, close, amount)
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if w not in wins:
            continue
        widx = RS._ok_window(w, widx, sample, kind, vol, close, rr)
        if widx is None:
            continue
        p, Fe, e, end = RS._contract_path(close, vol, F, widx[0])
        m = slice(1, min(len(p), e + 1))
        for g in GS:
            p["dir"] = Fe["dir_snowball"].fillna(0.0).values
            D4.rec_prep(p, Fe)
            rule = replace(S48.rule(1000), name=f"fb{g}", gamma_ra=float(g))
            b = run_rule(p, rule, C.IMPACT_LAM)
            out.append(pd.DataFrame(dict(code=code, window=w, rule=f"表 delta γ_b{g}", date=p.index[m], pnl=(b.pnl.values[m] * 1e4).astype("float32"))))
    return out


def main(sample="711", kind="1 月起息"):
    codes = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist() if sample == "711" else RS.holdout_codes()
    with Pool(12, initializer=S55._init) as pool:
        a = pd.concat([x for xs in pool.imap_unordered(one, [(c, sample, kind) for c in codes], chunksize=4) for x in xs], ignore_index=True)
    if (sample, kind) == ("711", "1 月起息"):
        b = pd.read_parquet(OUTD / "step55_daily.parquet")
        b = b[(b.structure == "snowball") & b.rule.str.startswith(("55a", "55b"))][["code", "window", "rule", "date", "pnl"]]
        a = pd.concat([a, b], ignore_index=True)
    n = a[a.rule == "表 delta γ_b1000"].groupby("window").code.nunique()
    a["pw"] = a.pnl / a.window.map(n)
    y = a.pivot_table(index="date", columns="rule", values="pw", aggfunc="sum").fillna(0.0)
    cum = y.cumsum()
    st = pd.DataFrame({"合计": y.sum(), "日标准差": y.std(), "最大回撤": (cum - cum.cummax()).min(),
                       "最差 1% 日均": y.apply(lambda s: np.sort(s.values)[: max(1, len(s) // 100)].mean())})
    pd.set_option("display.width", 200)
    print(f"整本账（{sample} · {kind}，每批等权，bp / 份；检验批次合计）"); print(st.round(2).to_string())
    st.to_csv(OUTD / f"book_frontier_{sample}_{kind.replace(' ', '')}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        main(sys.argv[1], sys.argv[2] + " " + sys.argv[3])
    else:
        main()
