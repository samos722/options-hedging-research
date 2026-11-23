"""第三阶段第 12 步：卖出 call 的炸板只用在当月两融标的上（2026-11-02，事先定）。
依据：炸板放进 call 伤尾部的合约集中在不是两融标的的妖股上（监管口径检验）；个股场外期权按规定只能做两融标的，名单每月事先公布。
规则：推荐规则（Zakamouline γ1000 + 强收 + VWAP 并集）+ 炸板（成交额 ≥1 亿）；炸板只在当天所属月份的融资标的名单里的股票上用。

python -m src.p3 run src.p3_step12 step12 && python -m src.p3 sum step12
"""
import glob

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .p3 import COND_F
from .p3_base import zak
from .p3_step3 import first, call_vw_union
from . import p3_step9 as S9

_ML = None


def _lists():
    global _ML
    if _ML is None:
        L = {}
        for f in sorted(glob.glob(str(DATA_DIR / "margin_underlying_sz" / "*.csv"))):
            d = pd.read_csv(f, dtype={"证券代码": str})
            L[pd.Timestamp(f[-12:-4])] = set(d.loc[d["融资标的"] == "Y", "证券代码"])
        _ML = L
    return _ML


def features(code, close, amount, F):
    out = S9.features(code, close, amount, F)
    L = _lists()
    keys = sorted(L)
    months = pd.Series([pd.Timestamp(k) for k in keys], index=[(k.year, k.month) for k in keys])
    elig = np.array([code in L[months[(t.year, t.month)]] if (t.year, t.month) in months.index else False for t in close.index])
    out["zb_g1_elig"] = pd.Series(np.where(elig, out["zb_g1"].values, 0.0), index=close.index)
    return out


def call_vw_zb_elig(p, F):
    p["dir"] = first(p["dir"].values, F["dir_vw_call"].fillna(0.0).values, F["zb_g1_elig"].fillna(0.0).values)


def specs():
    z = zak(1000, risk_limit=0.05, **COND_F)
    return [("Zakamouline γ1000 + 强收 + VWAP 并集", "call", z, call_vw_union),
            ("Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）", "call", z, call_vw_zb_elig)]
