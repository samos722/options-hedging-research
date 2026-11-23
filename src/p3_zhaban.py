"""第三阶段第 3 步：炸板（盘中触及涨跌停价、收盘没封住）次日往回走，叠加到对冲规则上（2026-11-02）。
第 2 步的面板回归：对齐次日 −0.23σ（t −3.3），t+2 −0.28σ，9/9 年，2016–2017 同号。
  卖出 call：炸板日顺势那笔不追（同强收日，守 5% 上限）；卖出雪球：炸板日逆势那笔调到目标。不加其他条件。

python -m src.p3 run src.p3_zhaban zhaban && python -m src.p3 sum zhaban
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import Rule
from .final_rules import RULES
from . import limits
from .p3 import COND_F
from .p3_base import zak

EPS = 1e-6


def features(code, close, amount, F):
    L = limits.limit_prices(code)
    if L is None:
        return {"touch": pd.Series(0.0, index=close.index)}
    L = L.reindex(close.index)
    lim = L.lim.fillna(0).values
    up_t = (lim == 0) & (L.high.values >= L.up.values - EPS)
    dn_t = (lim == 0) & (L.low.values <= L.dn.values + EPS)
    t = np.where(up_t & ~dn_t, 1.0, np.where(dn_t & ~up_t, -1.0, 0.0))
    return {"touch": pd.Series(t, index=close.index)}


def add_zb(p, F):
    p["dir"] = np.where(p["dir"].values != 0, p["dir"].values, -F["touch"].fillna(0.0).values)


def only_zb(p, F):
    p["dir"] = -F["touch"].fillna(0.0).values


def specs():
    fin_c = RULES["call"][2]
    fin_s = replace(RULES["snowball"][2], freeze_col="fz")
    return [("最终规则 + 炸板不追", "call", fin_c, add_zb),
            ("Zakamouline γ300 + 上限 5% + 强收", "call", zak(300, risk_limit=0.05, **COND_F), None),
            ("Zakamouline γ300 + 上限 5% + 强收 + 炸板", "call", zak(300, risk_limit=0.05, **COND_F), add_zb),
            ("诊断：只用炸板（每日对冲 + 炸板不追）", "call", fin_c, only_zb),
            ("最终规则 + 涨跌停推迟 + 炸板调到目标", "snowball", fin_s, add_zb),
            ("诊断：只用炸板（WW γ30 + 上限 5% + 涨跌停推迟 + 炸板）", "snowball", fin_s, only_zb)]
