"""call 专项第 29 步：24a 涨跌停潮不追的相邻参数（2026-11-02，事先定）。

python -m src.p3 run src.p3_step29 step29 && python -m src.p3 sum step29
"""
import numpy as np
import pandas as pd

from .final_rules import RULES
from .p3_step3 import first
from .p3_step24 import features as f24
from .p3_step16 import _waves


def features(code, close, amount, F):
    out = f24(code, close, amount, F)
    idx = close.index
    ww = _waves(code).reindex(idx)
    sg, lim = F["sg"].values, F["lim"].values
    sm = np.nan_to_num(np.where(sg > 0, ww.mkt_up.values, ww.mkt_dn.values))
    si = np.nan_to_num(np.where(sg > 0, ww.ind_up.values, ww.ind_dn.values))
    base = (lim == 0) & (sg != 0)
    for nm, cond in (("w5", (si >= 0.05) | (sm >= 0.05)), ("w20", (si >= 0.20) | (sm >= 0.20)), ("wind", si >= 0.10), ("wsys", sm >= 0.10)):
        out[nm] = pd.Series(np.where(base & cond, -sg, 0.0), index=idx)
    return out


def mk(col):
    def prep(p, F):
        p["dir"] = first(p["dir"].values, F[col].fillna(0.0).values)
    return prep


def specs():
    inc = RULES["call"][2]
    return [("现任 + 涨跌停潮不追（门槛 5%）", "call", inc, mk("w5")), ("现任 + 涨跌停潮不追（门槛 20%）", "call", inc, mk("w20")),
            ("现任 + 只用行业涨跌停潮", "call", inc, mk("wind")), ("现任 + 只用系统性涨跌停", "call", inc, mk("wsys"))]
