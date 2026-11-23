"""第 18 步的诊断（2026-11-02，看完第 18 步结果后加的，只用来解释，不作候选）：
"市场风险高时收紧"拆成两半——只把上限 5% → 2.5%（带宽不变），只把 Zakamouline γ1000 → γ3000（上限不变）。

python -m src.p3 run src.p3_step18b step18b && python -m src.p3 sumrec step18b
"""
import numpy as np

from .backtest import Rule
from .p3 import COND_F
from .p3_step14 import call_vw_zb_elig
from .p3_step18 import features, specs as s18  # noqa: F401  （features 供框架调用）


def mk(cap_hi, band_hi):
    def prep(p, F):
        call_vw_zb_elig(p, F)
        hi = F["M_hi"].fillna(0.0).values > 0
        g = "3000" if band_hi else "1000"
        for c in ("zc", "zh"):
            p[f"{c}_s"] = np.where(hi, p[f"{c}{g}"].values, p[f"{c}1000"].values)
        p["cap_s"] = np.where(hi, cap_hi, 1.0)
    return prep


def specs():
    r = Rule("zks", kind="ww", gamma_ra=1000, tilt_col="zc_s", hw_col="zh_s", risk_limit=0.05, cap_col="cap_s", **COND_F)
    return s18()[:1] + [("诊断：市场风险高时只收上限（2.5%）", "call", r, mk(0.5, False)),
                        ("诊断：市场风险高时只收带宽（γ3000）", "call", r, mk(1.0, True))]
