"""call 专项第 32 步：按上方跳空加 gamma 修正的对冲目标：目标 = δ(S·(1+κ))（2026-11-02）。

python -m src.p3 run src.p3_step32 step32 && python -m src.p3 sum step32
"""
from dataclasses import replace

import numpy as np

from . import config as C
from .final_rules import RULES
from .pricing import bs_call_greeks
from .p3_step24 import features  # noqa: F401

CAP = 0.05


def mk(kappa):
    def prep(p, F):
        x = p.S.values
        tau = np.maximum(C.CALL_T - p.t.values / C.DAYS, 1.0 / C.DAYS)
        d_up = bs_call_greeks(x * (1 + kappa), tau, p.vol.values)[1]
        p["tilt_x"] = np.clip(d_up - p.q_target.values, -CAP / x, CAP / x)
    return prep


def specs():
    inc = RULES["call"][2]
    r = replace(inc, name="inc_tilt", tilt_col="tilt_x")
    return [(f"现任 + 上方跳空修正（κ {k:.0%}）", "call", r, mk(k)) for k in (0.01, 0.02, 0.03)]
