"""call 专项第 26 步：现任 + 涨跌停潮不追 + 上涨趋势提前对冲（看完第 24 步后定）。

python -m src.p3 run src.p3_step26 step26 && python -m src.p3 sum step26
"""
from dataclasses import replace

from .final_rules import RULES
from .p3_step24 import features, wave, trend  # noqa: F401


def both(p, F):
    wave("wave_all")(p, F)
    trend(5, 0.1, True)(p, F)


def both_elig(p, F):
    wave("wave_elig")(p, F)
    trend(5, 0.1, True)(p, F)


def specs():
    inc = RULES["call"][2]
    tilted = replace(inc, name="inc_tilt", tilt_col="tilt_x")
    return [("现任 + 涨跌停潮不追 + 上涨趋势提前对冲", "call", tilted, both),
            ("现任 + 涨跌停潮不追（仅两融）+ 上涨趋势提前对冲", "call", tilted, both_elig)]
