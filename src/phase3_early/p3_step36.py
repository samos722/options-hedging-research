"""call 专项第 36 步：deep hedging 的特征消融和只管风险的目标，在引擎里评价（2026-11-03，事先定）。
两折同第二版：起息在 2023 年以前用 A 折，之后用 B 折；检验窗口 = 起息在 2021 年以后（汇总用 python -m src.p3_step27 sum step36）。

python -m src.p3_dl3 train 36a 36b 36c 36d 36e
python -m src.p3 run src.p3_step36 step36 && python -m src.p3_step27 sum step36
"""
from dataclasses import replace

from .final_rules import RULES
from .p3_dl2 import features, dl2_features  # noqa: F401
from .p3_step27 import mk as mk27
from .p3_step35 import mk, ab_fold

NAMES = {"36a": "36a 只看期权状态", "36b": "36b 期权状态 + 当天信息", "36c": "36c 去掉大盘", "36d": "36d 只管风险（19 个特征）",
         "36e": "36e 只管风险、只看期权状态"}


def specs():
    inc = RULES["call"][2]
    out = [("deep hedging M1（目标偏移）", "call", replace(inc, name="dl_m1", tilt_col="dl_tilt"), mk27("M1"))]
    return out + [(nm, "call", replace(inc, name=f"dl_{v}", tilt_col="dl_tilt"), mk(v, ab_fold)) for v, nm in NAMES.items()]
