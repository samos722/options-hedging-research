"""雪球专项第 42 步：拆单比例与上限的前沿（诊断，2026-11-03，见 docs/第三阶段_研究日志.md）。

python -m src.p3 run src.p3_step42 step42 && python -m src.p3_step42 sum
"""
import sys

from .backtest import Rule
from .p3 import COND_S
from .p3_step3 import sb_zb
from . import p3_dl4 as D4
from .p3_step41 import summ, BASE, mk as mk41
from .p3_dl4 import features  # noqa: F401  （features 供框架调用）
from dataclasses import replace


def specs():
    out = [(BASE, "snowball", D4.REC_RULE, D4.rec_prep),
           ("41c 拆单比例网络（+ 当天信息，均值 + 尾部）", "snowball", replace(D4.REC_RULE, name="dl_41c", adj_col="dl_a"), mk41("41c"))]
    for a in (0.0, 0.1, 0.3, 0.5):
        out.append((f"每天调 {a:.0%} + 上限 10% + 强收 + 涨跌停推迟 + 炸板", "snowball",
                    Rule(f"p{a}", kind="partial", adj=a, risk_limit=0.10, freeze_col="fz", **COND_S), sb_zb))
    for c in (0.05, 0.075):
        out.append((f"只守上限 {c:.1%} + 强收 + 涨跌停推迟 + 炸板", "snowball",
                    Rule(f"c{c}", kind="partial", adj=0.0, risk_limit=c, freeze_col="fz", **COND_S), sb_zb))
    return out


if __name__ == "__main__":
    {"sum": lambda: summ("step42")}[sys.argv[1]]()
