"""第三阶段第 17 步：涨跌停潮放进卖出雪球（2026-11-02，事先定，见 docs/第三阶段_研究日志.md）。
雪球推荐规则 + 涨跌停潮日（第 16 步的条件：同行业 ≥10% 同向涨跌停或全市场 ≥10% 同向涨跌停、本股没有，仅两融标的）逆势那笔调到目标。

python -m src.p3 run src.p3_step17 step17 && python -m src.p3 sumrec step17
"""
from .backtest import Rule
from .p3 import COND_S
from .p3_step3 import first, sb_zb
from .p3_step10 import mk as adapt
from .p3_step11 import ad_zb
from .p3_step16 import features  # noqa: F401  （features 供框架调用）


def sb_wave(p, F):
    adapt(6)(p, F)
    sb_zb(p, F)
    p["dir"] = first(p["dir"].values, F["wave_elig"].fillna(0.0).values)


def specs():
    s = Rule("ad6z", kind="partial", adj_col="adj_t", risk_limit=0.10, freeze_col="fz", **COND_S)
    return [("自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板", "snowball", s, ad_zb(6)),
            ("推荐雪球 + 涨跌停潮（仅两融标的）", "snowball", s, sb_wave)]
