"""第三阶段第 1 步：新成本口径 + ST 改正后的基线（2026-11-02）。
把已知的候选和现任规则放在一起比：call 的 Zakamouline / WW 带 + 强收条件、部分调整 + 强收条件；
雪球的部分调整（拆单）+ 强收 + 涨跌停推迟、WW 带 + 条件。

python -m src.p3 run src.p3_base base && python -m src.p3 sum base
"""
from dataclasses import replace

from .backtest import Rule
from .p3 import COND_F, COND_S

CAP = 0.05


def zak(g, **kw):
    return Rule(f"zk{g}", kind="ww", gamma_ra=g, tilt_col=f"zc{g}", hw_col=f"zh{g}", **kw)


def specs():
    c = [("Zakamouline γ300 + 上限 5% + 强收", "call", zak(300, risk_limit=CAP, **COND_F), None),
         ("Zakamouline γ1000 + 上限 5% + 强收", "call", zak(1000, risk_limit=CAP, **COND_F), None),
         ("Zakamouline γ300（不加条件）", "call", zak(300), None),
         ("WW γ300 + 上限 5% + 强收", "call", Rule("ww300c", kind="ww", gamma_ra=300, risk_limit=CAP, **COND_F), None),
         ("部分调整 50% + 上限 5% + 强收", "call", Rule("p50c", kind="partial", adj=0.5, risk_limit=CAP, **COND_F), None),
         ("部分调整 75% + 上限 5% + 强收", "call", Rule("p75c", kind="partial", adj=0.75, risk_limit=CAP, **COND_F), None),
         ("部分调整 50%（不加条件）", "call", Rule("p50", kind="partial", adj=0.5), None)]
    s = [("部分调整 50%（不加条件）", "snowball", Rule("p50", kind="partial", adj=0.5), None),
         ("部分调整 50% + 上限 5%", "snowball", Rule("p50k", kind="partial", adj=0.5, risk_limit=CAP), None),
         ("部分调整 50% + 上限 5% + 强收 + 涨跌停推迟", "snowball", Rule("p50cs", kind="partial", adj=0.5, risk_limit=CAP, freeze_col="fz", **COND_S), None),
         ("部分调整 75% + 上限 5% + 强收 + 涨跌停推迟", "snowball", Rule("p75cs", kind="partial", adj=0.75, risk_limit=CAP, freeze_col="fz", **COND_S), None),
         ("最终规则（不推迟）", "snowball", Rule("ww30cs", kind="ww", gamma_ra=30, risk_limit=CAP, **COND_S), None),
         ("WW γ30 + 上限 5%（不加条件）", "snowball", Rule("ww30", kind="ww", gamma_ra=30, risk_limit=CAP), None),
         ("WW γ100 + 上限 5% + 强收 + 涨跌停推迟", "snowball", Rule("ww100cs", kind="ww", gamma_ra=100, risk_limit=CAP, freeze_col="fz", **COND_S), None)]
    return c + s
