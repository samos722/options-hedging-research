"""第三阶段第 9 步：组合与相邻参数（2026-11-02）。事先定：
call：Zakamouline γ1000 + 强收 + VWAP 并集（第 6 步最好）再叠加雪球上通过的炸板护栏版（看第 5b 步）；γ2000 同样组合。
雪球：部分调整 50% + 上限 10% + 强收 + 涨跌停推迟（第 6 步通过）+ 炸板；相邻参数：拆单比例 30% / 70%，上限 7.5% / 15%（风险限额菜单，不用来挑）。

python -m src.p3 run src.p3_step9 step9 && python -m src.p3 sum step9
"""
from .backtest import Rule
from .p3 import COND_F, COND_S
from .p3_base import zak
from .p3_step3 import features as f3, call_vw_union, sb_zb, first
from . import p3_step5b as S5


def features(code, close, amount, F):
    out = f3(code, close, amount, F)
    out.update({k: v for k, v in S5.features(code, close, amount, F).items() if k.startswith(("zb_", "rl_"))})
    return out


def call_vw_zbg(p, F):
    p["dir"] = first(p["dir"].values, F["dir_vw_call"].fillna(0.0).values, F["zb_g1"].fillna(0.0).values)


def sp(adj, cap, zb=False):
    return Rule(f"p{adj}c{cap}", kind="partial", adj=adj, risk_limit=cap, freeze_col="fz", **COND_S), (sb_zb if zb else None)


def specs():
    c = [("Zakamouline γ1000 + 强收 + VWAP 并集", "call", zak(1000, risk_limit=0.05, **COND_F), call_vw_union),
         ("Zakamouline γ2000 + 强收 + VWAP 并集", "call", zak(2000, risk_limit=0.05, **COND_F), call_vw_union),
         ("Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（成交额 ≥1 亿）", "call", zak(1000, risk_limit=0.05, **COND_F), call_vw_zbg)]
    s = []
    for nm, adj, cap, zb in (("部分调整 50% + 上限 10% + 强收 + 涨跌停推迟", 0.5, 0.10, False),
                             ("部分调整 50% + 上限 10% + 强收 + 涨跌停推迟 + 炸板", 0.5, 0.10, True),
                             ("部分调整 30% + 上限 10% + 强收 + 涨跌停推迟（相邻）", 0.3, 0.10, False),
                             ("部分调整 70% + 上限 10% + 强收 + 涨跌停推迟（相邻）", 0.7, 0.10, False),
                             ("部分调整 50% + 上限 7.5% + 强收 + 涨跌停推迟（限额菜单）", 0.5, 0.075, False),
                             ("部分调整 50% + 上限 15% + 强收 + 涨跌停推迟（限额菜单）", 0.5, 0.15, False)):
        r, prep = sp(adj, cap, zb)
        s.append((nm, "snowball", r, prep))
    return c + s
