"""第 214a 步（Cont–Vuletić 2025 的 LASSO 带）写进两份每 30 分钟主报告的那一页用的数（11-19 用户："放进报告"）。
report/build_sb30b.py、report/build_call30c.py 各 import 一次，只读文件、不重算回测；这里的断言保证页上的数跟第 214a 步的输出一致。
数据：p3/final_lasso214/{judge,select,updown,width}_{prod}.csv、eval/table_{prod}_late.csv；参照行读 p3/final_intraday178b/judge_{prod}.csv。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
L214 = P3 / "final_lasso214"
FAM = "LASSO 带（Cont–Vuletić）"
ALPHAS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
VERS = ("收盘", "盘中")                      # 第 214a 步的版本名；报告里写"只在收盘""每 30 分钟"
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
REF = {"sb": {"WW γ100｜盘中": "WW γ100｜每 30 分钟", "WW γ1000｜收盘": "WW γ1000｜收盘", "每 30 分钟调到 delta｜盘中": "每 30 分钟调到 delta｜每 30 分钟"},
       "call": {"WW γ1000｜盘中": "WW γ1000｜每 30 分钟", "WW γ1000｜收盘": "WW γ1000｜收盘", "每 30 分钟调到 delta｜盘中": "每 30 分钟调到 delta｜每 30 分钟"}}


def _v4(s):
    return [float(x) for x in str(s).split()]


def rule(a, v):
    return f"{FAM} α{a:g}｜{v}"


def data(prod, FR, daily):
    """FR = 报告自己的结果表（index = 报告里的规则名，列 gain / err / crit1 / crit2），daily = 报告里每日对冲的规则名。"""
    J = pd.read_csv(L214 / f"judge_{prod}.csv").set_index("rule")
    S = pd.read_csv(L214 / f"select_{prod}.csv").set_index("rule")
    U = pd.read_csv(L214 / f"updown_{prod}.csv")
    W = pd.read_csv(L214 / f"width_{prod}.csv")
    T = pd.read_csv(L214 / "eval" / f"table_{prod}_late.csv")
    T = T[(T["sample"].astype(str) == "711") & (T.kind == "1 月起息")].set_index("rule")
    R = pd.read_csv(P3 / "final_intraday178b" / f"judge_{prod}.csv").set_index("rule")
    base = T.loc["每日 delta｜收盘"]
    assert abs(base.sd - FR.loc[daily].err) < 0.01                                   # 第 214a 步的基准 = 报告的每日对冲
    assert len(J) == len(S) == 20 and all(rule(a, v) in J.index and rule(a, v) in S.index for a in ALPHAS for v in VERS)
    sel = {}
    for v in VERS:
        s_ = S[S.version == v]
        assert int(s_.selected.sum()) == 1 and not bool(s_.edge.any())               # 选出的 α 不在网格边上
        r_ = s_[s_.selected].index[0]
        assert s_.d_score_early.idxmax() == r_                                       # 早期样本得分最高的那个
        assert bool(J.loc[r_].selected)
        sel[v] = float(s_.loc[r_].alpha)
    grid = []
    for a in ALPHAS:
        row = dict(alpha=a)
        for v in VERS:
            r_ = rule(a, v)
            x, t_ = J.loc[r_], T.loc[r_]
            d4 = _v4(x.d_score)
            sc = (t_["mean"] - 1.5 * t_.sd) - (base["mean"] - 1.5 * base.sd)           # 711 只 1 月起息的得分差，从 table 重算
            assert abs(sc - d4[0]) < 0.06, (r_, sc, d4[0])
            k = ("c" if v == "收盘" else "i") + f"{a:g}"
            row[v] = dict(early=float(S.loc[r_].d_score_early), d4=d4, d711=float(x.d_score_711), lo=float(W[k].min()), hi=float(W[k].max()),
                          both=bool(x.crit1_score) and bool(x.crit2_direction))
        grid.append(row)
    out = {}
    for v in VERS:
        r_ = rule(sel[v], v)
        x, t_ = J.loc[r_], T.loc[r_]
        u_ = U[U.rule == r_].set_index("half")
        k = ("c" if v == "收盘" else "i") + f"{sel[v]:g}"
        sl, sb = _v4(x.slope), _v4(x.slope_base)
        c2 = all(abs(a_) <= abs(b_) + 1e-9 for a_, b_ in zip(sl, sb))
        assert c2 == bool(x.crit2_direction)
        out[v] = dict(rule=r_, alpha=sel[v], d4=_v4(x.d_score), d711=float(x.d_score_711), m711=float(x.d_mean_711), s711=float(x.d_sd_711),
                      cv711=float(x.d_cvar5_711), c1=bool(x.crit1_score), c2=bool(x.crit2_direction),
                      gain=float(t_["mean"] - base["mean"]), err=float(t_.sd), cost=float(t_.cost), cost_base=float(base.cost), trades=float(t_.trade_days),
                      up=float(u_.loc["上涨"].d_mean), dn=float(u_.loc["下跌"].d_mean), n_up=int(u_.loc["上涨"].n), n_dn=int(u_.loc["下跌"].n),
                      slope=sl, slope_base=sb, bad_slope=[G4[i] for i, (a_, b_) in enumerate(zip(sl, sb)) if abs(a_) > abs(b_) + 1e-9],
                      lo=float(W[k].min()), hi=float(W[k].max()), ww100=(float(W.ww100_median_pct.min()), float(W.ww100_median_pct.max())))
        assert abs(out[v]["gain"] - _v4(x.d_mean)[0]) < 0.06
    ref = {}
    for k_, rr in REF[prod].items():
        x = R.loc[k_]
        assert abs(_v4(x.d_score)[0] - FR.loc[rr].score_d) < 0.06, (k_, x.d_score, FR.loc[rr].score_d)      # 第 178b 步 = 报告结果表
        ref[rr] = dict(d4=_v4(x.d_score), d711=float(x.d_score_711), gain=float(FR.loc[rr].gain), err=float(FR.loc[rr].err),
                       c1=bool(x.crit1_score), c2=bool(x.crit2_direction))
    return dict(grid=grid, sel=out, ref=ref, base_err=float(base.sd), base_cost=float(base.cost), base_trades=float(base.trade_days))


def wfmt(lo, hi):
    """半宽中位数的范围（% 名义本金）：两段早期样本数据集上各一个中位数。"""
    f = lambda x: f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 10 else f"{x:.0f}")
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}～{f(hi)}"
