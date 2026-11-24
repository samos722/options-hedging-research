# -*- coding: utf-8 -*-
"""简化版报告正文：表里和句子里的数全部从 outputs/report_simple/tail.csv（report/simple_book_calc.py）生成，不手抄。
    /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_md → docs/简化报告_组合对冲_策略与尾部.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = pd.read_csv(ROOT / "outputs" / "report_simple" / "tail.csv")
A = pd.read_csv(ROOT / "outputs" / "report_simple" / "abs_decomp.csv")
F9 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book309" / "summary309.csv")
F10 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book310" / "summary310.csv")
SEL10 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book310" / "select310.csv")
F21 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book321" / "summary321.csv")
Y21 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book321" / "by_year321.csv", dtype={"year": str})
T23 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book323" / "trades323.csv", dtype={"cohort": str})
C23 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book323" / "cohort323.csv", dtype={"cohort": str})
_P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
F6 = pd.concat([pd.read_csv(f) for f in (_P3 / "final_book320" / "summary320.csv", _P3 / "final_book322" / "summary322.csv") if f.exists()], ignore_index=True)
S24 = pd.read_csv(_P3 / "final_book324" / "summary324.csv") if (_P3 / "final_book324" / "summary324.csv").exists() else None
R6 = ["每 5 天 + 末日 0.05", "每 7 天 + 末日 0.05", "每 10 天 + 末日 0.05", "每 10 天 + 末日 0.075", "只在末日查 0.05 带", "每 20 天 + 末日 0.075",
      "G h₀×0.25", "G h₀×0.5 + 每 20 天 + 末日 0.075", "最后的规则（第 317 步）"]
P6 = ["h1617", "early", "late", "h1315"]
P6L = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}
B6 = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}
IND6 = ["其他", "材料化工", "电子信息", "装备制造", "消费"]
S25 = pd.read_csv(_P3 / "final_book325" / "summary325.csv")
Y26 = pd.read_csv(_P3 / "final_book326" / "years326.csv", index_col=0)          # 第 326 步：按自然年的时点和个股方差比
S26 = pd.read_csv(_P3 / "final_book326" / "summary326.csv")
NL26 = pd.read_csv(_P3 / "final_book326" / "ac_nolimit326.csv").set_index("year")
S27 = pd.read_csv(_P3 / "final_book327" / "summary327.csv") if (_P3 / "final_book327" / "summary327.csv").exists() else None
S28 = pd.read_csv(_P3 / "final_book328" / "summary328.csv") if (_P3 / "final_book328" / "summary328.csv").exists() else None   # 第 328 步：随机 50 / 100 只
S29 = pd.read_csv(_P3 / "final_book329" / "summary329.csv") if (_P3 / "final_book329" / "summary329.csv").exists() else None   # 第 329 步：随机账换情景
S50 = pd.read_csv(_P3 / "final_book350" / "summary350.csv") if (_P3 / "final_book350" / "summary350.csv").exists() else None   # 第 350 步：起息日涨停第二天接着建
S52 = pd.read_csv(_P3 / "final_book352" / "summary352.csv") if (_P3 / "final_book352" / "summary352.csv").exists() else None   # 第 352 步：单一行业每 3 天
S53 = pd.read_csv(_P3 / "final_book353" / "summary353.csv") if (_P3 / "final_book353" / "summary353.csv").exists() else None   # 第 353 步：电子信息换情景
S55 = pd.read_csv(_P3 / "final_book355" / "summary355.csv") if (_P3 / "final_book355" / "summary355.csv").exists() else None   # 第 355 步：留出股票
S56 = pd.read_csv(_P3 / "final_book356" / "summary356.csv") if (_P3 / "final_book356" / "summary356.csv").exists() else None   # 第 356 步：尾部按起息批拆
S57 = pd.read_csv(_P3 / "final_book357" / "summary357.csv") if (_P3 / "final_book357" / "summary357.csv").exists() else None   # 第 357 步：参数邻域
S58 = pd.read_csv(_P3 / "final_book358" / "summary358.csv") if (_P3 / "final_book358" / "summary358.csv").exists() else None   # 第 358 步：同批里的尾部
S59 = pd.read_csv(_P3 / "final_book359" / "summary359.csv") if (_P3 / "final_book359" / "summary359.csv").exists() else None   # 第 359 步：单一行业新口径
S61 = pd.read_csv(_P3 / "final_book361" / "summary361.csv") if (_P3 / "final_book361" / "summary361.csv").exists() else None   # 第 361 步：每 10 天 + 末日 0.05   # 第 327 步：成本 / 行权价 / 期限   # 不触板日的一阶自相关（独立核对后加）
M23 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_book323" / "month323.csv")
M23_SEG = {"rally": (201503, 201504, 201505), "swing": (201412, 201501, 201507, 201508, 201509)}
R21 = ["每天查 0.05 带", "每 10 天", "每 10 天 + 末日 0.10", "每 15 天 + 末日 0.10", "每 20 天 + 末日 0.075", "只在末日查 0.05 带",
       "每 10 天 + 末日 0.05", "每 7 天 + 末日 0.05", "每 5 天 + 末日 0.05"]
P4 = ("h1617", "early", "late", "h1315")
DST = ROOT / "docs" / "简化报告_组合对冲_策略与尾部.md"
PARTS = ("h1617", "early", "late")
DIV = "6 类各 10"
NDIV = 60
YUAN = 300
ORDER = ["每天检查 0.05 带", "每 10 天", "每 15 天", "每 20 天", "每 30 天", "每 60 天", "每 10 天 + 0.10", "每 15 天 + 0.10", "每 20 天 + 0.075",
         "每 30 天 + 0.10", "每 60 天 + 0.10", "最后交易日 0.05 带"]
NAME = {"每天检查 0.05 带": "每天查 0.05 带", "每 10 天 + 0.10": "每 10 天 + 末日 0.10", "每 15 天 + 0.10": "每 15 天 + 末日 0.10",
        "每 20 天 + 0.075": "每 20 天 + 末日 0.075", "每 30 天 + 0.10": "每 30 天 + 末日 0.10", "每 60 天 + 0.10": "每 60 天 + 末日 0.10",
        "最后交易日 0.05 带": "只在末日查 0.05 带", "期初对冲后不动": "期初对冲后不动（参照）"}
NAME = {r: NAME.get(r, r) for r in ORDER + ["每 2 天", "每 3 天", "每 5 天", "每 7 天", "期初对冲后不动"]}
EVERY_N = ["每 2 天", "每 3 天", "每 5 天", "每 7 天", "每 10 天", "每 15 天", "每 20 天", "每 30 天", "每 60 天"]
IND = ["其他", "材料化工", "电子信息", "装备制造", "消费"]
IND_RULES = ["每天检查 0.05 带", "每 10 天", "每 20 天", "每 10 天 + 0.10", "每 15 天 + 0.10", "每 30 天 + 0.10", "最后交易日 0.05 带"]


def g(des, rule, part, col):
    return float(T[(T.design == des) & (T.rule == rule) & (T.part == part)][col].iloc[0])


def f0(v):
    r = int(np.round(v))
    return "0" if r == 0 else f"{r:+d}".replace("-", "−")


def u0(v):
    return str(int(np.round(v)))


def tri(des, rule, col, fmt=f0, parts=PARTS):
    return " / ".join(fmt(g(des, rule, p, col)) for p in parts)


def verdict(des, rule):
    t = T[(T.design == des) & (T.rule == rule)].iloc[0]
    n, ok, okx = int(t.n_seed), int(t.ok), int(t.okx)
    if okx == n:
        return "稳过"
    if ok == n:
        return "三段过" if rule == "每天检查 0.05 带" else f"三段过，去掉大行情 {okx}/{n}"
    return f"{ok}/{n} 组过" if ok > 0 else "不过"


def rng(des, rules, col, parts=PARTS, fmt=f0, scale=1.0):
    v = [g(d, r, p, col) * scale for d in ([des] if isinstance(des, str) else des) for r in rules for p in parts]
    a, b = fmt(min(v)), fmt(max(v))
    if max(v) < 0:
        a, b = b, a
    return a if a == b else f"{a}～{b}"


def table_cost():
    rows = [f"| 规则 | 次 / 年 | 手续费 | 冲击 | 占每日对冲 | 每份省下 | {NDIV} 份的账一年省下（万元） |", "|---|---|---|---|---|---|---|",
            f"| 每日对冲（基准） | 236～240 | {tri(DIV, ORDER[0], 'fee0', u0)} | {tri(DIV, ORDER[0], 'imp0', u0)} | 100% | — | — |"]
    for r in ORDER:
        money = " / ".join(f"{g(DIV, r, p, 'saved') * YUAN * NDIV / 1e4:.1f}" for p in PARTS)
        rows.append(f"| {NAME[r]} | {rng(DIV, [r], 'tr', fmt=u0)} | {tri(DIV, r, 'fee', u0)} | {tri(DIV, r, 'imp', u0)} | {rng(DIV, [r], 'cost_ratio', fmt=u0, scale=100)}% | {tri(DIV, r, 'saved', u0)} | {money} |")
    return "\n".join(rows)


def table_effect(des):
    rows = ["| 规则 | 平均 PnL | 最差 5% 的平均（判定用） | 最差 1% | 打平 |", "|---|---|---|---|---|"]
    for r in ORDER:
        rows.append(f"| {NAME[r]} | {tri(des, r, 'mean')} | {tri(des, r, 'cvar05')} | {tri(des, r, 'q01')} | {verdict(des, r)} |")
    return "\n".join(rows)


def a(des, part, col):
    return float(A[(A.design == des) & (A.part == part)][col].iloc[0])


def table_daily(des):
    rows = ["| 起息 | 权利金 | 到期赔付 | 股票对冲盈亏 | 交易成本 | 绝对 PnL 平均 | 最差 5% 的平均 | 最差 1% |", "|---|---|---|---|---|---|---|---|"]
    lab = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后"}
    for p in PARTS:
        rows.append(f"| {lab[p]} | {a(des, p, 'premium'):.0f} | −{a(des, p, 'payoff'):.0f} | {f0(a(des, p, 'hedge'))} | −{a(des, p, 'cost'):.0f} | {f0(g(des, ORDER[0], p, 'abs0_mean'))} | {f0(g(des, ORDER[0], p, 'abs0_cvar05'))} | {f0(g(des, ORDER[0], p, 'abs0_q01'))} |")
    return "\n".join(rows)


def table_abs(des):
    rows = ["| 规则 | 绝对 PnL 平均 | 最差 5% 的平均 | 最差 1% |", "|---|---|---|---|",
            f"| 每日对冲（基准） | {tri(des, ORDER[0], 'abs0_mean')} | {tri(des, ORDER[0], 'abs0_cvar05')} | {tri(des, ORDER[0], 'abs0_q01')} |"]
    for r in ORDER:
        rows.append(f"| {NAME[r]} | {tri(des, r, 'abs_mean')} | {tri(des, r, 'abs_cvar05')} | {tri(des, r, 'abs_q01')} |")
    return "\n".join(rows)


def table_ind_abs():
    rows = ["| 行业 | 权利金（三段） | 每日对冲：平均 | 每日对冲：最差 5% 的平均 | 每 10 天 + 末日 0.10：平均 | 每 10 天 + 末日 0.10：最差 5% 的平均 |", "|---|---|---|---|---|---|"]
    for ind in IND:
        des = f"只有{ind} 50"
        prem = " / ".join(f"{a(des, p, 'premium'):.0f}" for p in PARTS)
        rows.append(f"| {ind} | {prem} | {tri(des, ORDER[0], 'abs0_mean')} | {tri(des, ORDER[0], 'abs0_cvar05')} | {tri(des, '每 10 天 + 0.10', 'abs_mean')} | {tri(des, '每 10 天 + 0.10', 'abs_cvar05')} |")
    return "\n".join(rows)


def table_rand():
    rows = ["| 规则 | 平均 PnL（50 只） | 最差 5% 的平均（50 只） | 最差 5% 的平均（100 只） | 打平（50 只 / 100 只） |", "|---|---|---|---|---|"]
    for r in ORDER:
        rows.append(f"| {NAME[r]} | {tri('随机 50', r, 'mean')} | {tri('随机 50', r, 'cvar05')} | {tri('随机 100', r, 'cvar05')} | {verdict('随机 50', r)} / {verdict('随机 100', r)} |")
    return "\n".join(rows)


def table_ind():
    rows = ["| 行业 | 规则 | 次 / 年 | 每份省下 | 平均 PnL | 最差 5% 的平均 | 打平 |", "|---|---|---|---|---|---|---|"]
    for ind in IND:
        des = f"只有{ind} 50"
        for k, r in enumerate(IND_RULES):
            rows.append(f"| {('**' + ind + '**') if k == 0 else ''} | {NAME[r]} | {rng(des, [r], 'tr', fmt=u0)} | {tri(des, r, 'saved', u0)} | {tri(des, r, 'mean')} | {tri(des, r, 'cvar05')} | {verdict(des, r)} |")
    return "\n".join(rows)


def table_interval(des):
    rows = ["| 规则 | 一年调几次 | 成本占每日对冲 | 平均 PnL | 最差 5% 的平均 | 打平 |", "|---|---|---|---|---|---|",
            "| 每日对冲（基准） | 236～240 | 100% | 0 | 0 | — |"]
    for r in EVERY_N + ["期初对冲后不动"]:
        rows.append(f"| {NAME[r]} | {rng(des, [r], 'tr', fmt=u0)} | {rng(des, [r], 'cost_ratio', fmt=u0, scale=100)}% | {tri(des, r, 'mean')} | {tri(des, r, 'cvar05')} | {verdict(des, r)} |")
    return "\n".join(rows)


def passing(des, rules=None):
    rules = rules or ORDER
    return [r for r in rules if verdict(des, r) in ("稳过", "三段过")]


def best(des, rules):
    return max(rules, key=lambda r: np.mean([g(des, r, p, "mean") for p in PARTS])) if rules else None


def near(des, rules=None):
    """差一点的：6 组里有过的、或三段过但去掉大行情没全过的。"""
    rules = rules or ORDER
    return [r for r in rules if verdict(des, r) not in ("稳过", "三段过", "不过")]


def f9(nb, rule, part, col):
    return float(F9[(F9.n == nb) & (F9.rule == rule) & (F9.part == part)][col].iloc[0])


def v9(nb, rule):
    t = F9[(F9.n == nb) & (F9.rule == rule)].set_index("part")
    bad = [p for p in P4 if not t.loc[p, "ok"]]
    badx = [p for p in P4 if t.loc[p, "ok"] and not t.loc[p, "okx"]]
    lab = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}
    if not bad and not badx:
        return "四段稳过"
    out = []
    if bad:
        out.append("不过：" + "、".join(lab[p] for p in bad))
    if badx:
        out.append("去掉大行情不过：" + "、".join(lab[p] for p in badx))
    return "；".join(out)


def count_309(resid0):
    out = {}
    for nb in (50, 100):
        g = F9[(F9.n == nb) & F9.rule.str.match(r"^(因子|论文版) k\d" + ("0" if resid0 else "d"))]
        okb = g[g.part.isin(["h1617", "early"])].groupby("rule").ok.all()
        out[nb] = (len(okb), int(okb.sum()))
    return out


def table_309():
    rows = ["| 账 | 做法 | 一年调几次（四段） | 平均 PnL（四段） | 最差 5% 的平均（四段） | 打平 |", "|---|---|---|---|---|---|"]
    picks = {50: ["因子 k3d h₀×0.25", "论文版 k3d γ3000", "原来的 G h₀×0.25", "只在末日查 0.05 带"],
             100: ["因子 k1d h₀×0.25", "论文版 k3d γ3000", "原来的 G h₀×0.25", "只在末日查 0.05 带"]}
    nm = {"因子 k3d h₀×0.25": "贪心 + 因子风险（3 个因子，选中）", "因子 k1d h₀×0.25": "贪心 + 因子风险（1 个因子，选中）",
          "论文版 k3d γ3000": "论文版（3 个因子，γ3000，选中）", "原来的 G h₀×0.25": "原来的贪心 G（对照）", "只在末日查 0.05 带": "只在末日查 0.05 带（对照）"}
    for nb in (50, 100):
        for k, r in enumerate(picks[nb]):
            q = lambda c, fmt: " / ".join(fmt(f9(nb, r, p, c)) for p in P4)
            rows.append(f"| {f'{nb} 只' if k == 0 else ''} | {nm[r]} | {q('tr', u0)} | {q('mean', f0)} | {q('cvar05', f0)} | {v9(nb, r)} |")
    return "\n".join(rows)


def f10(nb, rule, part, col):
    return float(F10[(F10.n == nb) & (F10.rule == rule) & (F10.part == part)][col].iloc[0])


def v10(nb, rule):
    t = F10[(F10.n == nb) & (F10.rule == rule)].set_index("part")
    bad = [p for p in P4 if not t.loc[p, "ok"]]
    badx = [p for p in P4 if t.loc[p, "ok"] and not t.loc[p, "okx"]]
    lab = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}
    if not bad and not badx:
        return "四段稳过"
    out = []
    if bad:
        out.append("不过：" + "、".join(lab[p] for p in bad))
    if badx:
        out.append("去掉大行情不过：" + "、".join(lab[p] for p in badx))
    return "；".join(out)


def pick10(nb, fam):
    return str(SEL10[(SEL10.n == nb) & SEL10.family.str.startswith(fam)].pick.iloc[0])


def nm10(rule):
    if rule.startswith("压力项"):
        return rule.replace("压力项 λ", "贪心 G + 压力项（J × ").replace(" h₀", "，h₀") + "）"
    if rule.startswith("G–P"):
        return rule.replace("G–P κ", "G–P 部分调仓（κ = ") + "）"
    return rule


def table_310():
    rows = ["| 账 | 做法 | 一年调几次（四段） | 平均 PnL（四段） | 最差 5% 的平均（四段） | 打平 |", "|---|---|---|---|---|---|"]
    for nb in (50, 100):
        rules = [pick10(nb, "压力项"), pick10(nb, "G–P"), "原来的 G h₀×0.25", "只在末日查 0.05 带"]
        for k, r in enumerate(rules):
            lab = nm10(r) + ("，选中" if k < 2 else "，对照")
            q = lambda c, fmt: " / ".join(fmt(f10(nb, r, p, c)) for p in P4)
            rows.append(f"| {f'{nb} 只' if k == 0 else ''} | {lab} | {q('tr', u0)} | {q('mean', f0)} | {q('cvar05', f0)} | {v10(nb, r)} |")
    return "\n".join(rows)


def diff10(nb, rule, col, parts=P4):
    return [f10(nb, rule, p, col) - f10(nb, "原来的 G h₀×0.25", p, col) for p in parts]


def f21(des, rule, col):
    return float(F21[(F21.design == des) & (F21.rule == rule)][col].iloc[0])


def c21(des, rule, short=False):
    t = F21[(F21.design == des) & (F21.rule == rule)].iloc[0]
    v = "稳过" if t.okx else ("含股灾过" if t.ok else "不过")
    if short:                                                            # 11-22 09:10 改：判定另起一行（PyMuPDF Story 在格子里中文处自动折行会丢一个字）
        return f"{f0(t.cvar05)}（{f0(t.cvar05_x)}）<br>{v}"
    return f"{f0(t['mean'])} / {f0(t.cvar05)}（{f0(t.cvar05_x)}）<br>{v}"


def y21(rule, year, col):
    return float(Y21[(Y21.rule == rule) & (Y21.year == year)][col].iloc[0])


def m23(rule, seg, col="dd"):
    """第 323 步 2014 年起息合约逐月 dd 的和（bp / 份）；seg = all / rally（2015 年 3～5 月）/ swing（2014-12、2015-01、2015-07～09）。"""
    g = M23[M23.rule == rule]
    return float(g[col].sum() if seg == "all" else g[g.month.isin(M23_SEG[seg])][col].sum())


def cz(coh, rule, col):
    """第 323 步 cohort323.csv：某起息年、某规则的一列（bp / 份）。"""
    return float(C23[(C23.cohort == coh) & (C23.rule == rule)][col].iloc[0])


def t23(rule, col, coh="2014"):
    return float(T23[(T23.cohort == coh) & (T23.rule == rule)][col].iloc[0])


def table_321a():
    rows = ["| 规则 | 次 / 年（2013–2015） | 6 类各 10 只 | 随机 100 只 | 随机 50 只 |", "|---|---|---|---|---|"]
    for r in R21:
        rows.append(f"| {r}{'*' if r.endswith('0.05') and not r.endswith('带') else ''} | {u0(f21('6 类各 10', r, 'tr'))} | {c21('6 类各 10', r)} | {c21('随机 100', r)} | {c21('随机 50', r)} |")
    return "\n".join(rows)


def table_321b():
    inds = ["其他", "材料化工", "电子信息", "装备制造", "消费"]
    rows = ["| 规则 | " + " | ".join(inds) + " |", "|---" * 6 + "|"]
    for r in R21:
        rows.append(f"| {r}{'*' if r.endswith('0.05') and not r.endswith('带') else ''} | " + " | ".join(c21(f"只有{i} 50", r, short=True) for i in inds) + " |")
    return "\n".join(rows)


def t6(des, rule, part):
    t = F6[(F6.design == des) & (F6.rule == rule) & (F6.part == part)]
    return t.iloc[0] if len(t) else None


def c6(des, rule, part):
    """第六节表格一格：平均 / 尾部平均（去掉大行情），不过的数加粗。"""
    t = t6(des, rule, part)
    if t is None:
        return "没跑完"
    b = B6[part]
    m = f"**{f0(t['mean'])}**" if t["mean"] < 0 else f0(t["mean"])
    c = f"**{f0(t.cvar05)}**" if t.cvar05 < -b else f0(t.cvar05)
    if part == "h1617":
        return f"{m} / {c}"
    x = f"**{f0(t.cvar05_x)}**" if (t.cvar05_x < -b or t.mean_x < 0) else f0(t.cvar05_x)
    return f"{m} / {c}（{x}）"


def v6(des, rule):
    """四段的判定：稳过 / 含大行情过 / 不过 / 没跑完。"""
    ts = [t6(des, rule, p) for p in P6]
    if any(t is None for t in ts):
        return "没跑完"
    if all(t.okx for t in ts):
        return "稳过"
    return "含大行情过" if all(t.ok for t in ts) else "不过"


def why6(des, rule):
    """单一行业表：稳过，或最不过的那一段（尾部平均 ÷ 额度最差的那个数）。"""
    v = v6(des, rule)
    if v in ("稳过", "没跑完"):
        return v
    worst, wp, wv = 0.0, None, None
    for p in P6:
        t = t6(des, rule, p)
        cands = [t.cvar05] + ([] if p == "h1617" else [t.cvar05_x])
        for c in cands:
            if -c / B6[p] > worst:
                worst, wp, wv = -c / B6[p], p, c
        if t["mean"] < 0 and wp is None:
            wp, wv = p, t["mean"]
    return f"{v}<br>{P6L[wp]} {f0(wv)}" if wp else v                    # 11-22 09:10 改：同 c21，另起一行


def tr6(des, rule):
    vals = [t6(des, rule, p) for p in P6]
    vals = [t.tr for t in vals if t is not None]
    return f"{min(vals):.0f}～{max(vals):.0f}" if vals and round(min(vals)) != round(max(vals)) else (f"{vals[0]:.0f}" if vals else "")


def table_6a():
    rows = ["| 规则 | 一年几次 | " + " | ".join(P6L[p] for p in P6) + " | 四段 |", "|---" * 7 + "|"]
    for r in R6:
        rows.append(f"| {r} | {tr6('6 类各 10', r)} | " + " | ".join(c6("6 类各 10", r, p) for p in P6) + f" | {v6('6 类各 10', r)} |")
    return "\n".join(rows)


def table_6b():
    rows = ["| 规则 | " + " | ".join(IND6) + " |", "|---" * 6 + "|"]
    for r in R6:
        rows.append(f"| {r} | " + " | ".join(why6(f"只有{i} 50", r) for i in IND6) + " |")
    return "\n".join(rows)


def table_6c():
    if S24 is None:
        return "（第 324 步还没跑完。）"
    rows = ["| 账 | 规则（第 320、322 步） | 6 组错开日子里四段都稳过的 | 6 组里最深的尾部平均：2018–2020 / 2021 年以后 / 2013–2015 | 按起息月重抽过的比例：2021 年以后 / 2013–2015（括号里 = 含、去掉大行情都过） | 稳 |", "|---" * 6 + "|"]
    for _, r in S24.iterrows():
        deep = " / ".join(f0(min(r[f"cvar_min_{p}"], r[f"cvarx_min_{p}"])) for p in ("early", "late", "h1315"))
        boot_fail = r.p_batch_late < 0.9 or r.p_batch_h1315 < 0.9                     # 重抽不到 90% 时不用等相位跑完，已是"不稳"
        st = ("否" if boot_fail else "未完") if not bool(r.done) else ("是" if str(r.stable).lower() == "true" else "否")
        nk = 1 if r.rule in ("只在末日查 0.05 带", "G h₀×0.25") else 6
        rows.append(f"| {r.design} | {r.rule} | {int(r.n_okx6)} / {nk}（跑完 {min(int(r.n_k), int(r.n_runs) // 4)} 组） | {deep} | {r.p_batch_late:.1%} / {r.p_batch_h1315:.1%}（{r.p_batch_both_late:.1%} / {r.p_batch_both_h1315:.1%}） | {st} |")
    return "\n".join(rows)


def four6(des="6 类各 10"):
    rs = [r for r in R6 if v6(des, r) == "稳过"]
    if not rs:
        return "没有"
    out = []
    for r in rs:
        ts = [t6(des, r, p) for p in P6]
        out.append(f"{r}（一年 {tr6(des, r)} 次，平均 {' / '.join(f0(t['mean']) for t in ts)}，最差 5% 的平均 {' / '.join(f0(t.cvar05) for t in ts)}，四段依次是 2016–2017、2018–2020、2021 年以后、2013–2015）")
    return "；".join(out)


def stab6(des="6 类各 10"):
    if S24 is None:
        return "换错开日子、按起息月重抽（第 324 步）还在跑。"
    g = S24[S24.design == des]
    if not len(g):
        return ""
    if not g.done.astype(bool).all():
        return f"换错开日子、按起息月重抽（第 324 步）还在跑（{int(g.done.astype(bool).sum())} / {len(g)} 条跑完）。"
    st = g.stable.astype(str).str.lower() == "true"
    ok = list(g[st].rule)
    no = list(g[~st].rule)
    return f"换 6 组错开日子、按起息月重抽（第 324 步）：{'、'.join(ok) or '没有一条'} 都稳" + (f"；{'、'.join(no)} 不稳" if no else "") + "。"


def st24(des, rule):
    """第 324 步的判定：稳 / 不稳 / 未完 / ''（没做）。"""
    if S24 is None:
        return "未完"
    g = S24[(S24.design == des) & (S24.rule == rule)]
    if not len(g):
        return "未完"
    r = g.iloc[0]
    if not bool(r.done):
        return "不稳" if (r.p_batch_late < 0.9 or r.p_batch_h1315 < 0.9) else "未完"
    return "稳" if str(r.stable).lower() == "true" else "不稳"


def ind6():
    out = []
    for i in IND6:
        rs = [r for r in R6 if v6(f"只有{i} 50", r) == "稳过"]
        out.append(f"{i}：" + ("、".join(f"{r}（第 324 步：{st24(f'只有{i} 50', r)}）" for r in rs) if rs else "没有"))
    return "；".join(out)


def s25(rule, col):
    return [float(S25[(S25.rule == rule) & (S25.part == p)][col].iloc[0]) for p in ("h1617", "early", "late")]


def table_325():
    rows = ["| 规则 | 时点（三段） | 漂移（三段） | 省下的成本（三段） | 比每日对冲多赚（三段） | 一年几次 |", "|---" * 6 + "|"]
    for r in ("每天查 0.05 带", "每 10 天", "只在末日查 0.05 带", "每 10 天 + 末日 0.05"):
        tr = s25(r, "tr")
        trs = f"{min(tr):.0f}～{max(tr):.0f}" if round(min(tr)) != round(max(tr)) else f"{min(tr):.0f}"
        rows.append(f"| {r} | {' / '.join(f0(v) for v in s25(r, 'timing'))} | {' / '.join(f0(v) for v in s25(r, 'drift'))} | {' / '.join(u0(v) for v in s25(r, 'saved'))} | {' / '.join(f0(v) for v in s25(r, 'd'))} | {trs} |")
    return "\n".join(rows)


def pm(v, d=2):
    """带正负号的小数，负号用 −。"""
    return f"{v:+.{d}f}".replace("-", "−")


def s26(rule, col):
    return float(S26[S26.rule == rule][col].iloc[0])


def table_326():
    rows = ["| 年 | 每天查带 | 每 10 天 + 末日 0.05 | 只在末日查带 | 一阶自相关 | VR(5) | VR(10) |", "|---" * 7 + "|"]
    for y, r in Y26.iterrows():
        rows.append(f"| {y}{'*' if y == Y26.index.max() else ''} | {f0(r.band)} | {f0(r.e10h05)} | {f0(r.lastband)} | {pm(r.ac1, 3)} | {r.vr5:.2f} | {r.vr10:.2f} |")
    return "\n".join(rows)


def bullets326():
    from scipy.stats import spearmanr
    W = Y26[Y26.ndays >= 120]
    k1, k2 = "每 10 天 + 末日 0.05", "只在末日查 0.05 带"
    raw = [spearmanr(W[c], W.vr5).correlation for c in ("e10h05", "lastband")]
    WN = W.join(NL26[["ac1_nolimit"]])
    rho_nl = [spearmanr(WN[c] / WN["var"], WN.ac1_nolimit).correlation for c in ("e10h05", "lastband")]
    out = [f"- 时点收益年年为正：{k1} {s26(k1, 'pos'):.0f} / {s26(k1, 'years'):.0f} 年，只在末日查带 {s26(k2, 'pos'):.0f} / {s26(k2, 'years'):.0f} 年（每天查带 {s26('每天查 0.05 带', 'pos'):.0f} / {s26('每天查 0.05 带', 'years'):.0f}）。不是一两年碰上的。",
           f"- 个股日收益：算上涨跌停的日子，{len(W)} 年平均一阶自相关 {pm(W.ac1.mean(), 3)}（{int((W.ac1 > 0).sum())} 年为正），VR(5) {W.vr5.mean():.2f}，看起来是弱的“接着走”；VR(10) 平均 {W.vr10.mean():.2f}、{int((W.vr10 < 1).sum())} 年小于 1。但这个“接着走”主要来自涨跌停连板：去掉当天或第二天触板（涨跌 ≥ 9.5%）或不动的日子，一阶自相关 {int((NL26.ac1_nolimit < 0).sum())} / {len(NL26)} 年为负，平均 {pm(NL26.ac1_nolimit.mean(), 3)}。所以不触板的日子里，个股第二天确实往回走一点。但这只是正负号一致：逐年看，“时点 ÷ 方差”跟不触板日的一阶自相关几乎不相关（Spearman {pm(rho_nl[0])} / {pm(rho_nl[1])}），2013、2014 年去掉触板后自相关接近 0、2024 年为正，时点都照样为正。",
           f"- 事先定的对照（时点除以当年日收益方差，跟 VR(5) 的 Spearman 相关 ≤ −0.5 算对得上）：{k1} {pm(s26(k1, 'rho_main'))}，对得上；只在末日查带 {pm(s26(k2, 'rho_main'))}，对不上。口径一换就不稳：不除以方差 {pm(raw[0])} / {pm(raw[1])}，去掉 2015、2024 年 {pm(s26(k1, 'rho_main_ex1524'), 3)} / {pm(s26(k2, 'rho_main_ex1524'), 3)}，换成 VR(10) {pm(s26(k1, 'rho_vr10'))} / {pm(s26(k2, 'rho_vr10'))}。",
           f"- 2015 年：算上涨跌停日，个股明显“接着走”（一阶自相关 {pm(Y26.loc[2015, 'ac1'])}、VR(5) {Y26.loc[2015, 'vr5']:.2f}），时点却很大（{f0(Y26.loc[2015, 'e10h05'])} / {f0(Y26.loc[2015, 'lastband'])}），只有每天查带是负的（{f0(Y26.loc[2015, 'band'])}）。这一年 {NL26.loc[2015, 'frac_limit']:.0%} 的日子触板；去掉触板和不动的日子，一阶自相关 {pm(NL26.loc[2015, 'ac1_nolimit'], 3)}，跟别的年份一样往回走，所以不算反例。",
           "- 所以：时点收益每年都有，跟“不触板的日子里第二天往回走”正负号一致，但逐年强弱对不上；按年对照只有 14 个点，只部分对得上，来源没有完全查清。规则本身不看涨跌，不是押方向；它依赖一种统计规律，规律变弱就没了，是风险，不是理由。"]
    return "\n".join(out)


C27 = [("cost", "手续费×0.5", "手续费 × 0.5"), ("cost", "手续费×1.5", "手续费 × 1.5"), ("cost", "不算冲击", "不算冲击"), ("cost", "冲击×2", "冲击 × 2"), ("cost", "都×0.5", "都 × 0.5"),
       ("strike", "K90", "行权价 90%"), ("strike", "K110", "行权价 110%"), ("tenor", "M6", "期限 6 个月"), ("tenor", "M3", "期限 3 个月")]


def t27(case, rule, part):
    t = S27[(S27.case == case) & (S27.rule == rule) & (S27.part == part)]
    return t.iloc[0] if len(t) else None


def c27(case, rule, part):
    t = t27(case, rule, part)
    if t is None:
        return "—"
    b = float(t.budget)
    m = f"**{f0(t['mean'])}**" if t["mean"] < 0 else f0(t["mean"])
    c = f"**{f0(t.cvar05)}**" if t.cvar05 < -b else f0(t.cvar05)
    if part == "h1617":
        return f"{m} / {c}"
    x = f"**{f0(t.cvar05_x)}**" if (t.cvar05_x < -b or t.mean_x < 0) else f0(t.cvar05_x)
    return f"{m} / {c}（{x}）"


def v27(case, rule):
    ts = [t27(case, rule, p) for p in P6]
    ts = [t for t in ts if t is not None]
    if not ts:
        return "—"
    if all(bool(t.okx) for t in ts):
        return "稳过"
    return "含大行情过" if all(bool(t.ok) for t in ts) else "不过"


def table_327():
    if S27 is None:
        return "（第 327 步还没跑完。）"
    rows = ["| 情景（额度：四段） | 每 N 天 + 末日 0.05 | " + " | ".join(P6L[p] for p in P6) + " | 判定 |", "|---" * 7 + "|"]
    for kind, case, lab in C27:
        bud = [t27(case, "每 5 天 + 末日 0.05", p) for p in P6]
        bs = " / ".join(f"{float(t.budget):.0f}" if t is not None else "—" for t in bud)
        for i, r in enumerate(("每 5 天 + 末日 0.05", "每 7 天 + 末日 0.05")):
            head = f"{lab}<br>{bs}" if i == 0 else ""
            rows.append(f"| {head} | {r.replace(' + 末日 0.05', '')} | " + " | ".join(c27(case, r, p) for p in P6) + f" | {v27(case, r)} |")
    return "\n".join(rows)


R28 = [(100, "每 5 天 + 末日 0.05"), (100, "每 7 天 + 末日 0.05"), (50, "每 5 天 + 末日 0.05"), (50, "每 7 天 + 末日 0.05")]


def r28(nb, rule):
    if S28 is None:
        return None
    t = S28[(S28.nb == nb) & (S28.rule == rule)]
    return t.iloc[0] if len(t) else None


def c28(nb, rule, part):
    t = r28(nb, rule)
    if t is None or not np.isfinite(t[f"mean_{part}"]):
        return "没跑完"
    b = B6[part]
    m, c, x = t[f"mean_{part}"], t[f"cvar05_{part}"], t[f"cvar05_x_{part}"]
    ms = f"**{f0(m)}**" if m < 0 else f0(m)
    cs = f"**{f0(c)}**" if c < -b else f0(c)
    if part == "h1617":
        return f"{ms} / {cs}"
    xs = f"**{f0(x)}**" if x < -b else f0(x)
    return f"{ms} / {cs}（{xs}）"


def table_328a():
    rows = ["| 账、规则 | 一年几次 | " + " | ".join(P6L[p] for p in P6) + " | 稳 |", "|---" * 7 + "|"]
    for nb, r in R28:
        t = r28(nb, r)
        if t is None:
            continue
        trs = [t[f"tr_{p}"] for p in P6 if np.isfinite(t[f"tr_{p}"])]
        tr = f"{min(trs):.0f}～{max(trs):.0f}" if trs and round(min(trs)) != round(max(trs)) else (f"{trs[0]:.0f}" if trs else "")
        st = "未完" if not bool(t.done) else ("是" if str(t.stable).lower() == "true" else "否")
        rows.append(f"| {nb} 只：{r} | {tr} | " + " | ".join(c28(nb, r, p) for p in P6) + f" | {st} |")
    return "\n".join(rows)


def table_328b():
    rows = ["| 账 | 规则（第 328 步） | 6 组错开日子里四段都稳过的 | 6 组里最深的尾部平均：2018–2020 / 2021 年以后 / 2013–2015 | 按起息月重抽过的比例：2021 年以后 / 2013–2015（括号里 = 含、去掉大行情都过） | 稳 |", "|---" * 6 + "|"]
    for nb, r in R28:
        t = r28(nb, r)
        if t is None:
            continue
        deep = " / ".join((f0(min(t[f"cvar_min_{p}"], t[f"cvarx_min_{p}"])) if np.isfinite(t[f"cvar_min_{p}"]) else "—") for p in ("early", "late", "h1315"))
        st = "未完" if not bool(t.done) else ("是" if str(t.stable).lower() == "true" else "否")
        rows.append(f"| 随机 {nb} 只 | {r} | {int(t.n_okx6)} / 6（跑完 {int(t.n_runs) // 4} 组） | {deep} | {t.p_batch_late:.1%} / {t.p_batch_h1315:.1%}（{t.p_batch_both_late:.1%} / {t.p_batch_both_h1315:.1%}） | {st} |")
    return "\n".join(rows)


def bullets327():
    if S27 is None:
        return ""
    R = ("每 5 天 + 末日 0.05", "每 7 天 + 末日 0.05")
    okc = [lab for _, c, lab in C27 if all(v27(c, r) == "稳过" for r in R)]
    low = [("手续费×0.5", "手续费 × 0.5"), ("不算冲击", "不算冲击"), ("都×0.5", "都 × 0.5")]
    lt = "、".join(f"{lab} {' / '.join(f0(t27(c, r, 'late').cvar05) for r in R)}（额度 −{float(t27(c, R[0], 'late').budget):.1f}）" for c, lab in low)
    k90 = [t27("K90", r, "late") for r in R]
    dd = [t6("6 类各 10", r, "late").cvar05 - t27(c, r, "late").cvar05 for c, _ in low for r in R]
    out = [f"- 四段稳过的情景：{'、'.join(okc)}。但行权价 90% 时 2021 年以后按起息月重抽只有 {k90[0].p_batch:.0%} / {k90[1].p_batch:.0%}，按第 324 步“稳”的口径（重抽 ≥ 90%）不算稳。",
           f"- 成本变低的三个情景，2021 年以后都超额度（每 5 / 7 天的最差 5% 的平均）：{lt}。尾部只比主口径深 {min(dd):.0f}～{max(dd):.0f}bp（主口径 {' / '.join(f0(t6('6 类各 10', r, 'late').cvar05) for r in R)}），主要是额度变小了：额度 = 那个情景下每日对冲一年的成本，成本越低，越不值得为省成本去冒尾部的险。",
           f"- 期限 6 个月、3 个月两条都不过（2021 年以后最差 5% 的平均 {' / '.join(f0(t27('M6', r, 'late').cvar05) for r in R)}、{' / '.join(f0(t27('M3', r, 'late').cvar05) for r in R)}）。我们推测是期限短的合约 gamma 大，每 5、7 天也太松（没有单独检验）。",
           "- 所以这两条只在主口径或成本更高、1 年期的合约上能用。完整报告第 331 步对最后的规则查出的是同样的情况。"]
    return "\n".join(out)


def four28():
    if S28 is None or not S28.done.astype(bool).all():
        return ""
    st = [f"{nb} 只{r.replace(' + 末日 0.05', '')}" for nb, r in R28 if str(r28(nb, r).stable).lower() == "true"]
    return f"**四段都看**（第七节，换 6 组错开日子、按起息月重抽）：每 5、7 天 + 末日 0.05 里“稳”的是 {'、'.join(st) or '没有'}，一年 43～56 次；这一族是看了 2013–2015 年才挑的；期限 6 个月以下都不稳；成本变低时 50 只（和 6 类各 10 只）不稳，100 只多数情景四段稳过（只跑了一组错开日子，第 327、329 步）。"


def v29(case, nb, rule):
    """第 329 步一格：稳过，或最不过的那一段（尾部平均 ÷ 额度最差）；2021 年以后重抽不到 90% 另注。"""
    g = S29[(S29.case == case) & (S29.nb == nb) & (S29.rule == rule)]
    if not len(g):
        return "—"
    worst, lab = 0.0, ""
    for _, t in g.iterrows():
        for c in [t.cvar05] + ([] if t.part == "h1617" else [t.cvar05_x]):
            if -c / t.budget > worst:
                worst, lab = -c / t.budget, f"{P6L[t.part]} {f0(c)}"
    if g.okx.astype(bool).all():
        lt = g[g.part == "late"]
        pb = float(lt.p_batch.iloc[0]) if len(lt) else 1.0
        return "稳过" + (f"<br>重抽 {pb:.0%}" if pb < 0.9 else "")
    return f"不过<br>{lab}"


def table_329():
    if S29 is None:
        return "（第 329 步还没跑完。）"
    keys = [(100, "每 5 天 + 末日 0.05"), (100, "每 7 天 + 末日 0.05"), (50, "每 5 天 + 末日 0.05"), (50, "每 7 天 + 末日 0.05")]
    rows = ["| 情景（额度：四段） | 100 只每 5 天 | 100 只每 7 天 | 50 只每 5 天 | 50 只每 7 天 |", "|---" * 5 + "|"]
    for kind, case, lab in C27:
        g = S29[(S29.case == case) & (S29.nb == 50) & (S29.rule == "每 5 天 + 末日 0.05")]
        bs = " / ".join((f"{float(g[g.part == p].budget.iloc[0]):.0f}" if len(g[g.part == p]) else "—") for p in P6)
        rows.append(f"| {lab}<br>{bs} | " + " | ".join(v29(case, nb, r) for nb, r in keys) + " |")
    return "\n".join(rows)


def bullets329():
    if S29 is None:
        return ""
    return "\n".join([
        "- 100 只：每 7 天在期限以外的情景下都四段稳过（成本两样都减半时 2021 年以后重抽只有 69%）；每 5 天只在成本两样都减半时 2018–2020 超额度。100 只相对每日对冲的尾部浅（2021 年以后 −11 / −13），额度变小也还够。",
        "- 50 只：跟 6 类各 10 只（第 327 步）一样，手续费减半、不算冲击、两样都减半时 2021 年以后都不过，不算冲击、两样都减半时 2013–2015 年也不过；行权价 90% 四段稳过，但 2021 年以后重抽 91% / 85%。",
        "- 期限 3 个月两种账都不过；6 个月只有 100 只每 7 天在 2018–2020 过。",
        "- 所以：100 只上这两条在成本变低时多数情景还能四段稳过（判定只看一组错开日子，不是“稳”的口径；表里另注了 2021 年以后按起息月重抽不到 90% 的格子），期限变短不行；50 只只在主口径或成本更高、1 年期合约上能用。"])


def table_top():
    """开头那张表：每种账上四段都"稳"的规则（第 324 / 328 步的判定）、一年几次、什么时候不能用（第 327 / 329 步）。"""
    def trr(vals):
        return f"{min(vals):.0f}～{max(vals):.0f}"
    rows = ["| 账 | 四段都稳的规则（换 6 组错开日子、按起息月重抽也稳） | 一年调几次 | 什么时候不能用 |", "|---|---|---|---|"]
    if S24 is not None:
        g = S24[(S24.design == "6 类各 10") & (S24.stable.astype(str).str.lower() == "true")]
        tr = [t6("6 类各 10", r, p).tr for r in g.rule for p in P6]
        rows.append(f"| 6 个行业各 10 只（60 只） | {'、'.join(g.rule)} | {trr(tr)} | 手续费减半、不算冲击、两样都减半；期限 6 个月以下；行权价 90% 时 2021 年以后重抽不到 90%（第 327 步） |")
    if S28 is not None:
        for nb, note in ((100, "期限 6 个月以下；两样都减半时每 5 天在 2018–2020 不过、每 7 天 2021 年以后重抽只有 69%（第 329 步）；每 10 天没查成本、期限"), (50, "手续费减半、不算冲击、两样都减半；期限 6 个月以下；行权价 90% 时每 7 天重抽 85%（第 329 步）")):
            g = S28[(S28.nb == nb) & (S28.stable.astype(str).str.lower() == "true")]
            tr = [t[f"tr_{p}"] for _, t in g.iterrows() for p in P6]
            names = list(g.rule)
            if S61 is not None:                                          # 第 361 步：每 10 天 + 末日 0.05（原口径稳的才列）
                e10 = S61[(S61.book == f"随机 {nb}") & (S61.口径 == "原口径") & (S61.stable == "是")]
                if len(e10):
                    names.append("每 10 天 + 末日 0.05（第 361 步）")
                    tr += [float(e10[f"tr_{p}"].iloc[0]) for p in P6 if f"tr_{p}" in e10 and np.isfinite(e10[f"tr_{p}"].iloc[0])]
            rows.append(f"| 随机 {nb} 只 | {'、'.join(names)} | {trr(tr)} | {note} |")
    if S24 is not None:
        g = S24[(S24.design != "6 类各 10") & (S24.stable.astype(str).str.lower() == "true")]
        names = "、".join(f"{d.replace('只有', '').replace(' 50', '')}：{r}" for d, r in zip(g.design, g.rule))
        tr = [t6(d, r, p).tr for d, r in zip(g.design, g.rule) for p in P6]
        rows.append(f"| 单一行业 50 只 | {names or '没有'}；其余四个行业没有（每 3 天也没有一个稳，第 352 步）；新口径下电子信息、装备制造的每 5、7 天都稳（第 359 步；每 7 天一年约 44 次） | {trr(tr) if tr else '—'} | 只查过电子信息每 5 天：手续费减半、不算冲击、两样都减半（主要是 2013–2015 年超）；期限 6 个月以下（第 353 步） |")
    return "\n".join(rows)


def table_350():
    if S50 is None:
        return ""
    rows = ["| 账、规则 | 2021 年以后：原口径 | 2021 年以后：新口径 | 四段：原 → 新 |", "|---" * 4 + "|"]
    order = [("6 类各 10", "只在末日查 0.05 带"), ("6 类各 10", "G h₀×0.25"), ("6 类各 10", "G h₀×0.5 + 每 20 天 + 末日 0.075"), ("6 类各 10", "最后的规则（第 317 步）"),
             ("只有装备制造 50", "G h₀×0.25"), ("只有消费 50", "G h₀×0.25"), ("只有消费 50", "G h₀×0.5 + 每 20 天 + 末日 0.075"), ("只有消费 50", "最后的规则（第 317 步）"), ("只有其他 50", "G h₀×0.25")]
    for d, r in order:
        g = S50[(S50.design == d) & (S50.rule == r)]
        t = g[g.part == "late"].iloc[0]
        o, n = g.okx0.astype(bool).all(), g.okx.astype(bool).all()
        f1 = lambda v: f"{v:.1f}".replace("-", "−")
        rows.append(f"| {d.replace('只有', '')}：{r} | {f1(t.cvar0)}（{f1(t.cvarx0)}） | {f1(t.cvar05)}（{f1(t.cvar05_x)}） | {'稳过' if o else '不过'} → {('**稳过**' + ('（压线）' if min(t.cvar05, t.cvar05_x) + B6['late'] < 1 else '')) if n else '不过'} |")
    return "\n".join(rows)


def table_353():
    if S53 is None:
        return ""
    rows = ["| 情景（额度：四段） | " + " | ".join(P6L[p] for p in P6) + " | 判定 |", "|---" * 6 + "|"]
    for kind, case, lab in C27:
        g = S53[(S53.case == case) & (S53.kind != "base")]
        bs = " / ".join((f"{float(g[g.part == q].budget.iloc[0]):.0f}" if len(g[g.part == q]) else "—") for q in P6)
        cells = []
        for q in P6:
            t = g[g.part == q]
            if not len(t):
                cells.append("—"); continue
            t = t.iloc[0]; b = float(t.budget)
            m = f"**{f0(t['mean'])}**" if t["mean"] < 0 else f0(t["mean"])
            c = f"**{f0(t.cvar05)}**" if t.cvar05 < -b else f0(t.cvar05)
            if q == "h1617":
                cells.append(f"{m} / {c}")
            else:
                x = f"**{f0(t.cvar05_x)}**" if (t.cvar05_x < -b or t.mean_x < 0) else f0(t.cvar05_x)
                cells.append(f"{m} / {c}（{x}）")
        v = "稳过" if g.okx.astype(bool).all() else "不过"
        rows.append(f"| {lab}<br>{bs} | " + " | ".join(cells) + f" | {v} |")
    return "\n".join(rows)


def table_355():
    if S55 is None:
        return ""
    rows = ["| 账、规则（留出股票） | 2018–2020（额度 −52.8） | 2021 年以后（额度 −46.7） | 一年几次 | 2021 年以后按起息月重抽 |", "|---" * 5 + "|"]
    for nb in (100, 50):
        for n in (5, 7):
            g = S55[(S55.nb == nb) & (S55.rule == f"每 {n} 天 + 末日 0.05") & (S55.pend == 0)]
            e, l = g[g.part == "early"].iloc[0], g[g.part == "late"].iloc[0]
            cell = lambda t: f"{f0(t['mean'])} / {f0(t.cvar)}（{f0(t.cvar_x)}）"
            rows.append(f"| {nb} 只：每 {n} 天 + 末日 0.05 | {cell(e)} | {cell(l)} | {l.tr:.0f} | {l.p_batch:.0%} |")
    return "\n".join(rows)


def table_356():
    if S56 is None:
        return ""
    rows = ["| 账、规则（尾部来源） | 2018–2020 | 2021 年以后 | 2013–2015 | 2021 年以后最差的账最多的起息月 |", "|---" * 5 + "|"]
    for book in ("6 类各 10", "随机 50", "随机 100"):
        for n in (5, 7):
            g = S56[(S56.book == book) & (S56.rule == f"每 {n} 天 + 末日 0.05") & (S56.口径 == "去掉大行情")]
            sh = {q: float(g[g.part == q].起息批共同部分占比.iloc[0]) for q in ("early", "late", "h1315")}
            mon = "、".join(x.split("（")[0] for x in g[g.part == "late"].最多的起息月.iloc[0].split("、"))
            rows.append(f"| {book}：每 {n} 天 | {sh['early']:.0%} | {sh['late']:.0%} | {sh['h1315']:.0%} | {mon} |")
    return "\n".join(rows)


def table_357():
    if S57 is None:
        return ""
    S = S57.copy()
    S["margin"] = np.where(S.part == "h1617", S.cvar05, np.minimum(S.cvar05, S.cvar05_x)) + S.part.map(B6)
    rows = ["| 规则（参数邻域） | 每年次数 | 6 类各 10 | 随机 50 | 随机 100 |", "|---" * 5 + "|"]
    for n, H in ((4, .05), (5, .04), (5, .05), (5, .06), (6, .05), (7, .04), (7, .05), (7, .06), (8, .05)):
        g0 = S[(S.N == n) & (abs(S.H - H) < 1e-9)]
        cells = []
        for b in ("6 类各 10", "随机 50", "随机 100"):
            g = g0[g0.book == b]
            k = g.margin.idxmin()
            cells.append(f"{g.loc[k, 'margin']:.1f}<br>{P6L[g.loc[k, 'part']]}" + ("" if g.okx.all() else "，不过"))
        tag = "（主推）" if (n, H) in ((5, .05), (7, .05)) else ""
        rows.append(f"| 每 {n} 天 + 末日 {H:g}{tag} | {g0.tr.mean():.0f} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def bullets358():
    if S58 is None:
        return ""
    o = S58[~S58.口径.str.contains("基线")]
    r = lambda part, kk, c, f=lambda v: f"{v:.0%}": (lambda g: f"{f(g[c].min())}～{f(g[c].max())}")(o[(o.part == part) & (o.口径 == kk)])
    pct = lambda v: f"{v:+.0%}"
    return "\n".join([
        f"- 同一批里是哪些合约拖的（第 358 步，存了每份合约的结果重跑）：最差的账里，最差那几只多是存续期涨得多、碰过涨停的——2021 年以后涨幅中位 {r('late', '去掉大行情', '最差k只涨幅中位', pct)}（全部合约在 0 左右），近九成碰过涨停（全部合约三分之二）；2013–2015 年去掉股灾 {r('h1315', '去掉大行情', '最差k只涨幅中位', pct)}（全部合约约 +31%）。",
        f"- 但不是几只“妖股”造成的：固定挑出每批存续期涨幅最大的 5% 合约，只解释缺口的 {r('late', '去掉大行情', '涨幅最大5pct合约')}（2021 年以后）、{r('h1315', '去掉大行情', '涨幅最大5pct合约')}（2013–2015）；同一份合约最多出现在几十本最差账里（最差账有几百到上千本）。跟完整报告第 333 步对最后的规则拆出来的差不多。"])


def table_359():
    if S59 is None or S24 is None:
        return ""
    rows = ["| 账、规则（单一行业） | 原口径：6 组都稳过 / 重抽（2021 年以后、2013–2015） / 稳 | 新口径：同左 |", "|---" * 3 + "|"]
    for d, r in (("只有电子信息 50", "每 5 天 + 末日 0.05"), ("只有电子信息 50", "每 7 天 + 末日 0.05"), ("只有装备制造 50", "每 5 天 + 末日 0.05"), ("只有装备制造 50", "每 7 天 + 末日 0.05")):
        o = S24[(S24.design == d) & (S24.rule == r)].iloc[0]
        n = S59[(S59.design == d) & (S59.rule == r)].iloc[0]
        st_o = "是" if str(o.stable).lower() == "true" else "否"
        rows.append(f"| {d.replace('只有', '').replace(' 50', '')}：{r.replace(' + 末日 0.05', '')} | {int(o.n_okx6)} / 6；{o.p_batch_late:.0%} / {o.p_batch_h1315:.0%}；{st_o} | {int(n.n_okx)} / 6；{n.p_batch_late:.0%} / {n.p_batch_h1315:.0%}；{n.stable} |")
    return "\n".join(rows)


def table_361():
    if S61 is None:
        return ""
    rows = ["| 账、口径（每 10 天 + 末日 0.05） | 6 组都四段稳过 | 6 组里最深的尾部平均：2018–2020 / 2021 年以后 / 2013–2015 | 按起息月重抽：2021 年以后 / 2013–2015 | 稳 |", "|---" * 5 + "|"]
    for _, r in S61.iterrows():
        k6 = f"{int(r.n_okx)} / 6" if r.n_k_done == 6 else ("只跑了一组（过）" if r.n_okx == 1 else "只跑了一组（不过）")
        rows.append(f"| {r.book}，{r.口径} | {k6} | {f0(r.deep_early)} / {f0(r.deep_late)} / {f0(r.deep_h1315)} | {r.p_batch_late:.0%} / {r.p_batch_h1315:.0%} | {r.stable} |")
    return "\n".join(rows)


def bullets328():
    if S28 is None or not S28.done.astype(bool).all():
        return "- 第 328 步还在跑。"
    st = [f"{nb} 只{r.replace(' + 末日 0.05', '')}" for nb, r in R28 if str(r28(nb, r).stable).lower() == "true"]
    t5, t7 = r28(50, "每 5 天 + 末日 0.05"), r28(50, "每 7 天 + 末日 0.05")
    out = [f"- 四条里“稳”的：{'、'.join(st)}（6 组错开日子都四段稳过，按起息月重抽都 ≥ 90%）。一年 43～56 次，比每日对冲（约 240 次）少得多。",
           f"- 100 只离额度很远。50 只最紧的两处：每 5 天在 2018–2020 年（6 组里最深 {f0(min(t5.cvar_min_early, t5.cvarx_min_early))}，额度 −51.4），每 7 天在 2021 年以后（最深 {f0(min(t7.cvar_min_late, t7.cvarx_min_late))}，额度 −41.5）。",
           "- 完整报告里 50 只的账没有推荐规则。这两条在 50 只上按现行判定是稳的；要是像完整报告那样要求两段压力行情（2021 年以后、2013–2015）的尾部留 20% 余量，每 7 天在 2021 年以后没有余量（−34 对 −33.2），每 5 天两段都有（−30、−40，6 组里最深的也有）。",
           "- 局限：这一族是看了 2013–2015 年才挑出来的，2013–2015 对它不算检验；两段留出集（2012、2011 年）已被完整报告用掉。成本变低、期限变短时怎样，见下面第 329 步。"]
    return "\n".join(out)


def bullets6():
    D = "6 类各 10"
    out = []
    four = [r for r in R6 if v6(D, r) == "稳过"]
    e10 = t6(D, "每 10 天 + 末日 0.05", "late")
    out.append(f"- **6 类各 10 只**：一组错开日子下四段都稳过的是 {'、'.join(four) or '没有'}（换 6 组、按起息月重抽见上表）。" + (
        f"其中每 10 天 + 末日 0.05 在 2021 年以后离额度只有 {e10.cvar05 + B6['late']:.0f}bp（去掉大行情 {e10.cvar05_x + B6['late']:.0f}bp），很薄；每 5、7 天离得远一些，代价是一年多调 10～20 次。" if e10 is not None and "每 10 天 + 末日 0.05" in four else ""))
    late_fail = [(r, t6(D, r, "late")) for r in R6[4:] if t6(D, r, "late") is not None and not t6(D, r, "late").ok]
    if late_fail:
        out.append("- 完整报告里那几条（第 320 步）放到 6 类各 10 只上，2021 年以后都超额度（含 / 去掉大行情）：" + "、".join(f"{r} {f0(t.cvar05)} / {f0(t.cvar05_x)}" for r, t in late_fail) + "（额度 −41.5）；去掉 2024-09-24～10-11 也不过，尾部不只来自那一段。它们是在随机 50 / 100 只的账上挑的。")
        gr = ["G h₀×0.25", "G h₀×0.5 + 每 20 天 + 末日 0.075", "最后的规则（第 317 步）"]
        ng = ["只在末日查 0.05 带", "每 20 天 + 末日 0.075"]
        tg, tn = [t6(D, r, "h1315") for r in gr], [t6(D, r, "h1315") for r in ng]
        if all(t is not None for t in tg + tn):
            out.append(f"- 2013–2015 年（6 类各 10 只），带 G 的三条过：最差 5% 的平均 {' / '.join(f0(t.cvar05) for t in tg)}，去掉股灾 {' / '.join(f0(t.cvar05_x) for t in tg)}。不带 G 的两条不过：只在末日查 0.05 带含股灾就不过（{f0(tn[0].cvar05)}），每 20 天 + 末日 0.075 含股灾 {f0(tn[1].cvar05)}、去掉股灾 {f0(tn[1].cvar05_x)}（只在末日查带去掉股灾 {f0(tn[0].cvar05_x)}）。去掉股灾以后最差的那些账多是 2014 年 4 月～2015 年 1 月起息的，股灾那段平均是赚的，含股灾时不在尾部。每 5、7、10 天 + 末日 0.05 也不带 G，但调得勤、阈值低，这一段过。")
    parts = []
    for i in IND6:
        rs = [r for r in R6 if v6(f"只有{i} 50", r) == "稳过"]
        parts.append(f"{i}{'：' + '、'.join(rs) if rs else '没有'}")
    out.append("- **单一行业 50 只**：一组错开日子下四段都稳过的——" + "；".join(parts) + "（上表里只有电子信息每 5 天“稳”）。")
    if S52 is not None and S52.done.astype(bool).all():
        st = [d.replace("只有", "").replace(" 50", "") for d, x in zip(S52.design, S52.stable) if str(x).lower() == "true"]
        cs, dz, zb = (S52[S52.design == f"只有{i} 50"].iloc[0] for i in ("消费", "电子信息", "装备制造"))
        out.append(f"- 再勤一点：单一行业每 3 天 + 末日 0.05（第 352 步，一年约 85 次；看了每 5 天的结果才试的一格，试完不再往下试）——五个行业里“稳”的：{'、'.join(st) or '没有'}。"
                   f"消费 6 组错开日子都四段稳过，但 2021 年以后按起息月重抽只有 {cs.p_batch_late:.0%}；"
                   f"电子信息、装备制造在 2013–2015 年反而比每 5 天差（最差 5% 的平均 {f0(dz.cvar05_h1315)} / {f0(zb.cvar05_h1315)}，每 5 天 {f0(t6('只有电子信息 50', '每 5 天 + 末日 0.05', 'h1315').cvar05)} / {f0(t6('只有装备制造 50', '每 5 天 + 末日 0.05', 'h1315').cvar05)}，额度 −63.3）；"
                   "平均在 2018–2020 以后三段比每 5 天低 10～33bp。调得越勤、时点收益越少，跟第 325 步的拆分一致（解释，没单独拆）。")
    R20 = R6[4:]
    def worst(i, rs, p, x=True):
        vals = [min(t6(f"只有{i} 50", r, p).cvar05, t6(f"只有{i} 50", r, p).cvar05_x if (x and p != "h1617") else 0) for r in rs]
        return f"{f0(min(vals))}～{f0(max(vals))}" if f0(min(vals)) != f0(max(vals)) else f0(min(vals))
    if all(t6(f"只有{i} 50", r, p) is not None for i in IND6 for r in R20 for p in P6):
        gr = ["G h₀×0.25", "G h₀×0.5 + 每 20 天 + 末日 0.075", "最后的规则（第 317 步）"]
        cg = [t6("只有消费 50", r, "late") for r in gr]
        out.append(f"- 完整报告那几条（第 320 步）在单一行业上："
                   f"装备制造的 G h₀×0.5 + 每 20 天 + 末日 0.075 和最后的规则四段稳过（2021 年以后最差 5% 的平均 {f0(t6('只有装备制造 50', gr[1], 'late').cvar05)} / {f0(t6('只有装备制造 50', gr[2], 'late').cvar05)}）；"
                   f"消费带 G 的三条 2021 年以后压线不过（{'、'.join(f'{f0(t.cvar05)} / {f0(t.cvar05_x)}' for t in cg)}，含 / 去掉大行情），2013–2015 年都过；"
                   f"“其他”五条在 2016–2017 年都已超额度（{worst('其他', R20, 'h1617')}，额度 −36.6）；"
                   f"材料化工、电子信息 2021 年以后差得远（{worst('材料化工', R20, 'late', False)}、{worst('电子信息', R20, 'late', False)}）。")
    xs = []
    for i in IND6:
        t = t6(f"只有{i} 50", "每 5 天 + 末日 0.05", "late")
        if t is not None and t.cvar05 < -B6["late"] and t.cvar05_x >= -B6["late"]:
            other = [P6L[q] + " " + f0(min(t6(f"只有{i} 50", "每 5 天 + 末日 0.05", q).cvar05, t6(f"只有{i} 50", "每 5 天 + 末日 0.05", q).cvar05_x if q != "h1617" else 0))
                     for q in P6 if q != "late" and not t6(f"只有{i} 50", "每 5 天 + 末日 0.05", q).okx]
            xs.append(f"{i}（{f0(t.cvar05)} → 去掉大行情 {f0(t.cvar05_x)}" + (f"；另外 {'、'.join(other)} 也不过" if other else "") + "）")
    if xs:
        out.append("- 不过的行业里，" + "、".join(xs) + "：每 5 天 + 末日 0.05 在 2021 年以后的超额度来自 2024-09-24～10-11 那段一起大涨，去掉那段就在额度以内。同一个行业的股票一起涨，偏离一起攒；这里试过的规则都没挡住。")
    m10 = [t6(D, "每 10 天 + 末日 0.05", q) for q in ("h1617", "early", "late")]
    if all(t is not None for t in m10):
        dm = [t["mean"] - g(DIV, "每天检查 0.05 带", q, "mean") for t, q in zip(m10, ("h1617", "early", "late"))]
        out.append(f"- 跟第一节比：每 10 天 + 末日 0.05 一年调的次数跟每天查 0.05 带差不多（约 36 次），2016 年以后三段平均高 {min(dm):.0f}～{max(dm):.0f}bp，最差 5% 的平均在 2016–2020 两段好得多、2021 年以后差约 {g(DIV, '每天检查 0.05 带', 'late', 'cvar05') - m10[2].cvar05:.0f}bp（{' / '.join(f0(t.cvar05) for t in m10)}，每天查带 {' / '.join(f0(g(DIV, '每天检查 0.05 带', q, 'cvar05')) for q in ('h1617', 'early', 'late'))}）；每天查带在 2013–2015 年不过。多出来的平均几乎都是时点收益（见下表），来源没有完全查清（第 326 步），是风险。")
    return "\n".join(out)


def main():
    BUD = {p: g(DIV, ORDER[0], p, "budget") for p in PARTS}
    r0, rd = count_309(True), count_309(False)
    bud_txt = " / ".join(f"−{BUD[p]:.1f}" for p in PARTS)
    R = "每 15 天 + 0.10"
    daily_money = " / ".join(f"{g(DIV, R, p, 'c0') * YUAN * NDIV / 1e4:.1f}" for p in PARTS)

    def desc(des, r):
        return (f"{NAME[r]}（一年 {rng(des, [r], 'tr', fmt=u0)} 次，成本占每日对冲 {rng(des, [r], 'cost_ratio', fmt=u0, scale=100)}%，"
                f"平均 {tri(des, r, 'mean')}，最差 5% 的平均 {tri(des, r, 'cvar05')}）")

    def groups(des, rules=None):
        """稳过（带规则：三段过）/ 打平但去掉大行情没全过 / 6 组里部分过。"""
        rules = rules or ORDER
        v = {r: verdict(des, r) for r in rules}
        a_ = [r for r in rules if v[r] in ("稳过", "三段过")]
        b_ = [r for r in rules if v[r].startswith("三段过，")]
        c_ = [r for r in rules if v[r].endswith("组过")]
        return a_, b_, c_, v

    def summary(des):
        a_, b_, c_, v = groups(des)
        s_ = [r for r in a_ if v[r] == "稳过"]
        t_ = [r for r in a_ if v[r] == "三段过"]
        out = "稳过的：" + ("；".join(desc(des, r) for r in s_) if s_ else "没有")
        if t_:
            out += "。三段过（没算去掉大行情，不算稳过）的：" + "；".join(desc(des, r) for r in t_)
        if b_:
            out += "。打平、但去掉大行情没全过的：" + "；".join(f"{desc(des, r)}，{v[r].split('，')[1]}" for r in b_)
        if c_:
            out += "。6 组里部分过的：" + "；".join(f"{desc(des, r)}，{v[r]}" for r in c_)
        return out

    # 调仓间隔
    ind_lines = []
    for ind in IND:
        des = f"只有{ind} 50"
        a_, b_, c_, v = groups(des, IND_RULES)
        parts_ = ["稳过 " + "、".join(NAME[r] + ("（三段过）" if v[r] == "三段过" else "") for r in a_) if a_ else "没有稳过的"]
        if b_:
            parts_.append("打平但去掉大行情没全过 " + "、".join(NAME[r] for r in b_))
        if c_:
            parts_.append("部分组过 " + "、".join(f"{NAME[r]}（{v[r]}）" for r in c_))
        ind_lines.append(f"{ind}：" + "，".join(parts_))
    repl = {r: [i for i in IND if verdict(f"只有{i} 50（有放回）", r) in ("稳过", "三段过")] for r in ("每天检查 0.05 带", "每 10 天 + 0.10")}
    repl_txt = "；".join(f"{NAME[r]}：{'、'.join(v) if v else '没有'}" for r, v in repl.items())

    pj = {nb: pick10(nb, "压力项") for nb in (50, 100)}
    pg = {nb: pick10(nb, "G–P") for nb in (50, 100)}
    j_dm = max(abs(v) for nb in (50, 100) for v in diff10(nb, pj[nb], "mean"))
    j_dc = max(abs(v) for nb in (50, 100) for v in diff10(nb, pj[nb], "cvar05"))
    j_dt = [v for nb in (50, 100) for v in diff10(nb, pj[nb], "tr")]
    g_dm = [v for nb in (50, 100) for v in diff10(nb, pg[nb], "mean", ("h1617", "early", "late"))]
    g_dm15 = [v for nb in (50, 100) for v in diff10(nb, pg[nb], "mean", ("h1315",))]
    kk = lambda nb, k, p: f10(nb, f"G–P κ{k}", p, "mean")
    md = f"""# 卖出 call 整本账的对冲（简化版）

（2026-11-21 初稿，11-22 加第四～六节。先看分散化的账，再看单一行业的账。第一、二节的数据是研究日志第 272 步存的逐份结果，加上补跑的每 2～60 天等规则，只有 2016 年以后三段；第五、六节加上 2013–2015 年起息的一段。交易成本拆成手续费和冲击。完整说明见 `call_临界点与ETF_报告.pdf`，但那份按"最差 5% 那一本、额度 41.5"判，这份按用户 11-21 定的"最差 5% 的平均、每段各自的额度"判，"打平"一列跟那份不一样。）

## 先看这一张表

（判定：平均 ≥ 0，最差 5% 的账的平均比每日对冲少赚的不超过额度，每段各自的额度；2018–2020、2021 年以后、2013–2015 去掉大行情也要过。"稳" 另外要求换 6 组错开日子都过、按起息月重抽 ≥ 90% 过；表里前三行在"起息日涨停第二天接着建仓"的新口径下也都稳（第 354 步）；随机 50 / 100 只的两条换成完整报告的"留出股票"（没进过第 271 步以后任何一本账的 249 只）也过（第 355 步）。参数挪一点（每 4～8 天、末日阈值 0.04～0.06）三种账也都四段稳过（第 357 步，一组错开日子；随机 50 只每 8 天只剩 2bp 余量）。规则：每 N 个交易日把每只股票调回 δ（各股错开），每周最后一个交易日偏离超过 0.05 的也调回。这一族是看了 2013–2015 年才挑出来的，2013–2015 对它不算检验。完整报告的 G 和最后的规则见那份报告；放到 6 个行业各 10 只上没有一条稳：原口径 2021 年以后都超额度；改成起息日涨停第二天接着建仓（第 350 步），最后的规则四段稳过，但 2021 年以后按起息月重抽只有 82%。）

{table_top()}

## 结论

1. **判定**：平均 PnL ≥ 0，而且最差 5% 的账的平均比每日对冲少赚的不超过额度；额度 = 那一段每日对冲一年的交易成本（{bud_txt}bp；2013–2015 是 −63.3），每段都要满足。
2. **分散化的账（6 个行业各 10 只）**：2016 年以后三段（第一节）——{summary(DIV)}。**加上 2013–2015 年**（第五、六节）：每天查 0.05 带在 2013–2015 年平均 {f0(f21('6 类各 10', '每天查 0.05 带', 'mean'))}、不过；一组错开日子下四段都稳过的是 {four6()}。{stab6()}完整报告里的 G 和最后的规则（在随机 50 / 100 只上挑的）放到这种账上，2021 年以后都超额度；改成起息日涨停第二天接着建仓后，最后的规则四段稳过，但 2021 年以后按起息月重抽只有 82%，不算稳（第六节第 350 步）。
3. **调仓间隔越长**（只按时间调）：平均 PnL 在 2016–2020 两段到每 15～30 天以后就不再明显增加（2018–2020：每 15 天 {f0(g(DIV, '每 15 天', 'early', 'mean'))}、每 30 天 {f0(g(DIV, '每 30 天', 'early', 'mean'))}、每 60 天 {f0(g(DIV, '每 60 天', 'early', 'mean'))}）；2021 年以后每 60 天更高（{f0(g(DIV, '每 60 天', 'late', 'mean'))}，去掉 2024-09-24～10-11 仍有 {f0(g(DIV, '每 60 天', 'late', 'mean_x'))}），但账与账之间差得很大，期初对冲后不动三段是 {tri(DIV, '期初对冲后不动', 'mean')}，正负都有，不稳；我们推测这是持仓离 δ 很远时碰上的涨跌方向，没有拆开检验。最差 5% 的平均从每 10 天往后一直变深（2021 年以后：每 10 天 {f0(g(DIV, '每 10 天', 'late', 'cvar05'))}、每 30 天 {f0(g(DIV, '每 30 天', 'late', 'cvar05'))}、每 60 天 {f0(g(DIV, '每 60 天', 'late', 'cvar05'))}）；更短的间隔在 2021 年以后也不浅（每 3、5 天 {f0(g(DIV, '每 3 天', 'late', 'cvar05'))}、{f0(g(DIV, '每 5 天', 'late', 'cvar05'))}）。交易成本占每日对冲从每 10 天的 {rng(DIV, ['每 10 天'], 'cost_ratio', fmt=u0, scale=100)}% 只降到每 60 天的 {rng(DIV, ['每 60 天'], 'cost_ratio', fmt=u0, scale=100)}%，期初对冲后不动也还要 {rng(DIV, ['期初对冲后不动'], 'cost_ratio', fmt=u0, scale=100)}%（建仓、平仓两笔省不掉）。所以不是越长越好：再拉长省得越来越少，尾部越来越重。
4. **随机 100 只**：{summary('随机 100')}。**随机 50 只**：{summary('随机 50')}。{four28()}
5. **单一行业 50 只**：2016 年以后三段——{'；'.join(ind_lines)}。四段都看（第六节）：{ind6()}。按“起息日涨停第二天接着建仓”的新口径，电子信息、装备制造的每 5、7 天都稳（第 359 步）。
6. **"隔一段才看"为什么平均高**：一年调的次数差不多时（每天查 0.05 带和只按时间调的每 7 天都约 35 次；这里的每 7 天不带末日检查），每 7 天多出来的几乎都是 delta 盈亏差（扣掉省下的成本，含约 1bp 的持股资金利息；三段每 7 天 {" / ".join(f0(g(DIV, '每 7 天', p, 'mean') - g(DIV, '每 7 天', p, 'saved')) for p in PARTS)}，每天查带 {" / ".join(f0(g(DIV, '每天检查 0.05 带', p, 'mean') - g(DIV, '每天检查 0.05 带', p, 'saved')) for p in PARTS)}）。分界不在"按时间还是按偏离"：只在末日查 0.05 带也是按偏离调，这一项却是这几条里最大的（{" / ".join(f0(g(DIV, '最后交易日 0.05 带', p, 'mean') - g(DIV, '最后交易日 0.05 带', p, 'saved')) for p in PARTS)}）。分界在"每天盯"还是"隔一段才看"：每天盯的带一偏就调，正好在大涨大跌之后马上调掉。四段都拆过（第五、六节）：多出来的几乎全是"偏离跟第二天涨跌的协动"这一块（2016 年以后三段，每天查带 {' / '.join(f0(v) for v in s25('每天查 0.05 带', 'timing'))}，每 10 天 + 末日 0.05 {' / '.join(f0(v) for v in s25('每 10 天 + 末日 0.05', 'timing'))}）；按自然年拆（第 326 步）：每 10 天 + 末日 0.05、只在末日查带的时点收益 {s26('每 10 天 + 末日 0.05', 'years'):.0f} 年里年年为正（每天查带 {s26('每天查 0.05 带', 'pos'):.0f} / {s26('每天查 0.05 带', 'years'):.0f} 年）；不触板的日子里个股第二天往回走一点（一阶自相关平均 {pm(NL26.ac1_nolimit.mean())}，{int((NL26.ac1_nolimit < 0).sum())} / {len(NL26)} 年为负），跟它正负号一致，但逐年强弱对不上；算上涨跌停连板，平均反而是弱的“接着走”；事先定的按年对照只有每 10 天 + 末日 0.05 对得上，只在末日查带对不上。所以来源只查清了一部分。规则本身不看涨跌，不是押方向；但如果这种规律变弱，隔一段才看的规则平均会往"只剩省下的成本"那边掉，这是风险，不是理由。
7. **每日对冲本身**（6 个行业各 10 只）：每份权利金 {" / ".join(f"{a(DIV, p, 'premium'):.0f}" for p in PARTS)}bp，绝对 PnL 平均 {tri(DIV, ORDER[0], 'abs0_mean')}bp / 份，最差 5% 的平均 {tri(DIV, ORDER[0], 'abs0_cvar05')}。权利金按起息日 BS 价（加权历史波动、不加点）算，实际卖价更高时绝对 PnL 整体上移，"比每日对冲"的数不变。

## 规则

δ = 期权的 BS delta。持股和偏离都按"合约对应股数"（300 万 ÷ 起息日股价）的比例算：偏离 0.05 = 持股比 δ 多或少合约对应股数的 5%（平值时约 15 万元市值）。所有规则都在起息日收盘建仓到 δ、到期平仓，只在收盘成交；收盘涨停买不进、跌停卖不出。末日 = 每周最后一个交易日（一般是周五）。以前单份合约用的"最多 7 天不对冲"在这些规则里不用。

| 规则 | 什么时候看 | 怎么调 |
|---|---|---|
| 每日对冲（基准） | 每个交易日收盘 | 调回 δ |
| 每天查 0.05 带 | 每个交易日收盘 | 偏离超过 0.05 就调回 δ；离上次成交满 30 个交易日也调回 δ（第一次在 1～30 天里随机，各股错开） |
| 每 N 天（N = 2～60） | 每只股票每隔 N 个交易日 | 调回 δ。各股票错开日子（第一次在 1～N 天里随机）；那天涨跌停调不了就第二天接着调 |
| 每 N 天 + 末日 H | 同"每 N 天"，另外每个末日收盘 | 每 N 天照常调回 δ；末日偏离超过 H 的股票也调回 δ（那天涨跌停调不了就不调，等下一次）。H = 0.10（N = 10、15、30、60）或 0.075（N = 20） |
| 只在末日查 0.05 带 | 只在末日收盘 | 偏离超过 0.05 就调回 δ（涨跌停调不了就等下一个末日），其余日子不动 |
| 期初对冲后不动（参照） | 不再看 | 起息日建仓到 δ 以后一直不动，到期平仓。持仓离 δ 越来越远，是方向敞口，只作参照 |

## 设定

- **账**：每个起息月从当月起息的合约里挑股票，每只股票卖一份 1 年期平值 call，名义本金 300 万（1bp = 300 元）。分散化 = 6 个行业各挑 10 只（共 60 只）；单一行业 = 同一个行业挑 50 只。每个起息月抽 500 本账。
- **绝对 PnL**（每份合约一年）= 收到的权利金 − 到期赔付 + 股票对冲盈亏（含买股票的资金成本，年化 2%）− 交易成本。权利金 = 起息日的 BS 价，波动率用加权历史波动，不加点。
- **比较**：除了"绝对 PnL"，其余的 PnL 都是跟"每日 delta 对冲"比：PnL = 规则的绝对 PnL − 每日对冲的绝对 PnL（bp / 份），它 = 省下的交易成本 + 少调带来的 delta 盈亏差。
- **成本**：手续费买入万 2、卖出万 7；冲击按前 20 个交易日的平均成交额和日波动率（加权历史波动 ÷ √252）算（Bucci 等 2019）。只在收盘成交；收盘涨停买不进、跌停卖不出。
- **最差 5% 的平均**（判定用，用户 11-21 定）：把这一段所有账（起息月数 × 500 本）的 PnL 从低到高排，最差那 5% 的账的平均。表里也列了"最差 1%"= 第 1% 位置那一本的值，只作参考。每种规则取 6 组错开日子的平均。
- **打平**（用户定）：平均 PnL ≥ 0，而且最差 5% 的平均 ≥ −额度，起息 2016–2017 / 2018–2020 / 2021 年以后三段都满足；6 组错开日子都要满足。额度每段各自定（用户 11-21）= 那一段每日对冲一年的交易成本（按随机 50 只的账算，同一段所有账用同一条线）：{bud_txt}bp。表里"a / b / c"就是这三段。
- **稳过** = 打平，而且去掉几段大行情（2018–2020 的 4 个大周一：2019-02-25、2019-05-06、2020-02-03、2020-07-13；2021 年以后是 2024-09-24～10-11；2013–2015 是股灾 2015-06-15～09-30 和 2016-01-04～07）以后也打平。"每天查 0.05 带"没算去掉大行情那一项，打平只写"三段过"。注意：第一、二节的打平已经要求 6 组错开日子都过；第五、六、七节的"稳过"只看一组错开日子，"稳"才另外要求 6 组都过、按起息月重抽 ≥ 90%。
- **几个词**：δ = 卖一份 call 该持有多少股票（每日对冲就是每天调到 δ）；错开日子 = 每只股票第一次调仓的日子随机定，换 6 组随机数重跑，看结论是不是靠运气；按起息月重抽 = 以起息月为单位有放回地抽 1000 次，看有多少次还过；额度 = 多亏的钱不能超过那一段每日对冲一年的交易成本；时点收益 = 偏离 δ 跟第二天涨跌的配合，比如大涨后没马上补买、第二天股价回落，就少亏一笔。表里的数四舍五入到整数，比如 −41 对额度 −41.5 是过的。
- **打平只看"比每日对冲"的那张表**。绝对 PnL 的尾部里大部分是每日对冲本身就有的亏损（每日对冲自己最差 5% 的平均就有 {tri(DIV, ORDER[0], 'abs0_cvar05')}），不用来判打平。

## 一、分散化的账：6 个行业各 10 只（共 60 只）

**每日对冲本身的 PnL**（bp / 份 / 年；数据截止时还没到期的合约，赔付按最后一天的 BS 价算）：

{table_daily(DIV)}

（股票对冲盈亏跟期权那一腿（权利金 − 赔付：{" / ".join(f0(a(DIV, p, 'premium') - a(DIV, p, 'payoff')) for p in PARTS)}）大部分抵掉，剩 {" / ".join(f0(a(DIV, p, 'premium') - a(DIV, p, 'payoff') + a(DIV, p, 'hedge')) for p in PARTS)}，再扣交易成本。绝对 PnL 平均为负，说明按加权历史波动定的权利金不够覆盖每日对冲以后剩下的亏损和成本。）

![每份合约一年的交易成本（手续费 + 冲击），三段](cost_div.png)

**交易成本**（bp / 份 / 年；三段）。{NDIV} 份的账用每日对冲，一年交易成本 {daily_money} 万元。

{table_cost()}

（次 / 年 = 成交次数 ÷ 存续天数 × 252，存续天数沿用完整报告的算法、含到期后几天，按实际约 253 天算要再多约 3%。）

![对冲效果：省下的交易成本、平均 PnL、最差 5% 的账的平均，三段](effect_div.png)

**对冲效果**（bp / 份；三段；都是比每日对冲。平均 ≥ 0、"最差 5% 的平均"在额度 {bud_txt} 以内，就是打平）：

{table_effect(DIV)}

**调仓间隔越长会怎样**（只按时间调；最后一行是参照）：

![调仓间隔 N 跟平均 PnL、最差 5% 的平均、成本的关系，三段](interval_div.png)

{table_interval(DIV)}

![分散化的账：最差的那些账，三段](tail_div.png)

![各规则的平均 PnL 和账与账之间的标准差，三段；每日对冲在原点](frontier_div.png)

![每日对冲和各规则的绝对 PnL：平均、最差 5% 的平均，三段](abs_div.png)

**绝对 PnL**（bp / 份 / 年；三段；= 每日对冲的绝对 PnL + 上面"比每日对冲多赚"的部分，按每本账算；不用来判打平）：

{table_abs(DIV)}

**换成随机挑 50 / 100 只**（参考；平均 PnL 100 只跟 50 只几乎一样，只列 50 只）：

{table_rand()}

## 二、单一行业的账：同一个行业 50 只

行业按证监会分类；医药每批只有 45～54 只，挑 50 只几乎就是整批，不单列；"其他" = 不属于另外五类的（主要是电力、金融、商务服务、建筑）。各行业的结果（bp / 份；三段）：

{table_ind()}

![单一行业 50 只：省下的交易成本、平均 PnL、最差 5% 的账的平均，三段](effect_ind.png)

![单一行业 50 只：平均 PnL 和账与账之间的标准差（颜色 = 行业，形状 = 规则）](frontier_ind.png)

**各行业的绝对 PnL**（bp / 份 / 年；三段）：

{table_ind_abs()}

- 省下的交易成本只看规则，跟行业几乎无关；差别在平均 PnL 和尾部。
- 单一行业多出来的尾部，一部分是行业一起动（"其他"、电子信息），一部分只是每批可挑的股票少（消费、材料化工）。每批里不放回地挑会低估尾部；改成有放回挑，打平的行业：{repl_txt}。

## 三、整本账风险换成因子模型：贪心 G 和论文的做法（第 309、309b 步）

（用户 11-21 问 Bergault–Guéant 2021《Size matters for OTC market makers》能不能用。这篇解的是场外做市商给很多资产报价，用因子模型把整本账的风险 q′Σq 降维；没有对冲规则可以照搬。这一节用**随机挑 50 / 100 只**的账（每个起息月 200 本），四段多加一段 2013–2015（2015 年大涨、股灾那段，没参与挑选）；判定同上（最差 5% 的平均、每段额度，2013–2015 的额度约 −63）。）

| 规则 | 怎么调 |
|---|---|
| 原来的贪心 G（对照，第 283、306 步） | 每周最后一个交易日，用这本账股票前 60 天的收益算整本账偏离组合的风险；超过阈值就按对风险的贡献从大到小、每轮调回 10% 的股票，直到不超（最多 10 轮）。阈值 h₀×0.25。"每轮挑贡献最大的 10%"是我们自己定的挑法 |
| 贪心 + 因子风险（第 309 步） | 同上，只把风险换成论文的因子模型：每个检查日用整批股票前 60 天收益的前 k 个主成分当因子（k = 1、2、3），残差照论文记 0，或者保留成对角；每种 3 档阈值，共 18 格 |
| 论文版（第 309b 步） | 照论文的目标（罚整本账因子风险）和"按价值函数差做决定"：每只股票单独判，把它调回 δ 能让 (γ/2)·5 天·整本账方差降多少，大于调它的手续费（按万 4.5）就调，各只同时判。价值函数用"一周内持仓不动"近似、成本率不含冲击，是我们的改写。k = 1、3 × 残差两种 × γ 五档，共 20 格 |

两种做法各自只用 2016–2020 两段挑格子（两段都打平里平均之和最大），2021 年以后、2013–2015 当检验。

![2016–2020 两段的平均–标准差（所有格子；空心 = 这一段没打平）](f309_frontier.png)

{table_309()}

![选中的格子在四段上的结果；红线是每段的额度](f309_picks.png)

- **贪心 + 因子风险**：保留残差时，结果跟原来的贪心 G（对照）几乎相同（按起息月配对差在 1bp 以内，逐本相关 0.97 以上）；1 个和 3 个因子的格子在 2016–2020 并列，选哪个没有含义。阈值按"中位数之比"换算到原来的 h₀，同一档下因子版一年多调 1～2 次。照论文把残差记 0：2016–2020 两段都打平的，50 只 {r0[50][0]} 格里只有 {r0[50][1]} 格、100 只 {r0[100][0]} 格里 {r0[100][1]} 格（保留残差的是 {rd[50][1]} / {rd[50][0]}、{rd[100][1]} / {rd[100][0]}）。只看因子时，单只股票自己的大偏离看不见，不会被调。
- **论文版**：一年调 35～37 次；2021 年以后 50、100 只都超额度（最差 5% 的平均 {f0(f9(50, '论文版 k3d γ3000', 'late', 'cvar05'))} / {f0(f9(100, '论文版 k3d γ3000', 'late', 'cvar05'))}）；2013–2015 两种账都打平，平均 {f0(f9(50, '论文版 k3d γ3000', 'h1315', 'mean'))} / {f0(f9(100, '论文版 k3d γ3000', 'h1315', 'mean'))}（这一段对这一类规则不算干净的样本外）。选中的 γ3000 在网格边上，但已经饱和：γ 从 1000 到 3000，一年只多调 0.5 次、平均只多 0.2bp。
- 所以论文的因子模型放进贪心 G 不改变结论，论文做法的对冲版（我们的改写）2021 年以后两种账都过不了；100 只上贪心 G h₀×0.25 本身按现行判定 2021 年以后去掉大行情也不过（表里那一行；随机 100 只的稳的规则见开头那张表），50 只在新判定下这一类规则 2021 年以后都不过。第一主成分平均能解释 28%～32% 的方差。

## 四、整本账风险加"一起跳"的压力项，和按协方差部分调仓（第 310、310b 步）

（用户 11-21 问很多标的期权做市那篇（Baldacci–Derchu–Manziuk 2020）有没有启发，要求"测跳跃压力项""两个都测了吧"。账、判定、选法、对照都同第三节：随机 50 / 100 只，每个起息月 200 本，四段。）

| 规则 | 怎么调 |
|---|---|
| 原来的贪心 G（对照） | 同第三节，阈值 h₀×0.25 |
| 贪心 G + 压力项（第 310 步） | 整本账风险² = 原来的样本风险² + J² ×（偏离在大盘方向上的总暴露）² ÷ n²。大盘 = 整批股票等权日收益，每只股票对大盘的 β 用前 60 天估；J = λ × 当天之前 750 个交易日里大盘单日涨跌绝对值的 99% 分位（只用当时已有的数据，2017—2019 年约 5%～7%）。涨跌对称，不押方向。λ = 1、2、3 × 阈值 h₀×0.25、×0.5，共 6 格。阈值用原来的 h₀，加了压力项风险只会更大，所以会多调 |
| G–P 部分调仓（第 310b 步） | 每周最后一个交易日，偏离不全调回 δ，而是按 Gârleanu–Pedersen（2013）的线性二次解只调一部分：大盘方向的偏离调得快，能互相抵掉的调得慢，快慢由 κ（风险厌恶 ÷ 成本）和第 309 步的因子模型（3 个因子 + 对角残差）定。论文假设成本是二次的，我们的手续费按比例收，所以这里只当"按协方差定调仓速度"的一种做法。κ = 3、10、30、100、300、1000、100000，不设带；κ ≤ 300 另试带 0.02（新持仓跟原持仓差不到 0.02 就不调），共 12 格。κ 越大调得越全，κ = 100000 约等于每周全调回 δ |

两种做法各自只用 2016–2020 两段挑格子（两段都打平里平均之和最大），2021 年以后、2013–2015 当检验。G–P 第一次选中的 κ300 在格子边上，补了 κ1000、100000 再选，仍是 κ300。独立核对查出 J 一开始算错（2016–2017 年把还没有股票数据的日子当成大盘不动，J 最多低了约 25%），改正后压力项全部重跑；50 只选中的格子从 J×1、h₀×0.25 变成 J×3、h₀×0.5，两格平均之和只差 0.4bp，等于并列。

![2016–2020 两段的平均–标准差（所有格子；空心 = 这一段没打平；κ 标在 G–P 不设带的点旁）](f310_frontier.png)

![G–P：κ 跟平均 PnL、最差 5% 的平均的关系（2016–2020 两段）](f310_kappa.png)

{table_310()}

![选中的格子在四段上的结果；红线是每段的额度](f310_picks.png)

- **压力项**：在四段上都跟原来的贪心 G 几乎一样（平均差 ≤ {j_dm:.1f}bp，最差 5% 的平均差 ≤ {j_dc:.1f}bp），一年多调 {min(j_dt):.0f}～{max(j_dt):.0f} 次。J 从 1 倍加到 3 倍：阈值 h₀×0.25 时尾部变化不到 0.5bp；h₀×0.5 时尾部好 2～3.5bp（2016–2020 两段），一年也多调约 7 次。一种可能的原因是样本协方差里本来就有大盘那个方向（推测，没有直接验证）。50 只 2021 年以后照旧超额度（{f0(f10(50, pj[50], 'late', 'cvar05'))}），100 只 2021 年以后含大行情过、去掉大行情 {f0(f10(100, pj[100], 'late', 'cvar05_x'))} 不过，跟原来的 G 一样。
- **G–P 部分调仓**：κ 小的（每周只往 δ 调一小部分）尾部远超额度。κ 从 3 加到 1000，尾部一路变好；平均先升后降，两段平均之和在 κ300 最高（2018–2020 单看在 κ100）。κ300 再往上，平均回落、尾部继续变好不少（50 只 2018–2020：κ300 {f0(f10(50, 'G–P κ300', 'early', 'cvar05'))}、κ1000 {f0(f10(50, 'G–P κ1000', 'early', 'cvar05'))}）；κ100000（每周几乎全调）平均回到原来的 G 的水平（50 只两段 {f0(kk(50, 100000, 'h1617'))} / {f0(kk(50, 100000, 'early'))}）。慢慢调回 δ 等于把偏离留着，尾部变差。选中的 κ300 平均比原来的 G 高 {min(g_dm):.0f}～{max(g_dm):.0f}bp（2013–2015 年高 {min(g_dm15):.0f}～{max(g_dm15):.0f}bp），代价是一年约 51 次（每周每只都调一点；加带 0.02 少约四成，κ300 是 51 次降到 29 次）和 2021 年以后更深的尾部：50 只 {f0(f10(50, pg[50], 'late', 'cvar05'))}、100 只 −{-f10(100, pg[100], 'late', 'cvar05'):.2f}（额度 −41.48，差 0.04bp，按判定不过）。
- 所以两种都不改推荐：试过的这两种改法，都没有让 50 只的账 2021 年以后回到额度以内，也没有让 100 只去掉大行情以后过。这只说明这两种改法不行，不说明别的调仓规则也不行。前几节的结论不变。
- 我们的成本没有每笔最低佣金，G–P 那种很多小额交易的做法在实际柜台上会更贵；当天调不了的股票，G–P 先按全部股票算再把它们恢复原样，是近似。

## 五、2013–2015 年起息：第一、二节那几条规则（第 321 步）

（第一、二节只有 2016 年以后三段。这一段有 2015 年的大涨和股灾，没参与第一、二节那些规则的挑选，但"每 N 天 + 末日 0.05"一族是看了这一段才挑的。这一节用第 289 步逐份合约的结果，每份只有一组错开日子；第六节用按日历推进的模拟器和另一组错开日子，同一条规则的数会差几 bp 到十几 bp（单一行业差到 40bp），以第六节为准。账的抽法同第一、二节（种子另取），每个起息月 500 本、36 个起息月；每份合约的结果是第 289 步存的，每份只有一组错开日子（第一、二节是 6 组的平均）。额度 = 这一段每日对冲一年的交易成本 63.3bp；"稳过" = 去掉股灾那段（2015-06-15～09-30、2016-01-04～07）也打平。）

**分散化和随机挑**（平均 / 最差 5% 的平均（去掉股灾），bp / 份；* = 这一族的格子来自第 281b 步（3M / 6M 合约），第 289b 步看了 2013–2015 年的结果才把它挑出来，这一段对它不算检验）：

{table_321a()}

**单一行业 50 只**（最差 5% 的平均（去掉股灾））：

{table_321b()}

![2013–2015：平均–标准差（实心 = 含股灾打平，红圈 = 去掉股灾不过）](f321_frontier.png)

![2013–2015：6 类各 10 只和随机 100 只，各规则的平均和尾部](f321_bars.png)

- **每天查 0.05 带在 2013–2015 年所有账上都不过，而且平均为负**（6 类各 10 只 {f0(f21('6 类各 10', '每天查 0.05 带', 'mean'))}，随机 100 只 {f0(f21('随机 100', '每天查 0.05 带', 'mean'))}，单一行业 {f0(min(f21(f'只有{i} 50', '每天查 0.05 带', 'mean') for i in IND))}～{f0(max(f21(f'只有{i} 50', '每天查 0.05 带', 'mean') for i in IND))}）：每份省下的成本约 {f21('6 类各 10', '每天查 0.05 带', 'saved'):.0f}bp（按账直接算），抵不过少调带来的 delta 盈亏差。第一节"分散化的账只有它稳过"只在 2016 年以后成立。按起息年拆（每份合约的平均）：亏都在 2014 年起息的合约（{f0(y21('每天查 0.05 带', '2014', 'd'))}，去掉股灾那段反而更差 {f0(y21('每天查 0.05 带', '2014', 'x'))}），它们经历的是 2014 年下半年到 2015 年上半年的一起大涨；2013、2015 年起息的是 {f0(y21('每天查 0.05 带', '2013', 'd'))}、{f0(y21('每天查 0.05 带', '2015', 'd'))}。同一批合约上每 10 天 + 末日 0.05 是 {f0(y21('每 10 天 + 末日 0.05', '2014', 'd'))}（去掉股灾 {f0(y21('每 10 天 + 末日 0.05', '2014', 'x'))}）。也就是说拖累它的是那段大起大落，不是股灾本身。
- **为什么**（第 323 步，逐日拆 2014 年起息的合约，描述）：分两部分看。
    - 比每日对冲亏的 {f0(m23('band', 'all'))}：大部分来自 2015 年 3～5 月的单边上涨（{f0(m23('band', 'rally'))}）。这段里调得少的规则都亏，每 10 天亏得更多（{f0(m23('e10', 'rally'))}）。
    - 每 10 天、每 10 天 + 末日 0.05 最后是正的：它们在 2014 年 12 月、2015 年 1 月和 2015 年 7～9 月这几段大起大落里赚回来（{f0(m23('e10', 'swing'))}、{f0(m23('e10h05', 'swing'))}），带在这几个月只有 {f0(m23('band', 'swing'))}（下图左）。
    - 不是因为带离 δ 远：它的持仓平均只偏 {C23[(C23.cohort == '2014') & (C23.rule == 'band')].dev_abs.iloc[0]:.3f}，比每 10 天（{C23[(C23.cohort == '2014') & (C23.rule == 'e10')].dev_abs.iloc[0]:.3f}）贴得更近。差别在成交的时点。卖 call 的对冲是涨了买、跌了卖；带只在偏离超过 0.05 时成交，成交多落在股价大涨大跌的日子：成交当天涨跌幅绝对值的平均 {t23('band', 'absr0'):.1f}%，每 10 天 {t23('e10', 'absr0'):.1f}%，每日对冲 {t23('daily', 'absr0'):.1f}%（带的成交里也含 30 天上限强制调的）。它卖出的那天股价平均跌 {-t23('band', 'r0_sell'):.1f}%，卖出以后 5 天平均涨 {t23('band', 'f5_sell'):.1f}%；每 10 天卖出以后是 {t23('e10', 'f5_sell'):.1f}%，每日对冲 {t23('daily', 'f5_sell'):.1f}%。也就是常卖在反弹之前。
    - 按登记的拆法（比每日对冲多赚 = 偏离 × 第二天股价变化 + 省下的成本 + 偏离那部分持股的资金利息，最后一项 ≤ 2bp），2014 年起息的合约：带 {f0(cz('2014', 'band', 'd'))} = {f0(cz('2014', 'band', 'dpnl'))}（偏离 × 股价变化）+ {u0(cz('2014', 'band', 'cost_saved'))}（省下的成本）；每 10 天 {f0(cz('2014', 'e10', 'd'))} = {f0(cz('2014', 'e10', 'dpnl'))} + {u0(cz('2014', 'e10', 'cost_saved'))}；每 10 天 + 末日 0.05 {f0(cz('2014', 'e10h05', 'd'))} = {f0(cz('2014', 'e10h05', 'dpnl'))} + {u0(cz('2014', 'e10h05', 'cost_saved'))}。几个大起大落的月份里，差别几乎全在"偏离 × 股价变化"这一项（每 10 天 {f0(m23('e10', 'swing', 'dpnl'))}，带约 {f0(m23('band', 'swing', 'dpnl'))}）。"偏离 × 股价变化"再拆成两块：持仓平均落后 δ、股价又平均在涨的"漂移"，三条规则三年都是负的（2014 年起息：带 {f0(cz('2014', 'band', 'drift'))}、每 10 天 {f0(cz('2014', 'e10', 'drift'))}）；其余是偏离跟第二天涨跌的协动（"时点"），三年里每 10 天是 {" / ".join(f0(cz(y, 'e10', 'timing')) for y in ('2013', '2014', '2015'))}、每 10 天 + 末日 0.05 是 {" / ".join(f0(cz(y, 'e10h05', 'timing')) for y in ('2013', '2014', '2015'))}，带只有 {" / ".join(f0(cz(y, 'band', 'timing')) for y in ('2013', '2014', '2015'))}（依次是 2013、2014、2015 年起息）。带也拿到一些时点上的收益，但比按时间调的少得多，2014 年是负的，又被漂移抵掉，所以 2014 年那批整体亏。
    - 这是解释，不是新规则：按"跌后反弹"去设计规则就是押方向，不做；也只有这一段的证据（2013、2015 年起息的合约上，带卖出以后也反弹得多一些，但那两年带是赚的）。

![2014 年起息的合约：比每日对冲多赚的逐月累计；成交之后 5 天的股价](f323.png)
- 第一、二节其余几条：6 类各 10 只上只有每 10 天 + 末日 0.10、每 20 天 + 末日 0.075 含股灾打平，去掉股灾都远超额度（{f0(f21('6 类各 10', '每 10 天 + 末日 0.10', 'cvar05_x'))}、{f0(f21('6 类各 10', '每 20 天 + 末日 0.075', 'cvar05_x'))}）；只按时间调（每 10 天）、只在末日查带都不过。
- 这一段稳过的，都是每 5～10 天调一次加末日检查（一年 {u0(f21('6 类各 10', '每 10 天 + 末日 0.05', 'tr'))}～{u0(f21('6 类各 10', '每 5 天 + 末日 0.05', 'tr'))} 次）。6 类各 10 只上，每 5、7、10 天 + 末日 0.05 和每 5 天 + 末日 0.10（后者表里没列，见研究日志第 321 步）都稳过（每 10 天 + 末日 0.05 平均 {f0(f21('6 类各 10', '每 10 天 + 末日 0.05', 'mean'))}、最差 5% 的平均 {f0(f21('6 类各 10', '每 10 天 + 末日 0.05', 'cvar05'))}，去掉股灾 {f0(f21('6 类各 10', '每 10 天 + 末日 0.05', 'cvar05_x'))}）；随机 100 只上每 5、7 天 + 末日 0.10 也稳过（表里没列）。八种账（加上随机 50 只和五个行业）全部稳过的只有每 5 天 + 末日 0.05；每 7 天 + 末日 0.05 在"其他"不过，每 10 天 + 末日 0.05 在装备制造不过、在"其他"去掉股灾不过。这一族的格子来自第 281b 步，第 289b 步看了 2013–2015 年才挑出来，这一段对它不算检验；它在 2016 年以后这些账上的结果见第六节。
- 单一行业里消费每个起息月只有 49～57 只，挑 50 只几乎是整批，尾部低估，不能读成"消费好对冲"。

## 六、分散化和单一行业的账，四段都看（第 320、322、324 步）

（第一、二节只有 2016 年以后三段；第五节显示 2013–2015 年分散化的账上只有"每 N 天 + 末日 0.05"一族稳过。这里把这一族（第 322 步）和完整报告里最新的几条规则（第 320 步）放到 6 类各 10 只和五个单一行业 50 只的账上，四段都看。账的抽法同第一、二节（2013–2015 年种子另取），每个起息月 500 本；每本账一组错开日子；判定同前：每段各自的额度，"稳过" = 2018–2020、2021 年以后、2013–2015 去掉大行情也过。）

| 规则 | 怎么调 |
|---|---|
| 每 N 天 + 末日 0.05（N = 5、7、10） | 每只股票每 N 个交易日收盘调回 δ（各股错开）；另外每周最后一个交易日，偏离超过 0.05 的也调回 δ。这一族的格子来自第 281b 步（3M / 6M 合约），第 289b 步看了 2013–2015 年才挑出来，所以 2013–2015 对它不算检验；它没在 2016 年以后的 1 年期账上调过参数 |
| 每 10 天 + 末日 0.075 | 同上，末日阈值 0.075 |
| 只在末日查 0.05 带 | 第一节那条：只在每周最后一个交易日查，偏离超过 0.05 才调回 |
| 每 20 天 + 末日 0.075 | 每 20 个交易日调回 δ（各股错开）+ 末日 0.075 |
| G h₀×0.25 | 第三节的贪心 G：整本账风险超过阈值才调，先调对风险贡献最大的那只 |
| G h₀×0.5 + 每 20 天 + 末日 0.075 | 三者都用（完整报告第 311 步） |
| 最后的规则（第 317 步） | G h₀×0.5 + 按波动分档的定期调（波动低的每 10 天、中的每 20 天、高的每 40 天）+ 末日 0.075 |

**6 类各 10 只**（平均 / 最差 5% 的平均（去掉大行情），bp / 份；加粗 = 这一项不过；额度 −36.6 / −51.4 / −41.5 / −63.3）：

{table_6a()}

![6 类各 10 只：四段的平均–标准差（实心 = 这一段打平，红圈 = 去掉大行情不过）](f320_div.png)

![6 类各 10 只：各规则四段的尾部和额度](f320_tail.png)

**单一行业 50 只**（"稳过"，或者不过时最差那一段的尾部平均）：

{table_6b()}

![单一行业 50 只：四段的平均–标准差](f320_ind.png)

**换错开日子、按起息月重抽**（第 324 步，事先定的："稳" = 6 组错开日子都四段稳过，而且 2021 年以后、2013–2015 按起息月重抽 1000 次都 ≥ 90% 过）：

{table_6c()}

![第 324 步：每条规则 6 组错开日子的四段尾部（红虚线 = 额度）](f324.png)

{bullets6()}

**起息日被涨停挡住时第二天接着建仓**（第 350 步，口径检查）：按日历推进的模拟器原来在起息日被涨停挡住、建不了仓时不顺延，要等检查日才补（完整报告第 338 步发现）。把第 320 步压线的几格改成第二天接着建重算（最差 5% 的平均，括号里去掉大行情；额度 −41.5）：

{table_350()}

- 6 类各 10 只的最后的规则、装备制造的 G h₀×0.25（压线，2021 年以后去掉大行情 −41.2，额度 −41.5）翻成四段稳过，但 2021 年以后按起息月重抽只有 82% / 60%，按“稳”的口径仍不稳。其余几格仍不过（“其他”的 G h₀×0.25 卡在 2016–2017 年：−51.4 → −42.8，额度 −36.6）。
- 2013–2015 年变化最大（6 类各 10 只带 G 的三条尾部好 9～12bp），那几年起息日触板的合约多；别的段尾部变化 −1.6～+8.6bp。
- 每 5、7 天 + 末日 0.05（第 351 步，6 类各 10 只、随机 50 / 100 只，原来那组错开日子）：新口径下尾部变化 −0.3～+6.8bp（几乎只好不坏，2021 年以后好 0.4～1.5bp）；平均变化 −1.2～+0.6bp，四段稳过都不变。新口径下也补做了换 6 组错开日子和按起息月重抽（第 354 步）：六格都“稳”，6 组都四段稳过，重抽 ≥ 97.9%。

**单一行业按新口径**（第 359 步）：电子信息、装备制造的每 5、7 天 + 末日 0.05，按“起息日涨停第二天接着建仓”补做换 6 组错开日子和按起息月重抽：

{table_359()}

- 新口径下四格都“稳”；原口径下只有电子信息每 5 天稳，装备制造卡在 2013–2015 年按起息月重抽（74%）。
- 原口径下，起息日被涨停挡住的合约要等到下一个清零日或周末的 0.05 检查才建仓（最多约 5 个交易日）；新口径第二天就建，跟每日对冲一样。起息当天就涨停的合约在单一行业的账里扎堆（2024 年 10 月那批电子信息 45%，6 个行业各 10 只 18.5%）。但推迟建仓在不同批里有赚有亏：2024 年 10 月那批（涨停后第二天大跌）原口径晚建仓反而赚了，新口径下这批平均从 +198 降到 +53（电子信息每 7 天），原口径的平均是虚高的；稳不稳的变化主要来自 2015 年 5 月等几批（装备制造每 5 天这批的 5% 分位从 −131 变成 −57）。
- 其他、材料化工、消费按新口径也跑了（第 360 步，原来那组错开日子）：六格都仍不过，都卡在 2021 年以后。“其他”是 −102 / −97，去掉 2024 年 9 月底那段只剩 −31 / −23；材料化工去掉大行情 −51 / −65；消费最接近，每 7 天 −41.6 对额度 −41.5、差 0.15bp，但按起息月重抽只有 52%。

**换成本、行权价、期限**（第 327 步：6 类各 10 只上"稳"的每 5、7 天 + 末日 0.05，同完整报告第 331 步的情景；额度是那个情景下随机 50 只每日对冲的成本（1 年期合约是一年的成本，期限情景是存续期的成本），跟着情景变；平均 / 最差 5% 的平均（去掉大行情），加粗 = 不过；期限只有两段的合约）：

{table_327()}

![第 327 步：换成本、行权价、期限后的尾部和额度（上），平均-标准差（下）](f327.png)

{bullets327()}

**电子信息 50 只的每 5 天 + 末日 0.05 换同样的情景**（第 353 步；单一行业里只有这一条“稳”）：

{table_353()}

- 跟 6 类各 10 只一样：手续费 × 1.5、冲击 × 2、行权价 90% / 110% 下四段稳过；手续费减半、不算冲击、两样都减半时不过；期限 3 / 6 个月不过。
- 不同的是卡的地方：电子信息 2021 年以后尾部浅，低成本情景下主要卡在 2013–2015 年（最差 5% 的平均 −53～−58，额度 30～48）。

**"隔一段才看"多出来的平均从哪来**（第 325 步，2016 年以后的逐份合约，三段依次 2016–2017 / 2018–2020 / 2021 年以后，bp / 份）：比每日对冲多赚 = 时点 + 漂移 + 省下的成本 + 偏离的持股资金利息（≤ 2bp）。"漂移" = 持仓平均落后 δ、股价又平均在涨带来的亏；"时点" = 其余，即偏离跟第二天涨跌的协动。

{table_325()}

- 每天查 0.05 带的时点三段只有 {' / '.join(f0(v) for v in s25('每天查 0.05 带', 'timing'))}；每 10 天 + 末日 0.05 一年次数跟它一样，时点是 {' / '.join(f0(v) for v in s25('每 10 天 + 末日 0.05', 'timing'))}，漂移几乎一样（{' / '.join(f0(v) for v in s25('每 10 天 + 末日 0.05', 'drift'))} 对 {' / '.join(f0(v) for v in s25('每天查 0.05 带', 'drift'))}），省下的成本多 3～4bp。所以两者平均的差几乎全在时点；2013–2015 年也一样（第五节）。只在末日查 0.05 带的时点最大。

**时点收益是不是来自个股的短期反转**（第 326 步：四段的合约合在一起按自然年拆；时点 = 所有活着的合约这一年合计 ÷ 合约-日数 × 252，bp / 份 / 年；个股统计各股等权、一年 ≥ 120 天；判定事先写死）。表里几个量：一阶自相关 = 今天涨跌跟明天涨跌的相关，负的是“往回走”；VR(q) = q 天涨跌的方差 ÷（q × 1 天涨跌的方差），小于 1 是 q 天里往回走（Lo & MacKinlay 1988）；Spearman 相关 = 按大小排名算的相关，−1 到 1。

{table_326()}

带 * 的 2026 年只到 10 月 29 日。按年切开加总的时点比整份合约的大 10～35%（年与年之间的那部分为负，按年切开时算进了漂移），不影响正负。

![第 326 步：每年的时点收益（左）和"时点 ÷ 当年方差"对个股 VR(5)（右）](f326.png)

{bullets326()}

## 七、随机 50 / 100 只的账，四段（第 328 步）

（第一节结论第 4 条的随机 50 / 100 只只有 2016 年以后三段。第 291 步在旧判定下看过每 5、7 天 + 末日 0.05 的四段；这里按现行判定重看，并做第 324 步那样的稳健性检查。账 = 完整报告的随机账（每个起息月前 200 本，跟完整报告第 308、311、317 步同一批），每 5、7 天错开调回 δ、每周最后交易日偏离超过 0.05 的也调回。只评估这两条，不选格子。"每 N 天 + 末日 0.05"这一族是看了 2013–2015 年才挑出来的，2013–2015 对它不算检验。）

{table_328a()}

（平均 / 最差 5% 的平均（去掉大行情），bp / 份，原来那组错开日子；加粗 = 不过；额度 −36.6 / −51.4 / −41.5 / −63.3。）

{table_328b()}

![第 328 步：随机 50 / 100 只，6 组错开日子的四段尾部和平均-标准差](f328.png)

{bullets328()}

**更省的一条：每 10 天 + 末日 0.05**（第 361 步，一年约 36 次；原口径 + “起息日涨停第二天接着建仓”的新口径）：

{table_361()}

- 只在随机 100 只上“稳”（两种口径都是）：比每 7 天少调约 8 次，四段平均高 5～15bp（原口径 +45 / +76 / +64 / +83），尾部更深一些但离额度还远。
- 6 类各 10 只两种口径都不稳（2021 年以后按起息月重抽 76% / 86%）；随机 50 只两种口径都超额度（2021 年以后 −44～−48、2013–2015 去掉股灾 −64～−65）。
- 没查成本、行权价、期限。

**换成本、行权价、期限**（第 329 步：同第 327 步的情景和额度，账换成随机 50 / 100 只，原来那组错开日子；表里是"稳过"，或者不过时超额度比例最大的那一段的尾部平均）：

{table_329()}

![第 329 步：随机 50 / 100 只换成本、行权价、期限（上：尾部 ÷ 额度，低于 −1 就不过；下：平均-标准差）](f329.png)

{bullets329()}

**换一批没进过这些账的股票**（第 355 步）：完整报告第 341 步用 249 只没进过第 271 步以后任何一本账的股票（"留出股票"）建了一批账，只测了它自己的规则。把这两条也放上去，账、额度都照它的，判定事先写死。只有 2018–2020（50 只 28 个起息月、100 只只有 2020 年的 10 个）和 2021 年以后两段。

{table_355()}

- 四格在两段都过：换一批没进过第 271 步以后任何一本账的股票（同一段行情）也过。按“起息日涨停第二天接着建仓”的新口径也过（2018–2020 尾部好 4～9bp，2021 年以后几乎不变）。
- 同一批账上，完整报告第 341 步的只在末日查 0.05 带 2021 年以后是 −89（100 只）/ −107（50 只），远超额度；这两条离额度很远。
- 局限：行情还是同一段；这批股票第三阶段前期逐份比较时用过；一半多是 20% 涨跌幅的创业板；100 只的账之间重叠大，尾部的抽样误差约 10bp；2013–2015 没有数据。

**尾部从哪来**（第 356 步，描述，只用已有的账）：最差 5% 的账比一般的账少赚的部分（缺口）里，有多少是“起息在不利的月份、整批都差”（最差账所在那一批本来就差），其余是同一批里抽到了哪些合约。三段都是去掉大行情的口径：

{table_356()}

- 起息批的共同部分 2021 年以后占三到五成、2013–2015 年四到七成，跟完整报告第 333 步对最后的规则拆出来的差不多（40% / 56%）；50 只的账同一批里抽到哪些合约影响更大。
- 最差的账分散在很多批里（2021 年以后 36～51 批），不是一两个月的事。最多的批：2021 年以后是 2023 年 2 月～2024 年 1 月起息的（存续期里有 2024 年初的大跌）；2018–2020 年是 2020 年 2 月起息的（疫情那段大跌）；2013–2015 年去掉股灾后是 2014 年 8～10 月起息的（存续期正是 2014 年底到 2015 年上半年的大涨）。这只是按起息月看出来的，没有逐日拆。
{bullets358()}

**参数挪一点还过不过**（第 357 步，同完整报告第 332 步对最后的规则做的参数邻域）：每次只动一个参数——调仓间隔挪一天（每 4、6、8 天），或末日阈值挪 0.01（0.04、0.06）。三种账、四段、一组错开日子。表里是四段里离额度最近的余量（bp，越大越安全）和那一段：

{table_357()}

- 21 格全部四段稳过，主推的两条不是刚好卡在挑中的点上。
- 放松的方向余量变小：随机 50 只每 8 天在 2021 年以后只剩 2.1bp（只有一组错开日子，换错开日子可能不过）；每 8 天平均比每 7 天高约 4bp。
- 调得更勤（每 4 天）平均低约 7bp，尾部却没有变浅，有的账余量反而更小，跟第 352 步一样（“调得越勤、时点收益越少”是推测，这一步没量）。末日阈值挪 0.01，平均差不多（±1.3bp）；改成 0.04 时余量还略大。

## 注意

- 末日规则是看了数据以后定的。2013–2015 年起息的合约（经历 2015 年大涨和股灾）按现行判定重算见第五、六节；"每 N 天 + 末日 0.05"一族是看了 2013–2015 年才挑出来的，这一段对它不算检验。单一行业 2013–2015 年的尾部对错开日子很敏感（两种抽相位的办法差到 40bp），以第六节的 6 组错开日子为准。
- 按日历推进的模拟器（第三、四、六、七节的规则）在起息那天被涨停挡住、建不了仓时不顺延，要等下一个检查日或清零日才补，每日对冲第二天就补上。完整报告第 338 步对最后的规则量过：顺延后平均少 0.4～1.4bp、尾部好 0.3～10bp。第六节第 350、351 步把压线的几格和每 5、7 天 + 末日 0.05 按新口径重算了（结论不变：完整报告的规则在 6 类各 10 只上没有稳的；每 5、7 天 + 末日 0.05 仍稳，第 354 步在新口径下补做了 6 组错开日子和重抽）；其余的数都是原口径。
- 样本只有存续的股票（不含退市），尾部偏乐观。
- 最差 5% 的平均由少数几段行情决定，起息批在日历上重叠，这个数本身估得不稳。只按时间调、间隔 ≤ 10 天时，2021 年以后的尾部主要来自 2024-09-24～10-11（去掉这段，每 10 天 {f0(g(DIV, '每 10 天', 'late', 'cvar05'))} → {f0(g(DIV, '每 10 天', 'late', 'cvar05_x'))}、每 3 天 {f0(g(DIV, '每 3 天', 'late', 'cvar05'))} → {f0(g(DIV, '每 3 天', 'late', 'cvar05_x'))}）；更长的间隔和加了末日检查的规则，去掉这段以后尾部不变或更深（每 30 天 {f0(g(DIV, '每 30 天', 'late', 'cvar05'))} → {f0(g(DIV, '每 30 天', 'late', 'cvar05_x'))}、每 15 天 + 末日 0.10 {f0(g(DIV, '每 15 天 + 0.10', 'late', 'cvar05'))} → {f0(g(DIV, '每 15 天 + 0.10', 'late', 'cvar05_x'))}），尾部不来自这一段。
"""
    DST.write_text(md)
    print("written", DST, len(md))


if __name__ == "__main__":
    main()
