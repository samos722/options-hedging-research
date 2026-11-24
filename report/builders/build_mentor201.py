"""给带教的报告：11-16 的两个问题——止损线（第 199、200 步）和 t+几（第 201 步）。用户 11-17："就刚才带教说的所有这些东西，你都测一下，然后做一个pdf"。
数字读 outputs/stocks/grid711/p3/final_stop199/、final_stop200/、final_tplus201/；图读 outputs/report_stop199/、report_stop200/、report_tplus201/。
只跟每日对冲（只在收盘）比，不做方法之间的比较。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_mentor201
页面上的负号用 ASCII "-"（Hiragino 没有 U+2212）。
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from fontTools import subset as ftsub
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D9, D0, D1 = P3 / "final_stop199", P3 / "final_stop200", P3 / "final_tplus201"
OUTFILE = ROOT / "report" / "exports" / "带教的两个问题_止损线和t+几.pdf"
FIG = Path(tempfile.gettempdir()) / "mentor201_figs"
FIG.mkdir(exist_ok=True)
for src, dst in ((ROOT / "outputs" / "report_stop199" / "frontier_stop.png", "stop199.png"), (ROOT / "outputs" / "report_stop200" / "frontier_stop.png", "stop200.png"),
                 (ROOT / "outputs" / "report_tplus201" / "frontier_everyN.png", "everyN.png"), (ROOT / "outputs" / "report_tplus201" / "windows_k.png", "windows.png")):
    shutil.copyfile(src, FIG / dst)
FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
BASE = "每日 delta｜收盘"
G711 = "711 只三组合起来"
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
PRODS = (("sb", "雪球"), ("call", "call"))
LS = (2, 5, 10, 20, 50, 100, 200, 500)
NS = (1, 2, 3, 4, 5, 7, 10, 15, 20)
CAPS = (2, 3, 5, 7, 10, 20, 0)
REC = ("盘中推荐 WW γ100｜每 30 分钟", "收盘推荐 WW γ1000｜收盘")


def rd(d, f):
    return pd.read_csv(d / f)


T9 = {p: rd(D9, f"table_{p}.csv") for p, _ in PRODS}
T0 = {p: rd(D0, f"table_{p}.csv") for p, _ in PRODS}
J9 = {p: rd(D9, f"judge_{p}.csv") for p, _ in PRODS}
J0 = {p: rd(D0, f"judge_{p}.csv") for p, _ in PRODS}
U9 = {p: rd(D9, f"updown_{p}.csv") for p, _ in PRODS}
U0 = {p: rd(D0, f"updown_{p}.csv") for p, _ in PRODS}
T1 = {p: rd(D1, f"table_{p}.csv") for p, _ in PRODS}
J1 = {p: rd(D1, f"judge_{p}.csv") for p, _ in PRODS}
Y1 = {p: rd(D1, f"by_year_{p}.csv") for p, _ in PRODS}
W1 = {p: rd(D1, f"windows_{p}.csv") for p, _ in PRODS}
WY = {p: rd(D1, f"windows_by_year_{p}.csv") for p, _ in PRODS}
CK1 = {p: rd(D1, f"check_{p}.csv") for p, _ in PRODS}
CW = {p: rd(D1, f"check_windows_{p}.csv") for p, _ in PRODS}
CK9 = {p: rd(D9, f"check_{p}.csv") for p, _ in PRODS}
CK0 = {p: rd(D0, f"check_{p}.csv") for p, _ in PRODS}
DROP = {p: json.load(open(D1 / f"drop_{p}.json")) for p, _ in PRODS}
F30 = {"sb": rd(P3 / "final_report30", "frontier.csv"), "call": rd(P3 / "final_report30c", "frontier.csv")}


def g(v, nd=0, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    s = f"{float(v):+.{nd}f}" if sign else f"{float(v):.{nd}f}"
    return s.replace("+0.0", "0.0") if float(s) == 0 else s


def f(v, nd=0):
    return g(v, nd, False)


def t7(T, p):
    return T[p][T[p].group == G711].set_index("rule")


def tg(T, p, rule):
    return T[p][T[p].rule == rule].set_index("group")


def cstar(x):
    """第 163 步的"打平 c"：标准差更大、均值更高时 c < c* 才赢。"""
    if x.d_sd <= 0:
        return "任何 c 都赢" if x.d_mean >= 0 else "—"
    if x.d_mean <= 0:
        return "任何 c 都输"
    return f(x.d_mean / x.d_sd, 2)


CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)


def table(head, body, cls="", hl_=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl_(i, r) if hl_ else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


SEC = []
NC = int(t7(T1, "sb").loc[BASE, "n"])
N4 = int(sum(tg(T1, "sb", BASE).loc[G4, "n"]))
cost_b = {p: t7(T9, p).loc[BASE] for p, _ in PRODS}
stop_rules = lambda step, ver: [(f"止损线 {L}bp｜{ver}" if step == 199 else f"回撤止损 {L}bp｜{ver}") for L in LS]


def rng(p, col, vers=("收盘", "每 30 分钟"), steps=(199, 200)):
    v = []
    for st in steps:
        t = t7(T9 if st == 199 else T0, p)
        for ver in vers:
            v += list(t.loc[stop_rules(st, ver), col])
    return min(v), max(v)


sav_c = {p: (-rng(p, "d_cost", ("收盘",))[1], -rng(p, "d_cost", ("收盘",))[0]) for p, _ in PRODS}
sd_c = {p: rng(p, "d_sd", ("收盘",)) for p, _ in PRODS}
sc_sb = rng("sb", "d_score")
sc_callc = rng("call", "d_score", ("收盘",))
tr500 = {p: t7(T9, p).loc["止损线 500bp｜收盘", "trade_days"] for p, _ in PRODS}
tr7 = {p: t7(T1, p).loc["每 7 天｜收盘", "trade_days"] for p, _ in PRODS}
a1 = {p: t7(T1, p) for p, _ in PRODS}                              # A2 的上限、第一版 A1（挡住不补调、相位 0）
T2 = {p: rd(D1, f"table2_{p}.csv") for p, _ in PRODS}               # A1 修正版（11-17 按独立核对）：挡住就接着调；随机相位 / 相位 0
PS = {p: rd(D1, f"phase_sweep_{p}.csv") for p, _ in PRODS}
Y2 = {p: pd.read_csv(D1 / f"by_year2_{p}.csv", dtype={"year": str}) for p, _ in PRODS}
W2 = {p: rd(D1, f"windows2_{p}.csv") for p, _ in PRODS}             # B 修正版：截到合约结束、涨跌停接着追
WY2 = {p: pd.read_csv(D1 / f"windows2_by_year_{p}.csv", dtype={"year": str}) for p, _ in PRODS}
CW2 = {p: rd(D1, f"check_windows2_{p}.csv") for p, _ in PRODS}
DR2 = {p: json.load(open(D1 / f"windows2_dropped_{p}.json")) for p, _ in PRODS}


def a1r(p, n, ver="随机相位", grp=G711):
    x = T2[p]
    return x[(x.N == n) & (x.version == ver) & (x.group == grp)].iloc[0]


cst = {p: [a1r(p, n).c_star for n in NS[1:]] for p, _ in PRODS}
ccost = [(-a1r(p, n).d_cost) / a1r(p, n).d_sd for p, _ in PRODS for n in NS[1:]]
psr = {p: PS[p].groupby("N").d_score_711.agg(["min", "max"]) for p, _ in PRODS}
any_c1 = bool(any(PS[p].crit1.any() for p, _ in PRODS)) or any(all(a1r(p, n, grp=gg).d_score > 0 for gg in G4) for p, _ in PRODS for n in NS[1:])
capname = lambda nm, c: f"{nm}｜上限 {c} 天" if c else f"{nm}｜不设上限"
a2 = {(p, nm): [a1[p].loc[capname(nm, c), "d_score"] for c in CAPS] for p, _ in PRODS for nm in REC}
a2_7 = {(p, nm): a1[p].loc[capname(nm, 7), "d_score"] for p, _ in PRODS for nm in REC}
a2_dev = max(max(abs(x - a2_7[k]) for x in v) for k, v in a2.items())
idle7 = {(p, nm): a1[p].loc[capname(nm, 7), "idle_days"] for p, _ in PRODS for nm in REC}
tr7c = {(p, nm): a1[p].loc[capname(nm, 7), "trade_days"] for p, _ in PRODS for nm in REC}
wall = {p: W2[p][W2[p].dim == "全部"].set_index("k") for p, _ in PRODS}
pct_sav = {p: (sav_c[p][0] / cost_b[p].cost * 100, sav_c[p][1] / cost_b[p].cost * 100) for p, _ in PRODS}
risk_x = {p: wall[p].loc[1, "dP_sd"] / wall[p].loc[1, "saved_cost"] for p, _ in PRODS}
_wc = {p: W2[p].set_index(["dim", "cell", "k"]) for p, _ in PRODS}
limx = {p: _wc[p].loc[("t 当天涨跌停", "是", 1), "exposure_sd"] / _wc[p].loc[("t 当天涨跌停", "否", 1), "exposure_sd"] for p, _ in PRODS}
wy2 = {p: WY2[p].set_index(["k", "year"]) for p, _ in PRODS}
neg_years = {p: sorted({y for (k, y), r in wy2[p].iterrows() if r.dP_mean < 0}) for p, _ in PRODS}

# ─────────────────────────── 第 1 页：总结 ───────────────────────────
SEC.append(("sum", f"""
<h1>带教 11-16 的两个问题：止损线、t+几</h1>
<p class="sub">卖出个股雪球、卖出 1 年平值 call · 每 30 分钟可以对冲 · 成本 = 手续费（买万 2、卖万 7）+ 冲击（Y = 0.2）· 涨跌停时买卖不了 · 2021 年以后起息的四组，每个产品 {N4:,} 份合约 · 只跟每日对冲（只在收盘调到 delta）比</p>
<div class="box"><p><b>带教问的</b>：① "例如我们的止损线是 -5% 那这之前我们都不对冲 与每日对冲付出的手续费相较如何?""我们可以接受一定程度的亏损 但是不能太大以及持续扩大"；② "你有验证过这个t+几是我们能忍受的最大风险天数吗""也就是第几天开始 不对冲的盈亏和对冲的盈亏打平了 这个会有什么规律吗"。</p></div>
<ul>
<li><b>止损线能省手续费，但多出来的风险更大</b>（第 §PG[stopsb]§–§PG[stopfig200]§ 页）。止损线 = 因为没调仓、比每天调到 delta 多亏的钱，亏到线就调回 delta，最多 7 天。两种读法都测了：从上次调仓起累计亏到线（第 199 步）、从上次调仓以来的最高点回落到线（第 200 步，"不能持续扩大"）；线从 2bp 到 500bp（-5%）。
  <ul>
  <li>手续费：每日对冲每份付 {f(cost_b['sb'].cost, 1)}bp（雪球）/ {f(cost_b['call'].cost, 1)}bp（call），只在收盘检查止损线能省 {f(sav_c['sb'][0], 1)}–{f(sav_c['sb'][1], 1)} / {f(sav_c['call'][0], 1)}–{f(sav_c['call'][1], 1)}bp。</li>
  <li>代价：标准差多 {f(sd_c['sb'][0])}–{f(sd_c['sb'][1])}bp（雪球）/ {f(sd_c['call'][0])}–{f(sd_c['call'][1])}bp（call）。雪球 32 个版本（两种读法 × 两种检查频率 × 8 条线）按"均值 − 1.5 × 标准差"全部比每日对冲差（{g(sc_sb[0])} 到 {g(sc_sb[1])}）；call 只在收盘检查也全部更差（{g(sc_callc[0])} 到 {g(sc_callc[1])}）。</li>
  <li>只有 call 每 30 分钟检查、线很小（2bp）时两条判定都过，原因跟别的每 30 分钟规则一样：盘中涨上去时能在涨停前买到，不是止损线本身的作用。</li>
  <li>-5%（500bp）几乎碰不到：每份只调 {f(tr500['sb'], 1)} / {f(tr500['call'], 1)} 天，跟"每 7 天调一次"（{f(tr7['sb'], 1)} / {f(tr7['call'], 1)} 天）一样，两个产品都不过。</li>
  </ul></li>
<li><b>t+几：每天都调最好，7 天上限几乎不起作用</b>（第 §PG[tA1]§–§PG[tA2]§ 页）。
  <ul>
  <li>每 N 天调一次（计划日碰到涨跌停就第二天接着调，每份合约的起点随机）：N = 2 就比每日对冲差（得分 雪球 {g(a1r('sb', 2).d_score, 1)}、call {g(a1r('call', 2).d_score, 1)}），N 越大越差；把起点挨个试一遍，也{'有' if any_c1 else '没有'}一个 N 在四组都比每日对冲好。要比每日对冲好，得不太在乎风险：打平的 c 最多 {f(max(cst['sb']), 2)}（雪球）/ {f(max(cst['call']), 2)}（call），评价用的是 1.5。</li>
  <li>两条推荐规则的上限从 7 天换成 2、3、5、10、20 天或不设，得分最多差 {f(a2_dev, 1)}bp；上限 7 天时，真正被上限逼着调的日子每份只有 {f(min(idle7.values()), 2)}–{f(max(idle7.values()), 2)} 天。</li>
  </ul></li>
<li><b>第几天打平：按风险算一天也不划算；只看平均盈亏，没有打平的那一天，而且随行情变</b>（第 §PG[tB]§–§PG[trule]§ 页）。从每日对冲停 k 天再调回去：
  <ul>
  <li>省下的成本很少：停 1 天 {f(wall['sb'].loc[1, 'saved_cost'], 2)}bp（雪球）/ {f(wall['call'].loc[1, 'saved_cost'], 2)}bp（call），停 7 天 {f(wall['sb'].loc[7, 'saved_cost'], 2)} / {f(wall['call'].loc[7, 'saved_cost'], 2)}bp。</li>
  <li>多出来的盈亏波动大得多：标准差停 1 天 {f(wall['sb'].loc[1, 'dP_sd'])} / {f(wall['call'].loc[1, 'dP_sd'])}bp，停 7 天 {f(wall['sb'].loc[7, 'dP_sd'])} / {f(wall['call'].loc[7, 'dP_sd'])}bp。</li>
  <li>平均盈亏这段样本里每个 k 都略为正（不调仓反而多赚一点），所以按均值没有"打平"的那一天；但 call 有的起息年是负的（{"、".join(neg_years['call'])}），雪球 2024 年起息一年占了大头。这正是"手续费跟对冲误差的权衡"，只比盈亏会很依赖行情。</li>
  </ul></li>
<li><b>规律</b>（第 §PG[trule]§ 页）：省下的成本 ÷ 多出来的风险，波动越高越小（越不能拖），跟 Leland 公式说的一致；涨跌停当天之后停调，风险大 {f(min(limx.values()), 1)}–{f(max(limx.values()), 1)} 倍。</li>
</ul>
<div class="box"><p><b>合起来</b>：不对冲省下的是手续费，换来的是对冲误差。手续费省得慢（停一天省不到 0.2bp），误差涨得快，所以按"均值 − 1.5 × 标准差"看，t+几 = 每天都调；止损线也一样，省下的手续费抵不过多出来的风险。7 天上限在推荐规则上几乎不起作用，不用改。两条推荐规则不变（盘中 WW γ100 每 30 分钟、收盘 WW γ1000）。</p></div>
<p class="note">页码：§PG[map]§ 带教说的每一条测了什么 · §PG[stopdef]§–§PG[stopfig200]§ 止损线 · §PG[tq]§–§PG[trule]§ t+几 · §PG[read]§ 怎么读、局限 · §PG[app]§ 检查和核对</p>
"""))

# ─────────────────────────── 第 2 页：对照表 ───────────────────────────
s30 = {p: a1[p].loc[capname(REC[0], 7), "d_score"] for p, _ in PRODS}
sc_ = {p: a1[p].loc[capname(REC[1], 7), "d_score"] for p, _ in PRODS}
rows = [
    ["11-11 \"比如符合这个规则，我们当天就不对冲\"", "持仓离 delta 不远就不调（不交易带）", "Whalley–Wilmott 带等 7 族规则（第 151b、178b 步）",
     f"两条推荐规则就是这个：盘中 WW γ100（每 30 分钟）比每日对冲 雪球 {g(s30['sb'], 1)}、call {g(s30['call'], 1)}；收盘 WW γ1000 雪球 {g(sc_['sb'], 1)}、call {g(sc_['call'], 1)}"],
    ["11-11 \"如果当天触碰到了某个规则，那我们盘中就可以去提前对冲避免损失扩大\"", "盘中每 30 分钟检查一次，出带就调", "第 176、178、178b 步；11-11 起是主口径",
     "call 上好处大（盘中涨上去时在涨停前买到）；雪球上小"],
    ["11-11 \"第二天如果市场朝着我们不利的方向变化…一旦触碰到了它，就要去平掉这个昨天delta敞口\"；11-16 \"止损线是 -5% 那这之前我们都不对冲\"",
     "没调仓、比每天调到 delta 多亏的钱累计到线，就调回 delta", "第 199 步（新）", f"第 §PG[stopsb]§–§PG[stopjudge]§ 页"],
    ["11-16 \"不能太大以及持续扩大\"", "从上次调仓以来的最高点回落到线就调", "第 200 步（新）", f"第 §PG[stopsb]§–§PG[stopjudge]§ 页"],
    ["11-16 \"与每日对冲付出的手续费相较如何\"", "每条线省多少手续费、冲击，换来多少风险", "第 199、200 步", f"第 §PG[stopsb]§、§PG[stopcall]§ 页"],
    ["11-11 \"t+几是我们能忍受的最大天数\"；11-16 \"你有验证过…第几天开始…打平…规律\"", "最多几天不调；停 k 天省多少、风险多大",
     "第 201 步（新，现在的口径）；以前第 73、85 步和 10-31 第一阶段（旧口径）", f"第 §PG[tq]§–§PG[trule]§ 页"],
    ["11-11 \"这个规则 你可以自由发挥 可以用量价指标 趋势指标 等等\"", "用指标决定调不调",
     "股价走了多少才调（股价容忍带，第 178b 步）；宏观、事件、美股、市场波动做成附加条件（第 189、197 步）",
     "股价走 5% 才调：雪球不过、call 每 30 分钟版过（同别的每 30 分钟规则）；附加条件里只有\"前一晚美股大动、开盘调回 delta\"稳定，但吃的是盘中回吐。个股的量价、趋势信号没有单独做成规则：按信号决定多拿或少拿股票就是押方向（11-07 定的不做）"],
]
SEC.append(("map", f"""
<h2>一、带教说的每一条，测了什么</h2>
{table(["带教的原话", "我们的理解", "怎么测（研究日志第几步）", "结果"], rows, cls="wide", text_cols=4, widths=[175, 130, 150, 265])}
<p class="note">比较都在同一套主口径下：局部波动模型的 delta；手续费 + 冲击（冲击按当天成交额和日波动）；收盘和盘中涨停价买不进、跌停价卖不出；雪球净 delta 不超过 2 倍名义本金；最多 7 天不对冲。得分 = 每份合约损益的均值 − 1.5 × 标准差（Cao 等 2021），判定 1 = 2021 年以后四组得分都比每日对冲高，判定 2 = 四组的剩余 delta 暴露（损益对股价涨跌的斜率的绝对值）都不比每日对冲大。</p>
"""))

# ─────────────────────────── 第 3 页：止损线的定义 ───────────────────────────
SEC.append(("stopdef", f"""
<h2>二、止损线：规则怎么定</h2>
<h3>"亏损"指什么</h3>
<p>带教拿止损线跟每日对冲比，所以"亏损"= <b>因为没调仓、比一直调到 delta 多亏的钱</b>（偏离盈亏）。从上次调仓起，每到一个检查点累加一次：</p>
<p style="margin-left: 14px">A = Σ（手里的股数 − 上一个检查点的 delta）×（这一个检查点的股价 − 上一个检查点的股价），按名义本金算。</p>
<p>A 是正的说明不调仓反而多赚了，负的说明多亏了。不含成本（成本单独报）。</p>
<h3>两种读法</h3>
{table(["", "什么时候调回 delta", "对应带教的话", "研究日志"], [
    ["累计版", "A ≤ −L（从上次调仓起累计亏到 L）", "“止损线是 -5% 那这之前我们都不对冲”", "第 199 步"],
    ["回撤版", "A 比自上次调仓以来的最高点低 L（赚了又吐回去也算亏）", "“可以接受一定程度的亏损 但是不能太大以及持续扩大”", "第 200 步"]],
    cls="wide", text_cols=4, widths=[60, 290, 290, 80])}
<h3>其余设定</h3>
<ul>
<li>线 L = 2、5、10、20、50、100、200、500bp（按名义本金；500bp 就是带教举的 -5%）。L 越小越接近每日对冲，越大越接近"每 7 天调一次"。</li>
<li>两种检查频率：只在收盘检查；每 30 分钟检查（开盘、7 根 30 分钟线收盘、收盘，盘中用盘中价）。</li>
<li>最多 7 天不调（带教："t+几是我们能容忍不对冲的最大的天数（我们先按照最多能容忍7天来限制范围）"）。有成交就把 A 清零；涨跌停买卖不了时 A 不清零、继续累加。</li>
<li>选线：在 2021 年以前起息的合约上，每种读法、每种频率按得分挑一条线；挑出的这条和 500bp 在 2021 年以后的四组上判定。8 条线全部列出、画成前沿，不只看挑出的那条。</li>
</ul>
<p class="note">文献里没找到"按不调仓带来的累计亏损触发调仓"的对冲规则。最接近的是按偏离大小调的容忍带（Whalley–Wilmott 1993 等），以及交易里"从最高点回落多少就平仓"的跟踪止损（Glynn–Iglehart 1995，是买卖股票的规则）。这里按带教的设计做，报告里写明是带教的规则。</p>
"""))


# ─────────────────────────── 第 4、5 页：止损线的成本和风险 ───────────────────────────
def stop_table(p, st):
    t = t7(T9 if st == 199 else T0, p)
    body = []
    for L in LS:
        r = [f"{L}bp" + ("（-5%）" if L == 500 else "")]
        for ver in ("收盘", "每 30 分钟"):
            x = t.loc[(f"止损线 {L}bp｜{ver}" if st == 199 else f"回撤止损 {L}bp｜{ver}")]
            r += [g(x.d_cost, 1), g(x.d_sd), g(x.d_cvar5), g(x.d_score), f(x.trade_days, 1)]
        body.append(r)
    head = ["线 L", "收盘查：成本差", "标准差差", "最差 5% 差", "得分差", "调仓天数", "30 分钟查：成本差", "标准差差", "最差 5% 差", "得分差", "调仓天数"]
    return table(head, body, cls="wide", widths=[64] + [56] * 10)


for p, nm in PRODS:
    b = cost_b[p]
    d30 = t7(T9, p).loc["每 30 分钟调到 delta｜盘中"]
    SEC.append((f"stop{p}", f"""
<h2>{'三' if p == 'sb' else '四'}、止损线跟每日对冲比：卖出{nm}</h2>
<p>711 只三组合起来（{NC:,} 份），bp / 份，都是"减去每日对冲"。每日对冲每份付成本 {f(b.cost, 1)}（手续费 {f(b.fee, 1)} + 冲击 {f(b.imp, 1)}），调仓 {f(b.trade_days, 1)} 天，标准差 {f(b.sd)}。成本差为负 = 省了；得分差为负 = 比每日对冲差。左边 5 列只在收盘检查，右边 5 列每 30 分钟检查。</p>
<h3>累计版（第 199 步）</h3>
{stop_table(p, 199)}
<h3>回撤版（第 200 步）</h3>
{stop_table(p, 200)}
<p class="note">参照（不是止损线）：每 30 分钟都调到 delta 的成本差 {g(d30.d_cost, 1)}、标准差差 {g(d30.d_sd)}、得分差 {g(d30.d_score, 1)}。最差 5% 差为负 = 最差的 5% 合约亏得更多。</p>
"""))

# 文字读法写在第 5 页下面会挤，单独放在判定页
sb9, sb0 = t7(T9, "sb"), t7(T0, "sb")


def jrows(p, st):
    J = (J9 if st == 199 else J0)[p]
    T = (T9 if st == 199 else T0)[p]
    b = T[T.rule == BASE].set_index("group")
    out = []
    for _, r in J.iterrows():
        if r.rule.startswith("每 30 分钟调到"):
            continue
        x = T[T.rule == r.rule].set_index("group")
        lab = r.rule.replace("｜收盘", "（只在收盘）").replace("｜每 30 分钟", "（每 30 分钟）") + ("，选出" if r.selected else "")
        out.append([("雪球" if p == "sb" else "call"), lab, " ".join(g(v) for v in (x.score - b.score).loc[G4]), "过" if r.crit1 else "不过", "过" if r.crit2 else "不过",
                    g(x.score[G711] - b.score[G711], 1)])
    return out


jr = jrows("sb", 199) + jrows("sb", 200) + jrows("call", 199) + jrows("call", 200)
u9c = U9["call"].set_index(["rule", "half"])
u0c = U0["call"].set_index(["rule", "half"])
e9 = rd(D9, "early_call.csv").set_index("rule")
SEC.append(("stopjudge", f"""
<h2>五、止损线：判定和读法</h2>
{table(["产品", "规则", "四组得分差（711 1 月 / 7 月 / 另外 249 只 / 711 其余月份）", "判定 1", "判定 2", "711 只三组合起来"], jr, cls="wide small", text_cols=2,
       hl_=lambda i, r: "hb" if (r[3] == "过" and r[4] == "过") else "", widths=[40, 230, 250, 50, 50, 90])}
<ul>
<li><b>雪球</b>：两种读法、两种频率、8 条线全部比每日对冲差，判定的 8 条四组都不过。只在收盘检查时省 {f(sav_c['sb'][0], 1)}–{f(sav_c['sb'][1], 1)}bp，标准差却多 {f(sd_c['sb'][0])}–{f(sd_c['sb'][1])}bp；每 30 分钟检查的回撤版线小时还多付成本。累计版触发少：雪球合约平均只存续约 92 天（多数提前敲出），止损线还没碰到，7 天规则就先调了，偏离一直留着。</li>
<li><b>call 只在收盘检查</b>：全部更差。L 越小越好，但在早期样本上每日对冲本身比所有的线都好。</li>
<li><b>call 每 30 分钟检查、线 2bp</b>：两种读法都过两条判定。好处主要在股价涨的合约（累计版：涨的合约均值多 {g(u9c.loc[('止损线 2bp｜每 30 分钟', '上涨'), 'd_mean'], 1)}、跌的 {g(u9c.loc[('止损线 2bp｜每 30 分钟', '下跌'), 'd_mean'], 1)}；回撤版 {g(u0c.loc[('回撤止损 2bp｜每 30 分钟', '上涨'), 'd_mean'], 1)} / {g(u0c.loc[('回撤止损 2bp｜每 30 分钟', '下跌'), 'd_mean'], 1)}），跟所有每 30 分钟的规则一样：盘中涨上去时少拿了股票，亏到线就买，赶在涨停前买到。这不是止损线本身的作用。另外 2bp 在网格最下沿，回撤版更小的线（独立核对事后补算 0.5bp、1bp）在早期样本上还更好；去掉差额最大的 1% 合约，回撤版的得分差从 +253 降到 +98，好处很靠尾部。</li>
<li><b>"-5%"按股价理解</b>（股价离上次调仓走了 5% 才调，已有的股价容忍带）：雪球四组都不过；call 每 30 分钟版两条都过（同上，每 30 分钟的作用）。</li>
<li><b>一个要注意的地方</b>：刚调完仓的下一个检查点，没调仓的盈亏一定是 0（手里的股数正好等于 delta），所以只要线大于 0，只在收盘检查最多隔一天才能调。线再小也不会变回每日对冲。</li>
</ul>
"""))

SEC.append(("stopfig199", f"""
<h2>六、止损线的前沿：累计版（第 199 步）</h2>
{img("stop199.png", 770)}
<p class="note">灰点 = 两份每 30 分钟版报告里的其余方法；蓝线 = 只在收盘检查、红线 = 每 30 分钟检查（L = 2–500bp）；紫色菱形 = 股价走 5% 才调；空心圈 = 早期样本选出的线。虚线以上的点得分比每日对冲高。</p>
"""))
SEC.append(("stopfig200", f"""
<h2>七、止损线的前沿：回撤版（第 200 步）</h2>
{img("stop200.png", 770)}
<p class="note">灰线 = 累计版（同样的 L）。只在收盘检查时两版几乎重合；每 30 分钟检查时回撤版触发得多，雪球离每日对冲近一些，但仍在虚线以下。</p>
"""))

# ─────────────────────────── t+几 ───────────────────────────
SEC.append(("tq", f"""
<h2>八、t+几：问题拆成三个</h2>
<ol>
<li><b>最多几天不调，比每天调好还是差？</b>（A1）每 N 天调一次到 delta，N = 1、2、3、4、5、7、10、15、20，跟每日对冲比成本、风险和得分。这是文献里"按时间调仓"的做法（Toft 1996 推了按时间调仓的期望成本和方差随间隔怎么变；我们只读到摘要）。为了测 N &gt; 7，这一部分关掉了 7 天规则。计划日碰到涨跌停调不了，就第二天接着调；每份合约从哪天开始数（相位）随机定，另外把所有相位都试一遍看范围。</li>
<li><b>两条推荐规则里的 7 天上限要不要改？</b>（A2）上限换成 2、3、5、7、10、20 天、不设，看得分变多少、上限实际逼着调了几天。</li>
<li><b>第几天开始打平，有没有规律？</b>（B）从每日对冲者某天收盘的持仓出发，接下来 k 天不调、第 k + 1 天收盘再调回去，跟照常每天调比：省下的成本（手续费 + 冲击）和多出来的盈亏（敞口）各多少，k = 1–10（停 k 天 = A1 里的每 k + 1 天）。合约中途结束（敲出、到期）就在结束那天调回去；调回去那天涨跌停调不过去，就之后每天接着追，直到跟每日对冲者的持仓一样。每个存续日都当一次起点，再按当天的波动、gamma、是否涨跌停分开看。</li>
</ol>
<h3>两个现成的公式（事先写的预期从这里来）</h3>
<ul>
<li><b>调一次的成本</b>（Leland 1985 式 (22)）≈ ½ × 来回费率 × Γ × S² × σ√Δt × √(2/π)：跟 gamma、日波动成正比。</li>
<li><b>不调带来的误差</b>（Kamal–Derman 1999）：离散对冲误差的标准差 ≈ √(π/4) × vega × σ / √N，调得越少误差越大。</li>
<li>我们按这两个式子推：<b>省下的成本 ÷ 多出来的风险 ≈ 费率 ÷ 日波动</b>，gamma 大约抵消掉。费率万 4.5、日波动 2%–3%，这个比只有千分之几，远小于评价用的 1.5：预期按风险算，停一天都不划算。</li>
</ul>
<h3>以前做过的（旧口径）</h3>
<ul>
<li>10-31 第一阶段 T+几（只算手续费、没有涨跌停、只在收盘）：整天不调几乎不省钱，平均敞口的正负看行情，"能拖几天"是风险预算问题。</li>
<li>第 73 步：推荐规则加 7 天上限几乎不花钱，改成 5 天、3 天都更差；第 85 步：按状态定上限（3–7 天）没有用。</li>
</ul>
<p class="note">这一步的第一版（登记时的做法）有三处被独立核对指出要改，结果都按改过的报：A1 计划日碰到涨跌停原来不补调（要再等 N 天），所有合约同一天开始数；B 原来把跨过合约结束日、调回那天涨跌停的段整个去掉（雪球敲出跟股价路径有关，这样去掉等于用了以后的信息）。第一版的数字留在研究日志里，第 §PG[tA1]§ 页并列了 A1 第一版的得分差。</p>
"""))


def a1_rows():
    out = []
    for n in NS[1:]:
        r = [f"每 {n} 天"]
        for p, _ in PRODS:
            x = a1r(p, n)
            r += [g(x.d_cost, 1), g(x.d_mean, 1), g(x.d_sd), g(x.d_score), cstar(x), f(x.trade_days, 1)]
        out.append(r)
    return out


def a1_rob():
    out = []
    for n in NS[1:]:
        r = [f"每 {n} 天"]
        for p, _ in PRODS:
            r += [g(a1[p].loc[f"每 {n} 天｜收盘", "d_score"]), g(a1r(p, n, "相位 0").d_score), f"{g(psr[p].loc[n, 'min'])} 到 {g(psr[p].loc[n, 'max'])}"]
        out.append(r)
    return out


SEC.append(("tA1", f"""
<h2>九、A1：每 N 天调一次，跟每日对冲比</h2>
<p>711 只三组合起来，bp / 份，减去每日对冲。只在收盘调，关掉 7 天规则；计划日碰到涨跌停就第二天接着调；每份合约的起点随机。每日对冲：雪球调 {f(a1['sb'].loc[BASE, 'trade_days'], 1)} 天、成本 {f(a1['sb'].loc[BASE, 'cost'], 1)}、标准差 {f(a1['sb'].loc[BASE, 'sd'])}；call 调 {f(a1['call'].loc[BASE, 'trade_days'], 1)} 天、成本 {f(a1['call'].loc[BASE, 'cost'], 1)}、标准差 {f(a1['call'].loc[BASE, 'sd'])}。"打平的 c" = 均值差 ÷ 标准差差：评价里对标准差的权重小于它，这个 N 才比每日对冲好。</p>
{table(["", "雪球：成本差", "均值差", "标准差差", "得分差", "打平的 c", "调仓天数", "call：成本差", "均值差", "标准差差", "得分差", "打平的 c", "调仓天数"], a1_rows(), cls="wide small",
       widths=[48] + [49] * 12)}
<h3>换一种做法，得分差变多少</h3>
{table(["", "雪球：第一版（挡住不补调、同一天开始数）", "补调、同一天开始数", "补调、所有起点的范围", "call：第一版", "补调、同一天开始数", "补调、所有起点的范围"], a1_rob(), cls="wide small",
       widths=[48, 120, 100, 120, 100, 100, 120])}
<ul>
<li><b>N = 2 就比每日对冲差，N 越大越差</b>；所有起点、四组里，判定 1 {'有' if any_c1 else '没有'}一个 N 过。</li>
<li><b>省下的成本跟天数不成比例</b>：隔一天调省 {f(-a1r('sb', 2).d_cost, 1)} / {f(-a1r('call', 2).d_cost, 1)}bp，每 20 天调也只省 {f(-a1r('sb', 20).d_cost, 1)} / {f(-a1r('call', 20).d_cost, 1)}bp（每日对冲的一半左右）：攒着一起调，delta 来回变的部分互相抵掉了，但净变化还是要买卖。</li>
<li><b>均值是多了</b>（雪球 {g(min(a1r('sb', n).d_mean for n in NS[1:]))} 到 {g(max(a1r('sb', n).d_mean for n in NS[1:]))}bp，call {g(min(a1r('call', n).d_mean for n in NS[1:]))} 到 {g(max(a1r('call', n).d_mean for n in NS[1:]))}bp），但大部分是这段样本里行情给的（下一页按起息年拆开），标准差多得更多：打平的 c 在 {f(min(min(v) for v in cst.values()), 2)}–{f(max(max(v) for v in cst.values()), 2)}，评价用的是 1.5。</li>
<li><b>第一版为什么差那么多</b>：碰到涨跌停没调成的话，第一版要再等 N 天才调，实际间隔变成 2N；call 碰到涨跌停的合约多，N ≥ 10 时被放大了好几倍（每 10 天 {g(a1['call'].loc['每 10 天｜收盘', 'd_score'])} → {g(a1r('call', 10).d_score)}）。起点不同也会让同一个 N 差几十到上百 bp（上表最后一列），所以主表用随机起点。</li>
<li>跟事先的预期比：方向对（停越久越差）。但打平的 c 比预期的"千分之几"大得多：均值差里大部分是不调仓的盈亏（行情），不是省下的成本；只算省下的成本时是 {f(min(ccost), 2)}–{f(max(ccost), 2)}。另外标准差差是总标准差（几百 bp）变大了多少，多出来的误差是按平方加上去的，所以比多出来的误差本身小。都远小于 1.5，结论不变。</li>
</ul>
"""))

years = sorted(set(Y2["sb"].year))
yrow = []
for p, nm in PRODS:
    for n in (2, 7):
        Y = Y2[p][Y2[p].N == n].set_index("year")
        yrow.append([f"{nm}：每 {n} 天"] + [g(Y.loc[y, "d_mean"], 1) for y in years])
SEC.append(("tA1fig", f"""
<h2>十、A1：前沿和"只看盈亏"</h2>
{img("everyN.png", 700)}
<h3>只看平均盈亏（均值差，按起息年拆开，711 只三组合起来）</h3>
{table(["", *[('最后一批' if y == 'last' else y + ' 年起息') for y in years]], yrow, cls="wide small", widths=[110] + [70] * len(years))}
<p class="note">雪球每隔 N 天调，均值每一年都更高（2024 年起息的那批最多）；call 在 2023、2024 年起息的那两批里每 2 天是负的。"不对冲的盈亏和对冲的盈亏哪天打平"只看均值，答案随行情变。</p>
"""))


def a2_rows():
    out = []
    for c in CAPS:
        r = [f"{c} 天" if c else "不设"]
        for p, _ in PRODS:
            for nm in REC:
                x = a1[p].loc[capname(nm, c)]
                r += [g(x.d_score, 1), f(x.idle_days, 2)]
        out.append(r)
    return out


cc7 = {c: tg(T1, "call", capname(REC[1], c)).score - tg(T1, "call", capname(REC[1], 7)).score for c in (10, 20, 0)}
cc7max = max(float(v.loc[G4].max()) for v in cc7.values())
SEC.append(("tA2", f"""
<h2>十一、A2：两条推荐规则的 7 天上限换成别的天数</h2>
<p>得分差 = 减去每日对冲（711 只三组合起来，bp / 份）；"上限逼着调" = 每份合约平均有几天是因为到了上限才调的。7 天那一行跟两份每 30 分钟版报告逐份相同。</p>
{table(["上限", "雪球 盘中推荐：得分差", "上限逼着调（天）", "雪球 收盘推荐：得分差", "上限逼着调（天）", "call 盘中推荐：得分差", "上限逼着调（天）", "call 收盘推荐：得分差", "上限逼着调（天）"],
       a2_rows(), cls="wide", hl_=lambda i, r: "hb" if r[0] == "7 天" else "", widths=[44] + [76] * 8)}
<ul>
<li><b>上限几乎不起作用</b>：上限 7 天时，每份合约只有 {f(min(idle7.values()), 2)}–{f(max(idle7.values()), 2)} 天是被上限逼着调的（占调仓天数的 {f(min(idle7[k] / tr7c[k] for k in idle7) * 100, 1)}%–{f(max(idle7[k] / tr7c[k] for k in idle7) * 100, 1)}%）。带本身已经会在偏离大的时候调，很少拖到 7 天。</li>
<li><b>换成别的天数，得分最多差 {f(a2_dev, 1)}bp</b>。雪球盘中推荐上限越短略好（2 天 {g(a1['sb'].loc[capname(REC[0], 2), 'd_score'], 1)}、7 天 {g(a2_7[('sb', REC[0])], 1)}、不设 {g(a1['sb'].loc[capname(REC[0], 0), 'd_score'], 1)}），但四组不是都更好；call 盘中推荐几乎不变。</li>
<li>按登记，7 天是带教定的范围，只有某个上限四组都比 7 天好、判定 2 也不变差才写"可以考虑改"。字面上 call 收盘推荐的 10 天、20 天、不设上限都"四组都更好"，但只好 {f(cc7max, 2)}bp 以内（这条规则上 7 天上限只占调仓日的 {f(idle7[('call', REC[1])] / tr7c[('call', REC[1])] * 100, 1)}%），而且判定 2 本来就不过；登记的规则没写"好多少才算"，这是漏洞。差别没有意义，<b>上限不改</b>。</li>
</ul>
"""))


def b_rows():
    out = []
    for k in range(1, 11):
        r = [f"停 {k} 天"]
        for p, _ in PRODS:
            x = wall[p].loc[k]
            r += [f(x.saved_cost, 2), g(x.exposure_mean, 2), f(x.dP_sd, 1), g(x.dP_q05, 1), f"{f(x.p_pos * 100)} / {f(x.p_zero * 100)}", f(x.info_ratio, 3)]
        out.append(r)
    return out


nwin = {p: int(wall[p].loc[1, "n"]) for p, _ in PRODS}
SEC.append(("tB", f"""
<h2>十二、B：停 k 天，省下的成本和多出来的盈亏</h2>
<p>从每日对冲者第 t 天收盘的持仓出发，第 t+1 到 t+k 天收盘都不调，第 t+k+1 天收盘调回每日对冲者的持仓；跟照常每天调比（bp / 份，一段）。合计 = 省下的成本 + 没调仓的盈亏。所有合约结束以前的存续日都当起点（雪球 {nwin['sb']:,} 段、call {nwin['call']:,} 段，711 只三组合起来）。合约在中途结束的段在结束那天调回去（停 10 天时雪球 {f(wall['sb'].loc[10, 'share_truncated'] * 100)}%、call {f(wall['call'].loc[10, 'share_truncated'] * 100)}% 的段）；调回那天涨跌停、要接着追的段占 {f(min(wall[p].loc[k, 'share_extended'] for p, _ in PRODS for k in range(1, 11)) * 100, 1)}%–{f(max(wall[p].loc[k, 'share_extended'] for p, _ in PRODS for k in range(1, 11)) * 100, 1)}%。</p>
{table(["", "雪球：省下的成本", "没调仓的盈亏（均值）", "合计的标准差", "合计 5% 分位", "合计 &gt; 0 / = 0（%）", "均值 ÷ 标准差", "call：省下的成本", "没调仓的盈亏（均值）", "合计的标准差", "合计 5% 分位", "合计 &gt; 0 / = 0（%）", "均值 ÷ 标准差"],
       b_rows(), cls="wide small", widths=[46] + [50] * 12)}
<ul>
<li><b>省下的成本很少，而且跟天数大致成正比</b>：雪球每多停一天约 {f(wall['sb'].loc[10, 'saved_cost'] / 10, 2)}bp，call 约 {f(wall['call'].loc[10, 'saved_cost'] / 10, 2)}bp。</li>
<li><b>风险涨得快</b>：停 1 天，合计的标准差就是省下成本的 {f(risk_x['sb'])} 倍（雪球）/ {f(risk_x['call'])} 倍（call），之后大约跟停的天数成正比。</li>
<li><b>"第几天打平"</b>：按风险看 A1（上两页），一天也不划算。只看均值，合计在每个 k 都略为正（这段样本里不调仓反而多赚一点），所以没有"均值打平"的那一天；按起息年看，call {"、".join(neg_years['call'])} 年起息的合计为负，雪球 2024 年起息的一批占了大头（停 10 天 {g(wy2['sb'].loc[(10, '2024'), 'dP_mean'], 1)}bp，其余年份 {g(min(wy2['sb'].loc[(10, y), 'dP_mean'] for y in sorted(set(WY2['sb'].year)) if y != '2024'), 1)} 到 {g(max(wy2['sb'].loc[(10, y), 'dP_mean'] for y in sorted(set(WY2['sb'].year)) if y != '2024'), 1)}bp），跟 0 分不开。</li>
<li>"均值 ÷ 标准差"是这一段的，不能拿去跟 1.5 比（一份合约一年里有很多段，风险不是简单相加），判定只看 A1、A2，这一页只看规律。合计 &gt; 0 的比例主要由 gamma 的方向决定：call 卖方空 gamma，多数段小赚、少数段大亏，所以比例过半。</li>
</ul>
"""))

SEC.append(("tBfig", f"""
<h2>十三、B：停 k 天的图</h2>
{img("windows.png", 640)}
<p class="note">上面两张：均值，纵轴只有几 bp；灰带是合计均值在各起息年里最低到最高。下面两张：风险，灰带是合计的 5%–95% 分位，红线是标准差，蓝线（省下的成本）贴着 0。</p>
"""))


def cell_rows(p):
    W = _wc[p]
    cells = [("全部", "全部")] + [(d_, f"{d_} 第 {i} 档") for d_ in ("vol", "|gamma|", "gamma 损益量级") for i in (1, 2, 3)] + \
        [("t 当天涨跌停", "否"), ("t 当天涨跌停", "是")] + ([("对冲者的 gamma", "多 gamma"), ("对冲者的 gamma", "空 gamma")] if p == "sb" else [])
    lab = lambda b: {"否": "当天没涨跌停", "是": "当天涨跌停", "多 gamma": "卖方多 gamma", "空 gamma": "卖方空 gamma", "全部": "全部"}.get(
        b, b.replace(" 第 1 档", " 低").replace(" 第 2 档", " 中").replace(" 第 3 档", " 高").replace("gamma 损益量级", "gamma 损益量级（事后加）"))
    out = []
    for a, b in cells:
        x1, x3 = W.loc[(a, b, 1)], W.loc[(a, b, 3)]
        out.append([lab(b), f"{int(x1.n):,}", f(x1.saved_cost, 2), f(x1.exposure_sd, 1), f(x1.cost_over_sd * 1000, 1), g(x1.exposure_mean, 2),
                    f(x3.saved_cost, 2), f(x3.exposure_sd, 1), f(x3.cost_over_sd * 1000, 1), g(x3.exposure_mean, 2)])
    return out


def ratio(p, a, b, k=1):
    return _wc[p].loc[(a, b, k), "cost_over_sd"] * 1000


SEC.append(("trule", f"""
<h2>十四、B：有什么规律（按起点那天的状态分）</h2>
<p>"成本 ÷ 风险" = 省下的成本 ÷ 没调仓盈亏的标准差 × 1000：越大越值得拖。vol、|gamma|、gamma 损益量级（|Γ| × 股价² × σ²，独立核对建议、事后加的）各按三等分（711 只三组合起来、合约结束以前的存续日）。都是起点那天收盘已经知道的。</p>
<h3>卖出雪球</h3>
{table(["", "段数", "停 1 天：省下的成本", "风险", "成本 ÷ 风险 ‰", "盈亏均值", "停 3 天：省下的成本", "风险", "成本 ÷ 风险 ‰", "盈亏均值"], cell_rows("sb"), cls="small", widths=[130, 60, 70, 50, 62, 56, 70, 50, 62, 56])}
<h3>卖出 call</h3>
{table(["", "段数", "停 1 天：省下的成本", "风险", "成本 ÷ 风险 ‰", "盈亏均值", "停 3 天：省下的成本", "风险", "成本 ÷ 风险 ‰", "盈亏均值"], cell_rows("call"), cls="small", widths=[130, 60, 70, 50, 62, 56, 70, 50, 62, 56])}
<ul>
<li><b>波动越高越不能拖</b>：成本 ÷ 风险 从 vol 低到高，雪球 {f(ratio('sb', 'vol', 'vol 第 1 档'), 1)} → {f(ratio('sb', 'vol', 'vol 第 3 档'), 1)}‰，call {f(ratio('call', 'vol', 'vol 第 1 档'), 1)} → {f(ratio('call', 'vol', 'vol 第 3 档'), 1)}‰（停 1 天）。跟公式说的"≈ 费率 ÷ 日波动"一致。</li>
<li><b>gamma 没有抵消</b>：公式说 gamma 高低不影响这个比，但实际 |gamma| 高的时候比更大（雪球 {f(ratio('sb', '|gamma|', '|gamma| 第 1 档'), 1)} → {f(ratio('sb', '|gamma|', '|gamma| 第 3 档'), 1)}‰，call {f(ratio('call', '|gamma|', '|gamma| 第 1 档'), 1)} → {f(ratio('call', '|gamma|', '|gamma| 第 3 档'), 1)}‰），跟事先的预期不一样，原因没有拆（按单位股价算的 gamma 跟 1/σ 成正比，|gamma| 三档里混着 vol）。</li>
<li><b>涨跌停当天之后停调，风险大得多</b>：没调仓盈亏的标准差，雪球 {f(_wc['sb'].loc[('t 当天涨跌停', '是', 1), 'exposure_sd'])} vs {f(_wc['sb'].loc[('t 当天涨跌停', '否', 1), 'exposure_sd'])}bp，call {f(_wc['call'].loc[('t 当天涨跌停', '是', 1), 'exposure_sd'])} vs {f(_wc['call'].loc[('t 当天涨跌停', '否', 1), 'exposure_sd'])}bp。</li>
<li><b>所有格子里成本 ÷ 风险都只有千分之几</b>，没有一种状态下"拖一天"按风险算划算。盈亏均值的正负在不同格子里不同（雪球卖方多 gamma 时为正、空 gamma 时为负；call 在当天没涨跌停、vol 低、|gamma| 高、gamma 损益小的格子里为负，整体为正主要来自涨跌停当天之后的段），是这段样本的行情，不当规律用。</li>
</ul>
"""))

SEC.append(("read", f"""
<h2>十五、合起来怎么读，局限</h2>
<h3>回答带教</h3>
<ol>
<li><b>止损线跟每日对冲的手续费比</b>：只在收盘检查时能省每日对冲成本的 {f(pct_sav['sb'][0])}%–{f(pct_sav['sb'][1])}%（雪球）/ {f(pct_sav['call'][0])}%–{f(pct_sav['call'][1])}%（call），但多出来的风险大得多，雪球所有版本、call 只在收盘检查的所有版本都不如每日对冲。call 每 30 分钟检查、线很小时过判定，靠的是"每 30 分钟可以调"本身。</li>
<li><b>t+几是不是能忍受的最大天数</b>：按"均值 − 1.5 × 标准差"看，每天都调最好，t+2 已经更差；7 天上限在推荐规则上几乎碰不到，改成 2–20 天或不设，得分最多差 {f(a2_dev, 1)}bp。所以 7 天可以留着当安全线，但它不是"最优的 t+几"。</li>
<li><b>第几天打平</b>：按风险，一天也不划算（停一天，合计的标准差是省下成本的 {f(risk_x['sb'])} 倍（雪球）/ {f(risk_x['call'])} 倍（call））；只看均值，这段样本里不调仓略多赚，没有打平的那一天，但这随起息年变（call 有的年份为负），分不开是规律还是行情。</li>
<li><b>规律</b>：波动越高、涨跌停之后越不能拖；|gamma| 高时"成本 ÷ 风险"反而略大（跟公式的预期不一样，原因没拆），但所有状态下都只有千分之几。</li>
</ol>
<h3>局限</h3>
<ul>
<li>B 部分从"每日对冲者的持仓"出发，回答的是"从每天调改成停几天"，不是"某条带规则在某个状态下该拖几天"；后者是 A2 和不交易带本身回答的。</li>
<li>B 的各段互相重叠（每天都起一段），只做描述，不做显著性检验。</li>
<li>A1 的"打平的 c"和得分差在不同起点之间差几十到上百 bp（第 §PG[tA1]§ 页），单个数不要看得太准，看方向。</li>
<li>样本只有存续的股票，最差的路径缺了一些，尾部会偏乐观（同两份主报告）。</li>
<li>止损线、t+几这三步都只描述、不改推荐；第 199、200 步的试验次数各 +8，第 201 步不挑规则、不加试验次数。</li>
</ul>
"""))

ck1 = {p: CK1[p].set_index("check").value for p, _ in PRODS}
SEC.append(("app", f"""
<h2>附录：检查和核对</h2>
<ul>
<li><b>引擎</b>：三步都用两份每 30 分钟版报告的同一个引擎（第 178b 步），只加了止损线的规则（第 199、200 步）和一个计数（第 201 步，上限逼着调的天数），原有规则逐份不变：第 178b 步存的每日对冲、两条推荐规则（上限 7 天）逐份差 0。</li>
<li><b>止损线</b>（第 199、200 步）：线很大时等于只剩 7 天规则；回撤版线 = 0 时逐份等于每日对冲 / 每 30 分钟调到 delta；numpy 逐日独立重算只在收盘版（各抽 200 份）差 ≤ 0.003bp。两步都另起子任务独立核对：全部合约、两个版本、8 条线用 numpy 重写对上（每 30 分钟版有少数合约的止损线恰好落在边上，单精度舍入让触发与否翻过来，第 200 步共 89 个"合约 × 线"，对各组均值的影响 ≤ 0.01bp）；查出的说法问题（雪球触发少的原因、线小时的"锚"）已改。</li>
<li><b>t+几</b>（第 201 步）：每 1 天（关掉 7 天规则）逐份 = 每日对冲；新加的"挡住就接着调"在没碰到涨跌停的合约上跟原来的每 N 天逐份相同；两条推荐规则上限 7 天跟报告逐份相同。B 部分自己逐日算的每日对冲者损益跟引擎逐份最大差 {f(max(CW2['sb'].daily_vs_engine_max_bp.max(), CW2['call'].daily_vs_engine_max_bp.max()), 4)}bp（引擎是单精度）；不停（k = 0）时多出来的盈亏逐段 = 0；抽 50 份合约、停 3 天逐段用纯循环手算（雪球 {int(CW2['sb'].k3_hand_windows.sum()):,} 段、call {int(CW2['call'].k3_hand_windows.sum()):,} 段），跟向量化结果差 &lt; 1e-12bp。到数据末尾还没追上而去掉的段：停 10 天时雪球 {DR2['sb']['10']}、call {DR2['call']['10']} 段。</li>
<li>§CHECK201§</li>
<li><b>代码和数字</b>：src/final_stop199.py、src/final_stop200.py、src/final_tplus201.py；outputs/stocks/grid711/p3/final_stop199/、final_stop200/、final_tplus201/；图 report/stop199_figs.py、stop200_figs.py、tplus201_figs.py；本报告 report/build_mentor201.py。研究日志第 199、200、201 步（登记、结果、独立核对）。</li>
</ul>
"""))

CHECK201 = (ROOT / "outputs" / "report_tplus201" / "check201.txt")
# 页码
PG = {k_: i + 1 for i, (k_, _) in enumerate(SEC)}
sections = []
for k_, h in SEC:
    for kk, v in PG.items():
        h = h.replace(f"§PG[{kk}]§", str(v))
    h = h.replace("<li>§CHECK201§</li>", (f"<li>{CHECK201.read_text(encoding='utf-8').strip()}</li>" if CHECK201.exists() else ""))
    assert "§PG[" not in h and "§" not in h, k_
    sections.append(h)


# ─────────────────────────── 排版 ───────────────────────────
def subset_ttf(src, dst, text):
    f_ = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f_)
    if "CFF " in f_:
        order_, gs = f_.getGlyphOrder(), f_.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order_; glyf.glyphs = {}
        for name in order_:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f_["loca"] = newTable("loca"); f_["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k2 in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k2, 0)
        maxp.maxZones = 1
        f_["maxp"] = maxp
        f_["head"].glyphDataFormat = 0
        post = f_["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order_
        for t_ in ("CFF ", "VORG"):
            if t_ in f_:
                del f_[t_]
        f_.sfntVersion = "\000\001\000\000"
    f_.save(str(dst))


sections = [s.replace("−", "-") for s in sections]
SUBDIR = Path(tempfile.gettempdir()) / "mentor201_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "带教 11-16 的两个问题：止损线、t+几 · 每 30 分钟可以对冲 · 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比 · 研究日志第 199、200、201 步"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "mentor201_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
overflow = []
for k_, html in enumerate(sections):
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, n = 1, 0
    while more:
        if n > 3:
            raise RuntimeError(f"第 {k_ + 1} 节排不下")
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        n += 1
    if n > 1:
        overflow.append((k_ + 1, SEC[k_][0], n))
writer.close()
if overflow:
    raise RuntimeError(f"有节排不下一页，页码引用会错：{overflow}")
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), FOOT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "mentor201_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
