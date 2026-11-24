"""第 190 步的单独报告：按股票特征定的对冲规则（specialized hedging rules），每 30 分钟口径，雪球 + call。
用户 11-15："你多研究研究吧，看看还有没有什么类似的结论，多研究一些，争取有specialized hedging rules，然后整理成一个pdf吧"。
数字读 outputs/stocks/grid711/p3/final_special190/，图读 outputs/report_special190/figs（report/special190_figs.py）；第 186、189 步的结论读各自的输出。
只跟每日对冲（只在收盘）比，不做方法之间的比较。排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_special190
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
D = P3 / "final_special190"
FIG = ROOT / "outputs" / "report_special190" / "figs"
OUTFILE = ROOT / "report" / "exports" / "按股票特征定的对冲规则_每30分钟.pdf"
GRPS = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
SEG1 = ["起息 vol", "过去涨跌停", "市值", "成交额"]
PN = {"sb": "雪球", "call": "call"}
FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
LIT = ROOT / "outputs" / "report_special190" / "lit.html"          # 文献页（看完文献子任务的结果后手写）；没有就写"待补"

SEL = pd.read_csv(D / "select_main.csv")
SEL2 = pd.read_csv(D / "select_late2.csv")
STB = pd.read_csv(D / "stability.csv")
EV = pd.read_csv(D / "eval_main.csv")
EV2 = pd.read_csv(D / "eval_late2.csv")
PA = pd.read_csv(D / "partial_main.csv")
PA2 = pd.read_csv(D / "partial_late2.csv")
BP = pd.read_csv(D / "by_period.csv")
CL = pd.read_csv(D / "cells_late_main.csv")
LB = {p: pd.read_csv(D / f"labels_{p}.csv", dtype={"code": str}) for p in ("sb", "call")}
DG = pd.read_csv(P3 / "final_volfee189" / "diag_vol_limits.csv")
CS = pd.read_csv(D / "cost_sens.csv")
RT0 = pd.read_csv(P3 / "final_rt191" / "rt.csv")
EVC = pd.read_csv(D / "eval_main_clean.csv")
EVC2 = pd.read_csv(D / "eval_late2_clean.csv")
PAC = pd.read_csv(D / "partial_main_clean.csv")
PAC2 = pd.read_csv(D / "partial_late2_clean.csv")
RTB = {p: RT0[(RT0["prod"] == p) & (RT0.ver == "每 30 分钟")].d_score_all.max() for p in ("sb", "call")}
RK = pd.read_csv(P3 / "final_rt191" / "rt_k.csv")                     # 第 191b 步：带宽补上成本系数
RKB = {p: RK[(RK["prod"] == p) & (RK.ver == "每 30 分钟")].d_score_all.max() for p in ("sb", "call")}
TRD = pd.read_csv(P3 / "final_rt191" / "check" / "trades.csv")
RB = pd.read_csv(P3 / "final_robust194" / "robust.csv") if (P3 / "final_robust194" / "robust.csv").exists() else None   # 第 194 步：换成本口径、换风险权重
W192 = P3 / "final_why192"                                             # 第 192、193 步：两处原因的检验
RC, RD = pd.read_csv(W192 / "reform_cells.csv"), pd.read_csv(W192 / "reform_did.csv")
RPH = pd.read_csv(W192 / "reform_posthoc.csv")
YC, YCI, YG, YPH = (pd.read_csv(W192 / f"years_{k}.csv") for k in ("cells", "ci", "gap", "posthoc"))         # 第 191b 步的成交统计（另写的 numpy 引擎，均值、标准差跟存的结果逐点相同）


def g(v, nd=0, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}" if sign else f"{float(v):.{nd}f}"
    return "0" if float(s) == 0 else s


def f(v, nd=0):
    return g(v, nd, False)


def short(r):
    return str(r).replace("｜盘中", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")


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


def ev(E, prod, cfg):
    return E[(E["prod"] == prod) & (E.config == cfg)].iloc[0]


def pa(P, prod, seg, k):
    return P[(P["prod"] == prod) & (P.seg == seg) & (P.k == k)].iloc[0]


def bp(prod, period, start):
    r = BP[(BP["prod"] == prod) & (BP.period == period) & BP.config.str.startswith(start)]
    return r.iloc[0]


def cell(prod, seg, c, rule):
    r = CL[(CL["prod"] == prod) & (CL.seg == seg) & (CL.cell == c) & (CL.rule == rule)]
    return r.iloc[0].d_score


def cs(prod, ex, k):
    return CS[(CS["prod"] == prod) & (CS.extra_bp == ex) & (CS.k == k)].iloc[0]


def uni(prod, S=SEL):
    return S[(S["prod"] == prod) & (S.seg == "全体同一条")].rule.iloc[0]


def ci(r):
    return f"{g(r.d_score_all, 1)}（[{g(r.d_score_lo, 0)}, {g(r.d_score_hi, 0)}]）"


def four(r, nd=1):
    return " / ".join(g(r[f"d_score|{gg}"], nd) if f"d_score|{gg}" in r and pd.notna(r[f"d_score|{gg}"]) else "—" for gg in GRPS)


NC = {p: int((LB[p].part == "late").sum()) for p in ("sb", "call")}
NE = {p: int((LB[p].part == "early").sum()) for p in ("sb", "call")}
SEC = []
WI = {"sb": "WW γ100｜盘中", "call": "WW γ1000｜盘中"}

# ─────────────────────────── 第 1 页：总结 ───────────────────────────
e_sb_u, e_call_u = ev(EV, "sb", "全体同一条"), ev(EV, "call", "全体同一条")
grp_rng = lambda prod: (min(ev(EV, prod, f"一组规则：{s}").d_score_all for s in list(SEG1) + ["vol × 涨跌停"]), max(ev(EV, prod, f"一组规则：{s}").d_score_all for s in list(SEG1) + ["vol × 涨跌停"]))
post_rng = lambda prod: (min(ev(EV, prod, f"事后最好：{s}").d_score_all for s in list(SEG1) + ["vol × 涨跌停"]), max(ev(EV, prod, f"事后最好：{s}").d_score_all for s in list(SEG1) + ["vol × 涨跌停"]))
sv1, sv2 = pa(PA, "sb", "起息 vol", 1), pa(PA, "sb", "起息 vol", 2)
cs1, cs2 = pa(PA, "call", "市值", 1), pa(PA, "call", "市值", 2)
sfr = STB[STB.seg != "全体同一条"]
SEC.append(("sum", f"""
<h1>按股票特征定的对冲规则：什么值得分开定，什么不值得</h1>
<p class="sub">卖出个股雪球、卖出 1 年平值 call · 每 30 分钟可以对冲 · 默认成本口径 = 手续费 + 冲击 · 在早期样本（2016–2020 年起息）上按组挑、在 2021 年以后（各 {NC['sb']:,} 份）检验 · 只跟每日对冲（只在收盘）比</p>
<div class="box"><p><b>问的是什么</b>：以前看到对冲的好处在不同股票上差得很多（call 小盘股、雪球高波动的股票）。能不能按股票的特征（起息时的波动、过去一年的涨跌停次数、市值、成交额）给每一类股票定不同的规则？为了不过拟合，<b>每一类挑哪条规则只看早期样本</b>，再拿到 2021 年以后没用过的合约上检验，跟当初选参数的做法一样。</p></div>
<ul>
<li><b>按股票挑"用哪一条带"，样本外跟全体同一条差不多</b>（第 §PG[oos]§ 页）：每一类各挑一条，2021 年以后比每日对冲的得分差，雪球 {g(grp_rng('sb')[0], 1)} 到 {g(grp_rng('sb')[1], 1)}、call {g(grp_rng('call')[0], 1)} 到 {g(grp_rng('call')[1], 1)}；全体用同一条是 {g(e_sb_u.d_score_all, 1)} / {g(e_call_u.d_score_all, 1)}（各自比每日对冲，合起来的 95% 区间宽约 ±18bp / ±140bp，差别都在区间里）。就算每一类直接用检验数据挑最好的（作弊的上界），也只到 {g(post_rng('sb')[1], 1)} / {g(post_rng('call')[1], 1)}。原因：挑中哪一族、哪个参数很不稳（第 §PG[sel]§ 页，重抽样本 200 次，挑中同一条的只有 {f(sfr.same_rule.min() * 100)}%–{f(sfr.same_rule.max() * 100)}%）。</li>
<li><b>稳的是"要不要盘中检查"</b>：早期样本上几乎每一类都挑每 30 分钟检查的带，重抽 200 次，单一分组各类挑中"每 30 分钟"的比例在 {f(STB[STB.seg.isin(SEG1)].intra_share.min() * 100)}%–100%。不同股票之间差别大的是<b>盘中检查值多少</b>，不是该用哪条规则。</li>
<li><b>call：每一类都值得盘中检查，小盘、成交额小、起息 vol 低的最值</b>（第 §PG[cells]§ 页）。WW γ1000（每 30 分钟）的得分差：小盘 {g(cell('call', '市值', '小', WI['call']))}、大盘 {g(cell('call', '市值', '大', WI['call']))}；成交额少 {g(cell('call', '成交额', '少', WI['call']))}、多 {g(cell('call', '成交额', '多', WI['call']))}。可能的原因是涨跌停：call 卖方是 short gamma，涨停时买不进；涨跌停的幅度固定，低 vol 的股票 gamma 大，亏得更多（第 §PG[mech]§ 页，理论上的解释；拿创业板 2020 年涨跌幅改制做的自然实验既不支持也不能否定，第 §PG[why1]§ 页）。</li>
<li><b>一条可以用的专门规则：如果只能对一部分合约做盘中检查，先做小盘（或成交额小）的 call</b>（第 §PG[part]§ 页）。只对小盘那三分之一做（档内的顺序是早期样本上排的；在早期样本上按市值、按成交额排差不多，分别拿到 67%、68%，用市值来写是看了 2021 年以后的结果才定的），2021 年以后得分差 {ci(cs1)}，拿到全部做盘中检查的 {f(cs1.share_of_full_gain * 100)}%；小盘加中盘 {f(cs2.share_of_full_gain * 100)}%。两段都成立：2021–2022 年起息 {f(bp('call', '2021–2022 起息', '只对小（').d_score_all / bp('call', '2021–2022 起息', '全部盘中').d_score_all * 100)}%、2023 年以后 {f(bp('call', '2023 以后起息', '只对小（').d_score_all / bp('call', '2023 以后起息', '全部盘中').d_score_all * 100)}%。换成本口径（只算手续费、冲击 Y = 0.5、加回半个价差）、换风险权重 c = 1–2 都成立（第 §PG[robust]§ 页）；但引擎里去掉涨跌停限制，call 的盘中好处就整个没了。它只在"盘中检查另有代价（人力、系统）"时有意义；按我们的成本，全部都做最好。</li>
<li><b>盘中检查有额外代价时</b>（第 §PG[cost]§ 页，盘中每笔另付 5–20bp）：call 多付到 20bp，全部做仍有 {g(cs('call', 20.0, 3).d_score_all, 1)}，2021–2022 年、2023 年以后起息两段都四组为正。雪球多付 5–10bp 时只对 vol 高的三分之一做看起来最好（{g(cs('sb', 5.0, 1).d_score_all, 1)} / {g(cs('sb', 10.0, 1).d_score_all, 1)}），但只在 2021–2022 年起息的合约上成立，2023 年以后过不了判定 1，不作为规则。</li>
<li><b>照文献的状态相关带</b>（第 §PG[rt]§–§PG[rtk]§ 页：带宽随 gamma 变、出带调回 δ；Rosenbaum–Tankov 2014 只按 gamma 定，再照 Fukasawa 2014 补上成本系数——我们的手续费按成交额收、冲击随流动性变）：每 30 分钟版本各自比每日对冲，16 个点里事后挑最好的，call {g(RTB['call'], 1)} / {g(RKB['call'], 1)}、雪球 {g(RTB['sb'], 1)} / {g(RKB['sb'], 1)}（只按 gamma / 补上成本系数）；并排看，WW 带 {g(e_call_u.d_score_all, 1)} / {g(e_sb_u.d_score_all, 1)}。出带调回 δ 的成交次数少、每笔大，平方根冲击下更贵。</li>
<li><b>雪球：盘中检查的好处集中在起息 vol 高的合约，但整体不稳</b>（第 §PG[part]§–§PG[period]§ 页）。只对 vol 高的三分之一做，2021 年以后 {ci(sv1)}，四组都过判定、拿到 {f(sv1.share_of_full_gain * 100)}%；但雪球盘中检查的好处几乎都来自 2021–2022 年起息的合约，2023 年以后全部都做也只有 {g(bp('sb', '2023 以后起息', '全部盘中').d_score_all, 1)}（711 只 1 月起息那组为负）；按年拆，弱的是 2024、2025 年，跟 2024 年 9 月的急涨、2025 年以后开盘跳空回吐变弱部分对得上（第 §PG[why2]§ 页，事后的拆分），更像是行情，跟股票特征关系不大。不建议据此给雪球定规则。</li>
</ul>
<div class="box"><p><b>给带教的说法</b>：规则本身不需要按股票分——每 30 分钟检查 + 一条公式带，在每一类股票里都接近最好；按股票挑带的种类和参数是在拟合噪声。真正随股票变的是"盘中检查值多少"：call 上小盘、成交额小的股票最值（涨停前能买进），雪球上高波动的股票最值（离散调仓的误差随波动变大）。如果盘中只能管一部分合约，call 先管小盘、成交额小的；雪球的盘中好处随年份、行情变（2024、2025 年起息的弱），不建议按股票挑。</p></div>
<p class="note">页码：§PG[how]§ 做法 · §PG[sel]§ 挑中了什么 · §PG[oos]§–§PG[fr]§ 样本外检验 · §PG[part]§–§PG[robust]§ 只对一部分合约做盘中检查 · §PG[cells]§–§PG[why2]§ 各类股票的差别和原因（含两个检验） · §PG[lit]§–§PG[rtk]§ 文献和照文献做的状态相关带 · §PG[read]§ 怎么读、局限 · §PG[app]§ 附录</p>
"""))

# ─────────────────────────── 第 2 页：做法 ───────────────────────────
k_lim = 4
SEC.append(("how", f"""
<h2>一、做法：早期样本上分组挑、2021 年以后检验</h2>
<h3>样本和规则菜单</h3>
<ul>
<li><b>挑规则用的早期样本</b>：雪球 {NE['sb']:,} 份（2016–2017 年起息，加 711 只股票其余月份 2018–2020 年起息）；call {NE['call']:,} 份（711 只股票其余月份 2018–2020 年起息）。</li>
<li><b>检验用的</b>：两份每 30 分钟版报告的"2021 年以后"四组（711 只 1 月、7 月起息，另外 249 只 1 月起息，711 只其余月份），各 {NC['sb']:,} 份，挑的时候完全不看。</li>
<li><b>菜单</b>：101 条公式规则——每 N 天、delta 容忍带、固定带宽、股价容忍带、WW 带、Zakamouline 带、LMKW 带 + 有限速度七族，每族几个参数，多数有"只在收盘"和"每 30 分钟"两个版本（每 N 天只有收盘版，WW 带 + MMS 速度只有盘中版），加每日对冲和每 30 分钟都调到 delta。不用回归、网络（押方向或学出来的带讲不通）。成本、涨跌停买卖限制、最多 7 天不调、2 倍上限都按默认口径。</li>
</ul>
<h3>按什么分（都是起息前就知道的；vol、市值、成交额在每个起息月内三等分，过去涨跌停按固定天数分）</h3>
{table(["分组", "怎么分", "为什么可能有关"], [
    ["起息 vol", "起息日的定价 vol，三等分", "离散调仓的误差 ∝ σ / √调仓次数（Kamal–Derman 1999）；手续费几乎不随 vol 变"],
    ["过去涨跌停", f"起息前 250 个交易日收盘涨跌停的天数：0 天 / 1–{k_lim} 天 / 多于 {k_lim} 天", "涨停买不进、跌停卖不出，挡住 short gamma 的成交；BS、WW 都假设能随时成交"],
    ["市值", "起息前 20 日流通市值，三等分", "以前按市值拆开看到 call 小盘好处大（是数据里看到的，不是理论先有的）"],
    ["成交额", "起息前 20 日日均成交额，三等分", "冲击 ∝ 日波动 × 成交占比，成交额小的股票每笔贵"],
    ["vol × 涨跌停", "上面前两种交叉，9 格", "唯一的两维分组"]], cls="wide small", text_cols=3, widths=[70, 240, 400])}
<h3>怎么挑、怎么判</h3>
<ul>
<li><b>挑</b>：每一格在早期样本上取得分（每份合约损益的均值 − 1.5 × 标准差）最高的那一条；少于 300 份的格子用"全体同一条"（早期样本全部合约上得分最高的那一条）。</li>
<li><b>判</b>：2021 年以后四组，每份合约用它那一格挑中的规则，比每日对冲：四组得分差都 &gt; 0（判定 1），四组"损益对股价涨跌的斜率"的绝对值都不大于每日对冲的（判定 2，不押方向）；合起来的得分差给两向自助法 95% 区间（起息月 × 股票一起重抽，2,000 次）。</li>
<li><b>对照</b>："全体同一条"；"事后最好"= 每一格直接用 2021 年以后的数据挑最好的（用了检验数据，只当上界）。</li>
<li><b>稳健性</b>：换一种切分——在 2021–2022 年起息的合约上挑，在 2023 年以后起息的上检验。</li>
<li><b>要注意</b>：挑规则用的合约按起息日划分，但它们的存续期会伸进检验期（早期样本里 call 33%、雪球 5% 在 2020 年以后才结束；第二种切分里 call 50%、雪球 16% 在 2022 年以后才结束），所以"挑的时候完全不看检验期"只对起息日成立。补了一个版本：把这些合约去掉再挑（第 §PG[clean]§ 页）。"过去 250 个交易日"不满 250 天的合约（数据从 2016-01 开始，或股票上市晚）：雪球早期 6,530 份（最少 61 天），call 早期 216 份，2021 年以后各 105 份；按实际有的天数数。</li>
</ul>
"""))

# ─────────────────────────── 第 3 页：挑中了什么 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for seg in SEG1:
        s = SEL[(SEL["prod"] == prod) & (SEL.seg == seg)].sort_values("cid")
        for _, r in s.iterrows():
            st = STB[(STB["prod"] == prod) & (STB.seg == seg) & (STB.cell == r.cell)]
            rows.append([PN[prod] if (seg == SEG1[0] and r.cid == 0) else "", seg if r.cid == 0 else "", r.cell, f"{int(r.n_early):,}", short(r.rule), g(r.d_score_early, 1), g(r.uni_d_score_early, 1),
                         f(st.intra_share.iloc[0] * 100) + "%" if len(st) else "—", f(st.same_rule.iloc[0] * 100) + "%" if len(st) else "—"])
su = {p: STB[(STB["prod"] == p) & (STB.seg == "全体同一条")].iloc[0] for p in ("sb", "call")}
s1 = STB[STB.seg.isin(SEG1)]
SEC.append(("sel", f"""
<h2>二、早期样本上每一类挑中了什么，稳不稳</h2>
{table(["产品", "分组", "类", "早期份数", "挑中的规则", "早期：挑中的得分差", "早期：全体同一条", "重抽：挑每 30 分钟的比例", "重抽：挑中同一条"], rows, cls="wide small", text_cols=5,
       widths=[30, 56, 32, 50, 170, 70, 70, 76, 70])}
<ul style="font-size: 8.3px">
<li>全体同一条：雪球 {short(uni('sb'))}（重抽 200 次挑中同一条 {f(su['sb'].same_rule * 100)}%），call {short(uni('call'))}（{f(su['call'].same_rule * 100)}%）。几乎每一类都挑每 30 分钟的版本；早期样本上，挑中的比全体同一条多出来的多数只有零点几到几 bp。</li>
<li><b>频率稳，具体哪一条带不稳</b>：早期样本两向重抽 200 次重新挑，单一分组的各类"挑每 30 分钟的比例"在 {f(s1.intra_share.min() * 100)}%–{f(s1.intra_share.max() * 100)}%（call 全是 100%），"挑中同一条"只有 {f(s1.same_rule.min() * 100)}%–{f(s1.same_rule.max() * 100)}%；vol × 涨跌停的 9 格里有几格例外（见附录）。换一种切分（2021–2022 年起息挑）挑中的也几乎全换了：雪球全体同一条变成 {short(uni('sb', SEL2))}，call 变成 {short(uni('call', SEL2))}。</li>
<li>vol × 涨跌停 9 格的挑选见附录。</li>
</ul>
"""))

# ─────────────────────────── 第 4 页：样本外 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for cfg in ["全体同一条"] + [f"一组规则：{s}" for s in list(SEG1) + ["vol × 涨跌停"]] + [f"事后最好：{s}" for s in list(SEG1) + ["vol × 涨跌停"]]:
        r = ev(EV, prod, cfg)
        rows.append([PN[prod] if cfg == "全体同一条" else "", cfg.replace("一组规则：", "按").replace("事后最好：", "事后最好 · "), four(r), "过" if r.crit1 else "不过", "过" if r.crit2 else "不过", ci(r)])
SEC.append(("oos", f"""
<h2>三、2021 年以后检验：按股票挑规则、全体同一条，各自比每日对冲</h2>
{img("configs.png", 560)}
{table(["产品", "做法", "四组得分差（711 1 月 / 7 月 / 另外 249 / 其余月份）", "判定 1", "判定 2", "合起来 [95% 区间]"], rows, cls="wide small", text_cols=2, widths=[30, 130, 230, 40, 40, 130],
       hl_=lambda i, r: "tot" if r[1] == "全体同一条" else "")}
<p class="note">"按 X"= 每一类各用早期样本上挑中的那条；"事后最好"= 每一类用 2021 年以后自己最好的那条（只当上界）。雪球按市值三档挑中的都是全体同一条，所以两行一样。</p>
"""))

# ─────────────────────────── 第 5 页：第二种切分 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for cfg in ["全体同一条"] + [f"一组规则：{s}" for s in list(SEG1) + ["vol × 涨跌停"]] + [f"事后最好：{s}" for s in ("起息 vol", "市值")]:
        r = ev(EV2, prod, cfg)
        rows.append([PN[prod] if cfg == "全体同一条" else "", cfg.replace("一组规则：", "按").replace("事后最好：", "事后最好 · "), four(r), "过" if r.crit1 else "不过", "过" if r.crit2 else "不过", ci(r)])
e2u = {p: ev(EV2, p, "全体同一条") for p in ("sb", "call")}
SEC.append(("late2", f"""
<h2>三（续）：换一种切分——2021–2022 年起息挑，2023 年以后起息检验</h2>
{table(["产品", "做法", "四组得分差（711 1 月 / 7 月 / 另外 249 / 其余月份）", "判定 1", "判定 2", "合起来 [95% 区间]"], rows, cls="wide small", text_cols=2, widths=[30, 130, 230, 40, 40, 130],
       hl_=lambda i, r: "tot" if r[1] == "全体同一条" else "")}
<ul>
<li><b>雪球</b>：这一段挑出的全体同一条是 {short(uni('sb', SEL2))}，2023 年以后合起来 {g(e2u['sb'].d_score_all, 1)}、711 只 1 月起息那组 {g(e2u['sb']['d_score|711 1 月起息'], 1)}，判定 1 不过；按股票挑的各种做法也都不过。2023 年以后雪球的盘中检查本身就不太值（第 §PG[period]§ 页）。</li>
<li><b>call</b>：全体同一条（{short(uni('call', SEL2))}）{g(e2u['call'].d_score_all, 1)}；按股票挑的 {g(min(ev(EV2, 'call', f'一组规则：{s}').d_score_all for s in list(SEG1) + ['vol × 涨跌停']), 1)} 到 {g(max(ev(EV2, 'call', f'一组规则：{s}').d_score_all for s in list(SEG1) + ['vol × 涨跌停']), 1)}，这一次都比全体同一条高——但这一段挑出的全体同一条本身偏弱（delta 容忍带），主切分的全体同一条（WW γ1000，每 30 分钟）在 2023 年以后是 {g(bp('call', '2023 以后起息', '全部盘中').d_score_all, 1)}（第 §PG[period]§ 页），比这里按股票挑的任何一种都高（事后最好的上界除外）。</li>
<li>合起来看两种切分：按股票挑规则没有稳定地超过一条事先选好的统一规则（只跟每日对冲比，并排看）。</li>
</ul>
"""))

# ─────────────────────────── 第 6 页：前沿 ───────────────────────────
FP = pd.read_csv(FIG.parent / "frontier_points.csv")


def fp(prod, name, col):
    x = FP[FP["prod"] == prod].set_index("name")
    if col == "sd_cut":
        return 1 - x.loc[name, "sd"] / x.loc["基准", "sd"]
    return x.loc[name, col]

SEC.append(("fr", f"""
<h2>三（续二）：2021 年以后的均值–标准差前沿</h2>
{img("frontier.png", 760)}
<p class="note">每条线是一族规则把参数从严到松扫一遍（虚线 = 只在收盘，实线 = 每 30 分钟）；★ = 每日对冲（只在收盘）；斜线 = 得分（均值 − 1.5 × 标准差）跟基准相同，往左上越好。空心圈 = 按股票挑的"一组规则"（雪球按市值那个跟全体同一条重合）；十字、叉 = 只对一部分合约做盘中检查（第 §PG[part]§ 页）。</p>
<ul>
<li>雪球：按股票挑的各种做法都在全体同一条（◆）附近，沿等得分线挪动——有的标准差小一点、均值也低一点，得分差不多。</li>
<li>call：每 30 分钟检查的规则都挤在左上角（全体同一条的标准差比基准低 {f(fp('call', '全体同一条', 'sd_cut') * 100)}%），按股票挑的跟全体同一条几乎重合；只对小盘做盘中检查落在中间，标准差降低的幅度是全部都做的 {f(fp('call', '只对小（市值）盘中', 'sd_cut') / fp('call', '全体同一条', 'sd_cut') * 100)}%。</li>
</ul>
"""))

# ─────────────────────────── 去掉伸进检验期的训练合约 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for nm, E1, E2 in (("全体同一条", "全体同一条", "全体同一条"),) + tuple((f"按{s}", f"一组规则：{s}", f"一组规则：{s}") for s in list(SEG1) + ["vol × 涨跌停"]):
        r1, r2 = ev(EVC, prod, E1), ev(EVC2, prod, E2)
        rows.append([PN[prod] if nm == "全体同一条" else "", nm, four(r1), ci(r1), "过" if (r1.crit1 and r1.crit2) else "不过", g(r2.d_score_all, 1) + ("" if (r2.crit1 and r2.crit2) else "（不过）")])
pk = {p: (pa(PAC, p, "起息 vol" if p == "sb" else "市值", 1), pa(PAC2, p, "起息 vol" if p == "sb" else "市值", 1)) for p in ("sb", "call")}
SEC.append(("clean", f"""
<h2>三（续三）：把存续期伸进检验期的训练合约去掉，再挑一遍</h2>
<p>挑规则用的合约按起息日划在检验期之前，但有的到检验期里才结束（早期样本里 call 33%、雪球 5%；第二种切分里 call 50%、雪球 16%），挑的时候就用到了一部分检验期的行情。这里把这些合约从挑的那一段去掉，其余不变，重挑、重新检验。</p>
{table(["产品", "做法", "主切分：四组得分差", "主切分：合起来 [95% 区间]", "判定 1、2", "第二种切分：2023 以后合起来"], rows, cls="wide small", text_cols=2, widths=[30, 100, 220, 140, 50, 140],
       hl_=lambda i, r: "tot" if r[1] == "全体同一条" else "")}
<ul>
<li>结论不变：按股票挑的各种做法跟全体同一条差不多（各自比每日对冲，并排看），call 上有几种还低一些（例如按 vol × 涨跌停 {g(ev(EVC, 'call', '一组规则：vol × 涨跌停').d_score_all, 1)}）。雪球在第二种切分里全体同一条、按股票挑的都过不了判定 1。</li>
<li>只对第一档做盘中检查：call 只对小盘 {ci(pk['call'][0])}（拿到 {f(pk['call'][0].share_of_full_gain * 100)}%），第二种切分 {g(pk['call'][1].d_score_all, 1)}（{f(pk['call'][1].share_of_full_gain * 100)}%）；雪球只对高 vol {ci(pk['sb'][0])}。</li>
</ul>
"""))

# ─────────────────────────── 第 7 页：只对一部分合约做盘中检查 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for seg in SEG1:
        for k in (1, 2):
            r, r2 = pa(PA, prod, seg, k), pa(PA2, prod, seg, k)
            full2 = pa(PA2, prod, seg, 3).d_score_all
            rows.append([PN[prod] if (seg == SEG1[0] and k == 1) else "", seg if k == 1 else "", r.cells, f(r.share_intra * 100) + "%", four(r), "过" if (r.crit1 and r.crit2) else "不过",
                         ci(r), f(r.share_of_full_gain * 100) + "%",
                         f"{r2.cells}：{g(r2.d_score_all, 1)}" + (f"（{f(r2.share_of_full_gain * 100)}%）" if full2 > 0 else "")])
pu = {p: pa(PA, p, "起息 vol", 0) for p in ("sb", "call")}
SEC.append(("part", f"""
<h2>四、如果只能对一部分合约做盘中检查，挑哪些</h2>
{img("partial.png", 600)}
{table(["产品", "按", "做盘中的类", "占比", "四组得分差", "判定 1、2", "合起来 [95% 区间]", "拿到全部的", "换一种切分：挑中的类、2023 以后合起来"], rows, cls="wide small", text_cols=3,
       widths=[30, 52, 56, 34, 180, 40, 104, 48, 140])}
<p class="note">换一种切分时用的是那一段挑出的规则（雪球 Zakamouline γ30 的盘中版和收盘版，call delta 容忍带 H0.05 的盘中版和收盘版），图里的虚线也是。雪球全部都做盘中检查在 2023 年以后是 {g(pa(PA2, 'sb', '起息 vol', 3).d_score_all, 1)}（负的），所以不给"拿到几成"。做法：在挑的那一段样本上，算每一类"全体同一条的盘中规则"比"全体同一条的收盘规则"（雪球 {short(pu['sb'].close_rule)}，call {short(pu['call'].close_rule)}）好多少，从好处最大的类开始依次改成盘中，其余只在收盘。"拿到全部的"= 合起来的得分差 ÷ 全部都做盘中检查的得分差。看了按股票挑规则的结果以后加的，只描述。</p>
"""))

# ─────────────────────────── 第 8 页：分两段 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for cfg in BP[BP["prod"] == prod].config.unique():
        r1 = BP[(BP["prod"] == prod) & (BP.config == cfg) & (BP.period == "2021–2022 起息")].iloc[0]
        r2 = BP[(BP["prod"] == prod) & (BP.config == cfg) & (BP.period == "2023 以后起息")].iloc[0]
        rows.append([PN[prod] if cfg.startswith("全部只在收盘") else "", short(cfg), four(r1), g(r1.d_score_all, 1), four(r2), g(r2.d_score_all, 1)])
SEC.append(("period", f"""
<h2>四（续）：同一套做法（早期样本上挑的），2021–2022 年起息和 2023 年以后起息分开看</h2>
{table(["产品", "做法", "2021–2022：四组得分差", "合起来", "2023 以后：四组得分差", "合起来"], rows, cls="wide small", text_cols=2, widths=[30, 190, 180, 50, 180, 50])}
<ul>
<li><b>call 两段都稳</b>：全部盘中 {g(bp('call', '2021–2022 起息', '全部盘中').d_score_all, 1)} / {g(bp('call', '2023 以后起息', '全部盘中').d_score_all, 1)}；只对小盘 {g(bp('call', '2021–2022 起息', '只对小（').d_score_all, 1)} / {g(bp('call', '2023 以后起息', '只对小（').d_score_all, 1)}，四组都为正。</li>
<li><b>雪球的盘中好处几乎都在 2021–2022 年起息的合约上</b>：全部盘中 {g(bp('sb', '2021–2022 起息', '全部盘中').d_score_all, 1)} / {g(bp('sb', '2023 以后起息', '全部盘中').d_score_all, 1)}，2023 年以后 711 只 1 月起息那组 {g(bp('sb', '2023 以后起息', '全部盘中')['d_score|711 1 月起息'], 1)}。只对高 vol 做盘中，2023 年以后 {g(bp('sb', '2023 以后起息', '只对高（').d_score_all, 1)}，那一组也是负的。</li>
<li>这是看了两种切分的结果以后加的分段，只描述。按起息年再拆，雪球弱的是 2024、2025 年（第 §PG[why2]§ 页）。</li>
</ul>
"""))

# ─────────────────────────── 盘中另有代价 ───────────────────────────
rows = []
for ex in (0.0, 5.0, 10.0, 20.0):
    rr = []
    for prod in ("sb", "call"):
        for k in range(4):
            r = cs(prod, ex, k)
            best = max(range(4), key=lambda kk: cs(prod, ex, kk).d_score_all)
            v = g(r.d_score_all, 1) + ("" if (r.crit1 and r.crit2) else ("（判定 2 不过）" if r.crit1 else "（判定 1 不过）"))
            rr.append(f"<b>{v}</b>" if k == best else v)
    rows.append([f"+{f(ex)}bp"] + rr)
SEC.append(("cost", f"""
<h2>四（续二）：盘中检查另有代价时——给每笔盘中成交另加成本</h2>
<p>"只对一部分合约做盘中检查"的前提，是盘中检查有模型里没算的代价。这里把代价直接写成盘中每笔成交另付 5、10、20bp（收盘那一笔不变），排序还是早期样本上定的（雪球按起息 vol，从高到低；call 按市值，从小到大）。表里是 2021 年以后合起来比每日对冲的得分差，粗体 = 这一行最好的。</p>
{table(["盘中每笔另付", "雪球：全部只在收盘", "只对高 vol", "高、中", "全部盘中", "call：全部只在收盘", "只对小盘", "小、中", "全部盘中"], rows, cls="wide small", text_cols=1,
       widths=[60, 80, 80, 80, 80, 80, 70, 70, 70])}
{table(["盘中每笔另付", "雪球：只对高 vol", "雪球：全部盘中", "call：只对小盘", "call：全部盘中"],
       [[f"+{f(ex)}bp"] + [f"{g(cs(p_, ex, k_)['d_score_all|2122'], 1)} / {g(cs(p_, ex, k_)['d_score_all|23'], 1)}" + ("" if cs(p_, ex, k_)['crit1|23'] else " ✗") for p_, k_ in (("sb", 1), ("sb", 3), ("call", 1), ("call", 3))]
        for ex in (0.0, 5.0, 10.0, 20.0)], cls="wide small", text_cols=1, widths=[70, 150, 150, 150, 150])}
<p class="note">每格 = 2021–2022 年起息 / 2023 年以后起息，合起来比每日对冲的得分差；✗ = 2023 年以后那一段判定 1 不过。雪球 2023 年以后起息的合约上，711 只 1 月起息那组在每一档成本下、每一种盘中做法都是负的。</p>
<ul>
<li><b>雪球</b>：不另加成本时，做高、中两档或全部做都差不多；多付 5bp，只对高 vol 的三分之一做最好（{g(cs('sb', 5.0, 1).d_score_all, 1)}，全部做只剩 {g(cs('sb', 5.0, 3).d_score_all, 1)}）；多付 10bp，只做高 vol 仍有 {g(cs('sb', 10.0, 1).d_score_all, 1)}、四组都过，全部做变成 {g(cs('sb', 10.0, 3).d_score_all, 1)}；多付 20bp，没有一种做法四组都赢每日对冲。<b>但这些都只在 2021–2022 年起息的合约上成立</b>：2023 年以后只对高 vol 做，多付 5bp {g(cs('sb', 5.0, 1)['d_score_all|23'], 1)}、10bp {g(cs('sb', 10.0, 1)['d_score_all|23'], 1)}，判定 1 都不过，跟只在收盘（{g(cs('sb', 0.0, 0)['d_score_all|23'], 1)}）差不多。</li>
<li><b>call</b>：多付到 20bp 盘中检查仍然很值（全部做 {g(cs('call', 20.0, 3).d_score_all, 1)}；两段 {g(cs('call', 20.0, 3)['d_score_all|2122'], 1)} / {g(cs('call', 20.0, 3)['d_score_all|23'], 1)}，四组都为正）；10bp 以内全部做最好，20bp 时小盘加中盘跟全部做差不多。只在收盘的那一列判定 1 过、判定 2 不过。</li>
<li>所以按"盘中检查的代价"能定下来的只有 call：<b>盘中每笔另付到 20bp 以内，call 都值得全部做盘中检查</b>。雪球的"代价高时只对高 vol 做"在 2023 年以后不成立，不作为规则。"做几档最好"是在 2021 年以后看的，只描述；排序本身来自早期样本，用市值这个维度是看了 2021 年以后的结果才定的。</li>
</ul>
"""))

# ─────────────────────────── 第 194 步：换成本口径、换风险权重 ───────────────────────────
if RB is not None:
    rb = lambda prod, cv, c, k: RB[(RB["prod"] == prod) & (RB.conv == cv) & (RB.c == c) & (RB.k == k)].iloc[0]
    CVS = ["主口径", "只算手续费（保留涨跌停）", "冲击 Y = 0.5", "加回半个价差", "只算手续费、不加涨跌停限制"]
    def okm(r):
        return "" if (r.crit1 and r.crit2) else ("（判定 2 不过）" if r.crit1 else "（判定 1 不过）")
    rows = []
    for cv in CVS:
        for c in (1.0, 1.5, 2.0):
            r0, r1, r2, r3 = (rb("call", cv, c, k) for k in range(4))
            sh = lambda v: f"{f(v * 100)}%" if r3.d_score_all > 10 else "—"           # 全部盘中的好处接近 0 或为负时，"拿到几成"没有意义
            rows.append([cv if c == 1.0 else "", f"{c:g}", g(r0.d_score_all, 1) + okm(r0), g(r1.d_score_all, 1) + okm(r1), sh(r1.share_of_full_gain), sh(r2.share_of_full_gain),
                         g(r3.d_score_all, 1) + okm(r3), f"{sh(r1['share|2122'])} / {sh(r1['share|23'])}"])
    rows_sb = []
    for cv in CVS:
        r1, r3 = rb("sb", cv, 1.5, 1), rb("sb", cv, 1.5, 3)
        rows_sb.append([cv, g(r1.d_score_all, 1) + okm(r1), g(r3.d_score_all, 1) + okm(r3), f"{g(r3['d_score_all|2122'], 1)} / {g(r3['d_score_all|23'], 1)}" + ("" if r3['crit1|23'] else " ✗")])
    RB_TXT = dict(rows=rows, rows_sb=rows_sb)
    SEC.append(("robust", f"""
<h2>四（续三）：同一条候选规则，换成本口径、换风险权重</h2>
<p>候选规则"盘中只能管一部分合约时，call 先管小盘股"只在主口径下算过。这里在项目已有的几种敏感性口径下重算（每种口径下重算每日对冲、WW γ1000 只在收盘、WW γ1000 每 30 分钟，各自比同一口径下的每日对冲），排序不变（早期样本、主口径排的：小 → 中 → 大）。得分 = 均值 − c × 标准差，c 是带教还没回答的风险权重（默认 1.5），只改打分。算之前登记过（研究日志第 194 步）。</p>
{table(["call：口径", "c", "全部只在收盘", "只对小盘", "拿到全部的", "小、中拿到", "全部盘中", "只对小盘：两段各拿到"], rows, cls="wide small", text_cols=2, widths=[130, 22, 104, 96, 54, 54, 96, 130])}
{table(["雪球：口径（c = 1.5）", "只对高 vol", "全部盘中", "全部盘中：2021–22 / 2023 以后"], rows_sb, cls="wide small", text_cols=1, widths=[180, 150, 150, 200])}
<p class="note">得分差都是各自比同一口径、同一 c 下的每日对冲（bp / 份）；"拿到全部的" = 只对小盘的得分差 ÷ 全部盘中的得分差（全部盘中不到 +10bp 时写"—"）；两段 = 2021–2022 年 / 2023 年以后起息。收盘那部分：call 用 WW γ1000｜收盘（第 190 步用的是早期样本上最好的 Zakamouline γ3000｜收盘，这个引擎里没有；主口径、c = 1.5 时只对小盘 {g(rb("call", "主口径", 1.5, 1).d_score_all, 1)}，第 190 步 {g(cs("call", 0.0, 1).d_score_all, 1)}），雪球同第 190 步（WW γ300｜收盘，逐位相同）。引擎里"只算手续费"（main = False）同时去掉了涨跌停限制，所以分成两行：保留涨跌停的那一行才是只去掉冲击。✗ = 2023 年以后那一段判定 1 不过。</p>
<ul style="font-size: 8.2px">
<li><b>call 的候选规则在保留涨跌停的各口径、各 c 下都成立</b>：只对小盘那三分之一做盘中检查，拿到全部做的 {f(min(rb("call", cv, c, 1).share_of_full_gain for cv in CVS[:4] for c in (1.0, 1.5, 2.0)) * 100)}%–{f(max(rb("call", cv, c, 1).share_of_full_gain for cv in CVS[:4] for c in (1.0, 1.5, 2.0)) * 100)}%，四组判定都过；两段各拿到约八成多 / 六成。去掉冲击几乎不变（全部盘中 {g(rb("call", "只算手续费（保留涨跌停）", 1.5, 3).d_score_all, 1)}，主口径 {g(rb("call", "主口径", 1.5, 3).d_score_all, 1)}）。</li>
<li><b>去掉涨跌停限制以后，call 的盘中好处整个没了</b>：全部盘中 {ci(rb("call", "只算手续费、不加涨跌停限制", 1.5, 3))}，只对小盘 {g(rb("call", "只算手续费、不加涨跌停限制", 1.5, 1).d_score_all, 1)}——跟第 §PG[mech]§ 页的诊断一致：call 上盘中检查的好处来自"涨跌停前能成交"，不是来自冲击或者离散调仓误差。所以这条候选规则成不成立，取决于涨跌停在模型里怎么处理（盘中涨停价买不进、跌停价卖不出，是带教定的规则）。</li>
<li><b>雪球</b>：只对高 vol 做在保留涨跌停的口径下合起来都为正，但 2023 年以后那一段在每个口径下都过不了判定 1，跟第 §PG[period]§ 页一样，仍不作为规则。加回半个价差时，雪球全部盘中只剩 {g(rb("sb", "加回半个价差", 1.5, 3).d_score_all, 1)}。</li>
<li>只描述，推荐不变；排序、口径都是事先定的，"拿到全部的"在全部盘中的好处接近 0 时没有意义（雪球加回半个价差那一行）。</li>
</ul>
"""))

# ─────────────────────────── 第 9 页：各类股票里常用规则 ───────────────────────────
rows = []
order = {"起息 vol": ["低", "中", "高"], "过去涨跌停": ["0 天", "少", "多"], "市值": ["小", "中", "大"], "成交额": ["少", "中", "多"]}
for prod in ("sb", "call"):
    for seg in SEG1:
        for rule in (WI[prod], "每 30 分钟调到 delta｜盘中", "WW γ1000｜收盘"):
            rows.append([PN[prod] if (seg == SEG1[0] and rule == WI[prod]) else "", seg if rule == WI[prod] else "", short(rule).replace("每 30 分钟调到 delta（每 30 分钟）", "每 30 分钟都调到 delta"),
                         " / ".join(g(cell(prod, seg, c, rule)) for c in order[seg])])
SEC.append(("cells", f"""
<h2>五、各类股票里，几条常用规则比每日对冲好多少（2021 年以后）</h2>
{img("cells.png", 620)}
{table(["产品", "分组", "规则", "三档的得分差（按分组顺序：低→高 / 0 天→多 / 小→大 / 少→多）"], rows, cls="wide small", text_cols=3, widths=[30, 60, 180, 300])}
<ul style="font-size: 8.3px">
<li><b>call</b>：盘中检查在每一类都值，小盘、成交额少、起息 vol 低、过去有涨跌停的最值；只在收盘的带，表里的单一分组都在 ±6 以内（vol × 涨跌停的格子最大 12）。</li>
<li><b>雪球</b>：WW γ100（每 30 分钟）随起息 vol 单调变大（低 vol 档跟每日对冲差不多），成交额多的股票更值（冲击便宜）；市值不单调。不加带的"每 30 分钟都调到 delta"只在高 vol 档、成交额多的一档为正。</li>
</ul>
"""))

# ─────────────────────────── 第 10 页：机制 ───────────────────────────
dg = lambda prod, t, part, col: DG[(DG["prod"] == prod) & (DG.terc == t) & (DG.part == part)].iloc[0][col]
SEC.append(("mech", f"""
<h2>六、为什么：涨跌停、gamma 的方向、波动</h2>
<h3>两层效应</h3>
<ol>
<li><b>波动越高，调得不够勤的代价越大</b>（Kamal–Derman 1999：误差 ∝ σ / √调仓次数）。手续费按名义本金几乎不随波动变（σ 大一倍，gamma 小一半），所以波动越高，多查几次越划算。两个产品都有这一层。</li>
<li><b>涨跌停挡住成交</b>：涨停价买不进、跌停价卖不出。call 卖方是 short gamma（涨了要买、跌了要卖），正好被挡；雪球卖方多数时候 long gamma（涨了卖、跌了买），基本不被挡。涨跌停的幅度是固定的（主板 ±10%，创业板 2020-08 起 ±20%），低 vol 的股票 gamma 大，同样一个涨停，short gamma 亏得更多；盘中检查能在涨停前买进。</li>
</ol>
<h3>证据（每 30 分钟都调到 delta 比每日对冲，起息 vol 低 / 中 / 高三档）</h3>
{table(["", "雪球", "call"], [
    ["存续期碰到过涨跌停的合约占比", " / ".join(f(dg('雪球', t, '全部', 'lim_share') * 100) + "%" for t in "低中高"), " / ".join(f(dg('call', t, '全部', 'lim_share') * 100) + "%" for t in "低中高")],
    ["涨跌停限制对每日对冲的影响（bp / 份，负 = 少赚）", " / ".join(g(dg('雪球', t, '全部', 'limcost_base'), 1) for t in "低中高"), " / ".join(g(dg('call', t, '全部', 'limcost_base'), 1) for t in "低中高")],
    ["没碰到涨跌停的合约：得分差", " / ".join(g(dg('雪球', t, '没碰到', 'd30_dscore'), 1) for t in "低中高"), " / ".join(g(dg('call', t, '没碰到', 'd30_dscore'), 1) for t in "低中高")],
    ["没碰到涨跌停的合约：标准差差", " / ".join(g(dg('雪球', t, '没碰到', 'd30_dsd'), 1) for t in "低中高"), " / ".join(g(dg('call', t, '没碰到', 'd30_dsd'), 1) for t in "低中高")],
    ["碰到过涨跌停的合约：得分差", " / ".join(g(dg('雪球', t, '碰到过涨跌停', 'd30_dscore'), 1) for t in "低中高"), " / ".join(g(dg('call', t, '碰到过涨跌停', 'd30_dscore'), 1) for t in "低中高")],
    ["去掉涨跌停限制以后：得分差", " / ".join(g(dg('雪球', t, '全部', 'nolim_d30_dscore'), 1) for t in "低中高"), " / ".join(g(dg('call', t, '全部', 'nolim_d30_dscore'), 1) for t in "低中高")]],
    cls="wide small", text_cols=1, widths=[250, 220, 220])}
<ul>
<li>call 去掉涨跌停限制、或者只看没碰到涨跌停的合约，规律就跟雪球一样（高 vol 档更值；去掉限制以后三档都为负，是高 vol 亏得少）；call 的盘中好处几乎都在碰到过涨跌停的合约上，而且低 vol 最大——这一层方向相反、量大一个数量级，把第一层盖住了。</li>
<li>小盘股碰到涨跌停更多，这可能是 call 上它们最值的原因；但这个对应不是每种分组都成立（成交额弱，起息 vol 方向相反，过去涨跌停不单调）。雪球不被涨跌停挡，剩下的是第一层：高 vol 更值。</li>
<li>call 在 2021 年以后存续期碰到过收盘涨跌停的合约占比（第 1 / 2 / 3 档）：市值 小 80% / 中 69% / 大 61%；成交额 少 73% / 中 68% / 多 69%；起息 vol 低 62% / 中 72% / 高 77%；过去涨跌停 0 天 47% / 少 72% / 多 91%。对照 WW γ1000（每 30 分钟）的得分差：市值 +449 / +150 / +97，成交额 +399 / +189 / +150，起息 vol +347 / +242 / +205，过去涨跌停 +179 / +314 / +286。</li>
<li>这些是看了结果以后做的诊断，只描述；"gamma 大 → 涨停亏得多"是理论上的解释，没有直接拆开验证。下一页拿创业板 2020-08 涨跌幅改制当自然实验检验了一次：碰到涨跌停的合约少了一半多，盘中好处相对主板却没有可见的变化（区间很宽）。</li>
</ul>
"""))

# ─────────────────────────── 第 192 步：创业板改制当自然实验 ───────────────────────────
CELLS4 = ["主板｜改制前", "创业板｜改制前", "主板｜改制后", "创业板｜改制后"]
rc = lambda prod, cell, col: RC[(RC["prod"] == prod) & (RC.cell == cell)].iloc[0][col]
rd = lambda prod, item, what: RD[(RD["prod"] == prod) & (RD.item == item) & (RD.what == what)].iloc[0]
rph = lambda cell, sub, col: RPH[(RPH.cell == cell) & (RPH["sub"] == sub)].iloc[0][col]
def didc(r, nd=1, pct=False):
    if pct:
        return f"{r.did * 100:+.0f} 个百分点 [{r.lo * 100:+.0f}, {r.hi * 100:+.0f}]"
    return f"{g(r.did, nd)} [{g(r.lo, nd)}, {g(r.hi, nd)}]"
def rrow(prod, name, col, fmt, item=None, what=None, pct=False, nd=1):
    return [name] + [fmt(rc(prod, c, col)) for c in CELLS4] + [didc(rd(prod, item, what), nd, pct) if item else ""]
rows = [rrow("call", "份数（起息月数）", "n", lambda v: f"{int(v):,}"),
        rrow("call", "起息 vol", "sigma0", lambda v: f"{v:.2f}"),
        rrow("call", "起息前 20 天成交额中位数（亿）", "adv20_med_yi", lambda v: f"{v:.2f}"),
        rrow("call", "存续期碰到过收盘涨跌停的合约", "lim_any", lambda v: f"{v * 100:.0f}%", "碰到过涨跌停的合约占比", "均值", pct=True),
        rrow("call", "涨跌停天数占比", "lim_day_pct", lambda v: f"{v:.2f}%", "涨跌停天数占比（%）", "均值", nd=2),
        rrow("call", "WW γ1000（每 30 分钟）得分差", "d_score|WW γ1000｜盘中", lambda v: g(v, 1), "WW γ1000｜盘中", "d_score"),
        ["　同上 ÷ 每日对冲的标准差 × 100"] + [f"{rc('call', c, 'd_score|WW γ1000｜盘中') / rc('call', c, 'base_sd') * 100:.1f}" for c in CELLS4] + [didc(rd("call", "WW γ1000｜盘中", "d_score / 基准标准差 × 100"))],
        rrow("call", "WW γ1000（只在收盘）得分差", "d_score|WW γ1000｜收盘", lambda v: g(v, 1), "WW γ1000｜收盘", "d_score"),
        rrow("sb", "雪球（安慰剂）：碰到过涨跌停的合约", "lim_any", lambda v: f"{v * 100:.0f}%", "碰到过涨跌停的合约占比", "均值", pct=True),
        rrow("sb", "雪球：WW γ100（每 30 分钟）得分差", "d_score|WW γ100｜盘中", lambda v: g(v, 1), "WW γ100｜盘中", "d_score"),
        rrow("sb", "雪球：同上的均值差", "d_mean|WW γ100｜盘中", lambda v: g(v, 1), "WW γ100｜盘中", "d_mean"),
        rrow("sb", "雪球：同上的标准差差", "d_sd|WW γ100｜盘中", lambda v: g(v, 1), "WW γ100｜盘中", "d_sd")]
rows[0][1:5] = [f"{int(rc('call', c, 'n')):,}（{int(rc('call', c, 'n_months'))}）" for c in CELLS4]
d_call = rd("call", "WW γ1000｜盘中", "d_score")
SEC.append(("why1", f"""
<h2>六（续）：检验"涨跌停"这个解释——创业板 2020-08-24 涨跌幅从 10% 改成 20%</h2>
<p>如果 call 上盘中检查的好处主要来自"涨停前能买进"，那创业板涨跌幅放宽以后碰到涨跌停的少了，它的盘中好处（相对主板）应该变小。改制前 = 到期早于 2020-08-24（两个板块都是 10%），改制后 = 起息不早于 2020-08-24；跨改制的合约不进比较。DiD = (创业板 − 主板)改制后 − (创业板 − 主板)改制前，区间是两向自助法（改制前、后各自按起息月重抽，股票共用一次重抽）。算之前登记过预期（研究日志第 192 步）。</p>
{img("why_reform.png", 690)}
{table(["", "主板｜改制前", "创业板｜改制前", "主板｜改制后", "创业板｜改制后", "DiD [95% 区间]"], rows, cls="wide small", text_cols=1, widths=[190, 82, 82, 82, 82, 170])}
<ul style="font-size: 8.2px">
<li><b>口径对</b>：改制后创业板碰到涨跌停的合约从 {f(rc('call', '创业板｜改制前', 'lim_any') * 100)}% 降到 {f(rc('call', '创业板｜改制后', 'lim_any') * 100)}%。<b>但预期不成立</b>：改制前创业板碰得比主板还多，盘中好处却小（{g(rc('call', '创业板｜改制前', 'd_score|WW γ1000｜盘中'), 1)} 对 {g(rc('call', '主板｜改制前', 'd_score|WW γ1000｜盘中'), 1)}）；改制后两者的差跟改制前差不多，DiD {didc(d_call)}。区间很宽，既不支持也不能否定"板块之间的差别来自涨跌幅"。<b>不按板块定规则。</b></li>
<li>事后拆（看了结果才做）：改制后创业板碰到过涨跌停的 {int(rph('创业板｜改制后', '碰到过', 'n')):,} 份盘中好处 {g(rph('创业板｜改制后', '碰到过', 'd_score'), 1)}，主板碰到过的 {g(rph('主板｜改制后', '碰到过', 'd_score'), 1)}；没碰到的 {g(rph('创业板｜改制后', '没碰到', 'd_score'), 1)} / {g(rph('主板｜改制后', '没碰到', 'd_score'), 1)}。可能是涨跌幅宽了碰到的少，但每次被挡的变动大一倍，得分按标准差算、大亏的几份分量重——没检验。</li>
<li>雪球（安慰剂，事先预期 DiD 接近 0）：得分差的 DiD 区间含 0，按登记算成立；但均值差、标准差差的 DiD 都显著为负（改制后创业板雪球盘中检查的标准差小得多、均值也少，两者对得分的作用相反、互相抵消）。说明改制前后创业板还有跟涨跌停、gamma 方向无关的变化，这些变化也会混进 call 的 DiD，进一步削弱上面的识别。</li>
</ul>
"""))

# ─────────────────────────── 第 193 步：雪球按起息年 ───────────────────────────
yc = lambda y, col: YC[(YC.dim == "年") & (YC.year.astype(str) == str(y))].iloc[0][col]
yci = lambda rule, y: YCI[(YCI.rule == rule) & (YCI.year == y)].iloc[0]
yo = lambda y, sub, col: YC[(YC.dim == "年 × 结局") & (YC.year.astype(str) == str(y)) & (YC["sub"] == sub)].iloc[0][col]
gp = lambda y: YG[YG.year == y].iloc[0]
yph = lambda grp, sub, col: YPH[(YPH.kind == "2024-09-24 到 10-08") & (YPH.grp == grp) & (YPH["sub"] == sub)].iloc[0][col]
YRS = sorted(int(v) for v in YCI.year.unique())
g0 = lambda v: g(v, 1) if abs(v) < 1 else g(v, 0)   # 区间端点离 0 不到 1bp 时多给一位，免得 +0.2 显示成 0
rows = []
for y in YRS:
    r1, r2 = yci("WW γ100｜盘中", y), yci("WW γ100｜收盘", y)
    rows.append([str(y), f"{int(yc(y, 'n')):,}", f"{yc(y, 'rv'):.2f}", f"{yo(y, '到期敲入', 'share') * 100:.0f}%", f"{yo(y, '第 2–12 个月敲出', 'share') * 100:.0f}%",
                 f"{g(r1.d_score, 1)} [{g0(r1.lo)}, {g0(r1.hi)}]", g(yc(y, 'd_mean|WW γ100｜盘中'), 1), g(yc(y, 'd_sd|WW γ100｜盘中'), 1), f"{g(r2.d_score, 1)} [{g0(r2.lo)}, {g0(r2.hi)}]",
                 f"{gp(y).slope_mean:.3f}"])
SEC.append(("why2", f"""
<h2>六（续二）：雪球盘中检查的好处为什么在后几年变弱</h2>
{img("why_years.png", 690)}
{table(["起息年", "份数", "实现波动", "到期敲入", "2–12 月敲出", "每 30 分钟：得分差 [95%]", "均值差", "标准差差", "只在收盘：得分差 [95%]", "同一日历年的跳空回吐斜率"], rows, cls="wide small", text_cols=1, widths=[36, 40, 48, 44, 56, 118, 44, 46, 112, 110])}\n<p class="note">规则都是 WW γ100，各自比每日对冲；份数、实现波动、结局占比按起息年；跳空回吐斜率按交易日所在的日历年（右图）。</p>
<ul style="font-size: 8.2px">
<li><b>点估计上 2024 年为负、2025 年很小</b>；2023 年仍为正，但已经降到 2021–2022 年的约四成。2023–2025 年的区间大面积重叠，数据分不开这几年。事先猜的"2023 年实现波动低、到期敲入多"不是主因：2023 年到期敲入的 {int(yo(2023, '到期敲入', 'n')):,} 份是 {g(yo(2023, '到期敲入', 'd_score|WW γ100｜盘中'), 1)}。</li>
<li><b>2024 年</b>：负的集中在第 2–12 个月敲出的那 {f(yo(2024, '第 2–12 个月敲出', 'share') * 100)}%（{g(yo(2024, '第 2–12 个月敲出', 'd_score|WW γ100｜盘中'), 1)}，均值差 {g(yo(2024, '第 2–12 个月敲出', 'd_mean|WW γ100｜盘中'), 1)}）。事后看（看了结果才做）：2024-09-24 到 10-08 那波急涨时还活着的合约（2021 年以后共 {int(yph('2021 年以后', '急涨时还活着', 'n')):,} 份）{g(yph('2021 年以后', '急涨时还活着', 'd_score'), 1)}，其余 {g(yph('2021 年以后', '没赶上', 'd_score'), 1)}；2024 年起息、没赶上那波的也是 {g(yph('2024 年起息', '没赶上', 'd_score'), 1)}，不全是这一段。</li>
<li><b>2025 年以后开盘跳空在盘中回吐得少了一半</b>（斜率 {gp(2025).slope_mean:.3f}，2021–2024 年 {min(gp(y).slope_mean for y in range(2021, 2025)):.3f} 到 {max(gp(y).slope_mean for y in range(2021, 2025)):.3f}；右图）。盘中检查在雪球上有一部分好处来自这种回吐（研究日志第 189 步宏观那一组的结果三）。2025 年回吐弱、好处也小，对得上；但 2024 年回吐正常、好处却最差，所以只是部分对得上，没检验。</li>
<li>年内按存续期实现波动三分，看不出"波动越高越值"；实现波动是事后量，跟结局绑在一起，不能当规则。</li>
<li><b>读法</b>：雪球盘中检查的好处随年份、行情变，事后能对上的只有一部分（2024 年 9 月的急涨、2025 年以后回吐变弱）；没有看到跟股票特征有关的规律——这支持"不给雪球按股票定规则"。只描述，推荐不变。</li>
</ul>
"""))

# ─────────────────────────── 第 11 页：文献 ───────────────────────────
lit_html = LIT.read_text(encoding="utf-8") if LIT.exists() else "<p>（文献检索还在做，待补。）</p>"
SEC.append(("lit", f"""
<h2>七、文献：有没有现成的"按状态定检查频率、带宽"或"涨跌停下怎么对冲"的做法</h2>
{lit_html}
"""))

# ─────────────────────────── 文献里的状态相关带（第 191 步） ───────────────────────────
RTF = P3 / "final_rt191" / "rt.csv"
if RTF.exists():
    RT = pd.read_csv(RTF)
    rows = []
    for prod in ("sb", "call"):
        for beta in (1.0, 1.5):
            for ver in ("收盘", "每 30 分钟"):
                r = RT[(RT["prod"] == prod) & (RT.beta == beta) & (RT.ver == ver)].sort_values("eps")
                best = r.loc[r.d_score_all.idxmax()]
                npass = int((r.crit1 & r.crit2).sum())
                rows.append([PN[prod] if (beta == 1.0 and ver == "收盘") else "", f"β = {beta:g}", "只在收盘" if ver == "收盘" else "每 30 分钟",
                             " / ".join(g(v, 0) for v in r.d_score_all), f"{npass} / {len(r)}", f"ε = {best.eps:g}：{four(best)}"])
    ww = {p: (EV[(EV["prod"] == p) & (EV.config == "全体同一条")].iloc[0]) for p in ("sb", "call")}
    rt_best = {p: RT[(RT["prod"] == p) & (RT.ver == "每 30 分钟")].d_score_all.max() for p in ("sb", "call")}
    SEC.append(("rt", f"""
<h2>七（续）：照文献做的"按 gamma 和成本形状定带宽"（Rosenbaum–Tankov 2014）</h2>
{img("rt.png", 700)}
<p>规则：持仓（盘中是当时的持仓）离当前 δ 超过 a = ε × |Γ|^(2/(4−β)) 就调回 δ（不是调到带边），否则不动。β = 1 对应比例手续费（gamma 指数 2/3，跟 WW 一样），β = 1.5 对应平方根冲击（指数 0.8）；ε 扫 8 个值（{" / ".join(f"{e:g}" for e in sorted(RT.eps.unique()))}），按中位数，a 是 WW γ1000 半宽的约 0.3–9 倍（雪球 β = 1.5 到约 11 倍；雪球用的 WW γ100 半宽是 γ1000 的 2.15 倍）。下表是每个 ε 在 2021 年以后合起来比每日对冲的得分差、四组判定都过的个数，以及最好的那个 ε 的四组得分差。ε 是在 2021 年以后扫的，不挑，只看整条线。</p>
{table(["产品", "成本形状", "频率", "8 个 ε 的得分差（从严到松）", "判定 1、2 都过", "事后挑的最好 ε：四组得分差"], rows, cls="wide small", text_cols=3, widths=[30, 50, 56, 260, 60, 220])}
<ul style="font-size: 8.3px">
<li>每 30 分钟版本里最好的点（两种 β × 8 个 ε，16 个点里事后挑的，是上界）：雪球 {g(rt_best['sb'], 1)}、call {g(rt_best['call'], 1)}；WW 带（雪球 γ100、call γ1000，每 30 分钟）是 {g(ww['sb'].d_score_all, 1)} / {g(ww['call'].d_score_all, 1)}（各自比每日对冲，并排看）。</li>
<li>它跟报告里已有的"delta 容忍带"（宽度固定、出带调回 δ）是同一类，只是宽度随 gamma 变；跟 WW 带的区别是出带以后调回 δ，而不是调到带边。</li>
<li>图：雪球上 R–T 的两条线都在 WW 每 30 分钟那条线的下方（ε 小的点在 WW 线左端的下方），call 上几条线几乎重合。点划线是下一页补上成本系数的版本。这是照文献的带宽形状直接搬过来，没有为雪球的障碍（gamma 变号）、涨跌停、买卖不对称的手续费做任何修改。</li>
</ul>
"""))

# ─────────────────────────── 第 191b 步：带宽补上成本系数 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    for beta, lab in ((1.0, "k = S（β = 1）"), (1.5, "流动性（β = 1.5）")):
        r = RK[(RK["prod"] == prod) & (RK.beta == beta) & (RK.ver == "每 30 分钟")].sort_values("mult")
        rc = RK[(RK["prod"] == prod) & (RK.beta == beta) & (RK.ver == "收盘")].sort_values("mult")
        best = r.loc[r.d_score_all.idxmax()]
        rows.append([PN[prod] if beta == 1.0 else "", lab, " / ".join(g(v, 0) for v in r.d_score_all), f"{int((r.crit1 & r.crit2).sum())} / {len(r)}",
                     f"×{best.mult:g}：{four(best)}", f"{g(rc.d_score_all.min(), 0)} 到 {g(rc.d_score_all.max(), 0)}"])
TR = {(p, k_): TRD[(TRD["prod"] == p) & TRD.rule.str.startswith(k_)].iloc[0] for p in ("sb", "call") for k_ in ("WW", "R–T β", "R–T+k β1 ", "R–T+k β1.5")}
def trd(p, k_):
    t = TR[(p, k_)]
    return f"{t.trades:.0f} 次（盘中 {t.intra_trades:.0f}）、每笔 {t.turn_per_trade:.4f}、成本 {t.cost_bp:.1f}bp"
SEC.append(("rtk", f"""
<h2>七（续二）：带宽补上成本系数（Fukasawa 2014 的带权重阈值）</h2>
<p><b>为什么补</b>：Rosenbaum–Tankov 的成本是 E Σ |Δ持仓|^β、系数不变（相当于按股数收费）。我们的手续费按成交额收，冲击随当天波动和成交额变，不在它的设定里。Fukasawa 2014 给了带权重的阈值：a = ε × (k·|Γ|²)^(1/(4−β))，k 是成本系数。照我们的成本公式：</p>
<ul style="font-size: 8.3px">
<li>β = 1（手续费按成交额收）：k = S，a = ε·(S·Γ²)^(1/3)——跟 WW 带的半宽同形，区别只在出带以后调回 δ。</li>
<li>β = 1.5（冲击公式大单那一段：每笔冲击 = 0.2 × 日波动 × √(成交额 / 20 日均成交额) × 成交额）：k = 日波动 × √(300 万 / 20 日均成交额) × S^1.5，日波动、成交额用当天的（跟引擎算冲击时一样）。成交额小、波动大的股票带更宽。</li>
<li>ε 的网格：ε = m × （WW γ1000 半宽的中位数 ÷ 带宽形状的中位数），m = 0.25 / 0.5 / 1 / 1.5 / 2 / 3 / 5 / 8，让 a 的中位数是 WW γ1000 半宽的这些倍数（只用存下的标签，不看损益）。其余跟上一页一样；算之前登记过预期（研究日志第 191b 步）。</li>
</ul>
{table(["产品", "成本系数 k", "每 30 分钟：8 个 m 的得分差（从严到松）", "判定 1、2 都过", "事后挑的最好 m：四组得分差", "只在收盘的版本"], rows, cls="wide small", text_cols=2, widths=[30, 76, 230, 52, 200, 66])}
<ul style="font-size: 8.3px">
<li><b>结果</b>（各自比每日对冲）：每 30 分钟版本 16 个点里事后挑最好的，雪球 {g(RKB['sb'], 1)}、call {g(RKB['call'], 1)}；上一页只按 gamma 的是 {g(RTB['sb'], 1)} / {g(RTB['call'], 1)}，WW 带 {g(e_sb_u.d_score_all, 1)} / {g(e_call_u.d_score_all, 1)}。只在收盘的版本 m ≤ 3 时都在每日对冲附近（−6.4 到 +2.4），m 大了变差。</li>
<li><b>事先的预期</b>：(a) β = 1 补上 S 以后跟只按 gamma 的差不多——成立；(b) β = 1.5 补上流动性以后成交额小的股票带更宽，可能在雪球上改善、在 call 上变差——不成立（雪球没有改善）；call 上 m 大的时候比每日对冲的好处更小（m = 8：{g(RK[(RK['prod'] == 'call') & (RK.beta == 1.5) & (RK.mult == 8) & (RK.ver == '每 30 分钟')].d_score_all.iloc[0], 1)}，β = 1 是 {g(RK[(RK['prod'] == 'call') & (RK.beta == 1.0) & (RK.mult == 8) & (RK.ver == '每 30 分钟')].d_score_all.iloc[0], 1)}），成交额小的股票正是 call 盘中检查最值的那些；(c) 照文献按成本形状定带宽，在我们的数据上没有带来改善——成立：两条线各自比每日对冲的得分，跟上一页只按 gamma 的版本在同一水平。</li>
<li><b>成交</b>（每 30 分钟，2021 年以后 {int(TR[('sb', 'WW')].n):,} 份的平均；每笔 = 成交额 ÷ 起息名义本金）：雪球 WW γ100 每份 {trd('sb', 'WW')}；只按 gamma（β = 1，ε = 0.03）{trd('sb', 'R–T β')}；补上 k = S（×3）{trd('sb', 'R–T+k β1 ')}。call WW γ1000 {trd('call', 'WW')}；只按 gamma（β = 1，ε = 0.02）{trd('call', 'R–T β')}；补上 k = S（×2）{trd('call', 'R–T+k β1 ')}。出带调回 δ 的次数少、每笔大，总成交额也更多；平方根冲击下每笔越大、单位成本越高，所以成本更高。</li>
<li>核对：ε → 0 时收盘版等于每日对冲（差 &lt; 0.001bp）、盘中版等于每 30 分钟调到 delta（差 0）；成交统计里的 8 个配置（补上成本系数的 4 个、WW 2 个、只按 gamma 的 2 个）用核对子任务另写的 numpy 引擎（float64）重算，均值、标准差跟存的结果到小数点后三位相同；表里其余的点没有另算。试验次数 +2，推荐不变。</li>
</ul>
"""))

# ─────────────────────────── 第 12 页：怎么读 ───────────────────────────
SEC.append(("read", f"""
<h2>八、怎么读、给带教的候选、局限</h2>
<h3>结论</h3>
<ol>
<li><b>不需要按股票定不同的规则</b>：每 30 分钟检查 + 一条公式带（雪球 WW γ100、call WW γ1000），在每一类股票里都接近最好。按股票挑带的种类、参数，样本外跟全体同一条差不多（各自比每日对冲），挑中的东西换个样本就变。</li>
<li><b>随股票变的是"盘中检查值多少"</b>：call 上小盘、成交额小、起息 vol 低的最值；雪球上起息 vol 高的最值。</li>
<li><b>照文献"随状态连续变"的带</b>（Rosenbaum–Tankov 2014 只按 gamma 定、Fukasawa 2014 补上成本系数，出带调回 δ）：各自比每日对冲，call 上跟 WW 带差不多，雪球上最好的点 {g(max(RTB['sb'], RKB['sb']), 1)}、WW 带 {g(e_sb_u.d_score_all, 1)}。它们成交次数少、每笔大，平方根冲击下更贵。β = 1、k = S 那条的带宽跟 WW 带同形，区别只在出带以后调回 δ 还是调到带边；这只说明"照搬文献的形状、调回 δ"在我们的成本下没有带来改善，不说明别的状态相关带都不行。</li>
<li><b>可以拿给带教的专门规则候选</b>：(a) 如果盘中检查有模型里没算的代价、只能管一部分合约，call 先管小盘股（三分之一的合约拿到全部好处的 74%，2021–2022 年、2023 年以后起息两段分别 84%、64%；换成本口径、换风险权重都在 72%–76%，第 §PG[robust]§ 页；前提是涨跌停照现在的规则处理）；(b) 按盘中检查的代价定：call 盘中每笔另付到 20bp 以内都可以全部做（两段都成立）。雪球没有这样的候选：它的盘中检查在 2023 年以后起息的合约上合起来只剩 {g(bp('sb', '2023 以后起息', '全部盘中').d_score_all, 1)}（弱的是 2024、2025 年，第 §PG[why2]§ 页），"代价高时只对高 vol 做"也只在 2021–2022 年成立。</li>
</ol>
<h3>局限</h3>
<ul>
<li>早期样本跟 2021 年以后不完全可比：雪球早期含 2016–2017 年；call 早期只有 2018–2020 年其余月份；创业板 2020-08 起涨跌幅从 10% 改成 20%，"过去涨跌停的天数"前后意义不同。</li>
<li>几种分组彼此相关（高 vol 的小盘略多、成交额也大），不是独立的证据；没有做控制。</li>
<li>"只对一部分合约做盘中检查"、按起息分两段，都是看了主结果以后加的描述，没有算进多重检验。</li>
<li>结论依赖成本模型（冲击按全天成交额和日波动）；盘中每笔多付 5bp，雪球全部盘中最紧的一组只剩 {g(cs('sb', 5.0, 3)['d_score|711 其余月份'], 1)}，多付 10bp 两组为负（第 §PG[cost]§ 页）。</li>
<li>只有 2016–2025 年的数据；雪球后几年盘中检查变弱，按年拆只找到一部分原因（2024 年 9 月的急涨、2025 年以后跳空回吐变弱，第 §PG[why2]§ 页）。</li>
<li>"涨跌停"这个解释：引擎里去掉涨跌停限制，call 的盘中好处就没了（第 §PG[mech]§ 页）；但创业板改制的自然实验没有看到预期的变化（第 §PG[why1]§ 页），所以不按板块定规则，按市值的候选也只当经验规律。</li>
</ul>
"""))

# ─────────────────────────── 附录 ───────────────────────────
rows = []
for prod in ("sb", "call"):
    s = SEL[(SEL["prod"] == prod) & (SEL.seg == "vol × 涨跌停")].sort_values("cid")
    for _, r in s.iterrows():
        st = STB[(STB["prod"] == prod) & (STB.seg == "vol × 涨跌停") & (STB.cell == r.cell)]
        rows.append([PN[prod] if r.cid == 0 else "", r.cell, f"{int(r.n_early):,}", short(r.rule) + ("（份数少，用全体同一条）" if r.fallback else ""), g(r.d_score_early, 1),
                     f(st.intra_share.iloc[0] * 100) + "%" if len(st) else "—", f(st.same_rule.iloc[0] * 100) + "%" if len(st) else "—"])
SEC.append(("app", f"""
<h2>附录：vol × 涨跌停 9 格的挑选；数据和做法</h2>
{table(["产品", "格", "早期份数", "挑中的规则", "早期得分差", "重抽：挑每 30 分钟的比例", "重抽：挑中同一条"], rows, cls="wide small", text_cols=4, widths=[30, 130, 50, 220, 60, 90, 80])}
<ul style="font-size: 8.2px">
<li>数据：逐份损益读第 178b 步存的 101 条规则（早期样本、2021 年以后），2021 年以后的基准跟两份每 30 分钟版报告逐份相同（差 &lt; 0.01bp）；判定 2 用的逐份股价涨跌读两份报告的合约表。</li>
<li>分组标签：起息日用存下来的逐日数据的第一天（77,656 个合约，雪球、call 一致）；流通市值、成交额同"按市值和行业拆开"那份报告的算法（换手率单位按股票判断）；过去涨跌停用收盘涨跌停的判断（含 ST 5%）。</li>
<li>两向自助法：起息月按平均块长 12 个月的平稳自助法 × 股票独立重抽，权重相乘，2,000 次（"只对一部分"那页 1,000 次）。稳定性：早期样本同样重抽 200 次，每次重新挑。</li>
<li>代码：src/final_special190.py（labels、end_dates、select、evaluate、stability、partial、by_period、cost_sens）、src/final_rt191.py（run、run_k）、report/special190_figs.py、report/build_special190.py；第 189 步的诊断在 src/final_volfee189.py（diag）。研究日志第 190 步（登记、三条补充、结果、独立核对）、第 191 步、第 191b 步；第 191b 步的成交统计和另写引擎的复算在 p3/final_rt191/check/。</li>
<li>独立核对（另起子任务、只读）：标签、挑选、检验、只对一部分、分两段、成本敏感性全部用另写的代码重算，差 &lt; 1e-11；按核对改了几处说法（"没有用"改成"差不多"，雪球的成本规则只在 2021–2022 年成立，"挑每 30 分钟的比例"一列原来有一格标错，机制只说"可能"，补了碰到涨跌停的比例），补了"去掉伸进检验期的训练合约"这一页。第 191 步也另起子任务核对过（64 行全部复现），按核对补了成本系数（第 191b 步）、改了图的读法。</li>
</ul>
"""))

PG = {k_: i + 1 for i, (k_, _) in enumerate(SEC)}
sections = []
for k_, h in SEC:
    for kk, v in PG.items():
        h = h.replace(f"§PG[{kk}]§", str(v))
    assert "§PG[" not in h, k_
    sections.append(h)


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
SUBDIR = Path(tempfile.gettempdir()) / "special190_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "按股票特征定的对冲规则 · 每 30 分钟可以对冲 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 早期挑、2021 年以后检验 · 只跟每日对冲比 · 研究日志第 190–194 步"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "special190_tmp.pdf"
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
        overflow.append((k_ + 1, n))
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
final_tmp = Path(tempfile.gettempdir()) / "special190_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
