"""卖出个股 call 的对冲，每 30 分钟可以调一次：照 report/exports/卖出个股call对冲规则研究.pdf（11-05 版，report/build_call_report.py）的版式重排。
用户 11-13："只需要跟benchmark比"、要前沿、"参考这一版（卖出个股call对冲规则研究1.pdf），其他的东西作为附录即可"。
数字读 outputs/report_call30/tables（python -m src.final_report30c main / costs / extra / tables），图读 outputs/report_call30/figs（report/call30b_figs.py）。
跟 11-05 版不同的地方（都在正文写明）：样本是 2021 年以后起息（盘中数据从 2021 年起），6 个年度样本；对冲误差换成合约之间的标准差；
"推荐 / 备选"换成 A、B 两条事先定的规则（call 不在推荐范围）；不放"B − A"这类规则之间的比较。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_call30b
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
RC = ROOT / "outputs" / "report_call30"
TAB, FIG = RC / "tables", RC / "figs"
OUTFILE = ROOT / "report" / "exports" / "卖出个股call对冲_每30分钟.pdf"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
NAME = {A: "规则 A：WW 带 γ1000，每 30 分钟可以调", B: "规则 B：WW 带 γ1000，只在收盘调", DAILY: "每日对冲（基准）"}
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


def rd(name, **k):
    return pd.read_csv(TAB / name, **k)


FR = rd("frontier_主口径.csv").set_index("rule")
FF = rd("frontier_只算手续费.csv")
LAST = rd("last1y_主口径.csv").set_index("rule")
ST = rd("settings.csv")
ATT = rd("attribution.csv")
DEC = rd("gain_decomp.csv")
RVB = rd("rv_buckets.csv")
RVD = rd("rv_daily_decomp.csv")
RA = rd("rule_attrib.csv").set_index("rule")
LIQ = rd("liquidity.csv")
LC = rd("limitcost.csv").set_index("rule")
WIN = pd.read_csv(TAB / "windows_主口径.csv", dtype={"window": str})
P30C = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_report30c"
SC = pd.read_csv(P30C / "scores.csv")
JG = SC.groupby("mid")[["crit1", "crit2"]].first()
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
DS = SC[SC.group.isin(G4)].pivot(index="mid", columns="group", values="d_score")[G4]
SL = SC[SC.group == "711 1 月起息"].set_index("mid").slope
LMI = "LMKW η1000｜每 30 分钟"
FFG = lambda r: FF[FF.rule == r].gain
CT = pd.read_csv(P30C / "contracts.csv", dtype={"window": str})
PX = np.load(P30C / "pnl.npz")
_m = (CT.grp == "711 1 月起息").values
_up = _m & (CT.own.values > 0)
_dn = _m & (CT.own.values <= 0)


def updown(rule):
    d = PX[rule].astype(np.float64) - PX[DAILY].astype(np.float64)
    return d[_up].mean(), d[_dn].mean()


def jg(rule):
    if rule == "每日 delta（基准）｜收盘":
        return "—"
    a, b = JG.loc[rule]
    return ("过" if a else "否") + " / " + ("过" if b else "否")
YEARS = ["2021", "2022", "2023", "2024", "2025", "last1y"]
YL = {y: ("近1年" if y == "last1y" else y) for y in YEARS}
NY = len(YEARS)
ALL = "全部（2021–近1年）"
S711, S7, S249, SR = "711 · 1 月起息", "711 · 7 月起息", "另外249 · 1 月起息", "711 · 其余月份"
SET_LABEL = {S711: "711 只 · 1 月开始", S7: "711 只 · 7 月开始", S249: "另外 249 只 · 1 月开始", SR: "711 只 · 其余月份开始"}
SCEN = {"主口径": "默认", "只算手续费": "只算手续费"}
CATN = {"基准": "基准", "公式带": "公式带", "回归": "回归", "机器学习": "神经网络"}


def sg(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}".replace("-", "−")
    return "0" if float(f"{float(v):+.{nd}f}") == 0 else s


def f0(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v):.{nd}f}".replace("-", "−")


def pct(v, nd=0):
    return f"{float(v) * 100:.{nd}f}%"


def st(setting, scen, rule, col):
    r = ST[(ST.setting == setting) & (ST.scenario == scen) & (ST.rule == rule)]
    return r.iloc[0][col]


def att(rule, group, col):
    return ATT[(ATT.rule == rule) & (ATT.group == group)].iloc[0][col]


def dec(rule, group, col):
    return DEC[(DEC.rule == rule) & (DEC.group == group)].iloc[0][col]


def show(rule):
    if rule in NAME and rule != DAILY:
        return NAME[rule].split("：")[0] + "：" + rule.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")
    return rule.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）").replace("每日 delta（基准）（只在收盘）", "每日对冲（基准）")


def ffg(rule, g="711 1 月起息"):
    x = FF[(FF.rule == rule) & (FF.group == g)]
    return float(x.gain.iloc[0]) if len(x) else np.nan


# 自检：分解各项相加 = 合计
for r in (A, B):
    for g in (ALL, "RV > 起息日 vol", "RV ≤ 起息日 vol"):
        assert abs(dec(r, g, "exposure") + dec(r, g, "fee_saved") + dec(r, g, "impact_saved") - dec(r, g, "total")) < 1e-9
for _, x in RVD.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.resid + x.delta_net - x.fee - x.impact - x.total) < 1e-4, x
for r, x in RA.iterrows():
    assert abs(x.exposure + x.fee_saved + x.impact_saved - x.gain) < 1e-6

CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)


def table(head, body, cls="", hl=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        cls_r = hl(i, r) if hl else ""
        out.append(f'<tr class="{cls_r}">{tds}</tr>' if cls_r else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


def hlrule(i, r):
    s = str(r[0])
    if s.startswith("规则 A"):
        return "hl"
    if s.startswith("规则 B"):
        return "hb"
    return ""


sections = []
r_a, r_b, r_d = FR.loc[A], FR.loc[B], FR.loc[DAILY]
ERR_D = r_d.err
common = RVD[RVD.b == -1].iloc[0]
COMMON = common.gamma + common.theta + common.vega + common.resid

# ───────────────────────── 第 1 页：总结 ─────────────────────────
kt = [[NAME[DAILY], "0", "—", "—", "0", "0", f0(r_d.cost), f0(r_d.trades), f0(r_d.nd, 2) + "%"]]
for r in (A, B):
    x = FR.loc[r]
    kt.append([NAME[r], sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1), sg(x.dcvar5), sg(LAST.loc[r].gain, 1), f0(x.cost), f0(x.trades), f0(x.nd, 2) + "%"])
sections.append(f"""
<h1>卖出个股欧式 call：每 30 分钟可以调一次</h1>
<p class="sub">711 只深市个股 · 一年期平值 call，卖方 · 2021–2025 每年 1 月开始一份，加近 1 年，共 {NY} 个年度样本 · 开盘 + 7 根 30 分钟线收盘 + 收盘都可以对冲 · 默认成本口径 = 手续费（买万 2 / 卖万 7）+ 冲击成本（Y = 0.2，每份 300 万，按全天成交额） · 所有规则都跟每日对冲（只在收盘调到 BS delta）比</p>
<div class="box"><p>call 不在推荐范围（最终方案第九节第 3 条：最终对比先只做雪球）。下面的规则 A、B 是同一条事先定的 WW 带（γ = 1000）的两种频率，不是按结果挑的；回归、神经网络在第 7–11 页（第 8–11 页画了网络学出来的带和持仓），同样只跟每日对冲比。</p></div>
<h3>{NAME[A]}</h3>
<p>在开盘、10:00–14:30 的 7 根 30 分钟线收盘、收盘这 9 个时点检查：净 delta 在 WW 不交易带里不动，越出带调到带边；盘中只用昨天收盘的状态加盘中价格；涨停价买不进、跌停价卖不出。</p>
<ul>
<li>相对每日对冲，每份合约多赚 <b>{sg(r_a.gain, 1)}bp</b>，{NY} 个年度样本 {int(r_a.pos)} 个为正，最差一年 {sg(r_a.worst, 1)}；最差 5% 合约的平均好 {sg(r_a.dcvar5)}bp；近 1 年 {sg(LAST.loc[A].gain, 1)}。</li>
<li>没用来设计规则的另外 249 只：{sg(st(S249, '主口径', A, 'gain'), 1)}（{st(S249, '主口径', A, 'pos')} 年为正）；改成 7 月开始：{sg(st(S7, '主口径', A, 'gain'), 1)}；其余月份开始：{sg(st(SR, '主口径', A, 'gain'), 1)}。<b>只算手续费（去掉冲击和涨跌停）：{sg(st(S711, '只算手续费', A, 'gain'), 1)}</b>。</li>
<li>钱从哪来：省下的手续费 {sg(dec(A, ALL, 'fee_saved'), 1)}、冲击 {sg(dec(A, ALL, 'impact_saved'), 1)}，其余 {sg(dec(A, ALL, 'exposure'), 1)} 是敞口：卖出 call 涨了要买，收盘涨停买不进，盘中在涨停前就买进了（第 13 页）。判定 1、2 都过（四组得分差 {'、'.join(sg(v) for v in DS.loc[A])}）。</li>
</ul>
<h3>{NAME[B]}</h3>
<p>同一条 WW 带，只在收盘检查。平均 {sg(r_b.gain, 1)}bp（{int(r_b.pos)}/{NY}），最差一年 {sg(r_b.worst, 1)}，最差 5% 合约 {sg(r_b.dcvar5)}；多赚的主要是省下的手续费（{sg(dec(B, ALL, 'fee_saved'), 1)}）。判定 1、2 都没过：四组得分差 {'、'.join(f"{v:+.2f}".replace("-", "−") for v in DS.loc[B])}（标准差略大，抵掉了多赚的几 bp）；711 只 1 月开始的 |剩余 delta 暴露| {f0(abs(SL.loc[B]), 2)}，比每日对冲的 {f0(abs(SL.loc[DAILY]), 2)} 略大。</p>
{table(["", "平均多赚", "为正年份", "最差一年", "最差 5% 合约", "近 1 年", "交易成本", "调仓天数", "平均持仓 − delta"], kt, cls="wide", hl=hlrule)}
<p class="note">单位：每份合约（一年期，一份就是一年），bp（占名义本金），相对每日对冲；交易成本、调仓天数、持仓 − delta 是绝对值。“最差 5% 合约”：每年把合约按盈亏排序，最差 5% 的平均比每日对冲好多少。711 只、1 月开始、默认成本口径。</p>
<h3>另外两点</h3>
<ul>
<li><b>对冲后的盈亏由实现波动 vs 起息日 vol 决定</b>：每日对冲下 gamma {sg(common.gamma)}、theta（含资金成本）{sg(common.theta)}，实现波动高于起息日 vol（卖出价格用的 vol）的合约平均 {sg(att('每日对冲', 'RV > 起息日 vol', 'total'))}bp，低于的 {sg(att('每日对冲', 'RV ≤ 起息日 vol', 'total'))}bp（第 13 页是按实现波动 ÷ 起息日 vol 分五档的拆分）。</li>
<li><b>卖出 call 最大的执行损失是封板买不进</b>：同一份合约假设涨跌停价也能成交再跑一遍（第 180 步），每日对冲两者之差每份 {sg(LC.loc[DAILY].cost)}bp；规则 B {sg(LC.loc[B].cost)}，<b>规则 A {sg(LC.loc[A].cost)}</b>：每 30 分钟检查找回了一半多，这就是 A 多赚的来源。</li>
</ul>
<p class="note">页码：2 设定 · 3 方法 · 4–5 不交易带和每 30 分钟检查 · 6–7 各规则的收益、尾部和标准差 · 8–11 神经网络学出来的带和持仓 · 12 逐年对比 · 13 PnL 归因 · 14 稳健性与成本 · 15–16 附录</p>
""")

# ───────────────────────── 第 2 页：设定 ─────────────────────────
sections.append(f"""
<h2>一、设定</h2>
<table class="wide">
<tr><th style="width: 120px">项目</th><th>取值</th></tr>
<tr><td>标的</td><td>深市个股 711 只（同 11-05 版）。日线前复权；涨跌停价用不复权价，主板 ST 期间按 5%。盘中价格用 30 分钟线。比较只用 2021 年以后起息的合约；2021 年以前起息的（其余月份，2018-02 到 2020-12）只用来按得分选参数，不进比较（第 178b 步）。</td></tr>
<tr><td>检验样本：另外 249 只</td><td>同一份标的清单（963 只）里、不在 711 只里的股票，<b>没用来设计规则，专门用来检验</b>。2021–2025 和近 1 年依次 144、175、204、229、241、249 只（满足当年至少 200 个交易日、起息前至少 60 个交易日的年份），共 6 个年度样本。</td></tr>
<tr><td>合约与年度样本</td><td>一年期欧式看涨，行权价 100%，<b>卖方</b>（short gamma），名义本金 300 万元，到期按 max(S/S0 − 1, 0) 结算、当天起平掉对冲，不续作。每只股票在 1 月第一个交易日开始一份（2021–2025 共 5 个），加近 1 年，共 6 个年度样本。稳健性：7 月开始（2021-07 到 2024-07，4 个）、其余月份开始（2021-02 到 2025-12，按年 5 个）。</td></tr>
<tr><td>定价与 greeks</td><td>Black–Scholes，r = 2%、q = 0，参数里只有 vol 逐日更新（用户 11-10"call就用bs吧"）。theta = V(第 d+1 天) − V(第 d 天)。</td></tr>
<tr><td>估值 vol 与日波动</td><td>估值 vol σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250，每天更新。起息当天的 σ 就是卖出价格（权利金）用的 vol，下称起息日 vol。日波动 = σ ÷ √252。</td></tr>
<tr><td>对冲目标</td><td>持股 = BS delta × 名义本金；持仓上限 2 倍名义本金；最多 7 天不调。</td></tr>
<tr><td>成交（每 30 分钟可以调）</td><td>检查点：开盘价，10:00、10:30、11:00、11:30、13:30、14:00、14:30 这 7 根 30 分钟线的收盘价，再加收盘，一天 9 次（最终方案 11-11 19:48）。盘中只用昨天收盘的状态（剩余期限、vol、gamma）加盘中价格。<b>涨停价买不进、跌停价卖不出</b>（盘中、收盘都是）。持仓按连续股数算（按手取整的敏感性只在雪球上做过）。</td></tr>
<tr><td>手续费</td><td>买入万 2，卖出万 7（含印花税）。</td></tr>
<tr><td>冲击成本</td><td>每笔冲击率 = Y · 日波动 · √φ · min(1, √(φ/0.1%))，φ = 这笔成交金额 ÷ 前 20 日均成交额（Bucci 等 2019）。Y = 0.2。盘中每笔也按全天的成交额算（用户 11-11 选"Whole day"）。</td></tr>
<tr><td>成本口径</td><td><b>默认成本口径</b> = 手续费 + 冲击。另报"只算手续费"（同时去掉冲击和涨跌停限制）。</td></tr>
</table>
<h3>比较的对冲规则（第 6–7 页）</h3>
<p>除"每 N 天"外，每条规则都有"只在收盘调"和"每 30 分钟可以调"两个版本（第 4–5 页）。参数在早期样本（其余月份里 2021 年以前起息的，2018-02 到 2020-12）上按得分选，WW γ1000、LMKW η1000 事先定。</p>
{table(["规则族", "参数", "做法"], [
    ["每日对冲（基准）", "—", "每天收盘调到 BS delta；另报每 30 分钟都调到 delta"],
    ["每 N 天", "N = 2", "隔 N 天调一次，调到目标"],
    ["delta 容忍带", "H = 0.02（收盘）/ 0.03（每 30 分钟）", "净 delta 超出 ±H 才调，调回 delta"],
    ["固定带宽", "H = 0.01", "净 delta 超出 ±H 才调，调到带边"],
    ["股价容忍带", "h = 0.01 / 0.02", "股价离上次调仓变动超过 ±h 才调回 delta"],
    ["WW 不交易带", "γ = 10000（收盘选出）、1000（事先定）", "半宽 (3λSΓ²/2γ)^(1/3)，越出调到带边；λ = 平均费率（万 4.5）"],
    ["Zakamouline 不交易带", "γ = 3000（收盘）/ 100（每 30 分钟）", "Zakamouline 2005：半宽 ≈ 1.08·λ^0.31·σ^(−0.25)·(Γ/γ)^0.5 + λ/(γSσ²τ)；带中心用调高的 vol 算 delta"],
    ["LMKW 带 + 有限速度", "η = 1000（事先定）", "Liu–Muhle-Karbe–Weber 2017：带内不动，越出带以有限速度往带边靠"],
    ["回归（Ruf–Wang 2022）", "5 个回归 × 是否加 WW 带", "对冲比例对 BS 敏感度回归（Delta-only、Delta-Vega-Vanna、Delta-Vega-Gamma-Vanna、Hull–White、放宽的 Hull–White），样本内 900 天、样本外 180 天滚动"],
    ["神经网络（Imaki 等 2021）", "不交易带 / 前馈 × _c2 / _c6 × 种子 0、1", "训练目标 Cao 等 2021；_c2 = 常数波动的几何布朗运动训，_c6 = 分块重抽样的真实行情 + Stutzer 权重训；按每天收盘调一次训，不重训放到每 30 分钟（第 172、184 步）"],
], cls="wide small", text_cols=3)}
<p class="note">γ 是不交易带的宽度旋钮（越小越宽），不代表偏好。</p>
""")

# ───────────────────────── 第 3 页：方法 ─────────────────────────
sections.append(f"""
<h2>二、方法：PnL 记账、归因和评价</h2>
<h3>逐日 PnL（每份合约，名义本金为 1，卖方）</h3>
<div class="box">
<p>日 PnL = 期权重估 + 股票盈亏 − 手续费 − 冲击，其中</p>
<p>期权重估 = −(V<sub>t</sub> − V<sub>t−1</sub>)：V 是 call 的价值，前面的负号是因为我们是卖方；<br>股票盈亏 = 各检查点之间的持股 × 价格变动（每 30 分钟的规则在盘中检查点上按 30 分钟线的收盘价换仓）。<br>对冲仓位的资金成本（r = 2%）并入 theta。</p>
<p>期权重估按 greeks 拆开：−[ δ·ΔS + ½Γ·ΔS² + θ + ν·Δσ ] − 高阶残差。δ、Γ、θ、ν 都是前一天收盘的值；Δσ 是估值 vol 的逐日更新；残差 = 重估 − 四项之和。</p>
<p><b>delta 净额</b> = 期权的 −δ·ΔS + 股票盈亏 = 持仓和目标不一致时赚或亏的钱。每日对冲下它主要是<b>封板成交不了</b>。规则在这一项上比每日对冲多出来（或少掉）的部分，叫<b>敞口</b>。</p>
</div>
<p>所以 规则 − 每日对冲 = <b>敞口</b> + <b>省下的手续费</b> + <b>省下的冲击</b>。gamma、theta、vega、残差各规则完全一样（同一条期权路径），规则改变不了它们；资金成本按每日对冲的持仓算，其他规则持仓不同带来的差并入敞口。逐份合约检查：各项加总与总 PnL 的最大差 0.010bp（数据存成 float32）。</p>
<h3>评价：一律相对每日对冲，同一份合约配对相减</h3>
<table class="wide">
<tr><th style="width: 150px">指标</th><th>定义</th></tr>
<tr><td>平均多赚</td><td>每个年度样本里 711 份合约"规则 − 每日对冲"的平均，再对 {NY} 个年度样本取平均（bp / 份）。另报：为正的年份数、最差一年、单份合约更好的比例。</td></tr>
<tr><td>最差 5% 合约（尾部）</td><td>每个年度样本按合约总 PnL 排序，取最差 5% 的平均；报规则与每日对冲之差，正 = 尾部更好。另报最差的那一年。</td></tr>
<tr><td>标准差</td><td>每份合约总盈亏在合约之间的标准差（bp）。每日对冲 {f0(ERR_D)}bp，各规则在 {f0(FR.err.min())}–{f0(FR.err.max())}bp。11-05 版这一列是"对冲误差"（每份合约逐日盈亏的标准差 × √天数），每 30 分钟的引擎没有存逐日序列，这里换成合约之间的标准差（也就是得分 = 均值 − 1.5 × 标准差里的那个标准差）。</td></tr>
<tr><td>得分差</td><td>得分 = 均值 − 1.5 × 标准差（Cao 等 2021，本研究的主指标），规则减每日对冲。</td></tr>
<tr><td>交易成本、调仓天数、持仓 − delta</td><td>手续费与冲击分开记；有成交的天数；持仓减 BS delta 的平均（带符号，名义本金 %；回归的目标不是 BS delta，不报）。</td></tr>
</table>
<h3>判定（第 147 步给网络登记的两条，第 172、184 步用在 call 上；这里每条规则都算）</h3>
<ul>
<li>判定 1：四组（711 只 1 月 / 7 月起息、另外 249 只、711 只其余月份）得分都比每日对冲高；判定 2（不押方向）：四组的剩余 delta 暴露（每份合约盈亏对股价自身对数涨跌的回归斜率，以前叫"方向斜率"）绝对值都不比每日对冲大。</li>
<li>判定 2 在 call 上分不出"降低方向暴露"和"押多"：卖出 call 的每日对冲斜率本来就很负，多拿股票的规则都会让 |斜率| 变小，所以另报"持仓 − delta"（第 172 步）。</li>
</ul>
<p class="note">只跟每日对冲比，不在规则之间互相比（用户 11-13）。</p>
""")

# ───────────────────────── 第 4–5 页：不交易带和每 30 分钟检查（11-13 用户："还需要看到 delta 曲线以及条带"：加绝对位置，拆成两页） ─────────────────────────
BSC = rd("band_static_curves.csv")
_b1 = BSC[np.isclose(BSC.tau, 1 / 12)]
_at = lambda g, xv: float(g.iloc[(g.x - xv).abs().argmin()].delta_abs)
_bh = lambda tau: float(BSC[np.isclose(BSC.tau, tau)].iloc[(BSC[np.isclose(BSC.tau, tau)].x - 1.0).abs().argmin()].ww_half)
f1 = lambda v: f0(v, 1)
_EXD = rd("nets_path_days.csv", parse_dates=["date"])
sections.append(f"""
<h2>三、不交易带和每 30 分钟检查长什么样</h2>
<table class="wide"><tr>
<td class="lay" style="width: 520px">{img("band_static.png", 515)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<p><b>规则 A</b>（每个检查点依次判断）：① 目标 = BS delta（盘中：昨天收盘的剩余期限、vol 加盘中价格查）；② 净 delta 在 WW 带里不动，越出调到带边；③ 涨停价买不进、跌停价卖不出；④ 最多 7 天不调、持仓上限 2 倍。</p>
<p><b>规则 B</b>：同一条 WW 带，只在收盘检查。</p>
<p class="note">左图：vol 35% 时。<b>上排是绝对位置</b>：深色线 = BS delta（目标持股，乘 S/K 换成名义本金 %），橙色 = 它两边的 WW 带，浅绿 = Zakamouline 带；带只有 ±1%–2%，在这个尺度上贴着 delta 曲线，所以每张图放大了平值附近一段（S/K 0.95–1.05，剩余 1 个月 0.98–1.02）。<b>下排</b>把带画成"带 − BS delta"，放大看宽度。</p>
<ul style="font-size: 8.2px">
<li>BS delta 本身：剩余 12 个月从 {f0(BSC[np.isclose(BSC.tau, 1.0)].delta_abs.min())}% 到 {f0(BSC[np.isclose(BSC.tau, 1.0)].delta_abs.max())}%（平值约 {f0(_at(BSC[np.isclose(BSC.tau, 1.0)], 1.0))}%）；剩余 1 个月在平值附近最陡，S/K 0.9 到 1.1 之间从 {f0(_at(_b1, 0.9))}% 升到 {f0(_at(_b1, 1.1))}%。</li>
<li>WW 带的半宽跟 gamma 一起变：平值时剩余 12 / 6 / 1 个月是 {f1(_bh(1.0))}% / {f1(_bh(0.5))}% / {f1(_bh(1 / 12))}%，离到期越近、越接近平值越宽；Zakamouline 带 γ100（每 30 分钟版选出的）中心不在 0：价外时略多持、价内时略少持。</li>
</ul>
</td></tr></table>
""")
sections.append(f"""
<h2>三（续）：一份合约上，规则 A、B 的持仓</h2>
<table class="wide"><tr>
<td class="lay" style="width: 560px">{img("band_path.png", 555)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<div class="box">
<p><b>每 30 分钟检查在 call 上为什么有用</b>：卖出 call 大涨时要加仓。只在收盘调，碰到收盘涨停就买不进，第二天接着涨；盘中在涨停前就能买进。</p>
<ul>
<li>同一份合约假设涨跌停价也能成交再跑一遍，每日对冲的差是 {sg(LC.loc[DAILY].cost)}bp / 份，规则 A {sg(LC.loc[A].cost)}（第 1 页）。</li>
<li>只算手续费（去掉冲击和涨跌停）时，规则 A 比每日对冲 {sg(st(S711, '只算手续费', A, 'gain'), 1)}：好处没有了（第 14 页）。</li>
</ul>
</div>
<p class="note">左图：海康威视（002415，同 11-05 版的例子）近 1 年那批里的一段。<b>第二排是绝对位置</b>：深色线 = BS delta（目标持股；这一段每日对冲的持仓跟它每天都一样，不另画），绿线 = 规则 B，紫虚线 = 规则 A 收盘时的持仓，浅橙 = WW 带；放大框是这一段里 delta 变化最小的 8 个交易日（只为看清带）。这一段 BS delta 在 {f0(_EXD.dabs.min())}%–{f0(_EXD.dabs.max())}% 之间（{_EXD.date[_EXD.dabs.idxmin()]:%m-%d} 最低）。<b>下两排</b>把"持仓 − BS delta"放大：规则 A 盘中调过，收盘时持仓也在带里；规则 B 只在收盘调。这一段没有收盘涨停的日子。</p>
</td></tr></table>
""")

# ───────────────────────── 第 5–6 页：各规则 ─────────────────────────
def frow(rname, x):
    if rname == DAILY:
        return [show(rname), CATN[x["cat"]], "0", "—", "—", "0", "—", f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), f0(x.nd, 2) + "%", "0", "—"]
    return [show(rname), CATN[x["cat"]], sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err),
            f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), (f0(x.nd, 2) + "%") if not np.isnan(x.nd) else "—", sg(x.score_d, 1), jg(rname)]


order = FR.sort_values("gain", ascending=False)
H5 = ["规则", "类别", "平均多赚", "为正年份", "最差一年", "最差 5% 合约", "尾部最差一年", "标准差", "手续费", "冲击", "调仓天数", "持仓 − delta", "得分差", "判定 1 / 2"]
t1 = [frow(r, x) for r, x in order.iterrows() if x["cat"] in ("基准", "公式带")]
t2 = [frow(r, x) for r, x in order.iterrows() if x["cat"] in ("回归", "机器学习")]
bandsI = FR[(FR["cat"] == "公式带") & FR.index.str.endswith("每 30 分钟")]
bandsC = FR[(FR["cat"] == "公式带") & FR.index.str.endswith("收盘")]
c6 = FR[FR.index.str.contains("_c6")]
c2 = FR[FR.index.str.contains("_c2")]
reg = FR[FR["cat"] == "回归"]
sections.append(f"""
<h2>四、各对冲规则：收益、尾部和标准差</h2>
<table class="wide"><tr><td class="lay" style="width: 540px">{img("frontier.png", 535)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">默认成本口径，711 只 1 月开始，{NY} 个年度样本；平均多赚、最差一年、最差 5% 合约相对每日对冲（bp / 份），标准差、手续费、冲击、调仓、持仓 − delta 是绝对值。空心 = 只在收盘，实心 = 每 30 分钟。
<b>只在收盘的公式带</b>：平均多赚 {sg(bandsC.gain.min(), 1)} 到 {sg(bandsC.gain.max(), 1)}，尾部 {sg(bandsC.dcvar5.min())} 到 {sg(bandsC.dcvar5.max())}，标准差跟每日对冲差不多。
<b>每 30 分钟的公式带</b>：多赚 {sg(bandsI.gain.min(), 1)} 到 {sg(bandsI.gain.max(), 1)}、尾部好 {sg(bandsI.dcvar5.min())} 到 {sg(bandsI.dcvar5.max())}、标准差小 {f0(ERR_D - bandsI.err.max())}–{f0(ERR_D - bandsI.err.min())}bp：整体往右上、往左移。
<b>回归</b>多赚 {sg(reg.gain.min(), 1)} 到 {sg(reg.gain.max(), 1)}，<b>网络 _c2</b> {sg(c2.gain.min(), 1)} 到 {sg(c2.gain.max(), 1)}，<b>_c6</b> {sg(c6.gain.min(), 1)} 到 {sg(c6.gain.max(), 1)}：它们比 delta 多拿股票（_c2 {f0(c2.nd.min(), 1)}%–{f0(c2.nd.max(), 1)}%、_c6 {f0(c6.nd.min(), 1)}%–{f0(c6.nd.max(), 1)}%，回归的目标比 BS delta 多 0.2–1.8 个百分点的 delta），涨的合约多赚、跌的合约少赚（附录 B），按"不押方向"不当成对冲变好（第 180、172 步）。</p></td></tr></table>
{table(H5, t1, cls="wide small", hl=hlrule, text_cols=2)}
""")
sections.append(f"""
<h2>四（续）：回归、神经网络</h2>
{table(H5, t2, cls="wide small", hl=hlrule, text_cols=2)}
<p class="note">同上页，711 只 1 月开始，相对每日对冲。回归（第 180 步）：样本内 900 个交易日、样本外 180 天滚动拟合；"持仓 − delta"不报（它们的目标本来就不是 BS delta，目标比 BS delta 多约 0.2%（Delta-only）到 1.7%–1.8%（Hull–White 类），delta 单位）。网络（第 172 步训练、第 184 步放到每 30 分钟，不重训）："持仓 − delta"是第 184 步存的，名义本金 %。</p>
<ul>
<li>回归、网络在判定 1 上全过（四组得分都比每日对冲高），但这是第 172 步说过的情况：多拿股票正好抵掉卖出 call 本来的负斜率，判定 2 也就过了。按各步登记的读法：回归不推荐，多拿算不算方向待用户、带教定（第 180 步）；网络只作对照（第 172、184 步）。</li>
</ul>
""")

# ───────────────────────── 第 7–8 页：神经网络学出来的带和持仓 ─────────────────────────
SH = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_call172" / "shape.csv", dtype={"sample": str})
SH = SH[(SH["sample"] == "711") & (SH.kind == "1 月起息")].set_index("rule")
NG = pd.read_csv(TAB / "nets_grid.csv")
NPth = pd.read_csv(TAB / "nets_path.csv").set_index("net")
NETL = {"ntb_cao_s0_c2": "不交易带 _c2 种子 0", "ntb_cao_s1_c2": "不交易带 _c2 种子 1", "ntb_cao_s0_c6": "不交易带 _c6 种子 0", "ntb_cao_s1_c6": "不交易带 _c6 种子 1",
        "ffn_cao_s0_c2": "前馈 _c2 种子 0", "ffn_cao_s1_c2": "前馈 _c2 种子 1", "ffn_cao_s0_c6": "前馈 _c6 种子 0", "ffn_cao_s1_c6": "前馈 _c6 种子 1"}
sht = []
for tg in [k for k in NETL if k.startswith("ntb")]:
    x = SH.loc[tg]
    sht.append([NETL[tg], pct(x.delta_in_band, 1), f0(x.half_med * 100, 2) + "%", f0(x.ww_half_med * 100, 2) + "%", f0(x.rank_corr_ww, 2), f0(x.offset_over_half_med, 2)])
fft = []
for tg in [k for k in NETL if k.startswith("ffn")]:
    x = SH.loc[tg]
    fft.append([NETL[tg], sg(x.dev_mean * 100, 1) + "%"] + [sg(x[c] * 100, 1) + "%" for c in ("dev_x0-0.8", "dev_x0.8-0.95", "dev_x0.95-1.05", "dev_x1.05-1.2", "dev_x1.2-99")])
c2n = [k for k in NETL if k.startswith("ntb") and k.endswith("c2")]
c6n = [k for k in NETL if k.startswith("ntb") and k.endswith("c6")]
CG = rd("nets_grid_curves.csv")
_cg = lambda net, tau: CG[(CG.net == net) & np.isclose(CG.tau, tau)].sort_values("x")
_c6s1 = {t: _cg("ntb_cao_s1_c6", t) for t in (1.0, 0.5, 1 / 12)}
_c6s0 = _cg("ntb_cao_s0_c6", 1.0).iloc[0]
_fq = lambda tau: pd.concat([_cg(n, tau)[_cg(n, tau).x < 0.8] for n in ("ffn_cao_s0_c6", "ffn_cao_s1_c6")])
_drop = {t: float(h[h.lo < 0].x.min()) + 1e-9 for t, h in _c6s1.items()}            # 下沿第一次掉到 BS delta 下方（同下一页的读法）
_c2 = CG[CG.net.str.startswith("ntb") & CG.net.str.endswith("c2")]
sections.append(f"""
<h2>四（续二）：神经网络学出来的带（一）：人造网格，绝对位置</h2>
<table class="wide"><tr>
<td class="lay" style="width: 505px">{img("nets_grid_abs.png", 500)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">同下一页那组状态和网络（网格的设定、怎么读网络的带都写在下一页），这里画绝对位置：深色线 = BS delta（目标持股，乘 S/K 换成名义本金 %），浅橙 = WW 带 γ1000，彩色线 = 网络的带的下沿、上沿（不交易带）或网络的持仓（前馈，昨天持仓 = BS delta）。下一页减去 BS delta 放大。</p>
<ul style="font-size: 8.4px">
<li><b>不交易带 _c2</b>：带在 BS delta 上方几个百分点以内（下沿高 0–{f0(_c2.lo.max(), 1)}、上沿高 0–{f0(_c2.hi.max(), 1)} 个百分点），这个尺度上几乎和 delta 曲线重合（宽度看下一页）。</li>
<li><b>不交易带 _c6</b>：种子 0 价外时整条在 delta 上方（剩余 12 个月 S/K = 0.6 时下沿 {f0(_c6s0.dabs + _c6s0.lo)}%、上沿 {f0(_c6s0.dabs + _c6s0.hi)}%，delta 只有 {f0(_c6s0.dabs)}%）；种子 1 在 S/K 高时下沿突然掉到 delta 下方很多（剩余 12 / 6 / 1 个月分别从 S/K ≈ {f0(_drop[1.0], 2)} / {f0(_drop[0.5], 2)} / {f0(_drop[1 / 12], 2)} 起；S/K = 1.6 时下沿 {f0(_c6s1[1.0].iloc[-1].dabs + _c6s1[1.0].iloc[-1].lo)}% / {f0(_c6s1[0.5].iloc[-1].dabs + _c6s1[0.5].iloc[-1].lo)}% / {f0(_c6s1[1 / 12].iloc[-1].dabs + _c6s1[1 / 12].iloc[-1].lo)}%，delta {f0(_c6s1[1.0].iloc[-1].dabs)}% / {f0(_c6s1[0.5].iloc[-1].dabs)}% / {f0(_c6s1[1 / 12].iloc[-1].dabs)}%）。</li>
<li><b>前馈</b>：_c2 的持仓跟 delta 几乎重合；_c6 价外时比 delta 多拿得多（剩余 12 个月 S/K &lt; 0.8 时持仓 {f0((_fq(1.0).dabs + _fq(1.0).q).min())}%–{f0((_fq(1.0).dabs + _fq(1.0).q).max())}%，delta {f0(_fq(1.0).dabs.min())}%–{f0(_fq(1.0).dabs.max())}%；剩余 1 个月 delta 接近 0 时还拿 {f0((_fq(1 / 12).dabs + _fq(1 / 12).q).min())}%–{f0((_fq(1 / 12).dabs + _fq(1 / 12).q).max())}%）。</li>
</ul></td></tr></table>
""")
sections.append(f"""
<h2>四（续三）：神经网络学出来的带（二）：人造网格，减去 BS delta</h2>
<table class="wide"><tr>
<td class="lay" style="width: 470px">{img("nets_grid.png", 465)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">人造网格：vol 35%，剩余 12 / 6 / 1 个月，横轴 S/K。网络的输入就是这三个数（ln S/K、剩余期限、vol，第 172 步）；检查点按验证损失选（同第 172、184 步）。上两排：不交易带网络的下沿、上沿减 BS delta（昨天持仓取 −10 / +10 时网络给的持仓，同第 172 步的形状指标）；下排：前馈网络的持仓减 BS delta（昨天持仓 = BS delta）。都乘 S/K 换成名义本金 %。浅橙色是 WW 带 γ1000，画出来只是对照形状。</p>
<ul style="font-size: 8.4px">
<li><b>_c2（常数波动的模拟里训）</b>：带的宽度跟 WW 带差不多（按股数，半宽中位数 {f0(SH.loc[c2n[0]].half_med * 100, 2)}% / {f0(SH.loc[c2n[1]].half_med * 100, 2)}%，WW {f0(SH.loc[c2n[0]].ww_half_med * 100, 2)}%），随 gamma 变的方向也像（秩相关 {f0(SH.loc[c2n[0]].rank_corr_ww, 2)} / {f0(SH.loc[c2n[1]].rank_corr_ww, 2)}），但<b>带在 δ 上方</b>：图里下沿在 δ 到 δ 上方 1.7 个百分点，上沿高 1–5 个百分点；剩余 1 个月、S/K 低于约 0.8 时带缩到 δ 上。真实收盘状态上 δ 在带里的天只有 {pct(SH.loc[c2n[0]].delta_in_band, 1)} / {pct(SH.loc[c2n[1]].delta_in_band, 1)}。前馈 _c2 按股数平均多拿 {sg(SH.loc['ffn_cao_s0_c2'].dev_mean * 100, 1)}% / {sg(SH.loc['ffn_cao_s1_c2'].dev_mean * 100, 1)}%。</li>
<li><b>_c6（重抽样的真实行情 + Stutzer 权重训）</b>：种子 0 的带整条在 δ 上方（图里 {f0(CG[CG.net == "ntb_cao_s0_c6"].lo.min(), 0)}–{f0(CG[CG.net == "ntb_cao_s0_c6"].hi.max(), 0)} 个百分点），多数日子带宽为 0（半宽中位数 {f0(SH.loc[c6n[0]].half_med * 100, 2)}%）；种子 1 上沿高 {f0(CG[CG.net == "ntb_cao_s1_c6"].hi.min(), 1)}–{f0(CG[CG.net == "ntb_cao_s1_c6"].hi.max(), 0)} 个百分点，S/K 高时（剩余 12 / 6 / 1 个月分别从约 {f0(_drop[1.0], 2)} / {f0(_drop[0.5], 2)} / {f0(_drop[1 / 12], 2)} 起）下沿掉到 δ 下方。跟 WW 半宽的秩相关是负的（{f0(SH.loc[c6n[0]].rank_corr_ww, 2)} / {f0(SH.loc[c6n[1]].rank_corr_ww, 2)}）。前馈 _c6 按股数平均多拿 {sg(SH.loc['ffn_cao_s0_c6'].dev_mean * 100, 1)}% / {sg(SH.loc['ffn_cao_s1_c6'].dev_mean * 100, 1)}%，S/K &lt; 0.8 时 {sg(SH.loc['ffn_cao_s0_c6']['dev_x0-0.8'] * 100, 0)}% / {sg(SH.loc['ffn_cao_s1_c6']['dev_x0-0.8'] * 100, 0)}%：股价跌得越多，多拿得越多。</li>
<li>4 个不交易带网络学出来的带都不围着 δ，按第 170 步的带判据（δ 在带里的天 ≥ 50%、秩相关 ≥ 0.3、偏离 ≤ 半宽的 25%）都不合理；4 个前馈网络没有带（第 170 步的前馈判据没在 call 上算），都<b>比 delta 多拿股票</b>。卖出 call 的 delta 本身为正，多拿 = 更偏多头；第 7 页的多赚跟这一点一致：上涨的合约多赚、下跌的合约少赚（附录 B）。</li>
</ul></td></tr></table>
{table(["不交易带网络", "δ 在带里的天", "半宽中位数（按股数）", "WW 半宽中位数（按股数）", "跟 WW 半宽的秩相关", "带中点偏离 δ ÷ 半宽"], sht, cls="wide small", text_cols=1, widths=[160, 100, 100, 100, 120, 120])}
{table(["前馈网络", "持仓 − δ 平均（按股数）", "S/K &lt; 0.8", "S/K 0.8–0.95", "0.95–1.05", "1.05–1.2", "&gt; 1.2"], fft, cls="wide small", text_cols=1, widths=[160, 90, 80, 80, 80, 80, 80])}
<p class="note">两张表：第 172 步在 711 只 1 月起息合约的存续日（真实收盘状态）上算的形状指标，只在收盘那一步；按股数（股数 × 期初价 ÷ 名义本金），没乘 S/K，图里乘了 S/K（名义本金 %）。第 170 步的合理性判据要求 δ 在带里的天 ≥ 50%、秩相关 ≥ 0.3、偏离 ≤ 半宽的 25%。</p>
""")
CPD = rd("nets_path_days.csv", parse_dates=["date"])
_jf = CPD["dev|ffn_cao_s1_c6"].idxmax()
sections.append(f"""
<h2>四（续四）：神经网络学出来的带（三）：一份真实合约，绝对位置</h2>
<table class="wide"><tr>
<td class="lay" style="width: 560px">{img("nets_path_abs.png", 555)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">同下一页那一段（海康威视 002415，近 1 年那批），这里画绝对位置：深色线 = BS delta（目标持股，名义本金 %），浅橙 = WW 带，浅色底 = 不交易带网络在每天收盘状态上的带，虚线 = 网络收盘时的持仓。下一页减去 BS delta 放大。</p>
<ul style="font-size: 8.4px">
<li>这一段 BS delta 在 {f0(CPD.dabs.min())}%–{f0(CPD.dabs.max())}% 之间，{CPD.date[CPD.dabs.idxmin()]:%m-%d} 最低（股价跌到行权价以下）。</li>
<li>4 个网络的持仓都在 delta 上面或贴着 delta：不交易带 _c2 种子 1 平均多 {f1(CPD["dev|ntb_cao_s1_c2"].mean())} 个百分点、_c6 种子 1 多 {f1(CPD["dev|ntb_cao_s1_c6"].mean())}，前馈 _c2 种子 0 多 {f1(CPD["dev|ffn_cao_s0_c2"].mean())}、_c6 种子 1 多 {f1(CPD["dev|ffn_cao_s1_c6"].mean())}。</li>
<li>前馈 _c6 种子 1 在 delta 低的时候多得最多：{CPD.date[_jf]:%m-%d} 持仓 {f0(CPD.dabs[_jf] + CPD["dev|ffn_cao_s1_c6"][_jf])}%、delta {f0(CPD.dabs[_jf])}%（多拿的幅度跟 delta 的相关系数 {f0(np.corrcoef(CPD["dev|ffn_cao_s1_c6"], CPD.dabs)[0, 1], 2)}）。</li>
</ul></td></tr></table>
""")
sections.append(f"""
<h2>四（续五）：神经网络学出来的带（四）：一份真实合约，减去 BS delta</h2>
<table class="wide"><tr>
<td class="lay" style="width: 560px">{img("nets_path.png", 555)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">同第 5 页的那一段（海康威视 002415，近 1 年那批）。网络放到每 30 分钟的检查点上（第 184 步的引擎，不重训），画收盘时的持仓减 BS delta；不交易带网络另画它在每天收盘状态上的带（浅紫 / 浅红）。浅橙色是 WW 带 γ1000。这份合约的网络损益跟第 184 步存的逐份损益一样（最大差 1e-8）。</p>
<ul style="font-size: 8.4px">
<li>不交易带 _c2 种子 1：带在 δ 上方（这一段平均下沿 {sg(NPth.loc['ntb_cao_s1_c2'].lo_mean, 2)}%、上沿 {sg(NPth.loc['ntb_cao_s1_c2'].hi_mean, 2)}%），持仓在带里来回，比 δ 多 {f0(NPth.loc['ntb_cao_s1_c2'].dev_min, 1)}% 到 {f0(NPth.loc['ntb_cao_s1_c2'].dev_max, 1)}%。</li>
<li>不交易带 _c6 种子 1：带很窄、在 δ 上方（平均下沿 {sg(NPth.loc['ntb_cao_s1_c6'].lo_mean, 2)}%、上沿 {sg(NPth.loc['ntb_cao_s1_c6'].hi_mean, 2)}%），持仓几乎跟着带走；8 月初有一天下沿掉到 δ 下方约 8%，那天持仓到 δ 下方 {f0(-NPth.loc['ntb_cao_s1_c6'].dev_min, 1)}%。</li>
<li>前馈 _c2 种子 0：一直比 δ 多约 {f0(NPth.loc['ffn_cao_s0_c2'].dev_mean, 1)}%，几乎是常数；前馈 _c6 种子 1：多 {f0(NPth.loc['ffn_cao_s1_c6'].dev_min, 1)}% 到 {f0(NPth.loc['ffn_cao_s1_c6'].dev_max, 1)}%，股价跌（价外）时多拿得更多。</li>
</ul></td></tr></table>
""")

# ───────────────────────── 第 7 页：逐年 ─────────────────────────
wt = []
for r in (A, B):
    w = WIN[WIN.rule == r].set_index("window")
    wt.append([NAME[r] + "：多赚"] + [sg(w.loc[y].gain, 1) for y in YEARS] + [sg(FR.loc[r].gain, 1)])
    wt.append(["　最差 5% 合约"] + [sg(w.loc[y].dcvar5) for y in YEARS] + [sg(FR.loc[r].dcvar5)])
    wt.append(["　单份合约更好的比例"] + [pct(w.loc[y].better) for y in YEARS] + [pct(FR.loc[r].better)])
wd = WIN[WIN.rule == DAILY].set_index("window")
wt.append(["每日对冲本身的 PnL"] + [sg(wd.loc[y].pnl) for y in YEARS] + [sg(FR.loc[DAILY].pnl)])
wa = WIN[WIN.rule == A].set_index("window")
wb = WIN[WIN.rule == B].set_index("window")
neg_a = [YL[y] for y in YEARS if wa.loc[y].gain <= 0]
sections.append(f"""
<h2>五、规则 A、B vs 每日对冲：逐年</h2>
{img("windows.png", 760)}
{table(["", *[YL[y] for y in YEARS], "平均"], wt, cls="wide small", hl=lambda i, r: "hl" if i < 3 else ("hb" if i < 6 else ""))}
<ul>
<li>每日对冲本身的 PnL 逐年在 {sg(wd.pnl.min())} 到 {sg(wd.pnl.max())} 之间，正负由当年实现波动决定。</li>
<li>规则 A 的增益在 {sg(wa.gain.min(), 1)} 到 {sg(wa.gain.max(), 1)} 之间{('，' + '、'.join(neg_a) + ' 为负') if neg_a else ''}；最差 5% 合约每年都好（{sg(wa.dcvar5.min())} 到 {sg(wa.dcvar5.max())}）。规则 B 在 {sg(wb.gain.min(), 1)} 到 {sg(wb.gain.max(), 1)}。</li>
<li>单份合约约 {pct(1 - FR.loc[A].better)}（A）比每日对冲差：规则的好处要靠很多份合约平均出来。</li>
<li>按年算的 95% 区间（6 个年度样本的均值 ± 1.96 × 标准误）：规则 A 相对每日对冲 [{sg(FR.loc[A].lo, 1)}, {sg(2 * FR.loc[A].gain - FR.loc[A].lo, 1)}]，规则 B [{sg(FR.loc[B].lo, 1)}, {sg(2 * FR.loc[B].gain - FR.loc[B].lo, 1)}]。</li>
</ul>
""")

# ───────────────────────── 第 8 页：归因 ─────────────────────────
rvt = []
for _, x in RVD.iterrows():
    k = int(x.b)
    lab = "全部" if k < 0 else f"{x.lo:.2f}–{x.hi:.2f}"
    gA = FR.loc[A].gain if k < 0 else RVB[RVB.bucket == k].iloc[0].gain_A
    gB = FR.loc[B].gain if k < 0 else RVB[RVB.bucket == k].iloc[0].gain_B
    rvt.append([lab, f0(x.n), sg(x.gamma), sg(x.theta), sg(x.gamma + x.theta), sg(x.vega), sg(x.resid), sg(x.delta_net), sg(-(x.fee + x.impact)), sg(x.total), sg(gA, 1), sg(gB, 1)])
rvt.sort(key=lambda r: (r[0] == "全部"))
q0, q2, q4 = (RVD[RVD.b == k].iloc[0] for k in (0, 2, 4))
rt = []
for rname in RA[RA["cat"].isin(["基准", "公式带"])].sort_values("gain", ascending=False).index:
    x = RA.loc[rname]
    rt.append([show(rname), sg(x.delta_net, 1), sg(-x.fee, 1), sg(-x.impact, 1), sg(x.total, 1), sg(x.gain, 1), sg(x.exposure, 1), sg(x.gain_hi, 1), sg(x.gain_lo, 1)])
ra_, rb_ = RA.loc[A], RA.loc[B]
uncC = RA[(RA["cat"] == "公式带") & RA.index.str.endswith("收盘")]
sections.append(f"""
<h2>六、各对冲规则的 PnL 归因（greeks 分解）</h2>
<p><b>所有规则共同的部分</b>：每日对冲，按实现波动 ÷ 起息日 vol 把合约五等分（bp / 份）。实现波动 = 存续期内日收益的年化标准差；起息日 vol（σ0）= 合约开始那天的 vol。</p>
{table(["实现 / σ0", "合约数", "gamma", "theta（含资金成本）", "gamma + theta", "vega", "残差", "delta 净额", "手续费 + 冲击", "合计", "规则 A 多赚", "规则 B 多赚"], rvt,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[68, 38, 46, 80, 60, 44, 36, 54, 64, 46, 56, 56])}
<ul>
<li><b>gamma + theta 的正负取决于实现波动和估值 vol 之差</b>：实现波动比起息日 vol 低的一档，卖方 gamma + theta 净赚 {sg(q0.gamma + q0.theta)}；中间一档 {sg(q2.gamma + q2.theta)}；最高一档净亏 {sg(q4.gamma + q4.theta)}。vega 同向放大（{sg(q4.vega)} / {sg(q0.vega)}）。</li>
<li>每日对冲的 delta 净额 {sg(common.delta_net)} 主要是封板买不进（假设涨跌停价也能成交，差 {sg(LC.loc[DAILY].cost)}），实现波动越高越严重（最高一档 {sg(q4.delta_net)}）；规则 A 的多赚在实现波动高的那几档最大。</li>
</ul>
<table class="wide"><tr>
<td class="lay" style="width: 318px">{img("rule_decomp.png", 312)}</td>
<td class="lay" style="padding-left: 6px">
<p style="font-size: 8.4px"><b>各规则不同的部分</b>：gamma + theta + vega + 残差 = {sg(COMMON, 1)}，各规则相同；下表是公式带的其余三项和合计（bp / 份；左图另有回归 + WW 带和网络的每 30 分钟版；回归、网络比 delta 多拿股票，见第 6–7 页）。</p>
{table(["规则", "delta净额", "手续费", "冲击", "合计", "多赚", "其中敞口", "实现&gt;σ0", "实现≤σ0"], rt, cls="wide small", hl=hlrule)}
<p class="note">"多赚"= 规则合计 − 每日对冲合计 = 敞口 + 省下的手续费 + 省下的冲击（左图三段）。最后两列：实现波动高于 / 不高于起息日 vol 的合约（{int(ra_.n_hi)} / {int(ra_.n_lo)} 份）各自的多赚。</p>
<ul style="font-size: 8.4px">
<li>规则 A 的钱主要来自敞口（{sg(ra_.gain, 1)} 里 {sg(ra_.exposure, 1)}）：盘中在涨停前买进，delta 净额从 {sg(RA.loc[DAILY].delta_net, 1)} 变成 {sg(ra_.delta_net, 1)}；它在实现波动高的合约上多赚 {sg(ra_.gain_hi, 1)}、低的 {sg(ra_.gain_lo, 1)}。</li>
<li>只在收盘的公式带，敞口在 {sg(uncC.exposure.min(), 1)} 到 {sg(uncC.exposure.max(), 1)}，多赚主要靠省成本（规则 B：省手续费 {sg(rb_.fee_saved, 1)}）。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 9 页：稳健性与成本 ─────────────────────────
srows = []
for setting in (S711, S7, S249, SR):
    for scen in ("主口径", "只算手续费"):
        h = ST[(ST.setting == setting) & (ST.scenario == scen)]
        ra, rb = h[h.rule == A].iloc[0], h[h.rule == B].iloc[0]
        srows.append([SET_LABEL[setting], SCEN[scen], sg(ra.gain, 1), ra.pos, sg(ra.dcvar5), sg(rb.gain, 1), rb.pos, sg(rb.dcvar5)])
sections.append(f"""
<h2>七、稳健性与成本</h2>
{table(["样本", "成本口径", "A 多赚", "A 为正年份", "A 尾部", "B 多赚", "B 为正年份", "B 尾部"], srows, cls="wide small", text_cols=2, widths=[130, 70] + [70] * 6)}
<p class="note">多赚、尾部（最差 5% 合约的平均）都相对同一口径下的每日对冲（bp / 份）。只算手续费 = 去掉冲击和涨跌停限制（每日对冲也一样）；这一档读的是第 180 步存的组级结果：多赚、尾部是把这组全部合约合在一起算的，不是逐年平均，没有逐年数（为正年份记"—"）。</p>
<div class="box"><b>结论</b>：规则 A 的多赚在四种样本里都在 {sg(min(st(s, '主口径', A, 'gain') for s in (S711, S7, S249, SR)), 1)} 到 {sg(max(st(s, '主口径', A, 'gain') for s in (S711, S7, S249, SR)), 1)}，尾部好几百 bp；只算手续费时变成 {sg(min(st(s, '只算手续费', A, 'gain') for s in (S711, S7, S249, SR)), 1)} 到 {sg(max(st(s, '只算手续费', A, 'gain') for s in (S711, S7, S249, SR)), 1)}：规则 A 的好处来自涨停前买进，跟冲击、涨跌停规则绑在一起（同一口径下的例外：LMKW η1000 每 30 分钟只算手续费时四组仍是 {sg(FFG(LMI).min(), 1)} 到 {sg(FFG(LMI).max(), 1)}）。规则 B 多赚只有几 bp。</div>
{img("liquidity.png", 760)}
<p class="note">{int(LIQ.n.sum())} 份合约（711 只 × {NY} 年），按起息前 20 个交易日的日均成交额从小到大五等分，横轴标的是组中位数。手续费、冲击按回测里的真实调仓量算；冲击是模型估计（Y = 0.2）。</p>
<ul>
<li>每日对冲的手续费在各档约 {f0(LIQ.fee_daily.min())}–{f0(LIQ.fee_daily.max())}bp；冲击从流动性最好一档的 {f0(LIQ.iloc[-1].impact_daily, 1)}bp 到最差一档的 {f0(LIQ.iloc[0].impact_daily, 1)}bp。手续费在每一档都是大头。</li>
<li>规则 A 在成交额小的股票上多赚得多：从小到大五档依次 {'、'.join(sg(v, 1) for v in LIQ.gain_A)}；规则 B 依次 {'、'.join(sg(v, 1) for v in LIQ.gain_B)}。</li>
</ul>
""")

# ───────────────────────── 附录 ─────────────────────────
UD_RULES = [A, B, "每 30 分钟调到 delta｜每 30 分钟", "LMKW η1000｜每 30 分钟", "Zakamouline γ100｜每 30 分钟", "Delta-only｜收盘", "Hull-White｜收盘", "Hull-White + WW 带｜每 30 分钟",
            "不交易带 _c2 种子 1｜每 30 分钟", "前馈 _c2 种子 0｜收盘", "不交易带 _c6 种子 1｜每 30 分钟", "前馈 _c6 种子 1｜收盘"]
udt = []
for r_ in UD_RULES:
    u_, d_ = updown(r_)
    udt.append([show(r_), sg(u_, 1), sg(d_, 1), sg(FR.loc[r_].gain, 1), (f0(FR.loc[r_].nd, 2) + "%") if not np.isnan(FR.loc[r_].nd) else "—"])
sections.append(f"""
<h2>附录</h2>
<h3>A. 均值–标准差前沿（711 只 1 月开始，默认成本口径）</h3>
{img("frontier_ms.png", 760)}
<p class="note">按最终方案第三节：横轴每份合约总盈亏在合约之间的标准差，纵轴均值（绝对值，bp / 份）；左图每个公式带族扫一串参数连成线（第 178b 步的网格），右图回归、网络每个一个点；斜线是过每日对冲（★）的得分等值线（得分 = 均值 − 1.5 × 标准差），往左上 = 得分更高。call 没做多重检验（第 152c 步只放了雪球）。</p>
""")
sections.append(f"""
<h2>附录（续）</h2>
<h3>B. 涨跌拆开（最终方案第三节"剩余 delta 暴露……加上涨 / 下跌拆开"）</h3>
{table(["规则", "股价上涨的合约", "股价下跌的合约", "全部（平均多赚）", "持仓 − delta"], udt, cls="wide small", hl=hlrule, text_cols=1, widths=[260, 90, 90, 90, 80])}
<p class="note">711 只 1 月开始的 {int(_m.sum())} 份合约按存续期内股价自己涨跌分成两半（上涨 {int(_up.sum())} 份、下跌 {int(_dn.sum())} 份），各自比每日对冲多赚的平均（bp / 份）；"全部" = 两半合起来的平均（每年都是 711 份，也就是 6 个年度样本的平均）。比 delta 多拿股票的规则在上涨的一半多赚、下跌的一半少赚。</p>
<h3>C. 口径核对</h3>
<ul>
<li>三个来源（第 178b 步公式带、第 180 步回归、第 184 步网络）都存了每日对冲的逐份损益，逐份比差 0；在 4 条共同规则上（每日对冲、每 30 分钟调到 delta、WW γ1000 只在收盘 / 每 30 分钟）也逐份差 0。</li>
<li>本报告重算的每日对冲、规则 A、B（final_nn179.pnl）跟存的逐份损益差 &lt; 0.01bp；每日对冲的 greeks 分解逐份加总跟总损益最大差 0.010bp（数据存成 float32）。</li>
<li>第 184 步的引擎检查：网络的只在收盘版跟第 172 步逐份一样（一个网络有 2 份因 float32 舍入差 19.7bp、1.5bp，单独算一样）；永远输出 δ 的假网络走网络那条路径跟"每 30 分钟调到 delta"差 0；网络在盘中收到的 3 个输入跟手算的最大差 3.6e-7。</li>
</ul>
<h3>D. 数据、代码在哪</h3>
{table(["内容", "位置"], [
 ["本报告的数据", "src/final_report30c.py（main / costs / extra / tables）→ outputs/stocks/grid711/p3/final_report30c/、outputs/report_call30/tables/"],
 ["图", "report/call30b_figs.py → outputs/report_call30/figs/"],
 ["公式带、回归、网络", "src/final_intraday178.py（第 178b 步）、src/final_callb180.py（第 180 步）、src/final_call172.py + src/final_calli184.py（第 172、184 步）"],
 ["附录 A 的前沿图", "report/call30b_frontier_ms.py（调 report/report30_figs.py 的 fig_frontier）→ outputs/report_call30/figs/frontier_ms.png"],
 ["排版", "report/build_call30b.py（版式照 report/build_call_report.py）"],
], cls="wide small", text_cols=2)}
<p class="note">AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 排版（同 build_call_report.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

sections = [s.replace("−", "-") for s in sections]                       # 冬青黑体没有 U+2212


def subset_ttf(src, dst, text):
    f = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f)
    if "CFF " in f:
        order_, gs = f.getGlyphOrder(), f.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order_; glyf.glyphs = {}
        for name in order_:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f["loca"] = newTable("loca"); f["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k, 0)
        maxp.maxZones = 1
        f["maxp"] = maxp
        f["head"].glyphDataFormat = 0
        post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order_
        for t_ in ("CFF ", "VORG"):
            if t_ in f:
                del f[t_]
        f.sfntVersion = "\000\001\000\000"
    f.save(str(dst))


SUBDIR = Path(tempfile.gettempdir()) / "call30b_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "卖出个股 call 的对冲，每 30 分钟可以调一次 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比 0123456789/ "
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "call30b_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
overflow = []
for k, html in enumerate(sections):
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, n = 1, 0
    while more:
        if n > 3:
            raise RuntimeError(f"第 {k + 1} 节排不下")
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        n += 1
    if n > 1:
        overflow.append((k + 1, n))
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), "卖出个股 call 的对冲，每 30 分钟可以调一次 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比", font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "call30b_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
import shutil
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
