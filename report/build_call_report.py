"""卖出 call 对冲规则：8 页报告（数字全部读 outputs/report_call/tables，图读 outputs/report_call/figs）。

python -m report.call_report_data && python -m report.call_report_figs && python report/build_call_report.py [A|B]
参数：推荐规则用 A（每日对冲 + 强收不追）还是 B（Zakamouline 不交易带 + 三类不追），默认 A。
需要 PyMuPDF。字体：macOS 用冬青黑体 / 黑体，Linux 用 Noto Sans CJK SC（先从 ttc 里取出 SC 字面）。
"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RC = ROOT / "outputs" / "report_call"
TAB, FIG = RC / "tables", RC / "figs"
REC_TAG = (sys.argv[1] if len(sys.argv) > 1 else "A").upper()
OUTFILE = ROOT / "report" / "exports" / "卖出个股call对冲规则研究.pdf"

DAILY = "每日对冲"
A = "现任：每日 + 强收不追"                                  # 程序里的规则名（报告里只显示 NAME）
B = "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追"
REC, ALT = (A, B) if REC_TAG == "A" else (B, A)
NAME = {A: "规则 A：每日对冲 + 强收不追", B: "规则 B：Zakamouline 不交易带 + 三类不追", DAILY: "每日对冲（基准）"}
TAG = {A: "A", B: "B"}
FAMD = {"基准": "基准", "固定间隔": "固定间隔", "固定带": "固定带", "WW 带": "WW 不交易带", "Zakamouline 带": "Zakamouline 不交易带",
        "部分调整": "拆单", "加条件": "加“不追”"}

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


def rd(name):
    return pd.read_csv(TAB / name)


FR = rd("frontier_主口径.csv").set_index("rule")
FF = rd("frontier_只算手续费.csv").set_index("rule")
LAST = rd("last1y_主口径.csv").set_index("rule")
EARLY = rd("early_主口径.csv").set_index("rule")
ST = rd("settings.csv")
ATT = rd("attribution.csv")
DEC = rd("gain_decomp.csv")
RVB = rd("rv_buckets.csv")
RVD = rd("rv_daily_decomp.csv")
RA = rd("rule_attrib.csv").set_index("rule")
LIQ = rd("liquidity.csv")
LC = rd("limitcost.csv").set_index("rule")
WIN = rd("windows_主口径.csv")
YEARS = [str(y) for y in range(2018, 2026)] + ["last1y"]
YL = {y: ("近1年" if y == "last1y" else y) for y in YEARS}
ALL = "全部（2018–近1年）"
S711, S7, S249 = "711 · 1 月起息", "711 · 7 月起息", "另外249 · 1 月起息"
SET_LABEL = {S711: "711 只 · 1 月开始", S7: "711 只 · 7 月开始", S249: "另外 249 只 · 1 月开始"}
SCEN = {"主口径": "默认", "只算手续费": "只算手续费"}


def sg(v, nd=0):
    s = f"{float(v):+.{nd}f}".replace("-", "−")
    return "0" if float(f"{float(v):+.{nd}f}") == 0 else s


def f0(v, nd=0):
    return f"{float(v):.{nd}f}".replace("-", "−")


def pct(v, nd=0):
    return f"{float(v) * 100:.{nd}f}%"


def st(setting, scen, rule, col):
    r = ST[(ST.setting == setting) & (ST.scenario == scen) & (ST.rule == rule)]
    return r.iloc[0][col]


def att(rule, group, col):
    return ATT[(ATT.rule == rule) & (ATT.group == group)].iloc[0][col]


def dec(rule, group, col):
    """规则 − 每日对冲的分解；资金成本之差（< 0.5bp）并入敞口。"""
    x = DEC[(DEC.rule == rule) & (DEC.group == group)].iloc[0]
    return x.exposure + x.fin if col == "exposure" else x[col]


def show(rule):
    return NAME.get(rule, rule.replace(" + 上限 5%", "").replace("部分调整", "拆单"))


# 自检：差额分解各项相加 = 合计；每日对冲按实现 / 起息日 vol 五等分的各项相加 = 合计
for r in (A, B):
    for g in (ALL, "RV > 起息日 vol", "RV ≤ 起息日 vol"):
        assert abs(dec(r, g, "exposure") + dec(r, g, "fee_saved") + dec(r, g, "impact_saved") - dec(r, g, "total")) < 1e-9
for _, x in RVD.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.resid + x.delta_net - x.fee - x.impact - x.total) < 1e-6
for r, x in RA.iterrows():
    assert abs(x.exposure + x.fee_saved + x.impact_saved - x.gain) < 1e-6

CSS = f"""
@font-face {{font-family: zh; src: url("{F_REG}");}}
@font-face {{font-family: zh; font-weight: bold; src: url("{F_BOLD}");}}
* {{font-family: zh;}}
body {{font-size: 9.6px; color: #1b2a3a; line-height: 1.45;}}
h1 {{font-size: 18px; font-weight: bold; margin: 0 0 3px 0;}}
h2 {{font-size: 14px; font-weight: bold; margin: 0 0 5px 0; color: #1b2a3a;}}
h3 {{font-size: 10.5px; font-weight: bold; margin: 6px 0 2px 0;}}
p {{margin: 0 0 4px 0;}}
.sub {{color: #52514e; font-size: 9px; margin-bottom: 6px;}}
.note {{color: #52514e; font-size: 8.3px;}}
.box {{background-color: #eef3f6; padding: 5px 8px; margin: 4px 0 6px 0;}}
.key {{background-color: #fdf1ea; padding: 5px 8px; margin: 4px 0 6px 0;}}
ul {{margin: 0 0 3px 0; padding-left: 13px;}}
li {{margin-bottom: 2px;}}
table {{border-collapse: collapse; margin: 3px 0 5px 0;}}
th {{background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 8.6px; padding: 2px 5px;}}
td {{font-size: 8.6px; padding: 1.4px 5px; border-bottom: 0.5px solid #d5dce3;}}
td.n {{text-align: right;}}
tr.hl td {{background-color: #fde8dd;}}
tr.hb td {{background-color: #e3f1ef;}}
tr.tot td {{font-weight: bold;}}
table.small th, table.small td {{font-size: 7.4px; padding: 0.3px 4px; line-height: 1.12;}}
table.wide {{width: 100%;}}
td.lay {{border-bottom: none; vertical-align: top; padding: 0;}}
.red {{color: #b3261e; font-weight: bold;}}
"""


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
    if s.startswith(NAME[REC].split("：")[0]) or s == NAME[REC]:
        return "hl"
    if s.startswith(NAME[ALT].split("：")[0]) or s == NAME[ALT]:
        return "hb"
    return ""


sections = []
r_rec, r_alt, r_d = FR.loc[REC], FR.loc[ALT], FR.loc[DAILY]
ERR_D = r_d.err
common = RVD[RVD.b == -1].iloc[0]
COMMON = common.gamma + common.theta + common.vega + common.resid      # gamma + theta + vega + 残差：各规则相同

# ───────────────────────── 第 1 页：总结 ─────────────────────────
rec_short = ("每天收盘对冲到 BS delta；<b>强收日</b>（上涨日收在当天振幅的最上面 20%，下跌日收在最下面 20%）如果要做的那笔是顺着当天涨跌（涨了买、跌了卖），今天不做，第二天再调；任何时候净 delta 不超过名义本金的 5%"
             if REC == A else
             "Zakamouline 不交易带（净 delta 在带内不调，越出调到带边）；强收、收盘离当天均价太远、可融资买入股票的炸板这三类日子，顺着当天涨跌的那笔不追；净 delta 不超过 5%")
alt_short = ("Zakamouline 不交易带 + 三类日子不追（强收、收盘离当天均价太远、可融资买入股票的炸板；第 4 页）" if ALT == B else "每日对冲 + 强收不追")
fail_txt = (f"但在另外 249 只上，最差 5% 合约的平均比规则 A 差 {abs(st(S249, '主口径', B, 'vsA_cvar5')):.1f}bp，超过事先定的 5bp 容忍度，所以不作推荐"
            if REC == A else "")
kt = [[NAME[DAILY], "0", "—", "—", "0", "0", f0(r_d.cost), f0(r_d.trades), f0(r_d.nd, 1) + "%"]]
for r in (REC, ALT):
    x = FR.loc[r]
    kt.append([NAME[r] + ("（推荐）" if r == REC else "（备选）"), sg(x.gain, 1), f"{int(x.pos)}/9", sg(x.worst, 1), sg(x.dcvar5),
               sg(LAST.loc[r].gain, 1), f0(x.cost), f0(x.trades), f0(x.nd, 1) + "%"])
sections.append(f"""
<h1>卖出个股欧式 call：什么时候可以少调仓</h1>
<p class="sub">711 只深市个股 · 一年期平值 call，卖方 · 2018–2025 每年 1 月开始一份，加近 1 年，共 9 个年度样本 · 每天尾盘按收盘价对冲 · 默认成本口径 = 手续费（买万 2 / 卖万 7）+ 冲击成本（Y = 0.2，每份 300 万）</p>
<h3>推荐规则：{NAME[REC]}</h3>
<p>{rec_short}。</p>
<ul>
<li>相对每日对冲，每份合约每年多赚 <b>{sg(r_rec.gain, 1)}bp</b>，9 个年度样本全部为正，最差一年 {sg(r_rec.worst, 1)}；最差 5% 合约的平均好 {sg(r_rec.dcvar5)}bp；近 1 年 {sg(LAST.loc[REC].gain, 1)}。</li>
<li>没用来设计规则的另外 249 只：{sg(st(S249, '主口径', REC, 'gain'), 1)}（{st(S249, '主口径', REC, 'pos')} 年为正）；改成 7 月开始：{sg(st(S7, '主口径', REC, 'gain'), 1)}；只算手续费：{sg(FF.loc[REC].gain, 1)}。</li>
<li>钱从哪来：省下的手续费 {sg(dec(REC, ALL, 'fee_saved'), 1)}、冲击 {sg(dec(REC, ALL, 'impact_saved'), 1)}，其余 {sg(dec(REC, ALL, 'exposure'), 1)} 是“不追”那一天留下的净 delta 赚到的往回走（敞口）。</li>
</ul>
<h3>备选：{NAME[ALT]}</h3>
<p>{alt_short}。平均 {sg(r_alt.gain, 1)}bp/年（9/9），比推荐多 {sg(FR.loc[ALT].vsA - FR.loc[REC].vsA, 1)}；{fail_txt}。冲击成本越高，它越占优。</p>
{table(["", "平均多赚", "为正年份", "最差一年", "最差 5% 合约", "近 1 年", "交易成本", "调仓次数/年", "平均 |净 delta|"], kt, cls="wide", hl=hlrule)}
<p class="note">单位：每份合约一年，bp（占名义本金），相对每日对冲；交易成本、调仓次数、净 delta 是绝对值。“最差 5% 合约”：每年把合约按盈亏排序，最差 5% 的平均比每日对冲好多少。711 只、1 月开始、默认成本口径。</p>
<h3>另外两点</h3>
<ul>
<li><b>对冲后的盈亏由实现波动 vs 起息日 vol 决定</b>：每日对冲下 gamma {sg(common.gamma)}、theta（含资金成本）{sg(common.theta)}，实现波动高于起息日 vol（卖出价格用的 vol）的合约平均 {sg(att(DAILY, 'RV > 起息日 vol', 'total'))}bp，低于的 {sg(att(DAILY, 'RV ≤ 起息日 vol', 'total'))}bp。对冲规则只改变几十 bp，改不了这个方向（第 7 页）。</li>
<li><b>卖出 call 最大的执行损失是封板买不进</b>：收盘涨停买不进，第二天接着涨。同一份合约假设封板也能成交再跑一遍，两者之差每份合约每年平均 {sg(LC.loc[DAILY].cost)}bp；各规则都在 {sg(LC.cost.max())} 到 {sg(LC.cost.min())} 之间，上面这些规则都碰不到它。</li>
</ul>
<p class="note">页码：2 设定 · 3 方法 · 4 不交易带和“不追”长什么样 · 5 各规则的收益、尾部和对冲误差 · 6 逐年对比 · 7 PnL 归因 · 8 稳健性与成本</p>
""")

# ───────────────────────── 第 2 页：设定 ─────────────────────────
sections.append(f"""
<h2>一、设定</h2>
<table class="wide">
<tr><th style="width: 120px">项目</th><th>取值</th></tr>
<tr><td>标的</td><td>深市个股 711 只：2018–2025 每一年和近 1 年都有完整数据。日线前复权；涨跌停价用不复权价，主板 ST 期间按 5%。</td></tr>
<tr><td>检验样本：另外 249 只</td><td>同一份标的清单（963 只）里、不在 711 只里的股票，<b>没用来设计规则，专门用来检验</b>。它们不是每年都有完整数据，只算当年至少有 200 个交易日、合约开始前至少有 60 个交易日历史（算 vol 用）的年份：2019–2025 和近 1 年依次 87、117、144、175、204、229、241、249 只（2018 年没有满足条件的），共 8 个年度样本。</td></tr>
<tr><td>合约与年度样本</td><td>一年期欧式看涨，行权价 100%，<b>卖方</b>（short gamma），名义本金 300 万元。每个自然年算一个年度样本：每只股票在 1 月第一个交易日开始一份、持有一年（2018–2025 共 8 个），加近 1 年（2025-10-30 → 2026-10-30），共 9 个。稳健性：另做一遍 7 月开始（2018-07 到 2024-07，7 个）。</td></tr>
<tr><td>定价与 greeks</td><td>Black–Scholes，r = 2%、q = 0，参数里只有 vol 逐日更新。期权价值、delta、gamma、vega 按“vol 档 × 已过交易日 × S/K”查表（vol 网格 10%–100%，相邻两档插值），theta = V(第 d+1 天) − V(第 d 天)，同一张表。</td></tr>
<tr><td>估值 vol 与日波动</td><td>估值 vol σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250（不同期限历史波动率加权，年化，只用当天收盘及以前的数据），每天更新，用来查表估值、算 delta。起息当天的 σ 就是卖出价格（权利金）用的 vol，下称起息日 vol。日波动 = σ ÷ √252。</td></tr>
<tr><td>对冲目标</td><td>持股 = BS delta × 名义本金（份数）。净 delta = 实际持股 − 目标，占名义本金。</td></tr>
<tr><td>成交</td><td>每天尾盘按收盘价成交；按手（100 股）取整；<b>收盘涨停买不进、跌停卖不出</b>（该方向顺延）。合约开始当天一次建仓。</td></tr>
<tr><td>手续费</td><td>买入万 2，卖出万 7（含印花税）。</td></tr>
<tr><td>冲击成本</td><td>自己的单子把价格推开造成的损失（买单推高、卖单压低）：单子占当天成交额越大，每元的冲击越大。每笔冲击率 = Y · 日波动 · √φ · min(1, √(φ/0.1%))，φ = 这笔成交金额 ÷ 前 20 日均成交额（小单近似线性、大单按平方根，Bucci 等 2019）。Y = 0.2，取文献范围（0.2–0.6）的下端。</td></tr>
<tr><td>成本口径</td><td><b>默认成本口径</b> = 手续费 + 冲击（每份 300 万）。另报“只算手续费”。</td></tr>
</table>
<h3>比较的对冲规则（第 5 页）</h3>
<p><b>不交易带</b>：净 delta 在带内就不调仓，越出带才调到带边。WW（Whalley–Wilmott）和 Zakamouline 是两种按 gamma、波动和成本定带宽的公式，以提出者命名。</p>
{table(["规则族", "参数", "做法"], [
    ["每日对冲（基准）", "—", "每天收盘调到目标"],
    ["固定间隔", "每 2 / 3 / 5 天", "隔 k 天调一次，调到目标"],
    ["固定带", "±1% / 2% / 3% / 5%", "净 delta 超出带才调，调到带边"],
    ["WW 不交易带", "γ = 30 / 100 / 300 / 1000，上限 5%", "半宽 (3λSΓ²/2γ)^(1/3)，越出调到带边；λ = 单边手续费（卖万 7、买万 2）+ 典型一笔的冲击率"],
    ["Zakamouline 不交易带", "γ = 300 / 1000 / 3000，上限 5%", "Zakamouline（2006）：半宽 ≈ 1.08·λ^0.31·σ^(−0.25)·(Γ/γ)^0.5 + λ/(γSσ²τ)（后一项离到期越近越大）；带中心用调高的 vol 算 delta（有成本时 delta 曲线放平，调仓更少）"],
    ["拆单（部分调整）", "每天调掉缺口的 50% / 75%，上限 5%", "冲击随单量凹时，分几天做更省"],
    ["加“不追”", "见第 4 页", "在每日对冲或 Zakamouline γ1000 上，加“不追”的日子"],
], cls="wide small", text_cols=3)}
<p class="note">γ 是不交易带的宽度旋钮（越小越宽），不代表偏好。“上限 5%”：任何时候 |净 delta| ≤ 名义本金的 5%，超出的部分照调。后面的表和图里规则名省略“+ 上限 5%”。</p>
""")

# ───────────────────────── 第 3 页：方法 ─────────────────────────
sections.append(f"""
<h2>二、方法：PnL 记账、归因和评价</h2>
<h3>逐日 PnL（每份合约，名义本金为 1，卖方）</h3>
<div class="box">
<p>日 PnL = 期权重估 + 股票盈亏 − 手续费 − 冲击，其中</p>
<p>期权重估 = −(V<sub>t</sub> − V<sub>t−1</sub>)：V 是 call 的价值，前面的负号是因为我们是卖方，call 涨价就亏；<br>股票盈亏 = q<sub>t−1</sub> × ΔS<sub>t</sub>：昨天收盘的持股乘今天的涨跌。<br>对冲仓位的资金成本（r = 2%）和权利金利息并入 theta。</p>
<p>期权重估按 greeks 拆开：−[ δ·ΔS + ½Γ·ΔS² + θ + ν·Δσ ] − 高阶残差。δ、Γ、θ、ν 都是前一天收盘的值（查表）；Δσ 是估值 vol 的逐日更新；残差 = 重估 − 四项之和。</p>
<p><b>delta 净额</b> = 期权的 −δ·ΔS + 股票 q·ΔS = 昨天收盘的净 delta × 今天涨跌，即持仓和目标不一致时赚或亏的钱。每日对冲下它应接近 0，剩下的是按手取整和<b>封板成交不了</b>。少调仓的规则在这一项上比每日对冲多出来（或少掉）的部分，叫<b>敞口</b>。</p>
</div>
<p>所以 规则 − 每日对冲 = <b>敞口</b> + <b>省下的手续费</b> + <b>省下的冲击</b>。gamma、theta、vega、残差各规则完全一样（同一条期权路径），规则改变不了它们；theta 里的资金成本按每日对冲的持仓算，其他规则持仓不同带来的差不到 0.5bp/年，并入敞口。逐份合约检查：各项加总与总 PnL 的最大差 3×10<sup>−11</sup>bp。</p>
<h3>评价：一律相对每日对冲，同一份合约配对相减</h3>
<table class="wide">
<tr><th style="width: 150px">指标</th><th>定义</th></tr>
<tr><td>平均多赚</td><td>每个年度样本里 711 份合约“规则 − 每日对冲”的平均，再对 9 个年度样本取平均（bp/年）。另报：为正的年份数、最差一年、按年算的 95% 区间、单份合约更好的比例。</td></tr>
<tr><td>最差 5% 合约（尾部）</td><td>每个年度样本按合约总 PnL 排序，取最差 5% 的平均；报规则与每日对冲之差，正 = 尾部更好。另报最差的那一年。</td></tr>
<tr><td>对冲误差</td><td>每份合约逐日 PnL 的标准差 × √天数（bp/年）。每日对冲 {f0(ERR_D)}bp，各规则在 {f0(FR.err.min())}–{f0(FR.err.max())}bp：大头是期权本身的波动率盈亏，各规则一样；少调仓留下的净 delta 让它变大。</td></tr>
<tr><td>交易成本、调仓次数、净 delta</td><td>手续费与冲击分开记；平均 |净 delta| 占名义本金。</td></tr>
</table>
<h3>规则 B 替换规则 A 的标准（看结果之前定好）</h3>
<p>规则 B 比规则 A 复杂（多一个不交易带、多两类信号），只有同时满足下面三条才推荐它：</p>
<ul>
<li>① <b>三种样本里都多赚</b>：711 只 1 月开始、711 只 7 月开始、另外 249 只，相对规则 A 都 &gt; 0；</li>
<li>② <b>逐年稳定</b>：711 只 1 月开始的 9 个年度样本里至少 7 年更好，且按年算的 95% 区间不含 0；</li>
<li>③ <b>尾部不变差</b>：三种样本里，最差 5% 合约的平均都不比规则 A 差 5bp 以上，对冲误差不多 2% 以上。</li>
</ul>
<p class="note">2016–2017 年没有参与任何规则设计，单独报告：规则 A {sg(EARLY.loc[A].gain, 1)}、规则 B {sg(EARLY.loc[B].gain, 1)}（bp/年，相对每日对冲）。</p>
""")

# ───────────────────────── 第 4 页：不交易带和“不追” ─────────────────────────
sections.append(f"""
<h2>三、不交易带和“不追”长什么样</h2>
<table class="wide"><tr>
<td class="lay" style="width: 470px">{img("band_static.png", 465)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<p><b>规则 A</b>（每天收盘依次判断）：① 目标 = BS delta；② 今天是强收日，且要做的那笔顺着当天涨跌 → 这笔今天不做；③ 否则调到目标；④ |净 delta| &gt; 5% 时调回 5%。</p>
<p><b>规则 B</b>：① 算 Zakamouline 不交易带（中心、半宽）；② 带内不动，越出调到带边；③ 今天是下面三类日子之一，且这笔顺着当天涨跌 → 不做；④ |净 delta| &gt; 5% 时调回 5%。</p>
<p class="note">左图：vol 35%、日均成交额 2 亿时，不交易带画成“持仓 − BS delta”。Zakamouline 带比 WW 窄，中心不在 0：价外时略多持、价内时略少持；离到期越近、越接近平值，带越宽，但都远小于 5% 上限。</p>
</td></tr></table>
<table class="wide"><tr>
<td class="lay" style="width: 520px">{img("band_path.png", 515)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<div class="box">
<p><b>哪几天“不追”</b>：收盘价被推过头的三类日子。</p>
<ul>
<li><b>强收</b>：上涨日收在当天振幅的最上面 20%，即（收盘 − 最低）÷（最高 − 最低）&gt; 0.8；下跌日收在最下面 20%。规则 A、B 都用。</li>
<li><b>收盘离当天均价太远</b>：当天均价（VWAP）= 成交额 ÷ 成交量。上涨日收盘价比均价高出 0.25 个日波动以上（日波动 2% 时就是高出 0.5%）；下跌日反过来。</li>
<li><b>炸板</b>：盘中碰到过涨停价或跌停价（用当天最高、最低价和涨跌停价比），收盘没封住。</li>
</ul>
<p>都要求 20 日均成交额 ≥ 1 亿、当天不是涨跌停、涨跌不超过 2 个日波动（炸板只要求成交额）。</p>
<p><b>“不追”的是哪一笔</b>：和当天涨跌同方向的那笔。卖出 call 时，涨了要买、跌了要卖，这一笔今天不做，等第二天价格往回走一些再做；其他方向的调整照常做。</p>
</div>
<p class="note">左图：规则 A 只在信号日偏离目标（红叉 = 当天不追），第二天回到 0；规则 B 平时在带里慢慢漂（浅绿是不交易带，灰线是只用不交易带、不加信号时的持仓），信号日不追，偏离最多到 5% 上限。</p>
</td></tr></table>
""")

# ───────────────────────── 第 5 页：各规则的收益、尾部和对冲误差 ─────────────────────────
order = FR.sort_values("gain", ascending=False)
ft = []
for rname, x in order.iterrows():
    ft.append([show(rname), FAMD[x.family], sg(x.gain, 1), f"{int(x.pos)}/9", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err),
               f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), f0(x.nd, 1) + "%"])
fb = FR[FR.family.isin(["固定带", "部分调整"])]
bands = FR[FR.family.isin(["WW 带", "Zakamouline 带"])]
P50 = FR.loc["部分调整 50% + 上限 5% + 强收不追"]
sections.append(f"""
<h2>四、各对冲规则：收益、尾部和对冲误差</h2>
<table class="wide"><tr><td class="lay" style="width: 520px">{img("frontier.png", 515)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">默认成本口径，711 只 1 月开始，9 个年度样本；平均多赚、最差一年、最差 5% 合约相对每日对冲（bp/年），对冲误差、手续费、冲击、调仓、净 delta 是绝对值。左图横轴在 −60 处断开（每 3 天、每 5 天的尾部差得多）。
不加条件的规则：固定间隔尾部很差；固定带和拆单平均高但逐年不稳，最差那一年尾部 {sg(fb.dcvar5_min.max())} 到 {sg(fb.dcvar5_min.min())}；WW、Zakamouline 带稳一些，但只多赚 {f0(bands.gain.min(), 1)}–{f0(bands.gain.max(), 1)}bp。
加上“不追”后整体往右上移：多出来的钱来自往回走，尾部也更好；例外是拆单 50% + 强收：平均 {sg(P50.gain, 1)}，但最差一年 {sg(P50.worst, 1)}、尾部只 {sg(P50.dcvar5)}。
右图：对冲误差 24 条里有 21 条在 {f0(FR.err.min())}–{f0(sorted(FR.err)[-4])}bp，固定间隔和宽固定带明显变大（每 5 天 {f0(FR.loc['每 5 天'].err)}bp）；规则 A、B 只比每日对冲高 {pct(FR.loc[A].err / ERR_D - 1, 1)}、{pct(FR.loc[B].err / ERR_D - 1, 1)}。</p></td></tr></table>
{table(["规则", "类别", "平均多赚", "为正年份", "最差一年", "最差 5% 合约", "尾部最差一年", "对冲误差", "手续费", "冲击", "调仓/年", "|净 delta|"], ft,
       cls="wide small", hl=hlrule, text_cols=2)}

""")

# ───────────────────────── 第 6 页：逐年 ─────────────────────────
wt = []
for r in (REC, ALT):
    w = WIN[WIN.rule == r].set_index("window")
    wt.append([NAME[r] + "：多赚"] + [sg(w.loc[y].gain, 1) for y in YEARS] + [sg(FR.loc[r].gain, 1)])
    wt.append(["　最差 5% 合约"] + [sg(w.loc[y].dcvar5) for y in YEARS] + [sg(FR.loc[r].dcvar5)])
    wt.append(["　单份合约更好的比例"] + [pct(w.loc[y].better) for y in YEARS] + [pct(FR.loc[r].better)])
wd = WIN[WIN.rule == DAILY].set_index("window")
wt.append(["每日对冲本身的 PnL"] + [sg(wd.loc[y].pnl) for y in YEARS] + [sg(FR.loc[DAILY].pnl)])
wa = WIN[WIN.rule == A].set_index("window")
wb = WIN[WIN.rule == B].set_index("window")
sections.append(f"""
<h2>五、推荐规则和备选 vs 每日对冲：逐年</h2>
{img("windows.png", 760)}
{table(["", *[YL[y] for y in YEARS], "平均"], wt, cls="wide small", hl=lambda i, r: "hl" if i < 3 else ("hb" if i < 6 else ""))}
<ul>
<li>两条规则每一年都比每日对冲好；每日对冲本身的 PnL 逐年在 {sg(wd.pnl.min())} 到 {sg(wd.pnl.max())} 之间，正负由当年实现波动决定。</li>
<li>规则 A 的增益在 {sg(wa.gain.min(), 1)} 到 {sg(wa.gain.max(), 1)} 之间；规则 B 在 {sg(wb.gain.min(), 1)} 到 {sg(wb.gain.max(), 1)}，2024 年是它唯一不如规则 A 的年份，最差 5% 合约也变差（{sg(wb.loc['2024'].dcvar5)}）：那年个股急涨急跌多（1–2 月小盘股急跌、9–10 月急涨），不交易带留下的净 delta 在这类行情里吃亏。</li>
<li>单份合约一年里约 {pct(1 - FR.loc[REC].better)} 比每日对冲差：规则的好处要靠很多份合约平均出来。</li>
</ul>
<p class="note">按年算的 95% 区间：规则 A 相对每日对冲 [{sg(FR.loc[A].lo, 1)}, {sg(2 * FR.loc[A].gain - FR.loc[A].lo, 1)}]，规则 B [{sg(FR.loc[B].lo, 1)}, {sg(2 * FR.loc[B].gain - FR.loc[B].lo, 1)}]。</p>
""")

# ───────────────────────── 第 7 页：各对冲规则的 PnL 归因 ─────────────────────────
rvt = []
for _, x in RVD.iterrows():
    k = int(x.b)
    lab = "全部" if k < 0 else f"{x.lo:.2f}–{x.hi:.2f}"
    gA = FR.loc[A].gain if k < 0 else RVB[RVB.bucket == k].iloc[0].gain_A
    gB = FR.loc[B].gain if k < 0 else RVB[RVB.bucket == k].iloc[0].gain_B
    rvt.append([lab, f0(x.n), sg(x.gamma), sg(x.theta), sg(x.gamma + x.theta), sg(x.vega), sg(x.resid), sg(x.delta_net),
                sg(-(x.fee + x.impact)), sg(x.total), sg(gA, 1), sg(gB, 1)])
rvt = rvt[:-1] if RVD.iloc[-1].b >= 0 else rvt
rvt.sort(key=lambda r: (r[0] == "全部"))
q0, q2, q4 = (RVD[RVD.b == k].iloc[0] for k in (0, 2, 4))
rt = []
for rname in RA.sort_values("gain", ascending=False).index:
    x = RA.loc[rname]
    rt.append([{A: "规则 A：每日 + 强收不追", B: "规则 B：不交易带 + 三类不追"}.get(rname, show(rname)), sg(x.delta_net, 1), sg(-x.fee, 1), sg(-x.impact, 1), sg(x.total, 1), sg(x.gain, 1), sg(x.exposure, 1),
               sg(x.gain_hi, 1), sg(x.gain_lo, 1)])
ra_, rb_ = RA.loc[A], RA.loc[B]
unc = RA[RA.family.isin(["固定间隔", "固定带", "WW 带", "Zakamouline 带"])]
sections.append(f"""
<h2>六、各对冲规则的 PnL 归因（greeks 分解）</h2>
<p><b>所有规则共同的部分</b>：每日对冲，按实现波动 ÷ 起息日 vol 把合约五等分（bp/年）。实现波动 = 当年日收益的年化标准差；起息日 vol（下面记为 σ0）= 合约开始那天的 vol，也就是卖出价格用的 vol。</p>
{table(["实现 / σ0", "合约数", "gamma", "theta（含资金成本）", "gamma + theta", "vega", "残差", "delta 净额", "手续费 + 冲击", "合计", "规则 A 多赚", "规则 B 多赚"], rvt,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[68, 38, 46, 80, 60, 44, 36, 54, 64, 46, 56, 56])}
<ul>
<li><b>gamma + theta 的正负取决于实现波动和每天估值用的 vol 之差</b>：实现波动比起息日 vol 低的一档，卖方 gamma + theta 净赚 {sg(q0.gamma + q0.theta)}；中间一档 {sg(q2.gamma + q2.theta)}；最高一档净亏 {sg(q4.gamma + q4.theta)}。vega 同向放大：估值 vol 每天按历史波动更新，实现波动高的合约估值 vol 一路上调，卖方亏（{sg(q4.vega)}），低的反过来（{sg(q0.vega)}）。</li>
<li>每日对冲的 delta 净额 {sg(common.delta_net)} 几乎全是封板买不进（同一份合约假设封板也能成交再跑一遍，两者之差 {sg(LC.loc[DAILY].cost)}），实现波动越高越严重（最高一档 {sg(q4.delta_net)}）。</li>
</ul>
<table class="wide"><tr>
<td class="lay" style="width: 318px">{img("rule_decomp.png", 312)}</td>
<td class="lay" style="padding-left: 6px">
<p style="font-size: 8.4px"><b>各规则不同的部分</b>：gamma + theta + vega + 残差 = {sg(COMMON, 1)}，各规则相同；下表是其余三项和合计（bp/年）。</p>
{table(["规则", "delta净额", "手续费", "冲击", "合计", "多赚", "其中敞口", "实现&gt;σ0", "实现≤σ0"], rt, cls="wide small", hl=hlrule)}
<p class="note">“多赚”= 规则合计 − 每日对冲合计 = 敞口 + 省下的手续费 + 省下的冲击（左图三段）。最后两列：实现波动高于 / 不高于起息日 vol 的合约（{int(ra_.n_hi)} / {int(ra_.n_lo)} 份）各自的多赚。</p>
<ul style="font-size: 8.4px">
<li>加“不追”的规则，钱主要来自敞口（规则 A：{sg(ra_.gain, 1)} 里 {sg(ra_.exposure, 1)}）：不追的那笔第二天价格往回走，按更好的价格成交。不加条件的不交易带、固定带、固定间隔，敞口在 {sg(unc.exposure.min(), 1)} 到 {sg(unc.exposure.max(), 1)}，多赚全靠省成本。</li>
<li>规则 A 在实现波动高、低两组都稳定（{sg(ra_.gain_hi, 1)} / {sg(ra_.gain_lo, 1)}）；规则 B 在实现波动最高的一档只剩 {sg(RVB.iloc[-1].gain_B, 1)}（上表）：不交易带留下的净 delta 在大波动里吃亏。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 8 页：稳健性与成本 ─────────────────────────
srows = []
for setting in (S711, S7, S249):
    for scen in ("主口径", "只算手续费"):
        h = ST[(ST.setting == setting) & (ST.scenario == scen)]
        ra, rb = h[h.rule == A].iloc[0], h[h.rule == B].iloc[0]
        srows.append([SET_LABEL[setting], SCEN[scen], sg(ra.gain, 1), ra.pos, sg(ra.dcvar5), sg(rb.gain, 1), rb.pos,
                      sg(rb.dcvar5), sg(rb.vsA, 1), rb.vsA_pos, sg(rb.vsA_cvar5, 1)])
sections.append(f"""
<h2>七、稳健性与成本</h2>
{table(["样本", "成本口径", "A 多赚", "A 为正年份", "A 尾部", "B 多赚", "B 为正年份", "B 尾部", "B − A", "B 更好的年份", "B − A 尾部"], srows, cls="wide small", text_cols=2, widths=[110, 58] + [54] * 9,
       hl=lambda i, r: "hl" if r[-1].startswith("−") and float(r[-1].replace("−", "-")) < -5 else "")}
<p class="note">多赚、尾部（最差 5% 合约的平均）都相对每日对冲（bp/年）；“B − A”是规则 B 相对规则 A。底色标出的行：B 的尾部比 A 差 5bp 以上。</p>
<div class="box"><b>按第 3 页的三条标准，规则 B 相对规则 A</b>：① 三种样本都多赚：通过（{sg(st(S711, '主口径', B, 'vsA'), 1)} / {sg(st(S7, '主口径', B, 'vsA'), 1)} / {sg(st(S249, '主口径', B, 'vsA'), 1)}）；
② 逐年稳定：通过（9 年里 {st(S711, '主口径', B, 'vsA_pos').split('/')[0]} 年更好，95% 区间不含 0）；③ 尾部不变差：<b>不通过</b>，另外 249 只上最差 5% 合约的平均比 A 差 {abs(st(S249, '主口径', B, 'vsA_cvar5')):.1f}bp（容忍 5bp）。
去掉炸板、或再去掉均价信号的两个简化版也没通过（前者 ②③ 都不过，后者 ② 不过）。
所以推荐{"规则 A" if REC == A else "规则 B"}；规则 B 作为备选：冲击成本越高，它比 A 多赚得越多（只算手续费 {sg(st(S711, '只算手续费', B, 'vsA'), 1)}，默认口径 {sg(st(S711, '主口径', B, 'vsA'), 1)}）。</div>
{img("liquidity.png", 760)}
<p class="note">6399 份合约（711 只 × 9 年），按合约开始前 20 个交易日的真实日均成交额从小到大五等分，每组约 1280 份，横轴标的是组中位数。手续费按回测里的真实调仓量算；冲击是模型估计（Y = 0.2）。</p>
<ul>
<li>手续费在各档都是每年约 {f0(LIQ.fee_daily.mean())}bp；冲击从流动性最好一档的 {f0(LIQ.iloc[-1].impact_daily, 1)}bp 到最差一档的 {f0(LIQ.iloc[0].impact_daily, 1)}bp。按 Y = 0.2，手续费在每一档都是大头。</li>
<li>两条规则在成交额大的股票上更有用（A：{sg(LIQ.iloc[0].gain_A, 1)} → {sg(LIQ.iloc[-1].gain_A, 1)}；B：{sg(LIQ.iloc[0].gain_B, 1)} → {sg(LIQ.iloc[-1].gain_B, 1)}）：信号要求 20 日均成交额 ≥ 1 亿，成交额小的股票信号日少。</li>
</ul>
""")


# ───────────────────────── 排版 ─────────────────────────
# 字体先按报告里用到的字裁成子集，并把 CFF 轮廓转成 TrueType（MuPDF 对 CFF / ttc 的 subset_fonts 会失败，整套嵌入会让 PDF 变成几十 MB）
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen


def subset_ttf(src, dst, text):
    f = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f)
    if "CFF " in f:
        order, gs = f.getGlyphOrder(), f.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order; glyf.glyphs = {}
        for name in order:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f["loca"] = newTable("loca"); f["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                  "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k, 0)
        maxp.maxZones = 1
        f["maxp"] = maxp
        f["head"].glyphDataFormat = 0
        post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order
        for t in ("CFF ", "VORG"):
            if t in f:
                del f[t]
        f.sfntVersion = "\000\001\000\000"
    f.save(str(dst))


SUBDIR = Path(tempfile.gettempdir()) / "call_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "卖出个股 call 的对冲规则 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 推荐 = 规则 AB 0123456789/ "
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-−.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
FONT_DIR, F_REG, F_BOLD = str(SUBDIR), "zh-regular.ttf", "zh-bold.ttf"
arch = pymupdf.Archive(str(FIG))
arch.add(FONT_DIR)
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "call_report_tmp.pdf"
if os.environ.get("CALL_REPORT_MEASURE"):
    for k, html in enumerate(sections):
        story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
        tall = pymupdf.Rect(WHERE.x0, WHERE.y0, WHERE.x1, WHERE.y0 + 5000)
        more, filled = story.place(tall)
        print(f"第 {k + 1} 页：需要 {pymupdf.Rect(filled).height:.0f}pt，可用 {WHERE.height:.0f}pt")
writer = pymupdf.DocumentWriter(str(tmp))
overflow = []
for k, html in enumerate(sections):
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, n = 1, 0
    while more:
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        n += 1
    if n > 1:
        overflow.append((k + 1, n))
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(Path(FONT_DIR) / F_REG))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), f"卖出个股 call 的对冲规则 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 推荐 = 规则 {TAG[REC]}", font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "call_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
import shutil
shutil.copyfile(final_tmp, OUTFILE)              # 拷贝覆盖（同步盘 / 挂载目录里不能先删再建）
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
