"""四种方法对比报告 PDF（研究日志第 177 步）：local vol 神经网络、local vol delta、对称 WW 带、Zakamouline 带。

数字读 outputs/stocks/grid711/p3/final_four177/（S122_MODEL=lv S122_CAP=1 python -m src.final_four177 run / grid / tables），
网络的训练设定读 p3/final_nnreport/train_table.csv、screen_all.csv、sim175b/（第 175、175b 步），多重检验读 final/mt152b/。
图：python -m src.final_four177_figs → p3/final_four177/figs/。
<venv311>/bin/python -m report.build_four_report                                         # 排版（PyMuPDF；Python 3.11 venv）
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
F = ROOT / "outputs" / "stocks" / "grid711" / "final"
O = P3 / "final_four177"
NR = P3 / "final_nnreport"
FIGD = O / "figs"
OUTFILE = ROOT / "report" / "exports" / "雪球对冲_四种方法对比.pdf"

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"

BASE, WW, ZAK, ZAK1K, NET = "每日 delta", "对称 WW 带", "Zakamouline γ30", "Zakamouline γ1000", "不交易带 _v2 集成"
SHOW = {BASE: "local vol delta", WW: "对称 WW 带", ZAK: "Zakamouline 带", NET: "local vol 神经网络"}
G4 = ["711 1 月起息", "711 7 月起息", "711 其余月份", "另外 249 只 1 月起息"]
GC = "711 只三组合起来"

# ───────────────────────── 数据 ─────────────────────────
R = pd.read_csv(O / "scores.csv")
JD = pd.read_csv(O / "judge.csv").set_index("rule")
MTT = pd.read_csv(O / "mt.csv").set_index("rule")
CR = pd.read_csv(O / "criteria.csv").set_index("rule")
UD = pd.read_csv(O / "updown.csv")
YR = pd.read_csv(O / "years.csv", dtype={"year": str})
CK = pd.read_csv(O / "check_run.csv")
TR = pd.read_csv(NR / "train_table.csv")
TR = TR[(TR.family == "v2") & (TR.kind == "不交易带")]
SA = pd.read_csv(NR / "screen_all.csv")
SA = SA[(SA.family == "v2") & ~SA.method.str.contains("_ens_")]
SS = pd.read_csv(NR / "sim175b" / "screen_sim.csv")
SS = SS[(SS.family == "v2") & ~SS.method.str.contains("_ens_")]
SYM = pd.read_csv(NR / "sim175b" / "sym_v2.csv")
EX = json.load(open(NR / "examples.json"))
EV7 = pd.read_csv(P3 / "final_ts173" / "eval_v7.csv")
_D = pd.read_parquet(O / "shape_days.parquet", columns=[f"lo{k}" for k in range(5)] + [f"up{k}" for k in range(5)])
_lo, _up = np.max(np.stack([_D[f"lo{k}"] for k in range(5)]), 0), np.min(np.stack([_D[f"up{k}"] for k in range(5)]), 0)
ENS_IN = float(((_lo <= 1e-6) & (_up >= -1e-6)).mean())          # δ 在集成的不交易区（5 个成员带的交集）里的天
ENS_EMPTY = float((_lo > _up + 1e-9).mean())                       # 交集为空的天
del _D, _lo, _up
_e7 = EV7[(EV7.data == "模拟（新，vol 每天重算）") & (EV7.rule == "不交易带 _v2 集成")].set_index("group").d_score
SIM_VD = [float(_e7[g]) for g in ("711 1 月起息", "711 7 月起息", "另外249 1 月起息")]


def sg(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{nd}f}"


def f1(v, nd=1):
    return f"{v:,.{nd}f}"


def pc(v, nd=0):
    return f"{100 * v:.{nd}f}%"


def rv(rule, group, col):
    return float(R[(R.rule == rule) & (R.group == group)][col].iloc[0])


def rng(s, fmt="{:.2f}", pct=False):
    lo, hi = float(s.min()), float(s.max())
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: fmt.format(v))
    return f"{f(lo)}–{f(hi)}"


# 自查：网络集成的四组和合起来跟第 173b 步 eval_v7.csv 一样；其余三种跟 final/pnl 逐份一样（check_run.csv）
_e = EV7[(EV7.data == "真实") & (EV7.rule == NET)].set_index("group").d_score
_map = {"711 1 月起息": "711 1 月起息", "711 7 月起息": "711 7 月起息", "711 其余月份": "711 其余月份（2021 起）", "另外 249 只 1 月起息": "另外249 1 月起息", GC: GC}
for g, gg in _map.items():
    assert abs(rv(NET, g, "d_score") - float(_e[gg])) < 0.01, (g, rv(NET, g, "d_score"), float(_e[gg]))
assert float(CK[~CK.check.str.startswith("slope")].value.astype(float).max()) == 0.0

sa_in, sa_rho, sa_off, sa_sp = rng(SA.delta_in_band, pct=True), rng(SA.rho_half_ww), rng(SA.offset_over_half), pc(float(SA.seed_spread_gt1.iloc[0]))
ss_in, ss_rho, ss_off, ss_sp = rng(SS.delta_in_band, pct=True), rng(SS.rho_half_ww), rng(SS.offset_over_half), pc(float(SS.seed_spread_gt1.iloc[0]))
cz, cz1 = CR.loc[ZAK], CR.loc[ZAK1K]
net_rows = CR[CR.index.str.startswith("_v2 种子")]
d4 = lambda h: " / ".join(sg(rv(h, g, "d_score")) for g in G4)
dc = lambda h: rv(h, GC, "d_score")
sym = lambda arm: [float(SYM[(SYM.arm == arm) & (SYM.group == g)].score.iloc[0] - SYM[(SYM.arm == "每日 delta") & (SYM.group == g)].score.iloc[0]) for g in ("711 1月", "711 7月", "249 1月")]
s_ww, s_net = sym("对称 WW 带"), sym("集成")
ud = lambda h, g, half: float(UD[(UD.rule == h) & (UD.group == g) & (UD.half == half)].d_mean.iloc[0])
_un = UD[UD.rule == BASE].pivot_table(index="group", columns="half", values="n")
UP_SHARE = rng(_un["上涨"] / _un.sum(axis=1), pct=True)
yr = lambda h: YR[YR.rule == h].set_index("year").d_score


# ───────────────────────── 排版小工具（同 build_final_report_v2.py） ─────────────────────────
CSS = """
@font-face {font-family: zh; src: url("FREG");}
@font-face {font-family: zh; font-weight: bold; src: url("FBOLD");}
* {font-family: zh;}
body {font-size: 10.2px; color: #1b2a3a; line-height: 1.62;}
h1 {font-size: 19px; font-weight: bold; margin: 0 0 6px 0; color: #1b2a3a;}
h2 {font-size: 14.5px; font-weight: bold; margin: 10px 0 5px 0; color: #1b2a3a;}
h3 {font-size: 11.5px; font-weight: bold; margin: 8px 0 3px 0; color: #24435e;}
p {margin: 0 0 6px 0;}
.sub {color: #52514e; font-size: 9.5px; margin-bottom: 8px;}
.note {color: #52514e; font-size: 8.8px; line-height: 1.5;}
.cap {color: #52514e; font-size: 8.8px; margin: 2px 0 10px 0; line-height: 1.5;}
.lead {background-color: #eef3f6; padding: 7px 10px; margin: 4px 0 8px 0;}
.key {background-color: #fdf1ea; padding: 7px 10px; margin: 6px 0 8px 0;}
.eg {background-color: #f2f7ee; padding: 7px 10px; margin: 6px 0 8px 0;}
ul {margin: 0 0 6px 0; padding-left: 15px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 8px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9px; padding: 3px 6px;}
td {font-size: 9px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3; vertical-align: top;}
td.n {text-align: right;}
tr.hl td {background-color: #fde8dd;}
tr.hb td {background-color: #e3f1ef;}
table.small th, table.small td {font-size: 8px; padding: 1px 4px; line-height: 1.25;}
table.wide {width: 100%;}
code {font-size: 9px;}
"""


def table(head, body, cls="", text_cols=1, hl=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl(i, r) if hl else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def fig(name, width, cap):
    return f'<div><img src="{name}" style="width: {width}px"/><p class="cap">{cap}</p></div>'


def ul(items):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


sections = []

# ───────────────────────── 封面 + 一页结论 ─────────────────────────
sections.append(f"""
<h1>卖出雪球的对冲：local vol 神经网络、local vol delta、WW 带、Zakamouline 带，四种方法对比</h1>
<p class="sub">研究日志第 177 步（11 月 11 日）· 只描述，不改判定、不改推荐 · 711 只深市个股 + 另外 249 只检验 · 主口径 = 手续费（买万 2 / 卖万 7）+ 冲击（Y = 0.2）+ 涨跌停不能交易 · 推荐由带教定</p>
<div class="lead"><b>一句话</b>：四种方法在同一批 2021 年以后的真实合约上、用同一个损益函数比。先看合理性：WW 带按构造围着 δ；Zakamouline 带（γ = 30）也围着 δ、宽窄跟 gamma 走，按同样的判据算合理；local vol 神经网络的带宽跟 WW 一起变、种子基本一致，但带的中点偏离 δ（偏离是半宽的 {sa_off}，判据 ≤ 0.25），按判据不算合理。再看成绩：711 只三组合起来，WW 带比 local vol delta 高 {sg(dc(WW))}bp，Zakamouline {sg(dc(ZAK))}bp，网络 {sg(dc(NET))}bp；只有 WW 带在多重检验下显著（块长 12、24；块长 6 的敏感性里刚好不显著），但它也没有四组都赢。</div>
<h2>要点</h2>
{ul([
 f"<b>四种方法</b>：local vol delta = 每天收盘调到局部波动表里的 delta（基准）；对称 WW 带 = 围着这个 delta 画一条 Whalley–Wilmott 带，出带才调；Zakamouline 带 = 中心按手续费调过波动的 delta、宽度用 Zakamouline 2005 的公式；local vol 神经网络 = Imaki 等 2021 的不交易带网络，在局部波动模拟器上训（_v2），5 个种子的集成。",
 f"<b>合理性（第一步）</b>：真实合约日上 δ 在带里的天——WW 100%（按构造）、Zakamouline {pc(cz.inband)}、网络 5 个成员 {rng(net_rows.inband, pct=True)}（集成实际的不交易区是成员带的交集，δ 在里面只有 {pc(ENS_IN)}）；带宽跟 WW 半宽的秩相关——Zakamouline {cz.rho:.2f}、网络 {rng(net_rows.rho)}；带中点偏离 δ ÷ 半宽——Zakamouline {cz.offset:.2f}、网络 {rng(net_rows.offset)}（判据 ≤ 0.25）。Zakamouline 过、网络不过（第 4 章）。",
])}
{ul([
 f"<b>成绩</b>：四组（711 只 1 月 / 7 月 / 其余月份 / 另外 249 只）比 local vol delta 的得分差：WW {d4(WW)}；Zakamouline {d4(ZAK)}；网络 {d4(NET)}。没有一种四组都赢（判定 1）。合起来 WW {sg(dc(WW))}、Zakamouline {sg(dc(ZAK))}、网络 {sg(dc(NET))}（第 5 章）。",
 f"<b>好处从哪来</b>：三种带都少调、省成本（{sg(rv(WW, GC, 'sav'))}、{sg(rv(ZAK, GC, 'sav'))}、{sg(rv(NET, GC, 'sav'))}bp）；持仓偏离 δ 带来的损益（不含成本的均值差）也是正的，但这是跟路径有关的暴露，不是对冲变好；标准差都变大。Zakamouline 的带最宽（半宽中位数 {cz.half_med:.3f}，WW {CR.loc[WW].half_med:.3f}），省得最多，风险也加得最多，得分反而低。最差 5% 三种都比 local vol delta 好（{sg(rv(WW, GC, 'd_cvar5'))}、{sg(rv(ZAK, GC, 'd_cvar5'))}、{sg(rv(NET, GC, 'd_cvar5'))}bp）。",
 f"<b>网络在它自己的模拟器里赢</b>（三组 {', '.join(sg(v) for v in s_net)}bp，WW {', '.join(sg(v) for v in s_ww)}），搬到真实行情就不赢了；它的＂偏＂在模拟里能降风险，但大半讲不通（第 7 章，第 175b 步）。",
 f"<b>结论</b>：四种里合理、又在多重检验下比 local vol delta 好的只有对称 WW 带（好处 {sg(dc(WW))}bp，t = {MTT.loc[WW, 't12']:.2f}；块长 6 时刚好不显著；另外 249 只那组输 {sg(rv(WW, G4[3], 'd_score'))}、判定 2 不过）。Zakamouline 带合理但在这批合约上太宽、得分不赢；网络既不合理、在真实行情里也不赢。",
])}
<p class="note">数字出处：研究日志第 146、149、151b、152b、170、175、175b、177 步；本报告新算的部分是第 177 步（src/final_four177.py，输出 p3/final_four177/）。每日 delta、WW 带、Zakamouline 带的逐份损益跟 final/pnl/ 逐份相同，网络集成的四组和合起来跟第 173b 步 eval_v7.csv 一样（自查写在代码里）。
AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 1 四种方法 ─────────────────────────
sections.append(f"""
<h1>1 四种方法是什么</h1>
<p>卖方卖出 1 年期雪球（敲入 75% 每日观察，敲出 100% 每月观察），用标的股票对冲。四种方法的区别只在＂每天收盘持有多少股票＂。下面 δ 都指局部波动表（Stutzer 倾斜曲面，第 146 步）在当天状态下查出来的 delta；持仓单位 = 名义本金的倍数。</p>
{table(["", "local vol delta（基准）", "对称 WW 带", "Zakamouline 带", "local vol 神经网络"], [
 ["每天做什么", "调到 δ", "持仓在 [δ − h, δ + h] 里不动，出带调到带边", "持仓在 [δ̃ − H, δ̃ + H] 里不动，出带调到带边", "持仓 = 把昨天的持仓夹到网络给的 [下沿, 上沿] 里"],
 ["中心", "δ", "δ", "δ̃ = 波动调成 σ√(1 ± K) 后查表的 delta（多 gamma 时调低、空 gamma 时调高）", "δ（网络给的上下沿是 δ − a、δ + b，a、b 由网络算）"],
 ["宽度", "0", "h = (1.5 × λ × S × Γ² / γ)^(1/3)，λ = 平均费率万 4.5", "H = 1.08 λ^0.31 σ^(−0.25) (|Γ|/γ)^0.5 + λ / (γ S σ² τ)；K = 6.85 λ^0.78 σ^(−0.25) (γ S² |Γ|)^0.15", "网络学出来的（4 层 × 32 节点）"],
 ["参数", "—", "γ = 1000（事先定的对照）", "γ = 30（2016–2020 早期样本上按得分选的，第 151b 步）", "在模拟器上训练出来的（第 3 章）"],
 ["出处", "局部波动模型（Dupire 1994 的思路，曲面见第 146 步）", "Whalley &amp; Wilmott 1997（没读到原文；公式据 Zakamouline 2005 式 (12)、Luoma 2010 式 (19)）", "Zakamouline 2005 式 (20)–(22)（第 151b 步搬到雪球：用 |Γ|、按 gamma 符号调波动，是我们做的最小改动）", "Imaki 等 2021 官方代码；训练目标 Cao 等 2021"],
 ["要不要训练", "不要", "不要", "不要（γ 要选）", "要（5 个种子 × 1000 轮）"],
], cls="small wide", text_cols=5)}
<p class="note">四种方法都过同一个损益函数（final_core.pnl）：手续费买万 2 / 卖万 7、冲击 Y = 0.2（名义本金 300 万）、收盘涨停不能买 / 跌停不能卖、持仓上限 2 倍、最多 7 天不调、敲出或到期当天平掉。Zakamouline 的 γ 跟 WW 不一样（30 对 1000）：γ = 30 是早期样本选出的，同主报告；同样用 γ = 1000 时的结果写在第 4、5 章的注里。</p>
<h2>1.1 怎么比</h2>
{ul([
 "样本：都是 2021 年以后起息、没参与任何训练和选参数的真实合约。四组：711 只 1 月起息、711 只 7 月起息、711 只其余月份、另外 249 只 1 月起息（这 249 只股票从不参与训练、拟合）。＂三组合起来＂= 711 只的前三组，共 " + f"{int(rv(BASE, GC, 'n')):,}" + " 份。",
 "得分 = 每份合约损益的均值 − 1.5 × 标准差（bp / 份，Cao 等 2021 的 c = 1.5）；＂得分差＂= 方法 − local vol delta，正的更好。",
 "判定 1：四组得分都比 local vol delta 高；判定 2：四组的方向斜率（每份合约损益对股价自身涨跌的回归斜率）绝对值都不比 local vol delta 大（第 147 步登记）。",
 "合理性：沿用第 165、170 步登记的判据（δ 在带里 ≥ 50% 的天、带宽跟 WW 半宽的秩相关 ≥ 0.3、带中点偏离 δ ≤ 半宽的 25%、种子分歧 ≤ 20%；还有一条＂已敲入深跌区持仓偏离 δ ≤ 0.03＂，网络过，见第 175 步）。",
])}
""")

# ───────────────────────── 2 共同的设定 ─────────────────────────
b0 = R[(R.rule == BASE) & (R.group == GC)].iloc[0]
sections.append(f"""
<h1>2 基准：local vol delta 本身</h1>
<p>local vol delta 是其余三种方法的中心（WW、网络）或出发点（Zakamouline）。它每天都调，所以＂对冲误差＂最小、成本最高。</p>
{table(["", "711 只三组合起来"], [
 ["份数", f"{int(b0.n):,}"], ["每份损益的均值", f"{b0['mean']:.1f}bp"], ["标准差", f"{b0.sd:.0f}bp"], ["得分（均值 − 1.5 × 标准差）", f"{b0.score:.1f}bp"],
 ["成本（手续费 + 冲击）", f"{b0.cost:.1f}bp"], ["成交天数", f"{b0.trade_days:.1f} 天 / 份"], ["最差 5% 的平均", f"{b0.cvar5:.0f}bp"],
], cls="small")}
<p class="note">标准差远大于均值：卖雪球的风险主要来自敲入，对冲只能减一部分。下面所有方法的差别都只有几 bp 到十几 bp，相对标准差很小，所以第 5.3 节要做多重检验。</p>
""")

# ───────────────────────── 3 网络怎么训 ─────────────────────────
trs = TR.sort_values("net")
sections.append(f"""
<h1>3 local vol 神经网络是怎么训出来的</h1>
<p>＂local vol＂指训练用的行情：每份训练合约的股价路径都由局部波动模型模拟出来，跟表里 δ 用的是同一个曲面。这样网络是在＂δ 就是正确 delta＂的世界里学怎么少调。</p>
{table(["", "设定", "出处 / 理由"], [
 ["结构", "Imaki 等 2021 的不交易带网络：输入 5 个状态 → 4 个隐藏层 × 32 节点（ReLU）→ 输出 2 个数 w₀、w₁；下沿 = δ − leaky_relu(w₀)，上沿 = δ + leaky_relu(w₁)；今天的持仓 = 把昨天的持仓夹到 [下沿, 上沿] 里", "官方代码 github.com/pfnet-research/NoTransactionBandNetwork"],
 ["输入", "ln(S/S0)、剩余期限、vol（blended HV）、是否已敲入、离下一个敲出观察日", "第 149 步"],
 ["目标函数", "成本均值 + 1.5 × 成本标准差（成本 = −每份合约的对冲损益），跟评价的得分是同一个目标", "Cao 等 2021 式 (5)"],
 ["损益", "同评价：final_core.pnl（手续费、冲击、涨跌停、2 倍上限、7 天规则都在里面，全程可微）", "第 147 步"],
 ["训练数据", "sb_LVtilt_train：16,449 份模拟合约（711 只 × 2016–2020 年 1 月、2018–2020 年 7 月起息的窗口 × 3 个随机种子）；每份合约用自己股票的起息日、成交额、涨跌幅限制，按倾斜曲面的局部波动风险中性地模拟；对冲者的 vol 是起息日的值", "第 149 步"],
 ["验证集 / 检验集", "验证集：同样的窗口、随机种子 3（5,483 份）；检验集：2021 年以后的窗口（711 只 1 月、7 月，另外 249 只 1 月）、随机种子 4（8,352 份，第 7 章用）", "—"],
 ["训练", "每轮随机抽 1 万份合约，Adam、学习率 1e-3，1000 轮；第 200 / 500 / 1000 轮存检查点，按验证集损失挑", "Adam 和学习率同官方代码；官方是 200 轮 × 5 万条路径，轮数和每轮份数是第 147 步定的；提前停止"],
 ["种子", "5 个（初始化种子 42 + k，抽样种子 1000 + k）；集成 = 5 个成员在同一状态、同一个昨天持仓下的输出取平均", "通行做法（Lakshminarayanan 等 2017，没读到原文）"],
], cls="small wide", text_cols=3)}
{table(["成员", "选中的轮次", "验证集损失（bp）", "验证集均值", "验证集标准差", "用时（分钟）"],
       [[r.net, str(int(r.chosen)), f"{r.val_loss_bp:.1f}", f"{r.val_mean_bp:.1f}", f"{r.val_sd_bp:.1f}", f"{r.sec / 60:.0f}"] for r in trs.itertuples()], cls="small")}
<p class="note">5 个成员的验证集损失只差 {trs.val_loss_bp.max() - trs.val_loss_bp.min():.1f}bp，4 个挑第 200 轮：后面再训，验证集上没有更好。集成的＂不交易区＂是 5 个成员带的交集，所以第 8 章的图里实际持仓可以落在＂成员带的中位数＂外面。同一个模拟器还训了前馈网络（2 个种子），不在这份报告里。</p>
<h2>3.1 模拟器跟真实行情差在哪</h2>
{ul([
 "模拟器里涨跌停天数约是真实的十分之一，合约损益标准差约一半；没有跳空、没有波动聚集（第 149 步研究前反思）。",
 "模拟器里对冲者的 vol 整条路径不变；真实回测里 vol 每天更新（blended HV）。",
 "模拟器是风险中性的：股价没有漂移，网络学到的偏离在模拟里不会因为押方向赚钱。",
])}
""")

# ───────────────────────── 4 合理性 ─────────────────────────
sections.append(f"""
<h1>4 合理性（第一步）：三种带围不围着 δ</h1>
<p>先看带的形状讲不讲得通，再看成绩。理论参照（Whalley–Wilmott 1997、Imaki 等 2021 图 3）：带应围着无成本的 delta，宽度跟 gamma 一起变（gamma 大的地方——敲入线、敲出线附近、快到期——带宽），种子之间一致。</p>
{fig("grid_abs.png", 760, "图 4.1 人造网格（只改 S/S0；第 157 天、剩余 0.38 年，vol、票息取 2021 年以后真实状态的中位数）：δ 和三种带的绝对位置。三种带都贴着 δ 走——形状的大轮廓都是 δ 给的。点线 = 敲入线 0.75、敲出线 1.0。")}
{fig("grid_rel.png", 760, "图 4.2 同一个人造网格，减去 δ 以后看带本身：浅蓝底 = 对称 WW 带，橙线 = Zakamouline 带的上下沿，紫细线 = 神经网络每个种子的上下沿。WW 和 Zakamouline 在 gamma ≈ 0 的地方都收成一点（已敲入：第 73 天在 S/S0 ≈ 0.73，第 157 天在 ≈ 0.88，第 220 天在 ≈ 0.93），Zakamouline 约宽 2–3 倍；网络的带在这些地方不收，宽窄跟 gamma 只有中等的关系（第 4 章的表：秩相关 0.32–0.54），种子之间也有差别。")}
{fig("real_binned.png", 760, "图 4.3 2021 年以后真实合约日，按状态（没敲入 / 已敲入 × 剩余期限）和价格分箱的中位数，都相对 δ：浅蓝底 = WW 带，橙线 = Zakamouline 带，紫虚线 = 网络带（5 个种子的中位数），点 = 各方法的实际持仓。只画天数 ≥ 300 的格子。")}
<h2>4.1 判据</h2>
{table(["判据（第 170 步）", "对称 WW 带", "Zakamouline 带（γ = 30）", "神经网络（5 个成员）", "门槛"], [
 ["δ 在带里的天", "100%（按构造）", pc(cz.inband), rng(net_rows.inband, pct=True) + f"（集成的交集带 {pc(ENS_IN)}）", "≥ 50%"],
 ["带宽跟 WW 半宽的秩相关", "1（按构造）", f"{cz.rho:.2f}", rng(net_rows.rho), "≥ 0.3"],
 ["带中点偏离 δ ÷ 半宽", "0（按构造）", f"{cz.offset:.2f}", rng(net_rows.offset), "≤ 0.25"],
 ["种子分歧超过一个 WW 半宽的天", "—（公式）", "—（公式）", sa_sp, "≤ 20%"],
 ["半宽中位数", f"{CR.loc[WW].half_med:.3f}", f"{cz.half_med:.3f}", rng(net_rows.half_med, '{:.3f}'), "—"],
 ["合理？", "是", "是", "否（中点偏离不过）", ""],
], cls="small wide", text_cols=5)}
<p class="note">2021 年以后真实合约日（同第 175 步的口径）。集成实际的不交易区是 5 个成员带的交集：δ 在交集里只有 {pc(ENS_IN)} 的天，{pc(ENS_EMPTY)} 的天交集是空的（这时集成每天都在调）。网络的数在它自己的模拟检验集上也差不多（δ 在带里 {ss_in}、秩相关 {ss_rho}、中点偏离 {ss_off}、种子分歧 {ss_sp}；第 175b 步）。Zakamouline 用 γ = 1000（跟 WW 同一个 γ）时带窄得多（半宽中位数 {cz1.half_med:.3f}），而中心 δ̃ 跟 δ 差得比半宽还多：δ 在带里只有 {pc(cz1.inband)} 的天，中点偏离 ÷ 半宽 {cz1.offset:.2f}——按这套判据不算＂围着 δ＂，但那是公式的设计（中心本来就不是 δ），不是学出来的偏。</p>
<h2>4.2 读法</h2>
{ul([
 f"<b>对称 WW 带</b>：按构造围着 δ、宽窄跟 gamma 走，是判据的参照。",
 f"<b>Zakamouline 带</b>：中心离 δ 很近（中点偏离只有半宽的 {cz.offset:.2f}），宽度跟 WW 几乎完全同步（秩相关 {cz.rho:.2f}），只是宽 2 倍多。按判据合理。敲入线附近（没敲入、S/S0 ≈ 0.75–0.78）gamma 很大，带也跟着跳（图 4.2 上排左端）。",
 f"<b>神经网络</b>：宽度跟 WW 一起变（秩相关 {rng(net_rows.rho)}），δ 在每个成员的带里的天 {rng(net_rows.inband, pct=True)}（在集成的交集带里只有 {pc(ENS_IN)}），5 个种子基本一致（分歧大的天 {sa_sp}）；但带的中点偏离 δ（半宽的 {rng(net_rows.offset)}），按判据不过。偏的方向随状态换：没敲入、剩余 &gt; 0.5 年时价格高往下、价格低往上；没敲入、快到期时往上；敲入以后随剩余期限和价格换方向（图 4.3）。第 175b 步在模拟里把带摆正，得分反而差 5–7bp，说明偏是学出来的；但能讲通的（纠正＂带里慢半拍＂）只占约 1–1.5bp，大半来自敲入以后多拿 0.7%–1.3%、没敲入快到期时多拿 1.4%–4.2%，讲不通。",
 "<b>实际持仓</b>（图 4.3 的点）：三种带在没敲入、价格高的地方持仓都在 δ 上面（涨上来的路上 δ 在降，带让持仓慢半拍留在上面），跌下来的地方在下面——这是＂带＂本身的效果，不是有意押方向，但它同样会带来跟路径有关的损益（第 5.2 节）。网络在快到期时比 δ 多拿，这一块是它自己学的。",
])}
""")

# ───────────────────────── 5 成绩 ─────────────────────────
rows = []
for g in G4 + [GC]:
    for h in (BASE, WW, ZAK, NET):
        r = R[(R.rule == h) & (R.group == g)].iloc[0]
        rows.append([g if h == BASE else "", SHOW[h], f"{r.score:.1f}", "—" if h == BASE else sg(r.d_score), f"{r['mean']:.1f}", f"{r.sd:.1f}", f"{r.cost:.1f}", f"{r.trade_days:.1f}",
                     "—" if h == BASE else sg(r.d_cvar5)])
sections.append(f"""
<h1>5 成绩：2021 年以后的真实合约</h1>
{fig("scores.png", 760, "图 5.1 左：比 local vol delta 的得分差（bp / 份），四组和 711 只三组合起来。右：三组合起来的得分差拆成三块：省下的成本 + 不含成本的均值差 − 1.5 × 标准差差（恒等式；菱形 = 合计）。")}
{table(["组", "方法", "得分", "得分差", "均值", "标准差", "成本", "成交天数", "最差 5% 差"], rows, cls="small", text_cols=2)}
<p class="note">bp / 份；得分差、最差 5% 差都是方法 − local vol delta（正 = 好）。成交天数是每份合约平均有成交的天数。Zakamouline 用 γ = 1000 时三组合起来 {sg(dc(ZAK1K))}bp，四组 {d4(ZAK1K)}。</p>
<h2>5.1 判定（第 147 步登记）</h2>
{table(["", "四组得分差", "判定 1（四组都赢）", "四组方向斜率", "判定 2（斜率不比基准大）"], [
 [SHOW[h], JD.loc[h, "d_score"], "—" if h == BASE else ("过" if JD.loc[h, "crit1"] in (True, "True") else "不过"), JD.loc[h, "slope"], "—" if h == BASE else ("过" if JD.loc[h, "crit2"] in (True, "True") else "不过")]
 for h in (BASE, WW, ZAK, NET)], cls="small wide", text_cols=5)}
<p class="note">四组顺序：711 只 1 月 / 7 月 / 其余月份 / 另外 249 只。方向斜率 = 每份合约损益（bp）对股价自身对数涨跌的回归斜率；绝对值比 local vol delta（第一行）大得越多，越押方向。网络的斜率四组都比 local vol delta 大，这跟它快到期时多拿股票一致。</p>
<h2>5.2 好处从哪来（三组合起来）</h2>
{table(["", "得分差", "省下的成本", "持仓偏离 δ 的损益（不含成本的均值差）", "− 1.5 × 标准差差", "成交天数比基准少"], [
 [SHOW[h], sg(rv(h, GC, 'd_score')), sg(rv(h, GC, 'sav')), sg(rv(h, GC, 'gross')), sg(rv(h, GC, 'vol')), f"{rv(BASE, GC, 'trade_days') - rv(h, GC, 'trade_days'):.1f}"] for h in (WW, ZAK, NET)],
 cls="small")}
{ul([
 "三种带都靠少调省钱：WW 少调 19 天、Zakamouline 少调 33 天、网络少调 12 天；省下的成本 6–10bp。",
 "代价是标准差变大：带让持仓偏离 δ，对冲误差变大。Zakamouline 的带最宽，标准差加得最多，抵掉了全部好处。",
 "＂不含成本的均值差＂是持仓偏离 δ 在这段行情里赚到的钱，跟路径有关（第 6 章：三种带都是下跌的合约多赚），是暴露，不是对冲变好；按＂不押方向＂不能当好处。网络这一块（+6.1）跟它快到期时多拿股票、方向斜率四组都更大有关。",
 "网络省的成本跟 WW 差不多，但标准差加得比 WW 多，所以得分只有 +0.1。",
])}
<h2>5.3 多重检验（第 152b 步，190 个方法）</h2>
{table(["", "得分差", "t（块长 12）", "StepM（块长 12）", "StepM（块长 24，直接自助法）", "MCS（p）"], [
 [SHOW[WW], sg(MTT.loc[WW, 'd_score']), f"{MTT.loc[WW, 't12']:.2f}", "显著" if MTT.loc[WW, 'stepm12'] in (True, 'True') else "不显著", "显著" if MTT.loc[WW, 'stepm24_direct'] in (True, 'True') else "不显著", f"在（{MTT.loc[WW, 'p_R']:.3f}）"],
 [SHOW[ZAK], sg(MTT.loc[ZAK, 'd_score']), f"{MTT.loc[ZAK, 't12']:.2f}", "不显著", "不显著", f"在（{MTT.loc[ZAK, 'p_R']:.3f}）"],
 [SHOW[NET] + "（5 种子集成）", sg(MTT.loc[NET, 'd_score']), f"{MTT.loc[NET, 't12']:.2f}", "—（不在全集里）", "—", "—"],
 [SHOW[NET] + "（种子 0 / 种子 1）", f"{sg(MTT.loc['ntb_cao_s0_v2', 'd_score'])} / {sg(MTT.loc['ntb_cao_s1_v2', 'd_score'])}", f"{MTT.loc['ntb_cao_s0_v2', 't12']:.2f} / {MTT.loc['ntb_cao_s1_v2', 't12']:.2f}", "不显著", "不显著", f"在（{MTT.loc['ntb_cao_s0_v2', 'p_R']:.3f} / {MTT.loc['ntb_cao_s1_v2', 'p_R']:.3f}）"],
], cls="small wide", text_cols=6)}
<p class="note">StepM 问＂在 190 个试过的方法里，哪些确实比 local vol delta 好＂（族错误率 5%，块长 12 时临界值 2.77）；MCS 问＂哪些跟最好的分不出来＂（α = 10%，T_R）。网络 5 种子集成不在第 152b 步的全集里，它的 t 是跟 local vol delta 一对一比的（同样的线性化和 Hansen 2005 的 studentized t），没按多重检验调整；t ≈ 0 已经说明分不出来。WW 带在块长 6 的敏感性里 t = {MTT.loc[WW, 't6']:.2f}，刚好低于临界值 2.76。</p>
""")

# ───────────────────────── 6 年份、上涨 / 下跌 ─────────────────────────
yw, yz, yn = yr(WW), yr(ZAK), yr(NET)
sections.append(f"""
<h1>6 按起息年份、上涨 / 下跌看</h1>
{fig("years.png", 700, "图 6.1 711 只三组合起来，按起息年份分开，每年单独算得分差。＂近 1 年＂是 2025-10-30 起息的那一批。")}
{ul([
 f"<b>WW 带每一年都为正</b>（{yw.min():+.1f} 到 {yw.max():+.1f}）；Zakamouline {yz.min():+.1f} 到 {yz.max():+.1f}、网络 {yn.min():+.1f} 到 {yn.max():+.1f}，两者都在 2021、2023 年为负（Zakamouline 2025 年也为负）。",
 f"2022 年起息的合约三种带都好得多（WW {yw['2022']:+.1f}、Zakamouline {yz['2022']:+.1f}、网络 {yn['2022']:+.1f}），为什么没有单独查。",
])}
{table(["", "上涨的合约（均值差）", "下跌的合约（均值差）"], [
 [SHOW[h], " / ".join(sg(ud(h, g, "上涨")) for g in G4), " / ".join(sg(ud(h, g, "下跌")) for g in G4)] for h in (WW, ZAK, NET)], cls="small")}
<p class="note">每组按合约存续期内股价自己涨了还是跌了分成两部分（上涨的占 {UP_SHARE}），比 local vol delta 的均值差（bp / 份），四组顺序同上。WW 带、Zakamouline 带四组都是下跌的合约多赚得更多，方向跟图 4.3 里带的＂慢半拍＂一致（跌下来的地方持仓在 δ 下面），没有单独检验。网络不一样：四组里上涨的合约多赚得一样多或更多（711 只 1 月起息 23.5 对 22.9 几乎一样），711 只 7 月起息的下跌合约上还少赚 1.8bp——跟它快到期时多拿股票（图 4.3）一致。</p>
""")

# ───────────────────────── 7 模拟器里 ─────────────────────────
sections.append(f"""
<h1>7 网络自己的世界：局部波动模拟检验集</h1>
{fig("sim.png", 560, "图 7.1 局部波动模拟检验集（sb_LVtilt_test，随机种子 4，网络没见过；8,352 份）上比 local vol delta 的得分差。Zakamouline 带的中心和半宽只给真实合约算过，模拟里没有。")}
{ul([
 f"在网络训练用的那个世界里，网络三组都比 local vol delta 好（{', '.join(sg(v) for v in s_net)}bp），也比 WW 带好（WW {', '.join(sg(v) for v in s_ww)}bp）。",
 f"搬到真实行情就不赢了（第 5 章，四组里三组反而更差）。为什么没有查清：＂vol 每天变＂不是原因——第 173b 步的模拟里 vol 每天重算，同一个集成反而更好（{', '.join(sg(v) for v in SIM_VD)}bp）；模拟器跟真实还差在涨跌停、跳空、波动聚集（第 3.1 节），没有逐项拆开。",
 "第 175b 步在这个检验集上把网络的带摆正（宽度不变、中点挪回 δ），三组得分差 5.6–6.6bp，全部来自标准差变大：偏是学出来的，但大半讲不通。",
])}
""")

# ───────────────────────── 8 逐日示例 ─────────────────────────
for i, e in enumerate(EX):
    sections.append(f"""
<h1>8.{i + 1} 逐日示例：{e['cat']}（{e['code']}）</h1>
<p>挑法是事先定的（第 175 步登记）：711 只、2021 年 1 月起息，按结局分三类，每类取自身涨跌幅是中位数的那份（这一类 {e['n_cat']} 份，这份涨跌 {np.expm1(e['own_ret']):+.1%}）。</p>
{fig(f"example_{i}.png", 610, "图 8." + str(i + 1) + " 上：股价（点线 = 敲入线、敲出线；红虚线 = 敲入那天）。中：四种方法每天的持仓（黑 = local vol delta = δ）。下：三种带相对 δ 的带（色块）和实际持仓（线）；网络的带画的是 5 个成员带的中位数，集成的实际持仓可以落在它外面（集成的不交易区是成员带的交集）。")}
""")

# ───────────────────────── 9 结论 ─────────────────────────
sections.append(f"""
<h1>9 结论和局限</h1>
{table(["", "合理（第一步）", "四组都赢", "三组合起来", "多重检验", "每年为正", "实现"], [
 [SHOW[BASE], "按定义", "—", "0（基准）", "—", "—", "查表"],
 [SHOW[WW], "是（按构造）", "否（另外 249 只 " + sg(rv(WW, G4[3], 'd_score')) + "）", sg(dc(WW)), "StepM 显著（块长 6 刚好不显著）", "是", "一个公式"],
 [SHOW[ZAK], "是", "否", sg(dc(ZAK)), "不显著", "否", "一个公式 + 选 γ"],
 [SHOW[NET], "否（中点偏离）", "否", sg(dc(NET)), "不显著（t ≈ 0）", "否", "训练 5 个网络"],
], cls="small wide", text_cols=7)}
{ul([
 "<b>四种里合理、又在多重检验下比 local vol delta 好的只有对称 WW 带</b>：好处小（+3bp），每年都为正，在网络的模拟世界里也不输；但另外 249 只那组输、判定 2 不过、块长 6 时刚好不显著，所以是＂小而比较确定＂，不是＂四组都赢＂。",
 "<b>Zakamouline 带</b>：形状合理，但 γ = 30 的带在这批合约上太宽，省下的成本被标准差抵掉；γ = 1000 时带窄了，得分更差（" + sg(dc(ZAK1K)) + "），原因没有单独查。",
 "<b>local vol 神经网络</b>：在模拟器里得分比 WW 高，但学出来的带在模拟里也不过判据（中点偏离 δ、大半讲不通），搬到真实行情里不赢；按＂合理性第一＂不推荐。",
])}
<h2>局限</h2>
{ul([
 "只有存续的股票；冲击模型没用 A 股数据校准（Y = 0.2 取文献下端）；估值都是模型估值，没有期权市场价。",
 "Zakamouline 的公式搬到雪球是我们做的最小改动（|Γ|、按 gamma 符号调波动），费率低于他的适用范围、vol 也常在他拟合的范围（0.1–0.4）以外（人造网格用的中位数 0.418），属于外推；γ = 30 是在早期样本上选的，WW 的 γ = 1000 是事先定的，两者不对等。",
 "网络集成不在第 152b 步的多重检验全集里，它的 t 是一对一的。",
 "判据的门槛（50%、0.3、25%、20%）是第 165、170 步定的，具体数字没有文献依据。",
 "示例合约只有三份，按规则挑的，不代表所有合约。",
])}
<h1>附录 数据、代码在哪</h1>
{table(["内容", "位置"], [
 ["四种方法的逐份损益、合约日上的带、示例、人造网格上的 Zakamouline 带", "src/final_four177.py（run / grid / tables）→ p3/final_four177/"],
 ["本报告的图", "src/final_four177_figs.py → p3/final_four177/figs/"],
 ["损益函数", "src/final_core.py（pnl）"], ["Zakamouline 带（真实合约）", "src/final_rulefam.py（zak）→ final/rules/zak_*.npz"],
 ["网络结构、训练", "external/NoTransactionBandNetwork/utils.py；src/final_dh.py"], ["网络的合理性（第 175、175b 步）", "p3/final_nnreport/screen_all.csv、sim175b/"],
 ["多重检验（第 152b 步）", "final/mt152b/"], ["研究日志", "docs/第三阶段_研究日志.md 第 146、149、151b、152b、170、175、175b、177 步"],
], cls="small")}
<h2>参考文献</h2>
{ul([
 "Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. <i>Mathematical Finance</i> 7(3): 307–324（没读到原文，公式据 Zakamouline 2005、Luoma 2010）。",
 "Zakamouline, V. (2005). Optimal hedging of options with transaction costs. EFMA 2005 会议论文（docs/papers；带宽、中心的回归式是式 (20)–(22)）。",
 "Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.",
 "Cao, J., Chen, J., Hull, J., Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. <i>Journal of Financial Data Science</i> 3(1): 10–27.",
 "Dupire, B. (1994). Pricing with a smile. <i>Risk</i> 7(1): 18–20.",
 "Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS（没读到原文，按通行做法引）。",
 "Hansen, P. R. (2005). A test for superior predictive ability. <i>Journal of Business &amp; Economic Statistics</i> 23(4): 365–380；Romano, J. P., Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. <i>Econometrica</i> 73(4): 1237–1282；Hansen, P. R., Lunde, A., Nason, J. M. (2011). The model confidence set. <i>Econometrica</i> 79(2): 453–497.",
])}
""")


# ───────────────────────── 排版（同 build_final_report_v2.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from html.parser import HTMLParser

sections = [s.replace("−", "-").replace("＂", '"') for s in sections]           # 冬青黑体没有 U+2212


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


SUBDIR = Path(tempfile.gettempdir()) / "four_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出雪球的对冲：四种方法对比（第 177 步）· 711 只深市个股 · 主口径 = 手续费 + 冲击（Y = 0.2）+ 涨跌停不能交易 · 只描述、推荐由带教定"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "0123456789/ +-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace("FREG", "zh-regular.ttf").replace("FBOLD", "zh-bold.ttf")
arch = pymupdf.Archive(str(FIGD))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -36)


def split_blocks(html):
    """把一章的 HTML 按最外层元素切成块；标题跟后面一块绑在一起（同 build_final_report_v2.py）。"""
    starts = [0]
    for ln in html.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.depth, self.cuts, self.start = 0, [], None

        def _off(self):
            ln, col = self.getpos()
            return starts[ln - 1] + col

        def handle_starttag(self, tag, attrs):
            if tag in ("img", "br"):
                if self.depth == 0:
                    self.cuts.append((self._off(), self._off() + len(self.get_starttag_text()), tag))
                return
            if self.depth == 0:
                self.start = self._off()
            self.depth += 1

        def handle_startendtag(self, tag, attrs):
            if self.depth == 0:
                self.cuts.append((self._off(), self._off() + len(self.get_starttag_text()), tag))

        def handle_endtag(self, tag):
            self.depth -= 1
            if self.depth == 0:
                self.cuts.append((self.start, self._off() + len(f"</{tag}>"), tag))

    pr = P()
    pr.feed(html)
    pr.close()
    blocks, pend = [], ""
    for a, b, tag in pr.cuts:
        piece = html[a:b]
        if tag in ("h1", "h2", "h3") or (tag == "p" and piece.rstrip().endswith("：</p>")):
            pend += piece
            continue
        if tag == "p" and (piece.startswith('<p class="note">') or piece.startswith('<p class="cap">')) and blocks and not pend:
            blocks[-1] += piece
            continue
        blocks.append(pend + piece)
        pend = ""
    if pend:
        blocks.append(pend)
    return blocks


tmp = Path(tempfile.gettempdir()) / "four_report_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
starts, npage, state = [], 0, {"dev": None, "y": 0.0}
TOP, BOT, X0, X1 = WHERE.y0, WHERE.y1, WHERE.x0, WHERE.x1


def newpage():
    global npage
    if state["dev"] is not None:
        writer.end_page()
    state["dev"] = writer.begin_page(PAGE)
    state["y"] = TOP
    npage += 1


def mk(b):
    return pymupdf.Story(html=f"<body>{b}</body>", user_css=CSS, archive=arch)


tall = []
for k, html in enumerate(sections):
    newpage()
    starts.append(npage)
    for b in split_blocks(html):
        story = mk(b)
        more, filled = story.place(pymupdf.Rect(X0, state["y"], X1, BOT))
        if more and state["y"] > TOP + 1:
            newpage()
            story = mk(b)
            more, filled = story.place(pymupdf.Rect(X0, TOP, X1, BOT))
        story.draw(state["dev"])
        state["y"] = pymupdf.Rect(filled).y1 + 2
        guard = 0
        while more:
            tall.append((k + 1, b[:40]))
            guard += 1
            if guard > 8:
                raise RuntimeError(f"block never fits (section {k + 1}): {b[:300]}")
            newpage()
            more, filled = story.place(pymupdf.Rect(X0, TOP, X1, BOT))
            story.draw(state["dev"])
            state["y"] = pymupdf.Rect(filled).y1 + 2
writer.end_page()
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((36, PAGE.height - 14), FOOT_TXT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 62, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "four_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB", "blocks longer than a page:", tall)
