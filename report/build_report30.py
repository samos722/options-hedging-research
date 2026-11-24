"""卖出个股雪球的对冲，每 30 分钟可以调一次：公式带、回归、机器学习——全部只跟每日 delta 比（照 report/exports/卖出个股雪球对冲规则研究.pdf 11-05 版式；
研究日志"11-13 用户对报告的要求，和雪球每 30 分钟版报告的重写登记"）。
数字读 p3/final_report30/（python -m src.final_report30 main / costs），图读 p3/final_report30/figs/（report/report30_figs.py）；
敏感性读第 178b 步 sens_sb.csv、第 179 步 final_four179/sens.csv；多重检验读 final/mt152c/；网络判据读 final_four179/criteria_shape.csv、final_nn179/criteria_ns.csv。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python report/build_report30.py（排版代码同 build_four30_report.py，整份最多 240 秒）
"""
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

T_START = time.time()
ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D = P3 / "final_report30"
FIGD = D / "figs"
MTD = ROOT / "outputs" / "stocks" / "grid711" / "final" / "mt152c"
OUTFILE = ROOT / "report" / "exports" / "卖出个股雪球对冲_每30分钟.pdf"
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"

G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
GL = "711 只 1 月起息 / 7 月起息 / 另外 249 只 1 月起息 / 711 只其余月份（2021 年以后起息）"
GC = "711 只三组合起来"
BASE = "每日 delta（基准）｜收盘"

MD = pd.read_csv(D / "methods.csv")
T = pd.read_csv(D / "scores.csv")
BT = pd.read_csv(D / "batches.csv", dtype={"batch": str})
BO = pd.read_csv(D / "by_outcome_rv.csv")
CC = pd.read_csv(D / "costs.csv")
CA = pd.read_csv(D / "check_align.csv")
CT = pd.read_csv(D / "contracts.csv", dtype={"window": str, "batch": str})
TC = T[T.group == GC].set_index("mid")
CCc = CC[CC.group == GC].set_index("mid")


def sg(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = 0.0 if abs(float(v)) < 0.5 * 10 ** -nd else float(v)
    return f"{v:+.{nd}f}"


def yn(b):
    return "过" if bool(b) else "不过"


def g4(mid, col="d_score", nd=1):
    x = T[(T.mid == mid) & T.group.isin(G4)].set_index("group").loc[G4, col]
    return " / ".join(sg(v, nd) for v in x)


def tc(mid, col):
    return float(TC.loc[mid, col])


def cost(mid, col="cost", g=GC):
    x = CC[(CC.mid == mid) & (CC.group == g)][col]
    return float(x.iloc[0]) if len(x) else np.nan


def batches(mid):
    """所有批次（四组）的得分差：为正的批次数 / 批次数、最差一批。"""
    x = BT[BT.mid == mid]
    return int((x.d_score > 0).sum()), len(x), float(x.d_score.min()), x.loc[x.d_score.idxmin()]


def name(mid):
    if mid == BASE:
        return "每日 delta（基准，只在收盘调）"
    s, v = mid.split("｜")
    return f"{s}（{'只在收盘' if v == '收盘' else '每 30 分钟'}）"


def parts(mid):
    """比基准：省下的成本、敞口（不含成本的均值差）、−1.5 × 标准差差（711 合起来）。"""
    sav = cost(BASE) - cost(mid)
    return sav, tc(mid, "d_mean") - sav, -1.5 * tc(mid, "d_sd")


def main_part(mid):
    sav, ex, vol = parts(mid)
    if np.isnan(sav):
        return "降风险" if vol > tc(mid, "d_mean") else "均值"
    return max((("敞口", ex), ("降风险", vol), ("省成本", sav)), key=lambda kv: kv[1])[0]


REC = ["WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "LMKW η1000｜收盘", "LMKW η1000｜每 30 分钟"]
KEY = [BASE, "每 30 分钟调到 delta｜每 30 分钟"] + REC
ML_KEY = ["不交易带 _v10 集成｜每 30 分钟", "不交易带 _v6 集成｜每 30 分钟", "不交易带 _v5 集成｜收盘", "Hull-White + WW 带｜每 30 分钟"]
b_mean, b_sd, b_score, b_cvar = (tc(BASE, c) for c in ("mean", "sd", "score", "cvar5"))
NB = len(BT[BT.mid == BASE])
n4 = [int(T[(T.mid == BASE) & (T.group == g)].n.iloc[0]) for g in G4]

# ───────────────────────── 排版小工具（同 build_four30_report.py） ─────────────────────────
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
ul {margin: 0 0 6px 0; padding-left: 15px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 8px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9px; padding: 3px 6px;}
td {font-size: 9px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3; vertical-align: top;}
td.n {text-align: right;}
tr.hl td {background-color: #fde8dd;}
tr.sec td {background-color: #e7edf2; font-weight: bold;}
table.small th, table.small td {font-size: 8px; padding: 1px 4px; line-height: 1.25;}
table.wide {width: 100%;}
code {font-size: 9px;}
"""


def table(head, body, cls="", text_cols=1, hl=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for i, r in enumerate(body):
        if isinstance(r, str):                                                   # 分组小标题行
            out.append(f'<tr class="sec"><td colspan="{len(head)}">{r}</td></tr>')
            continue
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl(i, r) if hl else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def fig(name_, width, cap):
    return f'<div><img src="{name_}" style="width: {width}px"/><p class="cap">{cap}</p></div>'


def ul(items):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items if x) + "</ul>"


sections = []

# ───────────────────────── 封面 ─────────────────────────
def cover_row(mid):
    if mid == BASE:
        return [name(mid), "—", "—", "—", "—", "—", "—", "—", "—", f"{cost(mid):.1f}", f"{cost(mid, 'trade_days'):.0f}"]
    pos, nb, worst, _ = batches(mid)
    return [name(mid) if mid != BASE else "每日 delta（基准，只在收盘调）", sg(tc(mid, "d_score")), g4(mid), f"{yn(tc(mid, 'crit1'))} / {yn(tc(mid, 'crit2'))}",
            sg(tc(mid, "d_mean")), sg(-1.5 * tc(mid, "d_sd")), sg(tc(mid, "d_cvar5"), 0), f"{pos}/{nb}", sg(worst), f"{cost(mid):.1f}", f"{cost(mid, 'trade_days'):.0f}"]


ww_i, ww_c = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
lm_i, lm_c = "LMKW η1000｜每 30 分钟", "LMKW η1000｜收盘"
rvq = BO[(BO.mid == BASE) & (BO.by == "rvq")]
oc = BO[(BO.mid == BASE) & (BO.by == "outcome")].set_index("cat")
RM = MD[MD.cat.isin(["回归", "机器学习"])].mid
c1_reg = [m for m in MD[MD.cat == "回归"].mid if bool(TC.loc[m, "crit1"])]
c1_ml = [m for m in MD[MD.cat == "机器学习"].mid if bool(TC.loc[m, "crit1"])]
ml_ex = [m for m in c1_ml if main_part(m) == "敞口"]
ml_vol = [m for m in c1_ml if main_part(m) == "降风险"]
sections.append(f"""
<h1>卖出个股雪球的对冲：每 30 分钟可以调一次</h1>
<p class="sub">711 只深市个股 + 另外 249 只检验 · 一年期雪球（敲出线 100%、每月观察；敲入线 75%、每天观察；票息取起息日的公允值），卖方 · 2021 年以后起息的真实合约，四组：{GL}，共 {sum(n4):,} 份 · 估值、delta：局部波动（Stutzer 倾斜曲面），vol = 加权历史波动、每天更新 · 主口径：开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；成本 = 手续费（买万 2 / 卖万 7）+ 冲击（Y = 0.2，按全天成交额），盘中不加半个价差；涨跌停价不能交易；持仓上限 2 倍名义本金；最多 7 天不调 · 所有方法都跟<b>基准 = 每日 delta（只在收盘调到 local vol delta）</b>比，同一份合约配对相减</p>
<div class="lead"><b>推荐</b>（最终方案 11-11 18:59，带教最后定）：公式的带——对称 WW 带（γ = 1000，事先定）或 LMKW 带 + 有限速度（η = 1000，事先定）。神经网络学出来的带不合理（研究日志第 170 步），只作对照。只在收盘调还是每 30 分钟可以调，待用户、带教定。
{ul([
 f"WW 带每 30 分钟版比基准：711 只三组合起来得分差 {sg(tc(ww_i, 'd_score'))}bp（四组 {g4(ww_i)}），{batches(ww_i)[1]} 个起息批次里 {batches(ww_i)[0]} 个为正，最差一批 {sg(batches(ww_i)[2])}；只在收盘版 {sg(tc(ww_c, 'd_score'))}bp（{batches(ww_c)[0]} / {batches(ww_c)[1]}）。",
 f"LMKW 带：每 30 分钟版 {sg(tc(lm_i, 'd_score'))}bp，只在收盘版 {sg(tc(lm_c, 'd_score'))}bp。",
 f"钱从哪来（WW 带每 30 分钟版，比基准）：省下的成本 {sg(cost(BASE) - cost(ww_i))}、不含成本的均值差（敞口）{sg(tc(ww_i, 'd_mean') - (cost(BASE) - cost(ww_i)))}、标准差小 {-tc(ww_i, 'd_sd'):.1f}（得分里 {sg(-1.5 * tc(ww_i, 'd_sd'))}）：每 30 分钟检查降的是风险（第 6 章）。",
])}</div>
{table(["方法", "得分差（711 合起来）", "四组得分差", "判定 1 / 2", "均值差", "−1.5 × 标准差差", "最差 5% 差", "为正的批次", "最差一批", "成本", "有成交的天"], [cover_row(m) for m in KEY], cls="small wide", text_cols=1,
       hl=lambda i, r: "hl" if i in (2, 3) else "")}
<p class="note">得分 = 每份合约损益的均值 − 1.5 × 标准差（bp / 份，Cao 等 2021）；得分差、均值差、标准差差、最差 5% 差都是方法 − 基准，正 = 好。四组顺序：{GL}。批次 = 每组按起息时间分的批（711 只 1 月、另外 249 只各 6 批，7 月 4 批，其余月份按年 5 批，共 {NB} 批），每批单独算得分差。成本（手续费 + 冲击，含平仓）、有成交的天是绝对值（711 只三组按份数加权）。判定 1：四组得分都比基准高；判定 2：四组的方向斜率都不比基准大。</p>
<h2>另外几点</h2>
{ul([
 f"<b>基准本身</b>：711 只三组合起来每份 {b_mean:+.1f}bp、标准差 {b_sd:.0f}bp、得分 {b_score:.1f}bp。卖方 long gamma：按实现波动 ÷ 起息日 vol 分五档，最低一档 {rvq.base_mean.iloc[0]:+.0f}bp、最高一档 {rvq.base_mean.iloc[-1]:+.0f}bp（第 6 章）。按结局：第 1 个月敲出的占 {100 * oc.loc['第 1 个月敲出', 'share']:.0f}%（{oc.loc['第 1 个月敲出', 'base_mean']:+.0f}bp / 份），没敲入也没敲出、一直到期的 {100 * oc.loc['到期：没敲入也没敲出', 'share']:.1f}%（{oc.loc['到期：没敲入也没敲出', 'base_mean']:+.0f}bp）（第 7 章）。",
 f"<b>回归和机器学习</b>（第 4 章）：回归 {len(c1_reg)} / {len(MD[MD.cat == '回归'])} 条过判定 1（{'、'.join(name(m) for m in c1_reg)}）；机器学习 {len(c1_ml)} / {len(MD[MD.cat == '机器学习'])} 个，都是 Imaki 的不交易带、前馈网络（每 30 分钟：_v10 集成 {sg(tc('不交易带 _v10 集成｜每 30 分钟', 'd_score'))}、_v6 集成 {sg(tc('不交易带 _v6 集成｜每 30 分钟', 'd_score'))}；只在收盘：_v5 集成 {sg(tc('不交易带 _v5 集成｜收盘', 'd_score'))}、_v6 集成 {sg(tc('不交易带 _v6 集成｜收盘', 'd_score'))}）；HedgeNet、LSTM、DDPG 都不过。网络学出来的带不围着 δ（附录 A），按＂合理性第一＂不进推荐。",
 "<b>前沿</b>（第 4 章图 4.1）：横轴标准差、纵轴均值，带参数的族扫一串参数连成线，画了过基准的得分等值线。每 30 分钟版的带大多在只在收盘版的左边（差不多的均值、更小的标准差）。",
])}
<p class="note">章节：一、设定 · 二、方法 · 三、带长什么样 · 四、各方法比基准、前沿 · 五、按起息批次 · 六、PnL 归因 · 七、按结局拆开 · 八、稳健性与成本 · 附录。数字出处：研究日志第 146、149、151b、152c、158、166、170、173b、174、176、178b、178c、179、181、183 步；本报告只读这些步存下的逐份损益（src/final_report30.py）。AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 一、设定 ─────────────────────────
grp_rows = [[g, f"{n4[i]:,}", "2021、2022、2023、2024、2025、近 1 年" if "1 月" in g else ("2021-07 到 2024-07 每年 7 月" if "7 月" in g else "2021-02 到 2025-12 每月（按年分 5 批）")] for i, g in enumerate(G4)]
meth_rows = []
FAMN = {"delta": "delta 容忍带", "WW": "WW 带", "Zakamouline": "Zakamouline 带", "LMKW": "LMKW 带 + 有限速度"}
for cat in ("基准", "公式带", "回归", "机器学习"):
    x = MD[MD.cat == cat]
    for fam, y in x.groupby("fam", sort=False):
        meth_rows.append([cat, FAMN.get(fam, fam), "、".join(sorted(set(y.show))), "、".join(sorted(set(y.ver)))])
sections.append(f"""
<h1>一、设定</h1>
{table(["项目", "取值", "出处"], [
 ["标的、样本", f"711 只深市个股 + 另外 249 只（不参与任何训练、选参数，只用来检验）。公式带的参数、网络的训练只用 2021 年以前起息的合约或模拟；回归按滚动窗口，只用检验期以前的数据。2021 年以后起息的真实合约，四组：{GL}", "第 150、176 步"],
 ["合约", "一年期（252 个交易日）雪球，名义本金 300 万，卖方。敲出：每 21 个交易日观察，收盘 ≥ 期初价；敲入：每天观察，收盘 ≤ 期初价 75%。不续作：敲出或到期当天平掉对冲", "用户 11-04；第 73 步"],
 ["估值、delta", "局部波动（Dupire 1994），曲面从历史收益造，风险中性化用 Stutzer 1996 的最大熵倾斜；vol = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250，每天更新", "用户＂就用 local vol 吧＂；第 146 步"],
 ["检查点", "开盘价，10:00、10:30、11:00、11:30、13:30、14:00、14:30 这 7 根 30 分钟线的收盘价，再加收盘，一天 9 次；盘中只用昨天收盘的状态加盘中价格", "最终方案 11-11 19:48；第 176、178 步"],
 ["成本", "手续费买万 2 / 卖万 7 + 冲击 Y = 0.2（Bucci 等 2019，按全天 20 日平均成交额、当天日波动率）；盘中不加半个价差", "带教 11-01；最终方案 11-11 23:48"],
 ["约束", "涨停价买不进、跌停价卖不出（盘中、收盘）；净 delta ≤ 2 倍名义本金；最多 7 天不调；连续持仓（按手取整作敏感性）", "带教"],
], cls="small wide", text_cols=3)}
{table(["组", "份数", "起息批次"], grp_rows, cls="small", text_cols=3)}
<h2>比较的方法</h2>
{table(["类别", "族", "方法", "频率"], meth_rows, cls="small wide", text_cols=4)}
<p class="note">公式带按 2016–2020 年早期样本选参数（第 151b、178b 步）；WW γ1000、LMKW η1000 事先定。回归按 Ruf–Wang 2022 滚动拟合（第 148b、178c、181 步）。神经网络：Imaki 等 2021 官方代码的不交易带 / 前馈网络、LSTM，训练目标 Cao 等 2021（均值 + 1.5 × 标准差）；训练数据各族不同（括号里的步号）；DDPG 是 Cao 等 2021 的强化学习。有每 30 分钟版的：公式带、回归、_v2（原网络直接放到盘中）、_v10（按 30 分钟规则重训）、_v6（直接放到盘中）；其余只有只在收盘调的版本。</p>
""")

# ───────────────────────── 二、方法 ─────────────────────────
sections.append(f"""
<h1>二、方法：PnL 记账、归因和评价</h1>
<h2>逐日 PnL（每份合约，名义本金为 1，卖方）</h2>
<p>日 PnL = 期权重估 + 股票盈亏 − 资金成本 − 手续费 − 冲击。期权重估 = −(V<sub>t</sub> − V<sub>t−1</sub>)，结束当天换成实际支付；股票盈亏在每个检查点之间按持仓 × 价格变动记（盘中检查点用 30 分钟线的收盘价）。每份合约从起息到平仓一共多少 bp，不折成每年。</p>
<h2>归因：方法 − 基准</h2>
<p>同一份合约上，期权那一侧（重估、支付）各方法完全一样，只有对冲那一侧和成本不同，所以：<b>方法 − 基准 = 不含成本的对冲盈亏之差（敞口）+ 省下的手续费 + 省下的冲击</b>。得分差再拆成：省下的成本 + 敞口（均值）− 1.5 × 标准差之差（风险）。11-05 版把期权一侧再按 greeks 拆成 gamma / theta / vega / 跳变；现在的局部波动引擎没有存期权一侧的 greeks，各方法共同的这部分不拆，用"按实现波动 ÷ 起息日 vol 分档"代替（第 6 章）。</p>
<h2>评价：一律跟基准比，同一份合约配对相减</h2>
{table(["指标", "定义"], [
 ["得分差（主指标）", "得分 = 每份合约损益的均值 − 1.5 × 标准差（Cao 等 2021 的 c = 1.5），方法减基准；正 = 好"],
 ["均值差、标准差差", "方法减基准；表里另报 −1.5 × 标准差差（正 = 风险降了）"],
 ["最差 5% 差", "合约按损益排序，最差 5% 的平均，方法减基准；正 = 尾部更好"],
 ["为正的批次、最差一批", f"每组按起息时间分批（共 {NB} 批），每批单独算得分差"],
 ["判定 1、2（第 147 步登记）", "判定 1：四组得分都比基准高；判定 2：四组的方向斜率（每份合约损益对股价自身对数涨跌的回归斜率）绝对值都不比基准大"],
 ["合理性（网络，第 170 步）", "带里有 δ 的天 ≥ 50%、带宽跟 WW 半宽的秩相关 ≥ 0.3、带中点偏离 δ ≤ 半宽的 25%、种子分歧大的天 ≤ 20%（附录 A）"],
 ["前沿", "横轴标准差、纵轴均值；带参数的族扫一串参数连成线，不挑单个＂最好＂的参数（Martellini–Priaulet 2002、Zakamouline 2005）；等值线 = 得分相同"],
], cls="small wide", text_cols=2)}
<p class="note">只跟基准比，不在方法之间互相排高低（用户 11-13）。多重检验（第 152c 步，StepM、MCS）放在附录 C。</p>
""")

# ───────────────────────── 三、带长什么样 ─────────────────────────
sections.append(f"""
<h1>三、带长什么样</h1>
<p>WW 带、Zakamouline 带围着 δ（local vol delta），宽窄跟 gamma 一起变；神经网络 _v10 的带由网络算。下面两张图来自四种方法对比的每 30 分钟版（第 179 步），人造网格上只改 S/S0。</p>
{fig("grid_abs.png", 760, "图 3.1 人造网格（第 157 天、剩余 0.38 年，vol、票息取 2021 年以后真实状态的中位数）：δ 和三种带的绝对位置。点线 = 敲入线 0.75、敲出线 1.0。")}
{fig("grid_rel.png", 760, "图 3.2 同一个网格减去 δ：浅蓝底 = WW 带，橙线 = Zakamouline 带（γ30），紫细线 = 神经网络 _v10 每个种子的上下沿。")}
{fig("example_1.png", 760, "图 3.3 一份敲入后没敲出的合约（002387，2021 年 1 月起息，按第 175 步事先定的挑法）：上：股价；中：δ 和两种每 30 分钟规则的收盘持仓；下：带（收盘状态）和收盘持仓。")}
""")

# ───────────────────────── 四、各方法比基准 ─────────────────────────
rows4, tabs4 = [], []
H4 = ["方法", "得分差（711 合起来）", "四组得分差", "均值差", "−1.5 × 标准差差", "最差 5% 差", "判定 1 / 2", "成本", "有成交的天"]
for cat in ("基准", "公式带", "回归", "机器学习"):
    if cat in ("回归", "机器学习") and rows4:
        tabs4.append(rows4); rows4 = []
    rows4.append({"基准": "基准", "公式带": "公式带（第 178b 步）", "回归": "回归（第 178c、181 步）", "机器学习": "机器学习"}[cat])
    for fam, y in MD[MD.cat == cat].groupby("fam", sort=False):
        if cat == "机器学习" and fam.startswith("_v5"):
            tabs4.append(rows4); rows4 = ["机器学习（续）：真实行情训的、强化学习"]
        if cat == "机器学习":
            rows4.append(f"　{fam}")
        for r in y.itertuples():
            m = r.mid
            if m == BASE:
                rows4.append([name(m), "—", "—", "—", "—", "—", "—", f"{cost(m):.1f}", f"{cost(m, 'trade_days'):.0f}"])
                continue
            c = cost(m)
            rows4.append([name(m), sg(tc(m, "d_score")), g4(m), sg(tc(m, "d_mean")), sg(-1.5 * tc(m, "d_sd")), sg(tc(m, "d_cvar5"), 0), f"{yn(tc(m, 'crit1'))} / {yn(tc(m, 'crit2'))}",
                          "—" if np.isnan(c) else f"{c:.1f}", "—" if np.isnan(cost(m, "trade_days")) else f"{cost(m, 'trade_days'):.0f}"])
tabs4.append(rows4)
BANDS_I = list(MD[(MD.cat == "公式带") & (MD.ver == "每 30 分钟")].mid)
BANDS_C = list(MD[(MD.cat == "公式带") & (MD.ver == "收盘")].mid)
c1_cat = {cat: (int(TC.loc[MD[MD.cat == cat].mid].crit1.sum()), len(MD[MD.cat == cat])) for cat in ("公式带", "回归", "机器学习")}
sections.append(f"""
<h1>四、各方法：比基准的收益、尾部和风险</h1>
{''.join(table(H4, rr, cls="small wide", text_cols=1, hl=lambda i, r: "hl" if isinstance(r, list) and r[0] in [name(m) for m in REC] else "") for rr in tabs4)}
<p class="note">都比基准（每日 delta，只在收盘调），bp / 份；四组顺序：{GL}。成本（手续费 + 冲击，含平仓）、有成交的天是绝对值（711 只三组按份数加权）；_v7、_v8r 集成的来源没存成本。公式带选出的参数：每族在 2016–2020 年早期样本上按得分选（只在收盘、每 30 分钟分开选）。</p>
{fig("frontier.png", 780, f"图 4.1 均值–标准差前沿（711 只三组合起来）。左：公式带每族扫一串参数（WW γ、Zakamouline γ、LMKW η、带宽 H / h、每 N 天）；右：回归、HedgeNet、神经网络各一个点。灰线 = 得分等值线，实线过基准（★），往左上 = 得分更高。图外：每 N 天 N ≥ 3、HedgeNet-1、DDPG（标准差 680–3300bp）。")}
{ul([
 f"<b>公式带</b>：{c1_cat['公式带'][0]} / {c1_cat['公式带'][1]} 条过判定 1。每 30 分钟版的带比基准 {sg(min(tc(m, 'd_score') for m in BANDS_I))} 到 {sg(max(tc(m, 'd_score') for m in BANDS_I))}bp，主要靠标准差小（WW γ1000 每 30 分钟版 −1.5 × 标准差差 {sg(-1.5 * tc(ww_i, 'd_sd'))}）；只在收盘调的带（每 2 天除外）比基准 {sg(min(tc(m, 'd_score') for m in BANDS_C if m != '每 2 天｜收盘'))} 到 {sg(max(tc(m, 'd_score') for m in BANDS_C))}bp，每 2 天 {sg(tc('每 2 天｜收盘', 'd_score'))}。每 30 分钟都调到 delta 成本最高，{sg(tc('每 30 分钟调到 delta｜每 30 分钟', 'd_score'))}bp。",
 f"<b>回归</b>：{c1_cat['回归'][0]} / {c1_cat['回归'][1]} 条过判定 1（{'、'.join(name(m) for m in c1_reg)}）；比基准 {sg(min(tc(m, 'd_score') for m in MD[MD.cat == '回归'].mid))} 到 {sg(max(tc(m, 'd_score') for m in MD[MD.cat == '回归'].mid))}bp。",
 f"<b>机器学习</b>：{c1_cat['机器学习'][0]} / {c1_cat['机器学习'][1]} 个过判定 1，都是不交易带、前馈网络（{'、'.join(name(m) for m in c1_ml)}）；HedgeNet、LSTM、DDPG 都不过（DDPG 的标准差是基准的 3–6 倍）。过判定 1 的里面，好处主要是敞口（不含成本的均值差）的：{'、'.join(name(m) for m in ml_ex) or '没有'}；主要是降风险的：{'、'.join(name(m) for m in ml_vol) or '没有'}（第 6 章）。网络学出来的带不围着 δ（附录 A），按＂合理性第一＂都只作对照。",
])}
""")

# ───────────────────────── 五、按起息批次 ─────────────────────────
BM = [BASE] + REC + ["每 30 分钟调到 delta｜每 30 分钟", "不交易带 _v10 集成｜每 30 分钟", "不交易带 _v6 集成｜每 30 分钟"]
blocks = []
for g in G4:
    bs = sorted(BT[(BT.group == g) & (BT.mid == BASE)].batch.unique(), key=lambda v: (v.startswith("last"), v))
    lab = lambda v: "近 1 年" if v.startswith("last") else v
    rows = []
    for m in BM:
        x = BT[(BT.group == g) & (BT.mid == m)].set_index("batch")
        if m == BASE:
            rows.append(["基准本身的均值（bp）"] + [f"{x.loc[v, 'base_mean']:+.0f}" for v in bs])
            rows.append(["份数"] + [f"{int(x.loc[v, 'n']):,}" for v in bs])
            continue
        rows.append([name(m)] + [sg(x.loc[v, "d_score"]) for v in bs])
    blocks.append(f"<h3>{g}</h3>" + table(["方法（得分差，比基准）"] + [lab(v) for v in bs], rows, cls="small wide", text_cols=1))
sections.append(f"""
<h1>五、按起息批次：推荐的带和几条对照</h1>
{''.join(blocks)}
<p class="note">每批单独算的得分差（方法 − 基准，bp / 份）；第一行是基准本身每份的平均损益，正负由那一批的行情（实现波动、结局）决定。711 只其余月份按起息年份分批。全部 {len(MD)} 个方法的逐批数在 p3/final_report30/batches.csv。</p>
""")

# ───────────────────────── 六、归因 ─────────────────────────
att, atts = [], []
for cat in ("基准", "公式带", "回归", "机器学习"):
    if cat in ("回归", "机器学习") and att:
        atts.append(att); att = []
    for m in MD[MD.cat == cat].mid:
        if m == BASE:
            continue
        c, f_, i_ = cost(m), cost(m, "fee"), cost(m, "imp")
        sav = cost(BASE) - c
        att.append([name(m), sg(tc(m, "d_score")), sg(sav), "—" if np.isnan(f_) else sg(cost(BASE, "fee") - f_), "—" if np.isnan(i_) else sg(cost(BASE, "imp") - i_),
                    sg(tc(m, "d_mean") - sav), sg(-1.5 * tc(m, "d_sd"))])
atts.append(att)
rq = BO[(BO.by == "rvq")]
qcats = list(rq[rq.mid == BASE].cat)
rv_rows = [["基准本身（bp / 份）"] + [f"{rq[(rq.mid == BASE) & (rq.cat == q)].base_mean.iloc[0]:+.0f}" for q in qcats],
           ["平均存续（天）"] + [f"{rq[(rq.mid == BASE) & (rq.cat == q)].days.iloc[0]:.0f}" for q in qcats]]
for m in KEY[1:] + ML_KEY:
    rv_rows.append([name(m)] + [sg(rq[(rq.mid == m) & (rq.cat == q)].d_mean.iloc[0]) for q in qcats])
ql = [q.replace("(", "").replace("]", "").replace(", ", "–") for q in qcats]
sections.append(f"""
<h1>六、PnL 归因</h1>
<h2>各方法共同的部分：基准按实现波动 ÷ 起息日 vol 分档</h2>
{table(["711 只三组合起来"] + [f"实现 / σ0 {q}" for q in ql], rv_rows, cls="small wide", text_cols=1)}
<p class="note">实现波动 = 存续期内日对数收益的年化标准差，σ0 = 起息日的 vol（定票息用的）；五档各 20% 的合约。下面几行是各方法在每一档里的均值差（比基准）。卖方 long gamma：实现波动高于起息日 vol 时赚，低于时亏。</p>
<h2>各方法不同的部分：得分差 = 省下的成本 + 敞口 − 1.5 × 标准差差</h2>
{''.join(table(["方法", "得分差", "省下的成本", "其中手续费", "其中冲击", "敞口（不含成本的均值差）", "−1.5 × 标准差差"], aa, cls="small wide", text_cols=1,
       hl=lambda i, r: "hl" if r[0] in [name(m) for m in REC] else "") for aa in atts)}
<p class="note">711 只三组合起来，bp / 份。"省下的成本"= 基准的成本 − 方法的成本；"敞口"= 均值差 − 省下的成本，是持仓偏离 δ（或调得更勤）在这段行情里多赚的，跟路径有关，按＂不押方向＂不当成对冲变好；"−1.5 × 标准差差"为正 = 风险降了。只在收盘的机器学习族只有总成本，_v7、_v8r 没有成本（—）。</p>
{fig("attrib.png", 700, "图 6.1 几条主要方法的得分差拆成三块（711 只三组合起来）：省下的成本、敞口、−1.5 × 标准差差；菱形 = 合计。")}
""")

# ───────────────────────── 七、按结局 ─────────────────────────
ob = BO[BO.by == "outcome"]
OUTC = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出", "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]
o1 = []
for c in OUTC:
    x = ob[(ob.mid == BASE) & (ob.cat == c)]
    if not len(x):
        continue
    x = x.iloc[0]
    o1.append([c, f"{int(x.n):,}（{100 * x.share:.0f}%）" if x.share >= 0.01 else f"{int(x.n):,}（{100 * x.share:.1f}%）", f"{x.days:.0f}", f"{x.base_mean:+.0f}", "—" if np.isnan(x.q5) else f"{x.q5:+.0f}"])
o2 = []
for m in KEY[1:] + ML_KEY:
    o2.append([name(m)] + [sg(ob[(ob.mid == m) & (ob.cat == c)].d_mean.iloc[0]) if len(ob[(ob.mid == m) & (ob.cat == c)]) else "—" for c in OUTC])
sections.append(f"""
<h1>七、按结局拆开</h1>
<h2>基准下每份合约的盈亏</h2>
{table(["结局", "份数（占比）", "平均存续（天）", "基准每份（bp）", "最差 5%（bp）"], o1, cls="small", text_cols=1)}
<p class="note">711 只三组合起来（{int(ob[ob.mid == BASE].n.sum()):,} 份）。结局按数据里每份合约的结束方式（敲出 / 到期 / 到数据末尾还没了结）和存续期内是否碰过敲入线分；敲出的按存续天数分到第几个月。</p>
<h2>各方法在每一类上比基准（均值差，bp / 份）</h2>
{table(["方法"] + OUTC, o2, cls="small wide", text_cols=1)}
""")

# ───────────────────────── 八、稳健性与成本 ─────────────────────────
S8 = pd.read_csv(P3 / "final_intraday178b" / "sens_sb.csv", dtype={"sample": str}).set_index(["variant", "rule", "sample", "kind"]).score
GK = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份（2021 起）")]
s_rows = []
for r, lab in (("WW γ1000｜盘中", "WW γ1000（每 30 分钟）"), ("WW γ100｜盘中", "WW γ100（每 30 分钟，选出）"), ("Zakamouline γ30｜盘中", "Zakamouline γ30（每 30 分钟）"),
               ("LMKW η1000｜盘中", "LMKW η1000（每 30 分钟）"), ("WW γ1000｜收盘", "WW γ1000（只在收盘）"), ("LMKW η1000｜收盘", "LMKW η1000（只在收盘）"), ("每 30 分钟调到 delta｜盘中", "每 30 分钟调到 delta")):
    out = [lab]
    for v in ("滑点 +10bp", "只算手续费"):
        bv = v if (v, "每日 delta｜收盘", "711", "1 月起息") in S8.index else "主口径"
        rv_ = v if (v, r, "711", "1 月起息") in S8.index else "主口径"            # 滑点只加在盘中：只在收盘的规则没存滑点那两档，同主口径
        assert rv_ == v or (v.startswith("滑点") and r.endswith("收盘")), (v, r)
        d = [S8[(rv_, r, s, k)] - S8[(bv, "每日 delta｜收盘", s, k)] for s, k in GK]
        out += [" / ".join(sg(x) for x in d), yn(min(d) > 0)]
    s_rows.append(out)
SN4 = pd.read_csv(P3 / "final_four179" / "sens.csv")
net10 = SN4[(SN4.rule == "_v10 集成｜盘中") & (SN4.sens == "+10bp")].iloc[0]
s_rows.append(["不交易带 _v10 集成（每 30 分钟）", " / ".join(net10.d_score.split()), yn(net10.crit1 in (True, "True")), "—", "—"])
mt_map = {"WW γ1000｜收盘": "对称 WW 带", ww_i: "WW γ1000｜盘中", lm_c: "LMKW 带 + 有限速度", lm_i: "LMKW η1000｜盘中", "Zakamouline γ30｜每 30 分钟": "Zakamouline γ30｜盘中",
          "每 30 分钟调到 delta｜每 30 分钟": "每 30 分钟调到 delta｜盘中", "不交易带 _v10 集成｜每 30 分钟": "_v10 集成｜盘中", "不交易带 _v5 集成｜收盘": "ntb_cao_ens5_v5",
          "不交易带 _v6 集成｜收盘": "ntb_cao_ens5_v6", "不交易带 _v7 集成｜收盘": "不交易带 _v7 集成", "Hull-White + WW 带｜收盘": "B Hull-White + WW 带",
          "Hull-White + WW 带｜每 30 分钟": "B Hull-White + WW 带｜盘中", "HedgeNet-1｜收盘": "B HedgeNet-1", "LSTM _v2 种子 0｜收盘": "lstm_cao_s0_v2", "DDPG _v2｜收盘": "ddpg_cao_s0_v2"}
st = {b_: pd.read_csv(MTD / f"stepm_l{b_}.csv").set_index("method") for b_ in (6, 12, 24)}
mc = pd.read_csv(MTD / "mcs_l12.csv").set_index("method")
mt_rows = [[name(m), sg(tc(m, "d_score")), f"{st[12].loc[k, 't']:.2f}", " / ".join("是" if bool(st[b_].loc[k, "superior"]) else "否" for b_ in (6, 12, 24)), "是" if bool(mc.loc[k, "in_R"]) else "否"]
           for m, k in mt_map.items()]
_s12 = st[12]
crit12 = float((_s12[_s12.superior].t.min() + _s12[~_s12.superior].t.max()) / 2)
sections.append(f"""
<h1>八、稳健性与成本</h1>
<h2>盘中成本再贵一点、只算手续费</h2>
{table(["规则", "盘中每笔另加 10bp（四组得分差）", "判定 1", "只算手续费（四组得分差）", "判定 1"], s_rows, cls="small wide", text_cols=1)}
<p class="note">都比同一口径下的基准（滑点只加在盘中成交上，基准不变；只算手续费时基准也只算手续费、不加涨跌停）。数据：第 178b 步 sens_sb.csv、第 179 步 sens.csv（网络没算只算手续费）。</p>
{ul([
 f"盘中每笔另加 10bp：表里 4 条每 30 分钟版的带 {sum(r[2] == '过' for r in s_rows[:4])} 条还过判定 1（第 178b 步判定的 7 条盘中带都不过）：雪球上每 30 分钟检查的好处对盘中成本很敏感（第 178b 步两点插值：多付 0.6–5.1bp 就不过）。只在收盘的带不受影响。",
 f"只算手续费、不加涨跌停：表里 4 条每 30 分钟版的带 {sum(r[4] == '过' for r in s_rows[:4])} 条过判定 1：雪球上每 30 分钟检查的好处不靠涨跌停（跟卖出 call 不同）。",
 "按手取整（每份一手 = 100 股 × 起息时不复权价 ÷ 300 万）：算过的 6 条规则（每日 delta、每 30 分钟调到 delta、WW 收盘 / 每 30 分钟、_v10 集成收盘 / 每 30 分钟）四组得分最多变 0.25bp（第 179 步）。",
])}
<h2>多重检验（第 152c 步，254 个方法，只用 711 只）</h2>
{table(["方法", "得分差（711 合起来）", "t（块长 12）", "StepM 显著（块长 6 / 12 / 24）", "MCS 里（块长 12）"], mt_rows, cls="small wide", text_cols=1)}
<p class="note">t：每份合约的损益按起息月份线性化，Hansen 2005 的 studentized t、平稳自助法块长 12 个月；StepM（Romano–Wolf 2005，5%）块长 12 的临界值约 {crit12:.2f}；MCS（Hansen–Lunde–Nason 2011，10%）。都是比基准。_v6 的每 30 分钟版（第 183 步）没进第 152c 步。</p>
""")

# ───────────────────────── 附录 ─────────────────────────
CR = pd.read_csv(P3 / "final_nn179" / "criteria_ns.csv")
CR = CR[(CR.family == "v10") & (CR.conv == "盘中")]
rngf = lambda s, fmt="{:.2f}": f"{fmt.format(min(s))}–{fmt.format(max(s))}"
ck = CA.groupby("source").max_diff_bp.max()
sections.append(f"""
<h1>附录</h1>
<h2>A. 神经网络的合理性（第 170 步的判据）</h2>
{table(["判据（门槛）", "不交易带 _v10（5 个成员，每 30 分钟）"], [
 ["δ 在带里的天（≥ 50%）", rngf(100 * CR.delta_in_band, "{:.0f}%")],
 ["带宽跟 WW 半宽的秩相关（≥ 0.3）", rngf(CR.rho_half_ww)],
 ["带中点偏离 δ ÷ 半宽（≤ 0.25）", rngf(CR.offset_over_half)],
 ["种子分歧超过一个 WW 半宽的天（≤ 20%）", f"{100 * CR.seed_spread_gt1.iloc[0]:.0f}%"],
 ["全部判据都过的成员", f"{int(CR.reasonable.sum())} / {len(CR)}"],
], cls="small", text_cols=2)}
<p class="note">其余各族（_v2、_v5、_ft、_v6、_v7、_v8r）的判据见研究日志第 170、175、175b、183 步：没有一族全过（中点偏离、种子分歧是主要的问题）。所以网络只作对照（最终方案 11-11 18:59）。</p>
<h2>B. 口径核对</h2>
{ul([
 "本报告的每个来源（第 178b、178c、181、179、183 步和 final/pnl、final/mt152b/pnl）都存了每日 delta 的逐份损益；按第 176 步盘中数组的合约对齐以后逐份比：最大差 " + " / ".join(f"{s} {v:.4f}" for s, v in ck.items()) + "bp。",
 "第 178b、178c、181、179 步和四种方法对比报告在 4 条共同规则（每日 delta、每 30 分钟调到 delta、WW γ1000 收盘 / 每 30 分钟）上逐份差 0（第 179 步口径核对，40 项）。",
 "只在收盘的机器学习族（final/pnl）是第 147–174 步按主口径（只在收盘）存的；它们收盘那一笔的成本、涨跌停、7 天规则跟每 30 分钟的引擎一样（每日 delta 逐份差 0）。",
])}
<h2>C. 网络训练、模拟器跟真实行情的差</h2>
{ul([
 "训练目标都是 Cao 等 2021 的均值 + 1.5 × 标准差，1000 轮、第 200 / 500 / 1000 轮按验证集挑检查点；集成 = 5 个成员在同一状态、同一上一个持仓下的输出取平均。",
 "_v2、_v10 的局部波动模拟器里，对冲者的 vol 整条路径固定在起息日的值；真实回测里每天更新。第 173b 步（_v7）在 vol 每天更新的模拟上重训，只换训练行情对真实合约的得分是 +1.3 / −1.2bp；第 185 步按主口径的 blended HV 每天更新、按 30 分钟规则重训（_v11），正在训，结果出来补进本报告。",
 "模拟器里涨跌停天数约是真实的十分之一，没有跳空、没有波动聚集；盘中价格是布朗桥插的（日内方差份额用 710 只股票 2016–2020 年的 30 分钟线估）。",
])}
<h2>D. 数据、代码在哪</h2>
{table(["内容", "位置"], [
 ["本报告的数据（对齐、比基准、批次、结局、前沿、成本）", "src/final_report30.py → p3/final_report30/"],
 ["图", "report/report30_figs.py → p3/final_report30/figs/；带的形状、示例来自 p3/final_four179/figs/"],
 ["公式带", "src/final_intraday178.py（S178_SPREAD=0）→ p3/final_intraday178b/"],
 ["回归", "src/final_mv178c.py、src/final_mv181.py → p3/final_mv178c/、p3/final_mv181/"],
 ["网络 _v2、_v10（每 30 分钟）", "src/final_nn179.py、src/final_four179.py → p3/final_nn179/、p3/final_four179/"],
 ["网络 _v6（每 30 分钟）", "src/final_v6i183.py → p3/final_v6i183/"],
 ["只在收盘的机器学习族、多重检验", "final/pnl/、final/mt152b/、final/mt152c/"],
 ["研究日志", "docs/第三阶段_研究日志.md"],
], cls="small wide", text_cols=2)}
<h2>参考文献</h2>
{ul([
 "Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. Mathematical Finance 7(3): 307–324（公式据 Zakamouline 2005、Luoma 2010）。",
 "Zakamouline, V. (2005). Optimal hedging of options with transaction costs. EFMA 2005.",
 "Liu, R., Muhle-Karbe, J., Weber, M. H. (2017). Rebalancing with linear and quadratic costs. SIAM Journal on Control and Optimization 55(6): 3533–3563.",
 "Martellini, L., Priaulet, P. (2002). Competing methods for option hedging in the presence of transaction costs. Journal of Derivatives 9(3): 26–38（据 Luoma 2010 转述）。",
 "Hull, J., White, A. (2017). Optimal delta hedging for options. Journal of Banking & Finance 82: 180–190.",
 "Ruf, J., Wang, W. (2022). Hedging with linear regressions and neural networks. Journal of Business & Economic Statistics 40(4): 1442–1454.",
 "Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network. arXiv:2103.01775.",
 "Cao, J., Chen, J., Hull, J., Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. Journal of Financial Data Science 3(1): 10–27.",
 "Buehler, H., Gonon, L., Teichmann, J., Wood, B. (2019). Deep hedging. Quantitative Finance 19(8): 1271–1291.",
 "Dupire, B. (1994). Pricing with a smile. Risk 7(1): 18–20. Stutzer, M. (1996). A simple nonparametric approach to derivative security valuation. Journal of Finance 51(5): 1633–1652.",
 "Bucci, F., Benzaquen, M., Lillo, F., Bouchaud, J.-P. (2019). Crossover from linear to square-root market impact. Physical Review Letters 122: 108302.",
 "Hansen, P. R. (2005). A test for superior predictive ability. JBES 23(4): 365–380. Romano, J., Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. Econometrica 73(4): 1237–1282. Hansen, P. R., Lunde, A., Nason, J. (2011). The model confidence set. Econometrica 79(2): 453–497.",
])}
""")

# ───────────────────────── 排版（同 build_four_report.py；加了总时限） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from html.parser import HTMLParser

sections = [s.replace("−", "-").replace("＂", '"') for s in sections]           # 冬青黑体没有 U+2212
T_LIMIT = 240.0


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


SUBDIR = Path(tempfile.gettempdir()) / "report30_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出个股雪球的对冲，每 30 分钟可以调一次 · 所有方法只跟每日 delta（只在收盘调）比 · 盘中只算手续费 + 冲击，不加价差 · 推荐由带教定"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "0123456789/ +-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace("FREG", "zh-regular.ttf").replace("FBOLD", "zh-bold.ttf")
arch = pymupdf.Archive(str(FIGD))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -36)


def split_blocks(html):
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


tmp = Path(tempfile.gettempdir()) / "report30_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
starts, npage, state = [], 0, {"dev": None, "y": 0.0}
TOP, BOT, X0, X1 = WHERE.y0, WHERE.y1, WHERE.x0, WHERE.x1


def newpage():
    global npage
    if time.time() - T_START > T_LIMIT:
        raise RuntimeError(f"排版超过 {T_LIMIT:.0f} 秒，停下（第 {npage} 页）")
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
final_tmp = Path(tempfile.gettempdir()) / "report30_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB",
      "blocks longer than a page:", tall, f"{time.time() - T_START:.0f}s")

