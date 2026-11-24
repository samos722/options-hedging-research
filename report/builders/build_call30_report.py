"""卖出个股 call 的对冲，"每 30 分钟可以对冲一次"版 PDF（研究日志＂call 每 30 分钟版 PDF 登记＂，11-13 01:13）。只整理已有、核对过的结果，不新算判定。

主口径（最终方案 11-11 19:48、23:48 两条）：开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；盘中成交只算手续费 + 冲击，不加半个价差；冲击按全天成交额和日波动率。
call 的估值、delta 用 BS（用户 11-10 23:47＂call就用bs吧＂，第 172 步改登记）。
数字读：p3/final_intraday178b/（第 178b 步公式带）、p3/final_callb180/（第 180 步回归）、p3/final_calli184/（第 184 步网络每 30 分钟版 + 基准）、p3/final_call172/（第 172 步网络形状）。
图：/Users/yrx/opt/anaconda3/bin/python report/call30_report_figs.py → p3/final_callrep/figs/
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_call30_report（PyMuPDF；Python 3.11 venv；排版代码同 build_four30_report.py，整份最多 240 秒）
"""
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

T_START = time.time()
ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D8, D0, D4, D2 = P3 / "final_intraday178b", P3 / "final_callb180", P3 / "final_calli184", P3 / "final_call172"
FIGD = P3 / "final_callrep" / "figs"
OUTFILE = ROOT / "report" / "exports" / "卖出call对冲_每30分钟.pdf"

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"

G = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份（2021 起）")]
GL = "711 只 1 月起息 / 711 只 7 月起息 / 另外 249 只 1 月起息 / 711 只其余月份（2021 年以后起息）"
GC = "711 只三组合起来"
RS = {"dtype": {"sample": str}}

# ───────────────────────── 数据 ─────────────────────────
J8 = pd.read_csv(D8 / "judge_call.csv").set_index("rule")
U8 = pd.read_csv(D8 / "updown_call.csv").set_index(["rule", "half"])
S8 = pd.read_csv(D8 / "sens_call.csv", **RS).set_index(["variant", "rule", "sample", "kind"]).score
SEL8 = pd.read_csv(D8 / "select_call.csv")
J0 = pd.read_csv(D0 / "judge.csv").set_index("rule")
S0 = pd.concat([pd.read_csv(D0 / f"sens_call172_{s}.csv", **RS) for s in ("real", "fresh")]).set_index(["variant", "rule", "sample", "kind"]).score
T4 = pd.read_csv(D4 / "table.csv", **RS)
SU4 = pd.read_csv(D4 / "summary.csv").set_index("rule")
CF4 = pd.read_csv(D4 / "config.csv").set_index("config")
U4 = pd.read_csv(D4 / "updown.csv", **RS)
CK4 = pd.read_csv(D4 / "check.csv")
SH2 = pd.read_csv(D2 / "shape.csv", **RS)
J2 = pd.read_csv(D2 / "judge.csv").set_index("rule")

BASE, D30, WWC, WWI = "每日 delta", "每 30 分钟调到 delta", "对称 WW 带", "WW γ1000 + 盘中"     # 第 184 步表里的名字（引擎跟第 178b 步逐份一样）


def sg(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = 0.0 if abs(float(v)) < 0.5 * 10 ** -nd else float(v)
    return f"{v:+.{nd}f}"


def sl(s):
    """judge 里"+1.0 +2.0 +3.0 +4.0"这种串 → "+1.0 / +2.0 / +3.0 / +4.0"。"""
    return " / ".join(str(s).split()) if isinstance(s, str) else "—"


def nums(s):
    return [float(x) for x in str(s).split()]


def yn(b):
    return "过" if bool(b) else "不过"


def rng(v, nd=1, pct=False):
    v = [float(x) for x in v]
    f = (lambda x: f"{x:.{nd}f}%") if pct else (lambda x: f"{x:.{nd}f}")
    return f"{f(min(v))}–{f(max(v))}"


def t4(rule, kind=GC, col="score"):
    return float(T4[(T4.rule == rule) & (T4.kind == kind)][col].iloc[0])


def t4w(rule, col):
    """711 只三组的按份数加权平均（成本、成交天数这些合起来那一行没存）。"""
    x = T4[(T4.rule == rule) & (T4["sample"] == "711") & (T4.kind != GC)]
    return float((x[col] * x.n).sum() / x.n.sum())


def sens_d(src, variant, rule):
    """四组得分差，比同一口径下的每日 delta｜收盘（滑点只加在盘中，基准不变；去掉涨跌停、只算手续费时基准也换成同口径）。"""
    S = S8 if src == "178b" else S0
    bv = variant if (variant, "每日 delta｜收盘", G[0][0], G[0][1]) in S.index else "主口径"     # 第 178b 步的滑点那两档没存每日 delta（滑点只加在盘中，基准跟主口径一样）
    assert bv == variant or variant.startswith("滑点"), variant
    Sb = S if bv == variant else S8
    return [S[(variant, rule, s, k)] - Sb[(bv, "每日 delta｜收盘", s, k)] for s, k in G]


def sens_main(rule):
    return [S8[("主口径", rule, s, k)] - S8[("主口径", "每日 delta｜收盘", s, k)] for s, k in G]


def be1020(rule):
    """+10bp 过、+20bp 不过时，在 +10 和 +20bp 之间线性插值的盈亏平衡（四组里最紧的一组）。"""
    d1, d2 = sens_d("178b", "滑点 +10bp", rule), sens_d("178b", "滑点 +20bp", rule)
    return min(10 + 10 * a / (a - b) if b < 0 < a else (np.inf if b >= 0 else 10 * 0) for a, b in zip(d1, d2))


# 第 178b 步的规则：参数怎么来
PRESET8 = {"WW γ1000｜收盘", "WW γ1000｜盘中", "LMKW η1000｜收盘", "LMKW η1000｜盘中"}
CLOSE8 = ["每 2 天｜收盘", "delta 容忍带 H0.02｜收盘", "固定带宽 H0.01｜收盘", "股价容忍带 h0.01｜收盘", "WW γ10000｜收盘", "Zakamouline γ3000｜收盘", "WW γ1000｜收盘", "LMKW η1000｜收盘"]
INTRA8 = ["每 30 分钟调到 delta｜盘中", "delta 容忍带 H0.03｜盘中", "固定带宽 H0.01｜盘中", "股价容忍带 h0.02｜盘中", "WW γ1000｜盘中", "Zakamouline γ100｜盘中", "LMKW η1000｜盘中"]
BANDS_I = INTRA8[1:]
WWI8 = "WW γ1000｜盘中"


def how8(r):
    if r == "每 30 分钟调到 delta｜盘中":
        return "—"
    if r in PRESET8:
        return "事先定" + ("（也是选出）" if bool(J8.loc[r, "selected"]) else "")
    return "早期样本选出"


# 基准
b_n, b_mean, b_sd, b_score, b_cvar = (t4(BASE, col=c) for c in ("n", "mean", "sd", "score", "cvar5"))
d_mean, d_sd, d_score, d_cvar = (t4(D30, col=c) for c in ("mean", "sd", "score", "cvar5"))
w_mean, w_sd, w_score, w_cvar = (t4(WWI, col=c) for c in ("mean", "sd", "score", "cvar5"))
dc = lambda r: float(J8.loc[r, "d_score_711"])
bands_c1 = [r for r in BANDS_I if bool(J8.loc[r, "crit1_score"]) and bool(J8.loc[r, "crit2_direction"])]
intra_useful = [r for r in BANDS_I if bool(J8.loc[r, "intra_useful"])]

# 敏感性（WW、每 30 分钟 delta、回归里最好的两条）
WW_NOLIM, WW_FEE = sens_d("180", "去掉涨跌停", WWI8), sens_d("178b", "只算手续费", WWI8)
D30_NOLIM = sens_d("180", "去掉涨跌停", "每 30 分钟调到 delta｜盘中")
HWW = "B Hull-White + WW 带｜盘中"
HWC = "B Hull-White｜收盘"
HW_NOLIM, HWC_NOLIM = sens_d("180", "去掉涨跌停", HWW), sens_d("180", "去掉涨跌停", HWC)
BE_D30 = be1020("每 30 分钟调到 delta｜盘中")
P10_bands = [min(sens_d("178b", "滑点 +10bp", r)) for r in BANDS_I]
P20_bands = [min(sens_d("178b", "滑点 +20bp", r)) for r in BANDS_I]

# 回归
REG = list(J0.index)
REGB = [r for r in REG if r.startswith("B ")]
best_reg = max(REGB, key=lambda r: float(J0.loc[r, "d_score_711"]))
reg_c1 = sum(bool(J0.loc[r, "crit1"]) and bool(J0.loc[r, "crit2"]) for r in REGB)
RVD = [v for r in REGB if not r.startswith("B Delta-only") for v in nums(J0.loc[r, "vs_delta_same_rule"])]
IVC8 = [float(J8.loc[r, "d_score_711_vs_close"]) for r in BANDS_I]                       # 公式带每 30 分钟 − 收盘（711 合起来）

# 网络
NETS = [f"{k}_cao_s{s}_{g}" for g in ("c2", "c6") for k in ("ffn", "ntb") for s in (0, 1)]
NL = {"ffn": "前馈", "ntb": "不交易带"}
nlab = lambda t: f"{NL[t.split('_')[0]]} _{t.split('_')[-1]} 种子 {t.split('_s')[1][0]}"
od4 = lambda r: nums(SU4.loc[r, "over_delta_pct"])
ntb_c2_i = [f"ntb_cao_s{s}_c2｜盘中" for s in (0, 1)]
ffn_c2_i = [f"ffn_cao_s{s}_c2｜盘中" for s in (0, 1)]
c6_i = [f"{k}_cao_s{s}_c6｜盘中" for k in ("ffn", "ntb") for s in (0, 1)]
cfg_all = bool(CF4.passed.all())
NVC = [v for t in NETS for v in nums(SU4.loc[f"{t}｜盘中", "vs_close_4"])]


def ud4(rule, half):
    """第 184 步：比 WW γ1000｜盘中，上涨 / 下跌合约的均值差，四组。"""
    x = U4[(U4.rule == rule) & (U4.half == half)].set_index(["sample", "kind"]).d_mean
    w = U4[(U4.rule == WWI) & (U4.half == half)].set_index(["sample", "kind"]).d_mean
    return [x.loc[(s, k)] - w.loc[(s, k)] for s, k in G]


def dm_vs_ww(rule):
    x = T4[T4.kind != GC].set_index(["sample", "kind", "rule"])
    return [x.loc[(s, k, rule), "mean"] - x.loc[(s, k, WWI), "mean"] for s, k in G], [-1.5 * (x.loc[(s, k, rule), "sd"] - x.loc[(s, k, WWI), "sd"]) for s, k in G], \
           [x.loc[(s, k, WWI), "cost"] - x.loc[(s, k, rule), "cost"] for s, k in G]


ntb_up = [v for r in ntb_c2_i for v in ud4(r, "上涨")]
ntb_dn = [v for r in ntb_c2_i for v in ud4(r, "下跌")]
ntb_dm = [v for r in ntb_c2_i for v in dm_vs_ww(r)[0]]
ntb_dv = [v for r in ntb_c2_i for v in dm_vs_ww(r)[1]]
ffn_dc = [v for r in ffn_c2_i for v in dm_vs_ww(r)[2]]
sh = SH2.groupby("rule").mean(numeric_only=True)

# 口径核对：第 180 步 vs 第 178b 步（4 条共同规则，两套数据）逐份
ck_rows = []
for s in ("real", "fresh"):
    a = np.load(D8 / f"pnl_call_late_call172_{s}.npz")
    b = np.load(D0 / f"pnl_call172_{s}.npz")
    keys = [k for k in b.files if k in a.files]
    ck_rows.append((s, len(a[keys[0]]), len(keys), max(float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max()) * 1e4 for k in keys)))
c4 = CK4.groupby(["set", "check"], sort=False).max_abs_bp.max()
a1_net = CK4[CK4.check.str.startswith("(a1)") & CK4.rule.str.contains("_c")]
a1_bad = a1_net[a1_net.max_abs_bp > 0.01]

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
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items if x) + "</ul>"


sections = []

# ───────────────────────── 封面 + 要点 ─────────────────────────
reg_best_d = float(J0.loc[best_reg, "d_score_711"])
ntb_d = [float(SU4.loc[r, "d_score_711"]) for r in ntb_c2_i]
ntb_vw = [float(SU4.loc[r, "vs_wwi_711"]) for r in ntb_c2_i]
sections.append(f"""
<h1>卖出个股 call 的对冲，每 30 分钟可以调一次：公式带、回归、神经网络</h1>
<p class="sub">研究日志第 178b、180、184 步（11 月 12–13 日）· 只整理已有结果，不改判定、不改推荐 · 卖出 1 年期平值欧式 call，用标的股票对冲 · 711 只深市个股 + 另外 249 只检验 · 主口径 = 开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；成本 = 手续费（买万 2 / 卖万 7）+ 冲击（Y = 0.2，按全天成交额），盘中不加半个价差；涨跌停价不能交易 · 估值、delta 用 BS · 推荐由带教定</p>
<div class="lead"><b>一句话</b>：同一批 2021 年以后的真实合约、同一个损益函数，比＂每天收盘调到 BS delta＂（711 只三组合起来）：WW 带每 30 分钟版 {sg(dc(WWI8))}bp，每 30 分钟都调到 delta {sg(dc('每 30 分钟调到 delta｜盘中'))}bp，回归里最高的 {best_reg[2:]} {sg(reg_best_d)}bp，不交易带网络 _c2 {sg(ntb_d[0])} / {sg(ntb_d[1])}bp（两个种子）。每 30 分钟版全部过判定。但好处分成两块，要分开看：<b>盘中检查</b>本身（公式带每 30 分钟版比自己的收盘版 {sg(min(IVC8))} 到 {sg(max(IVC8))}bp，711 合起来）几乎全部来自＂收盘涨停买不进、盘中涨停前买得进＂，去掉涨跌停限制，WW 带每 30 分钟版只剩 {sl(' '.join(f'{v:+.1f}' for v in WW_NOLIM))}；<b>回归、网络比 WW 带多出来的</b>那部分来自比 delta 多拿 1%–2% 股票（网络 _c6 多拿 7%–11%），涨的合约多赚、跌的合约少赚，按＂不押方向＂不当成对冲变好。</div>
<h2>要点</h2>
{ul([
 f"<b>口径</b>：最终方案 11-11 19:48（每 30 分钟可以对冲一次）、23:48（盘中只算手续费 + 冲击，不加半个价差，冲击按全天成交额）两条，同雪球；call 的估值、delta 用 BS（用户 11-10＂call就用bs吧＂）。三个来源（第 178b、180、184 步）在共同的 4 条规则上逐份损益完全一样（第 8 章）。",
 f"<b>基准</b>（第 2 章）：每天收盘调到 BS delta，711 只三组合起来每份损益均值 {b_mean:+.1f}bp、标准差 {b_sd:.0f}bp，得分 {b_score:.1f}bp；每 30 分钟都调到 delta 得分差 {sg(d_score - b_score)}bp。",
 f"<b>公式带</b>（第 3 章，第 178b 步）：只在收盘调的带比基准只差 {sg(min(dc(r) for r in CLOSE8[1:]))} 到 {sg(max(dc(r) for r in CLOSE8[1:]))}bp（每 2 天 {sg(dc('每 2 天｜收盘'))}）；每 30 分钟版 {sg(min(dc(r) for r in BANDS_I))} 到 {sg(max(dc(r) for r in BANDS_I))}bp，{len(bands_c1)} / {len(BANDS_I)} 条判定的带过判定 1、2。WW γ1000（事先定）每 30 分钟版 {sg(dc(WWI8))}，比它的收盘版高 {sg(float(J8.loc[WWI8, 'd_score_711_vs_close']))}。",
 f"<b>好处从哪来</b>（第 4 章）：WW 带每 30 分钟版的均值差 {sl(J8.loc[WWI8, 'd_mean'])}、标准差小 {sl(' '.join(f'{-v:.0f}' for v in nums(J8.loc[WWI8, 'd_sd'])))}、最差 5% 好 {sl(' '.join(f'{v:+.0f}' for v in nums(J8.loc[WWI8, 'd_cvar5'])))}。去掉涨跌停限制以后不过判定 1（{sl(' '.join(f'{v:+.1f}' for v in WW_NOLIM))}），只算手续费也一样（{sl(' '.join(f'{v:+.1f}' for v in WW_FEE))}）：卖出 call 涨得多时要加仓，收盘涨停买不进，盘中在涨停前买进就补上了。",
 f"<b>回归</b>（第 5 章，第 180 步，Ruf–Wang 2022 的 5 个）：5 个回归 × 4 个版本共 {len(REGB)} 条，{reg_c1} 条过判定 1、2；最高的 {best_reg[2:]} {sg(reg_best_d)}bp。回归的目标比 BS delta 多拿 1.3%–1.8% 股票（Delta-only 0.2%），换目标的好处（Delta-only 以外）{min(RVD):+.0f} 到 {max(RVD):+.0f}bp，几乎都在上涨的合约上；第 180 步的读法是不推荐，多拿算不算方向待用户、带教定。",
 f"<b>神经网络</b>（第 6 章，第 172 步训练、第 184 步放到每 30 分钟）：8 个网络两个频率都过判定（配置 {int(CF4.passed.sum())} / {len(CF4)} 个过）。比 WW 带每 30 分钟版：不交易带 _c2 {sg(ntb_vw[0])} / {sg(ntb_vw[1])}bp，前馈 _c2 {sg(float(SU4.loc[ffn_c2_i[0], 'vs_wwi_711']))} / {sg(float(SU4.loc[ffn_c2_i[1], 'vs_wwi_711']))}，_c6 +{min(float(SU4.loc[r, 'vs_wwi_711']) for r in c6_i):.0f} 到 +{max(float(SU4.loc[r, 'vs_wwi_711']) for r in c6_i):.0f}。_c2 比 δ 多拿 {rng([v for r in ntb_c2_i + ffn_c2_i for v in od4(r)])}%、_c6 多拿 {rng([v for r in c6_i for v in od4(r)])}%：按第 172 步的读法都不当成网络学到了更好的对冲。",
 f"<b>敏感性</b>（第 7 章）：盘中每笔另加 10bp、20bp，判定的 {len(BANDS_I)} 条盘中带四组最差的一组仍有 {min(P20_bands):+.0f}bp（加 20bp），都过判定 1；这一点跟雪球（带的盘中版多付 0.6–5.1bp 就不过）不一样。每 30 分钟都调到 delta 加 20bp 不过。",
 "<b>没做的</b>：call 没进多重检验（第 152c 步只放了雪球）；网络没算盘中加 10bp / 20bp；按手取整没算。",
])}
<p class="note">数字出处：研究日志第 172、176、178b、180、184 步；本报告只读这些步存下的结果（p3/final_intraday178b/、final_callb180/、final_calli184/、final_call172/），图在 report/call30_report_figs.py。AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 1 设定 ─────────────────────────
n4 = [int(T4[(T4.rule == BASE) & (T4["sample"] == s) & (T4.kind == k)].n.iloc[0]) for s, k in G]
sections.append(f"""
<h1>1 设定</h1>
{table(["项目", "设定", "出处"], [
 ["产品", "卖出 1 年期（252 个交易日）平值欧式 call，K = 起息价；到期按 max(S/S0 − 1, 0) 结算，当天起目标 = 0、平掉对冲（最多再留 7 天平仓）；不续作", "第 172 步登记（同雪球的结束规则）"],
 ["估值、delta、gamma", "BS 解析式，vol = 加权历史波动（blended HV），每天更新", "用户 11-10 23:47＂call就用bs吧＂（第 172 步改登记）"],
 ["检查点", "开盘价，10:00、10:30、11:00、11:30、13:30、14:00、14:30 这 7 根 30 分钟线的收盘价，再加收盘，一天 9 次", "最终方案 11-11 19:48"],
 ["盘中用的状态", "价格用盘中价；剩余期限、vol 等用昨天收盘的（盘中查表只用昨天收盘的状态加盘中价格）", "第 176、178 步"],
 ["成本", "手续费买万 2 / 卖万 7 + 冲击 Y = 0.2（Bucci 等 2019 的式子，按全天 20 日平均成交额、当天日波动率）；盘中不加半个价差", "带教 11-01；最终方案 11-11 23:48（用户＂你不要考虑什么价差了＂，冲击选＂Whole day＂）"],
 ["涨跌停", "盘中价在涨停价买不进、在跌停价卖不出；收盘涨停不能买、跌停不能卖", "带教 11-01"],
 ["其他", "持仓上限 2 倍名义本金；最多 7 天不调（检查点上有成交就算调过）；连续持仓（没按手取整）", "带教；第 73、147 步"],
], cls="small wide", text_cols=3)}
<h2>1.1 怎么比</h2>
{ul([
 f"样本：2021 年以后起息、没参与任何训练和选参数的真实合约，四组：{GL}，份数 {' / '.join(f'{v:,}' for v in n4)}；＂711 只三组合起来＂= 711 只的三组，共 {int(b_n):,} 份。股票和起息日跟雪球四组一样。",
 "得分 = 每份合约损益的均值 − 1.5 × 标准差（bp / 份，Cao 等 2021 的 c = 1.5）；＂得分差＂= 方法 − 每天收盘调到 BS delta（下面叫＂基准＂），正的更好。",
 "判定 1：四组得分都比基准高；判定 2：四组的方向斜率（每份合约损益对股价自身对数涨跌的回归斜率）绝对值都不比基准大（第 147 步登记）。网络两个种子都过才算这个配置过。",
 "判定 2 在 call 上分不出＂降低方向暴露＂和＂押多＂：卖出 call 的基准斜率本来就很负（涨得多的合约亏得多），任何多拿股票的规则都会让 |斜率| 变小（第 172 步）。所以下面另报＂比 delta 多拿多少股票＂和＂上涨 / 下跌的合约分开＂。",
])}
""")

# ───────────────────────── 2 基准 ─────────────────────────
sections.append(f"""
<h1>2 基准：每天收盘调到 BS delta</h1>
{table(["711 只三组合起来", "只在收盘调（基准）", "每 30 分钟都调到 delta", "WW 带 γ1000（每 30 分钟）"], [
 ["份数", f"{int(b_n):,}", f"{int(t4(D30, col='n')):,}", f"{int(t4(WWI, col='n')):,}"],
 ["每份损益的均值", f"{b_mean:+.1f}bp", f"{d_mean:+.1f}bp", f"{w_mean:+.1f}bp"],
 ["标准差", f"{b_sd:.0f}bp", f"{d_sd:.0f}bp", f"{w_sd:.0f}bp"],
 ["得分（均值 − 1.5 × 标准差）", f"{b_score:.1f}bp", f"{d_score:.1f}bp", f"{w_score:.1f}bp"],
 ["最差 5% 的平均", f"{b_cvar:.0f}bp", f"{d_cvar:.0f}bp", f"{w_cvar:.0f}bp"],
 ["成本（手续费 + 冲击）", f"{t4w(BASE, 'cost'):.1f}bp（{t4w(BASE, 'fee'):.1f} + {t4w(BASE, 'imp'):.1f}）", f"{t4w(D30, 'cost'):.1f}bp（{t4w(D30, 'fee'):.1f} + {t4w(D30, 'imp'):.1f}）", f"{t4w(WWI, 'cost'):.1f}bp（{t4w(WWI, 'fee'):.1f} + {t4w(WWI, 'imp'):.1f}）"],
 ["有成交的天 / 份", f"{t4w(BASE, 'trade_days'):.0f}", f"{t4w(D30, 'trade_days'):.0f}（盘中 {t4w(D30, 'intra_days'):.0f}）", f"{t4w(WWI, 'trade_days'):.0f}（盘中 {t4w(WWI, 'intra_days'):.0f}）"],
], cls="small", text_cols=1)}
<p class="note">数据：第 184 步同一个引擎现算的对照（p3/final_calli184/table.csv；跟第 178b 步逐份一样，第 8 章）。成本、成交天数是 711 只三组按份数加权。</p>
<p>标准差远大于均值：卖出 call 的风险主要在大涨的合约上（gamma 损失集中在上涨路径）。每 30 分钟都调到 delta，标准差降 {b_sd - d_sd:.0f}bp、最差 5% 好 {d_cvar - b_cvar:.0f}bp，成本多 {t4w(D30, 'cost') - t4w(BASE, 'cost'):.0f}bp，得分差 {sg(d_score - b_score)}bp。跟雪球（每 30 分钟都调反而 −10.4bp）相反。</p>
""")

# ───────────────────────── 3 公式带 ─────────────────────────
rows3 = []
for r in CLOSE8 + INTRA8:
    rows3.append([r, how8(r), sl(J8.loc[r, "d_score"]), sg(dc(r)), yn(J8.loc[r, "crit1_score"]), yn(J8.loc[r, "crit2_direction"]),
                  sl(J8.loc[r, "vs_close"]) if isinstance(J8.loc[r, "vs_close"], str) else "—"])
sections.append(f"""
<h1>3 公式带（第 178b 步）</h1>
<p>六族规则（每 N 天、delta 容忍带、固定带宽、股价容忍带、WW 带、Zakamouline 带）的参数在 2016–2020 年早期样本上按得分选（第 151b 步的做法，收盘版、每 30 分钟版分开选）；WW γ1000、LMKW η1000 是事先定的对照。带的中心都是 BS delta。</p>
{table(["规则", "参数", "四组得分差（比基准）", "711 合起来", "判定 1", "判定 2", "每 30 分钟 − 收盘（四组）"], rows3, cls="small wide", text_cols=2,
       hl=lambda i, r: "hl" if r[0] == WWI8 else "")}
<p class="note">四组顺序：{GL}；bp / 份。"每 30 分钟 − 收盘"= 同一条规则的每 30 分钟版减它自己的收盘版（同族同参数）。数据：p3/final_intraday178b/judge_call.csv、select_call.csv。第 178b 步 46 条盘中版里 {int(pd.read_csv(D8 / 'intra_vs_close_call.csv').useful.sum())} 条比自己的收盘版四组都好。</p>
{fig("combined.png", 700, "图 3.1 711 只三组合起来的得分差（比基准），每种方法只在收盘调和每 30 分钟可以调各一条。回归、网络见第 5、6 章；它们比 WW 带多出来的部分来自多拿股票。")}
""")

# ───────────────────────── 4 好处从哪来 ─────────────────────────
up_w, dn_w = float(U8.loc[(WWI8, "上涨"), "d_mean"]), float(U8.loc[(WWI8, "下跌"), "d_mean"])
up_d, dn_d = float(U8.loc[("每 30 分钟调到 delta｜盘中", "上涨"), "d_mean"]), float(U8.loc[("每 30 分钟调到 delta｜盘中", "下跌"), "d_mean"])
nup, ndn = int(U8.loc[(WWI8, "上涨"), "n"]), int(U8.loc[(WWI8, "下跌"), "n"])
rows4 = []
for lab, r in (("WW 带 γ1000（每 30 分钟）", WWI8), ("每 30 分钟都调到 delta", "每 30 分钟调到 delta｜盘中")):
    rows4.append([lab, sl(J8.loc[r, "d_mean"]), sl(' '.join(f'{-v:.0f}' for v in nums(J8.loc[r, 'd_sd']))), sl(J8.loc[r, "d_cvar5"]), sl(J8.loc[r, "cost"])])
sections.append(f"""
<h1>4 好处从哪来：涨停前买进</h1>
{table(["规则", "均值差", "标准差小了", "最差 5% 差", "成本（四组）"], rows4, cls="small wide", text_cols=1)}
<p class="note">比基准，四组顺序同上，bp / 份。基准的成本 {sl(' '.join(f'{v:.1f}' for v in [float(T4[(T4.rule == BASE) & (T4['sample'] == s) & (T4.kind == k)].cost.iloc[0]) for s, k in G]))}bp。</p>
{fig("sens.png", 760, "图 4.1 两条每 30 分钟规则在不同口径下的四组得分差，都比同一口径下的基准（去掉涨跌停、只算手续费时基准也按同一口径重算；滑点只加在盘中每笔上，基准不变）。数据：第 180 步 sens_*.csv（同一个引擎），主口径读第 178b 步。")}
{ul([
 f"<b>去掉涨跌停限制</b>：WW 带每 30 分钟版只剩 {sl(' '.join(f'{v:+.1f}' for v in WW_NOLIM))}（不过判定 1），每 30 分钟都调到 delta {sl(' '.join(f'{v:+.1f}' for v in D30_NOLIM))}。只算手续费（去掉冲击和涨跌停）也一样：WW {sl(' '.join(f'{v:+.1f}' for v in WW_FEE))}。所以盘中检查在 call 上的好处靠的是：卖出 call 在大涨时要加仓，收盘涨停买不进（基准吃这个亏），盘中在涨停前就买进了。第 176 步（当时盘中还加半个价差）估的是找回＂收盘涨停买不进＂那部分代价的 40%–50%。",
 f"<b>涨跌拆开</b>（711 只三组合起来，按存续期内股价自己涨了还是跌了，上涨 {nup:,} 份、下跌 {ndn:,} 份，均值差比基准）：WW 带每 30 分钟版 上涨 {sg(up_w)}、下跌 {sg(dn_w)}；每 30 分钟都调到 delta 上涨 {sg(up_d)}、下跌 {sg(dn_d)}。好处在上涨的合约上，下跌的合约不差（WW）：这是补上了买不进的那一笔，不是多拿了股票（WW 带每 30 分钟版的持仓比 delta 平均多 {rng([float(T4[(T4.rule == WWI) & (T4['sample'] == s_) & (T4.kind == k_)].over_delta_pct.iloc[0]) for s_, k_ in G], 2)}%）。",
 "这块好处是真的执行差别，但有两个前提：盘中真能在涨停前成交（这里用的是 30 分钟线的收盘价）；盘中每笔的冲击按全天成交额算（拆成几笔会少算冲击，第 9 章局限）。",
])}
""")

# ───────────────────────── 5 回归 ─────────────────────────
rows5 = []
for r in REG:
    rows5.append([r, sl(J0.loc[r, "d_score"]), sg(float(J0.loc[r, "d_score_711"])), f"{yn(J0.loc[r, 'crit1'])} / {yn(J0.loc[r, 'crit2'])}",
                  sl(J0.loc[r, "vs_delta_same_rule"]) if isinstance(J0.loc[r, "vs_delta_same_rule"], str) else "—",
                  f"{float(J0.loc[r, 'd_mean_上涨']):+.1f} / {float(J0.loc[r, 'd_mean_下跌']):+.1f}"])
sections.append(f"""
<h1>5 回归：Ruf–Wang 2022 的 5 个（第 180 步）</h1>
<p>按 Ruf–Wang 2022（Hull–White 2017 的推广）把对冲比例对 BS 敏感度做回归（Delta-only、Delta-Vega-Vanna、Delta-Vega-Gamma-Vanna、Hull–White、放宽的 Hull–White），36 个月滚动窗口拟合、下 1 个月用；每个做 4 个版本：只在收盘调到目标、每 30 分钟调到目标、目标 + WW 带（收盘 / 每 30 分钟）。</p>
{table(["规则", "四组得分差（比基准）", "711 合起来", "判定 1 / 2", "目标换回 delta 的差（同频率、同带）", "上涨 / 下跌的合约均值差"], rows5, cls="small wide", text_cols=1,
       hl=lambda i, r: "hl" if r[0] == best_reg else "")}
<p class="note">数据：p3/final_callb180/judge.csv。＂上涨 / 下跌＂= 711 只三组合起来按存续期股价涨跌分开，比基准的均值差（bp / 份）。</p>
<div class="key"><b>读法</b>（第 180 步登记、结果）：{ul([
 "回归的目标比 BS delta 多拿股票（存续日平均，名义本金）：Delta-only 0.2%，Delta-Vega-Vanna 1.3%，Delta-Vega-Gamma-Vanna、Hull–White、放宽的 1.7%–1.8%；Hull–White 的 1% / 99% 分位是 −0.3% / +4.0%（研究日志第 180 步）。多拿得越多，换目标的好处越大。",
 f"好处几乎都在上涨的合约上：Hull–White｜收盘 上涨 {float(J0.loc[HWC, 'd_mean_上涨']):+.1f}、下跌 {float(J0.loc[HWC, 'd_mean_下跌']):+.1f}；Hull–White + WW 带｜盘中 上涨 {float(J0.loc[HWW, 'd_mean_上涨']):+.1f}、下跌 {float(J0.loc[HWW, 'd_mean_下跌']):+.1f}（WW 带每 30 分钟版 上涨 {sg(up_w)}、下跌 {sg(dn_w)}）。去掉涨跌停以后回归的好处还在（Hull–White｜收盘 {sl(' '.join(f'{v:+.1f}' for v in HWC_NOLIM))}），它靠的是多拿的股票，不是涨停。",
 "为什么多拿（第 180 步看了结果以后查的）：2021 年以后估值用的 vol 跟着股价涨（日变化对当天涨跌的斜率 +0.046，相关 0.15），call 涨得比 BS delta 说的多，最小方差 delta 就比 BS delta 大。这跟美股＂涨时隐含波动下降＂相反。",
 "按登记的读法：赢主要来自上涨的合约，多拿的仓位是正的，跟第 172 步网络 _c2 是同一件事，按＂不押方向＂不推荐。跟网络不一样的是：回归的多拿有文献的理由（Hull–White 的最小方差 delta），原因查得到。用户 11-07 排除的是＂常数多对冲＂；这里的多拿不是常数，但大部分日子都在 +1%–4%。算不算方向，<b>待用户、带教定</b>。",
])}</div>
""")

# ───────────────────────── 6 网络 ─────────────────────────
rows6 = []
for t in NETS:
    for conv in ("收盘", "盘中"):
        r = f"{t}｜{conv}"
        rows6.append([f"{nlab(t)}｜{'只在收盘' if conv == '收盘' else '每 30 分钟'}", sl(SU4.loc[r, "d_score_4"]), sg(float(SU4.loc[r, "d_score_711"])),
                      sl(SU4.loc[r, "vs_wwi_4"]), sg(float(SU4.loc[r, "vs_wwi_711"])), rng(od4(r)), f"{yn(SU4.loc[r, 'crit1'])} / {yn(SU4.loc[r, 'crit2'])}"])
shrow = lambda t, c: float(sh.loc[t, c])
sections.append(f"""
<h1>6 神经网络（第 172 步训练，第 184 步放到每 30 分钟）</h1>
<p>同雪球最终设定里的那套网络、损益函数和判定，原样搬到 call 上（第 172 步）：Imaki 等 2021 官方代码的前馈网络（ffn）和不交易带网络（ntb），输入 3 个（ln(S/S0)、剩余期限、vol），训练目标 Cao 等 2021（均值 + 1.5 × 标准差），1000 轮按验证集挑检查点；训练集两套：_c2 = 常数波动的几何布朗运动（模拟器里 BS delta 就是方差最小的对冲），_c6 = 分块重抽样的真实行情 + Stutzer 权重（去漂移）。网络是按＂每天收盘调一次＂训的；第 184 步不重训，放到每 30 分钟的检查点上（盘中输入 = 盘中价的 ln(S/S0) + 昨天收盘的期限、vol）。</p>
{table(["网络", "四组得分差（比基准）", "711 合起来", "比 WW 带每 30 分钟版（四组）", "711 合起来", "比 δ 多拿（名义本金 %）", "判定 1 / 2"], rows6, cls="small wide", text_cols=1)}
<p class="note">数据：p3/final_calli184/summary.csv（table.csv、judge.csv、config.csv）。按配置（两个种子都过）：{', '.join(f"{c} {'过' if bool(CF4.loc[c, 'passed']) else '不过'}" for c in CF4.index)}。WW 带每 30 分钟版比基准 {sl(SU4.loc[WWI, 'd_score_4'])}（711 合起来 {sg(float(SU4.loc[WWI, 'd_score_711']))}）。</p>
<div class="key"><b>读法</b>（第 172、184 步登记）：{ul([
 f"<b>_c2 不交易带</b>每 30 分钟版比 WW 带四组都高，但均值差只有 {min(ntb_dm):+.1f} 到 {max(ntb_dm):+.1f}，好处在标准差（−1.5 × 标准差差 {min(ntb_dv):+.1f} 到 {max(ntb_dv):+.1f}）；上涨的合约比 WW 多赚 {min(ntb_up):+.1f} 到 {max(ntb_up):+.1f}，下跌的合约少 {max(ntb_dn):+.1f} 到 {min(ntb_dn):+.1f}。它的带中心在 δ 上方约 {rng([shrow(t, 'offset_over_half_med') for t in ('ntb_cao_s0_c2', 'ntb_cao_s1_c2')])} 个半宽，δ 在带里的天只有 {rng([100 * shrow(t, 'delta_in_band') for t in ('ntb_cao_s0_c2', 'ntb_cao_s1_c2')], 0)}%（第 172 步形状）：学到的是＂比 δ 多拿约 1% 股票、几乎不随状态变＂，接近用户 11-07 排除的＂常数多对冲＂，跟回归的多拿是同一个方向。不当成网络学到了更好的对冲。",
 f"<b>_c2 前馈</b>每个检查点都调到自己的输出，成本比 WW 多 {min(-v for v in ffn_dc):.0f}–{max(-v for v in ffn_dc):.0f}bp，跟 WW 打平；学出来的 delta 比 δ 平均高 {rng([shrow(t, 'dev_mean') for t in ('ffn_cao_s0_c2', 'ffn_cao_s1_c2')], 3)}，接近常数。",
 f"<b>_c6</b>（真实行情训）多拿 {rng([v for r in c6_i for v in od4(r)])}% 股票，涨的合约多赚几百 bp，是方向，不推荐（第 172 步）。",
 f"盘中检查对网络的好处跟对 WW 带差不多大（每 30 分钟版比自己的收盘版四组 {min(NVC):+.0f} 到 {max(NVC):+.0f}bp；WW 带 {min(nums(J8.loc[WWI8, 'vs_close'])):+.0f} 到 {max(nums(J8.loc[WWI8, 'vs_close'])):+.0f}），同样来自涨停前买进。",
 "对照，不进推荐、不进多重检验。",
])}</div>
""")

# ───────────────────────── 7 敏感性 ─────────────────────────
rows7 = []
for r in BANDS_I + ["每 30 分钟调到 delta｜盘中"]:
    p10, p20 = sens_d("178b", "滑点 +10bp", r), sens_d("178b", "滑点 +20bp", r)
    rows7.append([r, sl(' '.join(f'{v:+.1f}' for v in sens_main(r))), sl(' '.join(f'{v:+.1f}' for v in p10)), yn(min(p10) > 0), sl(' '.join(f'{v:+.1f}' for v in p20)), yn(min(p20) > 0)])
for r in (HWW, "B Relaxed Hull-White + WW 带｜盘中", "B Delta-only + WW 带｜盘中"):
    p10, p20 = sens_d("180", "滑点 +10bp", r), sens_d("180", "滑点 +20bp", r)
    rows7.append([r, sl(J0.loc[r, "d_score"]), sl(' '.join(f'{v:+.1f}' for v in p10)), yn(min(p10) > 0), sl(' '.join(f'{v:+.1f}' for v in p20)), yn(min(p20) > 0)])
sections.append(f"""
<h1>7 敏感性：盘中成本再贵一点</h1>
<p>主口径里盘中每笔只算手续费 + 冲击。下面把盘中每笔的成本另加 10bp、20bp（只加在盘中成交上，收盘那一笔不变），看判定 1 还过不过。</p>
{table(["规则（每 30 分钟版）", "主口径（四组）", "盘中 +10bp", "判定 1", "盘中 +20bp", "判定 1"], rows7, cls="small wide", text_cols=1)}
<p class="note">比基准（滑点不碰收盘那一笔，基准不变），bp / 份，四组顺序同上。数据：第 178b 步 sens_call.csv（公式带），第 180 步 sens_*.csv（回归）。网络没算这两档。</p>
{ul([
 f"判定的 {len(BANDS_I)} 条盘中带加 20bp 仍都过（四组最差的一组 {min(P20_bands):+.1f}bp）；每 30 分钟都调到 delta 成交最多，加 20bp 不过。",
 f"带的盈亏平衡在 20bp 以上（算过的最高一档仍过，没有往外推）；每 30 分钟调到 delta 在 +10 和 +20bp 之间插值约 {BE_D30:.0f}bp（四组里最紧的一组）。雪球上带的盘中版多付 0.6–5.1bp 就不过（第 178b 步两点插值）：call 的盘中好处大得多，对盘中成本不敏感得多。",
])}
""")

# ───────────────────────── 8 口径核对 ─────────────────────────
rows8 = [[f"第 180 步 vs 第 178b 步（{s}）", "每日 delta｜收盘、每 30 分钟调到 delta、WW γ1000｜收盘 / 盘中", f"{n:,}", str(k), f"{m:.4f}"] for s, n, k, m in ck_rows]
for s in ("call172_real", "call172_fresh"):
    rows8.append([f"第 184 步 vs 第 178b 步（{s.split('_')[1]}）", "同上 4 条", f"{int(CK4[(CK4.set == s) & CK4.check.str.startswith('(a2)')].n.max()):,}", "4", f"{c4[(s, '(a2) vs 第 178b 步')]:.4f}"])
for s in ("call172_real", "call172_fresh"):
    x = a1_net[a1_net.set == s]
    rows8.append([f"第 184 步收盘版 vs 第 172 步（{s.split('_')[1]}）", "8 个网络、每日 delta、对称 WW 带", f"{int(x.n.max()):,}", "10",
                  f"{x[x.max_abs_bp <= 0.01].max_abs_bp.max():.4f}" + (f"（另 1 个网络 2 份 {x.max_abs_bp.max():.1f}bp，见下）" if (x.max_abs_bp > 0.01).any() else "")])
sections.append(f"""
<h1>8 口径核对</h1>
<p>每个来源都存了几条同样的规则，逐份比损益。逐份一样就说明检查点、成本（冲击按全天成交额、不加价差）、涨跌停、7 天规则都一样。</p>
{table(["来源", "比的规则", "份数", "规则数", "最大差（bp）"], rows8, cls="small wide", text_cols=2)}
{ul([
 "第 184 步用的是雪球网络的引擎（final_nn179.pnl，结束日输入改正后）：让网络永远输出 δ，走网络那条路径，跟＂每 30 分钟调到 delta＂逐份差 0；到期以后的平仓期没有盘中交易；网络在盘中检查点上实际收到的 3 个输入跟手算的最大差 3.6e-7（独立核对截获，约 60 万个检查点）。",
 f"例外：不交易带 _c6 种子 0 的收盘版在 fresh 上有 2 份差 {a1_bad.max_abs_bp.max():.1f}bp 和 1.5bp（平均差 0.0006bp）：批大小不同的 float32 舍入让持仓在带边上挪了 1–2 个精度，引擎用＂成交量恰好为 0＂判断当天有没有成交，7 天规则因此换了日子。单独算这两份时跟第 172 步一样，不是接线错（研究日志第 184 步）。",
 "第 178b 步的收盘版跟第 178 步、第 172 步逐份一样；第 180 步的每日 delta 跟第 172 步一样（研究日志）。",
])}
""")

# ───────────────────────── 9 结论 ─────────────────────────
sections.append(f"""
<h1>9 结论和局限</h1>
{ul([
 f"<b>每 30 分钟检查对 call 很有用</b>：公式带每 30 分钟版比基准 {sg(min(dc(r) for r in BANDS_I))} 到 {sg(max(dc(r) for r in BANDS_I))}bp，判定的带都过判定 1、2，加 20bp 的盘中成本也还过。好处来自＂收盘涨停买不进、盘中涨停前买得进＂，去掉涨跌停限制就没了。",
 f"<b>回归、网络比 WW 带高出来的部分</b>来自比 delta 多拿股票：回归 1.3%–1.8%（有 Hull–White 的理由，A 股 vol 跟着股价涨），网络 _c2 约 1%（接近常数），_c6 7%–11%。涨的合约多赚、跌的合约少赚。按＂不押方向＂都不当成对冲变好；回归那一条算不算方向待用户、带教定。",
 "<b>跟雪球不一样</b>：雪球上每 30 分钟版只好十几 bp、盘中每笔多付 0.6–5.1bp 就不过；call 上好几百 bp、加 20bp 仍过。原因是卖出 call 的风险集中在大涨，涨停买不进的代价大。",
 "<b>推荐</b>：本报告只描述，不改判定、不改推荐；call 的推荐由带教定。",
])}
<h2>局限</h2>
{ul([
 "盘中每笔的冲击按全天成交额算（一根 30 分钟线面对的流动性更小），这是用户 11-11 23:48 定的口径；冲击是凸的，同一天拆成几笔会少算。盘中价格用 30 分钟线的收盘价，没有排队、没有盘口，涨停前那一刻能不能成交是假设。",
 "估值、delta 用 BS 加历史波动（用户定的），没有期权市场价；只有存续的股票；冲击模型没用 A 股数据校准（Y = 0.2 取文献下端）。",
 "判定 2 在 call 上分不出＂降低方向暴露＂和＂押多＂，所以另报了多拿的股票和涨跌拆开。",
 "call 没做多重检验（第 152c 步只放了雪球）；网络没算盘中加 10bp / 20bp；按手取整没算。网络是按＂每天收盘调一次＂训的，第 184 步只是放到盘中检查点上评价，没按 30 分钟规则重训。",
 "主结果都是连续持仓；最终方案第三节写的＂按手取整＂只在雪球上作过敏感性（每条规则最多变 0.25bp）。",
])}
""")

# ───────────────────────── 附录 ─────────────────────────
sections.append(f"""
<h1>附录 数据、代码在哪</h1>
{table(["内容", "位置"], [
 ["公式带的 30 分钟引擎、选参数、判定、敏感性", "src/final_intraday178.py（S178_SPREAD=0）→ p3/final_intraday178b/（judge_call.csv、table_call_late.csv、select_call.csv、intra_vs_close_call.csv、updown_call.csv、sens_call.csv）"],
 ["5 个回归", "src/final_callb180.py → p3/final_callb180/（judge.csv、table_*.csv、sens_*.csv）"],
 ["8 个网络的训练、只在收盘的评价、形状", "src/final_call172.py → p3/final_call172/（judge.csv、shape.csv、检查点）"],
 ["8 个网络的每 30 分钟版、本报告的基准", "src/final_calli184.py → p3/final_calli184/（table.csv、judge.csv、summary.csv、config.csv、updown.csv、check.csv）"],
 ["盘中价格（真实）", "src/final_intraday176.py → p3/final_intraday176/（intra_call172_*.npz）"],
 ["本报告", "report/call30_report_figs.py（图）、report/build_call30_report.py（排版）"],
 ["研究日志", "docs/第三阶段_研究日志.md 第 172、176、178b、180、184 步，＂call 每 30 分钟版 PDF 登记＂"],
], cls="small wide", text_cols=2)}
<h2>参考文献</h2>
{ul([
 "Black, F., Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy 81(3): 637–654.",
 "Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. Mathematical Finance 7(3): 307–324（没读到原文，公式据 Zakamouline 2005、Luoma 2010）。",
 "Zakamouline, V. (2005). Optimal hedging of options with transaction costs. EFMA 2005 会议论文。",
 "Liu, R., Muhle-Karbe, J., Weber, M. H. (2017). Rebalancing with linear and quadratic costs. SIAM Journal on Control and Optimization 55(6): 3533–3563.",
 "Hull, J., White, A. (2017). Optimal delta hedging for options. Journal of Banking & Finance 82: 180–190.",
 "Ruf, J., Wang, W. (2022). Hedging with linear regressions and neural networks. Journal of Business & Economic Statistics 40(4): 1442–1454.",
 "Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.",
 "Cao, J., Chen, J., Hull, J., Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. Journal of Financial Data Science 3(1): 10–27.",
 "Bucci, F., Benzaquen, M., Lillo, F., Bouchaud, J.-P. (2019). Crossover from linear to square-root market impact. Physical Review Letters 122: 108302.",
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


SUBDIR = Path(tempfile.gettempdir()) / "call30_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出个股 call 的对冲，每 30 分钟可以调一次（第 178b、180、184 步）· 盘中只算手续费 + 冲击，不加价差 · BS 估值 · 只描述、推荐由带教定"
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


tmp = Path(tempfile.gettempdir()) / "call30_report_tmp.pdf"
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
final_tmp = Path(tempfile.gettempdir()) / "call30_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB",
      "blocks longer than a page:", tall, f"{time.time() - T_START:.0f}s")

