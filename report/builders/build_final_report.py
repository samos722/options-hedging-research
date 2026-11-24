"""卖出雪球的对冲方法比较：最终报告 PDF（初稿）。数字全部读 outputs/stocks/grid711/final/，图读 final/figs/。

python -m src.final_table && python -m src.final_figs        # 先生成主表和两张图（Anaconda Python 3.9）
<venv311>/bin/python -m report.build_final_report            # 排版（PyMuPDF；Python 3.11 venv，见 memory 的 call-report-build-env）

内容按 docs/最终报告_草稿.md（日志第 152、161 步，M3c 等的结果），只放不押方向的方法（方案第六节第 5 条）。
版式同 report/build_snowball_report.py（A4 横版，PyMuPDF Story）。字体：macOS 冬青黑体 / 黑体；冬青黑体没有 U+2212，正文里的 "−" 换成 "-"。
"""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "outputs" / "stocks" / "grid711" / "final"
FIG = F / "figs"
DH = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_dh"
OUTFILE = ROOT / "report" / "exports" / "雪球对冲方法比较_最终报告_初稿.pdf"
BASE = "每日 delta"
ENS_N, ENS_F, WW, LMKW = "ntb_cao_ens5_v5", "ffn_cao_ens5_v5", "对称 WW 带", "LMKW 带 + 有限速度"
CAND = [ENS_N, WW, LMKW]
SHOW = {ENS_N: "不交易带网络，5 种子集成", ENS_F: "前馈网络，5 种子集成", WW: "对称 WW 带（γ = 1000）", LMKW: "LMKW 带 + 有限速度（η = 1000）",
        "每日 BS delta": "每日 BS delta", "B Delta-Vega-Gamma-Vanna": "回归 Delta-Vega-Gamma-Vanna", "WW γ300": "WW γ300（早期样本选出）",
        "ntb_cao_s1_ft": "不交易带（预训练 + 微调，种子 1）", "ntb_cao_s2_v5": "不交易带（种子 2）", "ntb_cao_s0_ft": "不交易带（预训练 + 微调，种子 0）",
        "ntb_cao_s0_v3": "不交易带（第 150 步，种子 0）", "WW 带 + MMS 速度": "WW 带 + Moreau 等的速度"}

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


# ───────────────────────── 数据 ─────────────────────────
def rd(p):
    return pd.read_csv(F / p)


T = rd("table_main.csv").set_index("method")
J = pd.concat([rd(f) for f in ("judge_late.csv", "lmkw/judge_lmkw.csv", "rules/judge_rules.csv", "macro/judge_har_late_main.csv",
                               "bs/judge_bs_late.csv", "b/judge_b.csv")], ignore_index=True).drop_duplicates("rule").set_index("rule")
STEP = rd("mt/stepm_l12.csv").set_index("method")
STEPD = rd("mt/stepm_direct_l12.csv").set_index("method")
MCS = rd("mt/mcs_l12.csv").set_index("method")
SC = rd("mt/scores.csv").set_index("method")
SPA = {b: rd(f"mt/spa_l{b}.csv").iloc[0] for b in (12, 6, 24)}
U = pd.concat([rd(f) for f in ("updown.csv", "lmkw/updown_lmkw.csv")]).drop_duplicates(["set", "sample", "kind", "half", "rule", "conv", "data"])
U = U[(U.conv == "主口径") & (U.data == "真实")]
U["sample"] = U["sample"].astype(str)
BK = rd("book/book_summary.csv").set_index("rule")
RB = rd("robust/judge_robust.csv")
CB = rd("c/breakeven_c.csv").set_index("rule")
CAP = rd("cap/compare_cap.csv")
B0 = T.loc[BASE]
G3 = [("711", "1 月起息"), ("711", "7 月起息"), ("711", "其余月份（2021 起）")]
SH = F / "shape"                                                   # 第 165、165b 步（src/final_shape.py）：学出来的策略长什么样
RT = pd.read_csv(SH / "region_table.csv", index_col=0)
SSH = pd.read_csv(SH / "summary_shape.csv").set_index("subset")
SPR = pd.read_csv(SH / "smooth_path_ratio.csv", index_col=0)["ratio"]
HWT = pd.read_csv(SH / "vs_hullwhite.csv").set_index("subset")
GRR = pd.read_csv(SH / "grid_roughness.csv")
DEV = pd.read_parquet(SH / "dev_pnl.parquet")                       # 第 165c 步：偏离每日 delta 的持仓在各区域赚了多少（不含成本）
_w = DEV.window
DEV = DEV[(DEV["sample"] == "711") & ((_w == "last1y") | ((_w.str[:4] >= "2021") & (_w.str[:4] <= "2025")))]   # 同主表的 711 只三组
NETS = [h for h in J.index if J.loc[h, "both"] and re.match(r"^(ffn|ntb|lstm)_", h) and h in T.index]
CFG = [h for h in NETS if J.loc[h, "config_passed"]]


def sg(v, nd=1):
    return f"{v:+.{nd}f}"


def f1(v, nd=1):
    return f"{v:,.{nd}f}"


def jt(h):
    """四组判定：过 / 不过。"""
    if h not in J.index:
        return "—"
    j = J.loc[h]
    return f"{'过' if j.crit1_score else '不过'} / {'过' if j.crit2_direction else '不过'}"


def stepm(h):
    if h not in STEP.index:
        return "—"
    if not STEP.loc[h, "superior"]:
        return "否"
    return "是" if STEPD.loc[h, "superior"] else "是*"


def mcs(h):
    return f"{'是' if MCS.loc[h, 'in_R'] else '否'}（{MCS.loc[h, 'p_R']:.2f}）"


def updown(h):
    u = U[(U.rule == h).values & np.array([(a, b) in G3 for a, b in zip(U["sample"], U.kind)])]
    out = {}
    for half in ("上涨", "下跌"):
        x = u[u.half == half]
        out[half] = float((x.n * x.d_mean).sum() / x.n.sum())
        out[half + "_n"] = int(x.n.sum())
    return out


def split(h):
    r = T.loc[h]
    sav = B0.cost - r.cost
    return dict(sav=sav, gross=r.d_mean - sav, vol=-1.5 * r.d_sd, tot=r.d_score)


def c_need(h):
    """第 163 步 breakeven_c.csv 的四组条件合成一句"四组都赢要求的 c"。"""
    lo, hi = 0.0, float("inf")
    for part in CB.loc[h, "breakeven"].split("|"):
        part = part.strip()
        m = re.match(r"c ([<>]) ([\d.]+) 赢", part)
        if part.startswith("任何 c"):
            continue
        if not m:
            return CB.loc[h, "breakeven"]
        v = float(m.group(2))
        lo, hi = (max(lo, v), hi) if m.group(1) == ">" else (lo, min(hi, v))
    if lo == 0 and hi == float("inf"):
        return "任何 c"
    return " 且 ".join(([f"c > {lo:g}"] if lo > 0 else []) + ([f"c < {hi:g}"] if hi < float("inf") else []))


def rl_val():
    rows = []
    for k in ("ddpg", "ddpg6"):
        for d in ("v2", "v5"):
            v = json.load(open(DH / f"{k}_cao_s0_{d}_rl.json"))["vals"]
            b = min(v, key=lambda e: v[e]["loss"])
            rows.append((k, d, int(b), v[b]["loss"]))
    return rows


# ───────────────────────── 排版小工具（同 build_snowball_report.py） ─────────────────────────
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
tr.fam td {{background-color: #f2f4f6; font-weight: bold;}}
table.small th, table.small td {{font-size: 7.6px; padding: 0.6px 4px; line-height: 1.15;}}
table.wide {{width: 100%;}}
td.lay {{border-bottom: none; vertical-align: top; padding: 0;}}
td.refs {{font-size: 7.2px; line-height: 1.22;}}
td.refs h3 {{font-size: 8.4px; margin: 3px 0 1px 0;}}
td.refs li {{margin-bottom: 0.6px;}}
"""


def table(head, body, cls="", hl=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        if isinstance(r, str):                                   # 分组标题行
            out.append(f'<tr class="fam"><td colspan="{len(head)}">{r}</td></tr>')
            continue
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        cls_r = hl(i, r) if hl else ""
        out.append(f'<tr class="{cls_r}">{tds}</tr>' if cls_r else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


def hl_cand(i, r):
    return "hl" if r[0] in (SHOW[ENS_N],) else ("hb" if r[0] in (SHOW[WW], SHOW[LMKW]) else "")


def row_main(h, name=None):
    r = T.loc[h]
    return [name or SHOW.get(h, h), sg(r.d_score), sg(r.d_mean), sg(r.d_sd), sg(r.d_cvar5), f1(r.cost), f1(r.trade_days), sg(100 * r.gain), jt(h), stepm(h), mcs(h)]


def sav_share(hs):
    sv = [B0.cost - T.loc[h, "cost"] for h in hs]
    sh = [(B0.cost - T.loc[h, "cost"]) / T.loc[h, "d_mean"] for h in hs]
    return f"{min(sv):.0f}–{max(sv):.0f}", f"{100 * min(sh):.0f}%–{100 * max(sh):.0f}%"


B_ROWS = ["delta 容忍带 H0.05", "固定带宽 H0.03", "股价容忍带 h0.02", "WW γ300", "Zakamouline γ30", WW, LMKW]
B_SAV, B_SHARE = sav_share(B_ROWS)
B6_SAV, B6_SHARE = sav_share([WW, LMKW, "WW γ300"])
STAR_NOTE = ""
MAIN_HEAD = ["方法", "得分差", "均值差", "标准差差", "最差 5% 差", "成本", "成交天数", "Gain %", "四组判定 1 / 2", "StepM", "MCS（p）"]
sections = []

# ───────────────────────── 第 1 页：结论 ─────────────────────────
e, w, l = (T.loc[h] for h in CAND)
ud = updown(ENS_N)
t_ens = SC.loc[ENS_N, "t_l12"]
crit_last = 2.721                       # 块长 12 arch StepM 最后一步的临界值（日志第 152 步结果，独立核对过）
n_sig = int(STEP.superior.sum())
n_mcs = int(MCS.in_R.sum())
sections.append(f"""
<h1>卖出雪球的对冲方法比较（报告初稿）</h1>
<p class="sub">1 年期雪球，敲入 75%（每日观察）、敲出 100%（每月观察），卖方用标的股票对冲；711 只深市个股（另外 249 只作样本外）；主口径：手续费买万 2 / 卖万 7 + 冲击 Y = 0.2 + 收盘涨跌停不能交易，2 倍 delta 上限，最多 7 天不对冲，名义本金 300 万。所有方法过同一个评价脚本，基准是每日调到局部波动 delta。</p>
<div class="box"><b>结论</b>（得分 = 每份合约损益的均值 − 1.5 × 标准差，bp；"差"都是减每日 delta；下面的数是 711 只、2021–2025 起息三组合起来的 {int(B0.n):,} 份）：
<ul>
<li><b>网络能赢，但统计上还确定不了</b>：不交易带网络的 5 种子集成得分 {sg(e.d_score)}，"2021 年以后"四组两个判定都过，vol 估错、只算手续费、不加涨跌停时都还过。但把试过的 {len(T)} 个方法算进去，它没有显著好于每日 delta（t = {t_ens:.2f}，临界值 {crit_last:.2f}）。均值差偏向下跌的合约：下跌的合约只占 {100 * ud['下跌_n'] / (ud['下跌_n'] + ud['上涨_n']):.0f}% 的份数，均值多 {sg(ud['下跌'])}，上涨的只多 {sg(ud['上涨'])}。学出来的策略平滑，但不交易带学出来的不是围着 delta 的带，5 个种子分歧大；两个网络在敲入线附近、敲入后（剩余 > 0.25 年）多数天比 delta 少拿股票（第九节）。</li>
<li><b>带的好处小但确定</b>：对称 WW 带 {sg(w.d_score)}、LMKW {sg(l.d_score)}，多重检验下显著好于每日 delta（显著的 {n_sig} 个里 13 个是带），但"2021 年以后"四组的判定都没全过。</li>
<li><b>回归降了对冲误差，得分没赢</b>：5 个回归的 Gain 是正的（+1.4% 到 +2.7%），得分都比每日 delta 低。BS delta 比局部波动 delta 差（{sg(T.loc['每日 BS delta', 'd_score'])}，最差 5% 差 {-T.loc['每日 BS delta', 'd_cvar5']:.0f}bp）。</li>
<li><b>强化学习没学会</b>：Cao 等 2021 的 DDPG 照官方代码搬到雪球，4 个配置都比每日 delta 差 1,300bp 以上。</li>
<li><b>整本账</b>：没有一个候选让整本账的日波动比每日 delta 小；三个候选在整本账上的好处表现为总损益多，不是更稳。</li>
</ul></div>
<div class="key"><b>推荐（初稿，最后由带教定）</b>：
<ul>
<li>单份合约、按 c = 1.5 的得分：<b>不交易带网络的 5 种子集成</b>，同时写明上面的三条限制（多重检验下不显著；均值差偏向下跌的合约；学出来的不是一个"带"，敲入附近少拿是方向暴露，第九节）。</li>
<li>不想用网络（不训练、只用公式）：<b>对称 WW 带</b>或 <b>LMKW 带 + 有限速度</b>。好处小，但多重检验下确定；代价是判定没全过，c 要小于 1.23（WW）/ 1.51（LMKW）才四组都赢。</li>
<li>MCS（"跟最好的分不出来"的一组，{n_mcs} 个）里同时有集成和对称 WW 带，按 MCS 分不出这两个（单独比一对，集成 t = 2.06，没有按多重检验调整）。</li>
</ul></div>
{table(MAIN_HEAD, [row_main(BASE, "每日 delta（基准，绝对值见下）")] + [row_main(h) for h in CAND], cls="wide", hl=hl_cand)}
<p class="note">每日 delta 自己：得分 {B0.score:.1f}，均值 {B0['mean']:.1f}，标准差 {B0.sd:.1f}，最差 5%（CVaR）{B0.cvar5:.1f}，成本 {B0.cost:.1f}bp / 份，成交 {B0.trade_days:.1f} 天 / 份。四组判定："2021 年以后"四组（711 只 1 月、7 月起息，另外 249 只 1 月起息，711 只其余月份 2021 年起），判定 1 = 得分四组都赢，判定 2 = 方向斜率不比每日 delta 大。StepM（族错误率 5%，块长 12）：是 = 显著好于每日 delta。MCS：α = 10%，统计量 T_R，括号里是 p 值。</p>
""")

# ───────────────────────── 第 2 页：设定和评价 ─────────────────────────
sections.append(f"""
<h2>一、设定和怎么比</h2>
<table class="wide"><tr><td class="lay" style="width: 370px">
<h3>合约、数据、估值</h3>
<ul>
<li><b>合约</b>：1 年期，敲入 75%（每日观察），敲出 100%（每月观察），敲出后不再续作；合约到敲出或到期，对冲平仓。</li>
<li><b>样本</b>：711 只深市个股（剔除退市），起息 2016–2025；另外 249 只只用来检验。每份合约每天的估值、delta、gamma 来自局部波动曲面（Stutzer 倾斜），波动用 blended HV。</li>
<li><b>成本</b>：手续费买万 2、卖万 7；冲击按 Bucci 等 2019（小单线性、大单平方根），Y = 0.2；收盘涨停不能买、跌停不能卖；停牌不动。</li>
<li><b>执行约束</b>：持仓最多 2 倍 delta 上限（带教定）；最多 7 天不对冲；起息、结束日调到目标；只在收盘交易。</li>
</ul>
<h3>指标</h3>
<ul>
<li><b>得分</b> = 每份合约损益的均值 − c × 标准差，c = 1.5（Cao 等 2021），bp / 份（占名义本金）。</li>
<li>另报：均值、标准差、最差 5%（CVaR5）、成本、成交天数、Gain（Hull–White 2017：1 − 对冲误差平方和 ÷ 每日 delta 的，不含成本）、方向斜率（合约损益对股价自己涨跌的斜率）。</li>
</ul>
</td><td class="lay" style="padding-left: 14px">
<h3>两个判定（第 147 步事先定的，之后各步沿用）</h3>
<ul>
<li><b>判定 1</b>：得分在"2021 年以后"四组都比每日 delta 高。四组 = 711 只 1 月、7 月起息，另外 249 只 1 月起息，711 只其余月份 2021 年起息。从 2021 年开始，是因为有的方法用 2016–2020 年的行情训练或选参数。</li>
<li><b>判定 2</b>：方向斜率的绝对值不比每日 delta 大（不押方向）。</li>
<li>网络要两个种子都过（或者 5 种子集成过）才算这个配置过。</li>
</ul>
<h3>多重检验（第 152 步事先登记）</h3>
<ul>
<li>试过的方法很多、差别又小，要把试验次数算进去：跑过 182 个配置，逐份损益完全相同的去掉，{len(T)} 个方法。</li>
<li>样本：711 只、2021-01 到 2025-12 起息的全部合约；时间单位是起息月（59 个），因为同一个月起息的合约走同一段行情；平稳自助法（Politis–Romano 1994），平均块长 12 个月（另做 6、24），10,000 次。</li>
<li>SPA（Hansen 2005）：有没有方法比每日 delta 好；StepM（Romano–Wolf 2005）：是哪些；MCS（Hansen–Lunde–Nason 2011）：哪些跟最好的分不出来。</li>
<li>局限：59 个月、块长 12，相当于 5 段左右独立的行情，检验力低。</li>
</ul>
</td></tr></table>
<h3>比了哪些方法</h3>
{table(["族", "方法", "出处", "参数从哪来", "策略是否路径依赖"], [
    ["A 按时间", "每日 delta（基准）、每 N 天、BS delta", "Boyle–Emanuel 1980*（离散 delta 对冲）；Martellini–Priaulet 2002*（定期）", "每 N 天：N = 2–7，早期样本上选出 N = 2", "每 N 天取决于上次调仓的日子"],
    ["B 条带", "delta 容忍带、固定带宽、股价容忍带、Zakamouline", "Luoma 2010；Martellini–Priaulet 2002*；Zakamouline 2005、2006a*", "2016–2020 起息的样本上选", "取决于昨天持仓 / 上次调仓价"],
    ["", "对称 WW 带；LMKW 带 + 有限速度", "Whalley–Wilmott 1997*；Liu–Muhle-Karbe–Weber 2017", "公式来自文献（LMKW 复现了原文图 2，WW 在 Luoma 附录 B 的设定下对上）；γ = η = 1000 是以前阶段沿用的事先定值，另报前沿", "取决于昨天持仓"],
    ["C 换目标", "5 个回归（Hull–White 等）、HedgeNet 3 组特征", "Hull–White 2017；Ruf–Wang 2022（官方代码）", "滚动窗口，只用之前的数据", "否"],
    ["D 机器学习", "前馈、不交易带、LSTM；集成、预训练 + 微调；DDPG", "Buehler 等 2019；Imaki 等 2021；Cao 等 2021（官方代码）", "训练（模拟器或去漂移的 2016–2019 真实行情）", "前馈、不交易带、DDPG 的输入含昨天持仓；LSTM 有记忆"],
    ["E 宏观", "HAR 预测的波动查 delta（± WW 带）", "Corsi 2009", "711 只 2016–2020 年数据估一次（第 78 步），不重新拟合", "同 A / B"],
], cls="small wide", text_cols=5, widths=[62, 170, 200, 200, None])}
<p class="note">* 本地没有全文，据别的文献转述（WW 1997 的带宽公式据 Zakamouline 2005 式 (12)、Luoma 2010 式 (19)；其余据 Luoma 2010、Ruf–Wang 2022）。每篇读到什么程度见最后一页参考文献。</p>
""")

# ───────────────────────── 第 3 页：主表 ─────────────────────────
rows = []
groups = [("A 按时间调仓", [BASE, "每日 BS delta", "每 2 天"]),
          ("B 条带（前 5 个是每族在早期样本上选出的参数）", ["delta 容忍带 H0.05", "固定带宽 H0.03", "股价容忍带 h0.02", "WW γ300", "Zakamouline γ30", WW, LMKW]),
          ("C 换对冲目标（回归、HedgeNet）", ["B Delta-only", "B Hull-White", "B Relaxed Hull-White", "B Delta-Vega-Vanna", "B Delta-Vega-Gamma-Vanna",
                                              "B HedgeNet-1", "B HedgeNet-2", "B HedgeNet-3"]),
          ("D 机器学习（判定都过的网络里的两个集成和两个单种子）", [ENS_N, ENS_F, "ntb_cao_s1_ft", "ntb_cao_s2_v5"]),
          ("E 宏观", ["HAR 波动 delta", "HAR 波动 delta + WW 带"])]
for g, hs in groups:
    rows.append(g)
    for h in hs:
        rows.append(row_main(h, name=h[2:] if h.startswith("B ") else SHOW.get(h, h)) if h != BASE else
                    [BASE + "（绝对值）", f"{B0.score:.1f}", f"{B0['mean']:.1f}", f"{B0.sd:.1f}", f"{B0.cvar5:.1f}", f1(B0.cost), f1(B0.trade_days), "0", "—", "—", mcs(BASE)])
d_ens = T.loc[NETS, "d_score"]
if any(r[9] == "是*" for r in rows if not isinstance(r, str)):
    STAR_NOTE = '（StepM 的"是*"= 块长 12 显著，但三个块长都用直接自助法时不显著）'
sections.append(f"""
<h2>二、主表（711 只、2021–2025 起息三组合起来，{int(B0.n):,} 份；主口径）</h2>
{table(MAIN_HEAD, rows, cls="small wide", hl=hl_cand)}
<p class="note">"差"= 方法 − 每日 delta，bp / 份；成本、成交天数是每份合约的平均；Gain 不含成本。四组判定、StepM、MCS 的定义见第 1 页{STAR_NOTE}。判定 1、2 都过的网络共 {len(NETS)} 个（{len(NETS) - 2} 个单个、2 个集成），得分差 {sg(d_ens.min())} 到 {sg(d_ens.max())}，中位数 {sg(d_ens.median())}。DDPG（4 个配置）得分比每日 delta 低 {int(-T.loc[[h for h in T.index if h.startswith('ddpg') and '回合' not in h], 'd_score'].max() // 100 * 100):,}bp 以上，不列。全部 {len(T)} 个见 final/table_main.csv。</p>
<ul>
<li><b>A</b>：少调就差，每 2 天已经差 {-T.loc['每 2 天', 'd_score']:.0f}bp；BS delta 比局部波动 delta 差，主要差在尾部。</li>
<li><b>B</b>：都省成本（表里这 7 行每份 {B_SAV}bp），占多出来的均值的 {B_SHARE}，其余是对冲损益；标准差反而变大；早期样本选出的参数在 2021 年以后都没赢满四组。</li>
<li><b>C</b>：5 个回归 Gain 正（+1.4% 到 +2.7%），标准差多数略小（Hull-White 除外），但均值低，得分都没赢；HedgeNet-3 得分略高（{sg(T.loc['B HedgeNet-3', 'd_score'])}），但判定 1 不过；HedgeNet-1 标准差大 {T.loc['B HedgeNet-1', 'd_sd']:.0f}bp，Gain {sg(100 * T.loc['B HedgeNet-1', 'gain'])}%。</li>
<li><b>D</b>：不交易带网络靠均值（省成本 + 不含成本的均值高）；前馈集成靠标准差小（{T.loc[ENS_F, 'd_sd']:.1f}bp）。Gain 都是负的。</li>
<li><b>E</b>：得分高，但方向斜率四组都比每日 delta 大，最差 5% 也差，判定都不过。</li>
</ul>
""")

# ───────────────────────── 第 4 页：前沿图 ─────────────────────────
sections.append(f"""
<h2>三、前沿：均值和标准差</h2>
{img("frontier.png", 770)}
<ul>
<li>每个条带族按参数连一条线，网络、回归是点；虚线是每日 delta 的得分等值线，左上方得分更高（灰线间隔：左图 50bp，右图 10bp）。</li>
<li>带族都从每日 delta 附近出发，带变宽时往右上走：窄到中等宽度时在等值线上方一点（各族最好的 +0.7 到 +3.5bp），再宽就落到下面；Zakamouline 六个参数都在下面。</li>
<li>判定都过的 {len(NETS)} 个网络都在等值线左上方；回归多数在每日 delta 左下方（标准差小 3–4bp、均值低 6–10bp）。</li>
</ul>
""")

# ───────────────────────── 第 5 页：多重检验 ─────────────────────────
st = STEP[STEP.superior].join(SC[["d_score"]]).sort_values("t", ascending=False)
st_rows = [[SHOW.get(h, h).replace("（η = 1000）", ""), sg(SC.loc[h, "d_score"]), f"{STEP.loc[h, 't']:.2f}", "是" if STEPD.loc[h, "superior"] else "否"] for h in st.index]
mc_in = MCS[MCS.in_R].join(SC[["d_score"]]).sort_values("d_score", ascending=False)
mc_cfg = [h for h in mc_in.index if h in CFG]
sections.append(f"""
<h2>四、多重检验：哪些确定比每日 delta 好，哪些跟最好的分不出来</h2>
<table class="wide"><tr><td class="lay" style="width: 360px">
<h3>SPA：有没有方法比每日 delta 好</h3>
<p>三个块长（12 / 6 / 24）p 值都是 {SPA[12].p_consistent:.3f}，拒绝"没有方法比每日 delta 好"。</p>
<h3>StepM：块长 12 显著好于每日 delta 的 {len(st_rows)} 个</h3>
{table(["方法", "得分差", "t", "直接法也显著"], st_rows, cls="small", widths=[175, 38, 30, 56])}
<p class="note">13 个是带，每份只好 +0.2 到 +3.5bp，但月度之间波动小（其中 12 个的平均损益 59 个月里 56–58 个月更高，delta 容忍带 H0.01 是 41 个月），所以显著；4 个是单种子的不交易带网络。两个 5 种子集成不显著：不交易带集成 t = {t_ens:.2f}，前馈集成 t = {SC.loc[ENS_F, 't_l12']:.2f}，临界值 {crit_last:.2f}。块长 24 的线性化检查没过登记的 10%（一个 DDPG 配置），那个块长换成直接对分数自助法；三个块长都换的严格读法下块长 12 是 14 个（最后一列"否"的 3 个不显著），集成不显著的结论不变。</p>
</td><td class="lay" style="padding-left: 14px">
<h3>MCS：跟最好的分不出来的一组（块长 12，T_R，α = 10%）</h3>
<p>留下 {n_mcs} 个：{sum(bool(re.match(r'^(ffn|ntb|lstm)_', h)) for h in mc_in.index)} 个网络、4 个规则（对称 WW 带、WW 带 + Moreau 等的速度、Zakamouline γ100、γ30）、2 个 HAR。两个判定都过、配置也过的网络有 {len(mc_cfg)} 个在里面，规则、HAR 都没过判定 1 或 2。</p>
<p><b>每日 delta、LMKW 不在里面</b>（p = {MCS.loc[BASE, 'p_R']:.3f}、{MCS.loc[LMKW, 'p_R']:.3f}）。这不等于它们比留下的每个方法都显著差：MCS 每一步只要有一个还在集合里的方法比它显著好就去掉它。每日 delta 是跟几乎一样、59 个月里 57 个月平均损益略好的 LMKW η10000 比的时候被去掉的；留下的 {n_mcs} 个里有 7 个得分比每日 delta 还低。T_R 去掉的是"差一点但很精确"的方法。换成统计量 T_max，留下 {int(MCS.in_max.sum())} 个，每日 delta 在里面（p = {MCS.loc[BASE, 'p_max']:.3f}）。</p>
<h3>怎么读</h3>
<ul>
<li>能在多重检验下确定的，主要是带的 +0.2 到 +3.5bp，加上几个单种子网络。</li>
<li>网络集成的点估计大得多（+{T.loc[ENS_F, 'd_score']:.0f}、+{e.d_score:.0f}bp），但在多重检验（StepM）下跟每日 delta 分不出来；单种子的结果依赖种子，所以推荐看集成。</li>
<li>推荐从 MCS 的 {n_mcs} 个里按假设、代价、路径依赖挑（第七节）。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 6 页：好处从哪来 ─────────────────────────
SPL = [WW, LMKW, "WW γ300", ENS_N, ENS_F, "ntb_cao_s1_ft", "ntb_cao_s2_v5", "B Delta-Vega-Gamma-Vanna", "每日 BS delta"]
sp_rows = []
for h in SPL:
    s_, u_ = split(h), updown(h)
    sp_rows.append([SHOW.get(h, h), sg(s_["tot"]), sg(s_["sav"]), sg(s_["gross"]), sg(s_["vol"]), sg(100 * T.loc[h, "gain"]), J.loc[h, "slope"] if h in J.index else "—",
                    sg(u_["上涨"]), sg(u_["下跌"])])
ue = updown(ENS_N)
dn_share = ue["下跌"] * ue["下跌_n"] / (ue["下跌"] * ue["下跌_n"] + ue["上涨"] * ue["上涨_n"])
sections.append(f"""
<h2>五、好处从哪来：省成本、降波动、方向</h2>
<table class="wide"><tr><td class="lay" style="width: 440px">{img("gain_split.png", 430)}</td>
<td class="lay" style="padding-left: 10px">
<p>得分差 = 省下的成本 + 不含成本的均值差 − 1.5 × 标准差差（恒等式）。方向看方向斜率和上涨 / 下跌拆开（按合约期间股价涨跌分）。</p>
<ul>
<li><b>带</b>：省成本 {B6_SAV}bp，占多出来的均值的 {B6_SHARE}，其余是对冲损益；标准差变大；方向斜率跟每日 delta 差不多，上涨、下跌两边都赢。</li>
<li><b>不交易带网络</b>：省成本跟带差不多，不含成本的均值也高 7–12bp，标准差略小；方向斜率比每日 delta 小。均值差偏向下跌的合约：集成的均值差 {100 * dn_share:.0f}% 来自只占 {100 * ue['下跌_n'] / (ue['下跌_n'] + ue['上涨_n']):.0f}% 份数的下跌合约，下跌合约里最差 5% 反而差 54–101bp（四组，含另外 249 只）。对每份多赚的钱按股价涨跌回归，截距（不涨不跌时）显著为正，跟涨跌有关的部分这几年平均是拖后腿的，不是靠碰上下跌赚的；但两个种子的做法、好处大小差一倍（日志第 158 步）。按区域拆（第九节）：偏向下跌合约来自敲入线附近、敲入后少拿（跌下去赚、反弹亏）；不含成本的均值差有 57% 来自 2023 年起息合约快到敲入线的那一段，跟第 158 步"不是靠碰上下跌赚的"有张力。</li>
<li><b>前馈集成</b>：不省成本，好处是标准差小，主要在上涨的合约。</li>
<li><b>回归</b>：Gain 正，方向斜率比每日 delta 小得多，但不含成本的均值低，得分没赢。</li>
</ul>
</td></tr></table>
{table(["方法", "得分差", "省下的成本", "不含成本的均值差", "-1.5 × 标准差差", "Gain %", f"方向斜率（四组；每日 delta {J.loc[BASE, 'slope'] if BASE in J.index else '+316 +242 +313 +295'}）", "上涨合约 均值差", "下跌合约 均值差"], sp_rows, cls="small wide", hl=hl_cand)}
<p class="note">上涨 / 下跌的均值差是 711 只三组按份数合起来的；方向斜率是"2021 年以后"四组。</p>
""")

# ───────────────────────── 第 7 页：稳健性、c、cap、整本账 ─────────────────────────
VARS = ["vol × 0.9", "vol × 1.1", "只算手续费", "不加涨跌停"]
rb_rows = []
for h in CAND:
    r = RB[RB.rule == h].set_index("variant")
    rb_rows.append([SHOW.get(h, h)] + [f"{r.loc[v, 'd_score']}（{'过' if r.loc[v, 'crit1_score'] else '不过'} / {'过' if r.loc[v, 'crit2_direction'] else '不过'}）" for v in VARS])
bk_rows = [[SHOW.get(h, h), BK.loc[h, "day_sd_rel"], BK.loc[h, "total"], c_need(h)] for h in CAND]
cp = CAP.set_index(["cap", "rule"])
cap_rows = [[f"{c:g} 倍" if c < 100 else "不设上限", cp.loc[(c, BASE), "d_score_vs_daily_cap2"], cp.loc[(c, WW), "d_score_vs_daily_cap2"], cp.loc[(c, LMKW), "d_score_vs_daily_cap2"]]
            for c in sorted(set(CAP.cap))]
sections.append(f"""
<h2>六、稳健性、c、2 倍上限、整本账</h2>
<h3>稳健性（第 159 步；四组得分差，括号里是判定 1 / 2；网络不重训、规则不重选参数）</h3>
{table(["方法"] + VARS, rb_rows, cls="small wide", hl=hl_cand)}
<p class="note">vol × 1.1 时不交易带集成仍四组都赢，但比 5 个成员掉得还多，靠的是主口径下的余量，不是对 vol 更稳；前馈单个网络 8 个里只有 2 个两个判定仍都过。LMKW 在"只算手续费"时就是 WW 带，它的那点好处要靠冲击成本，也要靠涨跌停规则。</p>
<h3>整本账（第 160 步）和 c 取多少（第 163 步）</h3>
{table(["方法", "整本账日波动比每日 delta（四组）", "整本账总损益差 bp（四组）", "四组都赢要求的 c（第 163 步）"], bk_rows, cls="small wide", hl=hl_cand)}
<p class="note">整本账：每批合约等权、逐日加总（同第 128、140 步）。三个候选都没有让整本账日波动更小，单份合约的标准差好处在整本账上看不到；剩下的是总损益多（三个候选四组都为正）。c：得分 = 均值 − c × 标准差，只重算不重训。</p>
<h3>2 倍上限换成别的（第 164 步；四组得分差，都比 2 倍时的每日 delta）</h3>
{table(["上限", "每日 delta", SHOW[WW], SHOW[LMKW]], cap_rows, cls="small wide")}
<p class="note">收紧到 1.5 倍四组都更差，而且偏向押下跌；放宽到 3 倍、不设上限好坏参半，跟 2 倍的差多数在噪声量级以内，挑不出 2 倍和 3 倍哪个更好。网络是在 2 倍下训的，放宽要重训，所以网络没有放进这张表。</p>
""")

# ───────────────────────── 第 8 页：推荐 ─────────────────────────
sections.append(f"""
<h2>七、推荐（初稿，最后由带教定）</h2>
<p><b>第一步</b>：MCS（块长 12、T_R）选出跟最好的分不出来的 {n_mcs} 个；其中两个判定都过、配置也过的 {len(mc_cfg)} 个全是网络，留下的 4 个规则、2 个 HAR 都没过判定 1 或 2。不交易带集成（p = {MCS.loc[ENS_N, 'p_R']:.3f}）和对称 WW 带（p = {MCS.loc[WW, 'p_R']:.3f}）都在里面，按 MCS 分不出谁更好。</p>
<p><b>第二步</b>：按假设、代价、路径依赖挑。</p>
{table(["", SHOW[ENS_N], SHOW[WW] + " / " + SHOW[LMKW]], [
    ["得分差（三组合起来）", sg(e.d_score), f"{sg(w.d_score)} / {sg(l.d_score)}"],
    ["四组判定 1 / 2", jt(ENS_N), f"{jt(WW)}；{jt(LMKW)}"],
    ["多重检验", f"StepM 不显著（t = {t_ens:.2f}）；在 MCS 里", f"StepM 显著；WW 在 MCS 里，LMKW 不在"],
    ["假设", "去漂移的 2016–2019 真实行情代表以后；训练样本里的统计套利去不干净", "局部波动的 delta、gamma 准；平均费率（万 4.5）；LMKW 另要冲击模型"],
    ["参数从哪来", "训练出来的，5 个种子平均", "公式来自文献、不拟合；γ = η = 1000 是以前阶段沿用的事先定值"],
    ["路径依赖（策略）", "取决于昨天的持仓", "取决于昨天的持仓"],
    ["成本、成交天数 / 份", f"{f1(e.cost)}bp，{f1(e.trade_days)} 天", f"{f1(w.cost)} / {f1(l.cost)}bp，{f1(w.trade_days)} / {f1(l.trade_days)} 天（每日 delta {f1(B0.cost)}bp，{f1(B0.trade_days)} 天）"],
    ["好处从哪来", "省成本 + 不含成本的均值高；均值差偏向下跌的合约：敲入线附近、敲入后少拿，跌下去赚、反弹亏（第九节）", "省成本 + 对冲损益；标准差变大"],
    ["学出来的形状（第九节）", "平滑；不是围着 delta 的带，5 个种子分歧大，集成是 5 个不同策略的平均", "按构造围着 delta，宽窄跟 gamma 走"],
    ["c", "任何 c 四组都赢", "c < 1.23（WW）/ 1.51（LMKW）"],
    ["整本账", "日波动高 2.0%–13.4%，总损益多", "日波动高 2.6%–6.1%（WW）/ 0.7%–1.4%（LMKW），总损益多"],
    ["实现", "要存、跑 5 个网络", "一个公式"],
], cls="small wide", text_cols=3)}
<ul>
<li><b>单份合约、按 c = 1.5 的得分</b>：不交易带集成。MCS 里两个判定都过的方法中只有两个单种子比它高，单种子依赖种子，所以用集成。要写明：多重检验下不显著；均值差偏向下跌的合约；学出来的不是围着 delta 的带，单个种子不可靠，敲入附近少拿是方向暴露，不含成本的均值差一半以上来自 2023 年起息的合约（第九节）；整本账日波动更高；要训练和维护网络。</li>
<li><b>不用网络</b>：对称 WW 带（好处 {sg(w.d_score)}、在 MCS 里），或者变化最小的 LMKW（{sg(l.d_score)}）。</li>
<li><b>更看重标准差（c 大）</b>：c ≥ 1.23 时 WW 已不再四组都赢（主口径 c = 1.5 时就没赢满），c ≥ 1.51 时 LMKW 也不再；集成任何 c 都赢。<b>更看重均值（c 小）</b>：集成均值差最大（{sg(e.d_mean)}），WW {sg(w.d_mean)}。</li>
<li><b>看整本账</b>：没有候选能让日波动更小；变化最小的是 LMKW。</li>
</ul>
<div class="box"><b>推荐依赖的前提</b>：delta 用局部波动曲面（BS delta 更差）；c = 1.5；2 倍上限；成本 = 手续费 + 冲击 Y = 0.2 + 涨跌停不能交易；样本只有存续的股票。<b>不推荐</b>：DDPG、HedgeNet-1、每 N 天、BS delta、HAR（方向斜率大）、回归（Gain 正但得分没赢）。</div>
""")

# ───────────────────────── 第 9 页：机器学习小结、局限 ─────────────────────────
rl = rl_val()
sections.append(f"""
<h2>八、机器学习做了哪些，局限</h2>
<table class="wide"><tr><td class="lay" style="width: 380px">
<h3>机器学习（先复现原文，再搬到雪球，只改必须改的）</h3>
<ul>
<li><b>监督式深度对冲</b>（Buehler 等 2019；Imaki 等 2021 的前馈、不交易带；LSTM）：在模拟器上训的输（模拟器没有跳空、涨跌停少）；在去漂移的真实行情上训的不交易带两个判定都过。</li>
<li><b>补充研究</b>：5 种子集成、模拟器预训练 + 真实数据微调、学习率和宽度：都过判定，好处的大小依赖种子。</li>
<li><b>HedgeNet</b>（Ruf–Wang 2022，官方代码）：3 组特征都不过。</li>
<li><b>强化学习</b>（Cao 等 2021，官方代码）：先用官方权重复现原文 8 个场景，全对上；同一个环境里监督式 8 个场景都比强化学习好；搬到雪球的 DDPG 4 个配置都不过，验证集损失是每日 delta 的 3–6 倍（{", ".join(f"{k}/{d} {v:.3f}" for k, d, _, v in rl)}；每日 delta 0.048 / 0.091），持仓跟 delta 只有部分相关，后期多数顶在 ±2。这是照原样、只训一轮、不调参的结果。</li>
<li><b>没做的</b>：值函数类强化学习（DDPG 都学不会）；用期权市场价训练的方法（没有雪球、个股期权的市场价）；GAN 生成器。</li>
</ul>
</td><td class="lay" style="padding-left: 14px">
<h3>局限</h3>
<ul>
<li><b>只有存续的股票</b>：跌到退市的不在样本里，尾部偏乐观。</li>
<li><b>冲击模型没用 A 股数据校准</b>：Y = 0.2 取文献下端；LMKW 的好处要靠冲击成本。</li>
<li><b>没有期权市场价</b>：所有估值都是模型估值；Gain 依赖每天的估值，得分（对已结束的合约）不依赖。</li>
<li><b>vol 估错</b>：vol 估高 10% 时前馈单个网络大多不过；事后真实的波动能好 137–215bp，但现成的预测（HAR、宏观）都拿不到。</li>
<li><b>去漂移去不干净</b>：训练样本内的"套利"迭代两次都去不干净；网络在没有漂移的模拟里输。</li>
<li><b>连续时间的公式用在每日收盘调仓上</b>：WW、LMKW 是连续盯盘的渐近公式。</li>
<li><b>多重检验的检验力低</b>：59 个起息月；2024 年初的敲入潮让平稳性只能写成局限。</li>
<li><b>两个参数要带教定</b>：c = 1.5、2 倍上限；第六节给了换成别的会怎样。</li>
<li><b>学出来的策略不是文献里的形状</b>：不交易带网络没有学出 Imaki 等 2021 那样围着 delta、宽窄跟 gamma 走的带，5 个种子差得很大；为什么没学出来没查清（第九节）。</li>
</ul>
</td></tr></table>
<p class="note">数字的出处：研究日志（docs/第三阶段_研究日志.md）第 147–165 步、M1–M3 各步的结果和独立核对；报告草稿 docs/最终报告_草稿.md；数据 outputs/stocks/grid711/final/。本 PDF 由 report/build_final_report.py 从这些文件生成。</p>
""")


# ───────────────────────── 第 10 页：学出来的策略长什么样（第 165、165b 步） ─────────────────────────
def pc(v, nd=0):
    return f"{100 * v:.{nd}f}%"


rk, ki5, ki_all = "敲入线 ±3%", "已敲入 · 剩余 > 0.5 年", "已敲入（全部）"
DEEPX, HUMP, APPR = ["已敲入 · S/S0 < 0.7（< 0.25 年）"], ["已敲入 · S/S0 0.7–1.0", "已敲入 · S/S0 0.7–1.0（< 0.25 年）"], ["没敲入 · S/S0 0.78–0.9", "没敲入 · S/S0 0.78–0.9（< 0.25 年）"]
dv = lambda h, cols: float(DEV[DEV.rule == h][cols].sum(1).mean())
share_reg = lambda h: dv(h, APPR) / float(DEV[DEV.rule == h].total.mean())
_dn = DEV.own <= 0                                                     # 报告"下跌"的口径（final_eval.own_ret ≤ 0）


def gap(h, cols):
    """下跌合约的均值 − 上涨合约的均值（不含成本，bp / 份）；cols = None 时是整份合约。"""
    g, d = DEV[DEV.rule == h], _dn[DEV.rule == h]
    x = g.total if cols is None else g[cols].sum(1)
    return float(x[d].mean() - x[~d].mean())


share_2023m = lambda h: float(DEV[(DEV.rule == h) & (DEV.window.str[:4] == "2023")][APPR].sum(1).sum() / (DEV.rule == h).sum() / DEV[DEV.rule == h].total.mean())
share_2023 = lambda h: float(DEV[(DEV.rule == h) & (DEV.window.str[:4] == "2023")][APPR].sum(1).sum() / DEV[DEV.rule == h][APPR].sum(1).sum())
mem_rng = lambda pre, base: f"{min(SPR[f'{pre}{k}_vs_{base}'] for k in range(5)):.2f}–{max(SPR[f'{pre}{k}_vs_{base}'] for k in range(5)):.2f}"
ntb_mem = f"{min(min(SPR[f'ntb_lo{k}_vs_ww'], SPR[f'ntb_up{k}_vs_ww']) for k in range(5)):.2f}–{max(max(SPR[f'ntb_lo{k}_vs_ww'], SPR[f'ntb_up{k}_vs_ww']) for k in range(5)):.2f}"
pts = SSH.loc["全部", [f"point{k}" for k in range(5)]]
rho_m = [float(SSH.loc["全部", f"rho_half_ww{k}"]) for k in range(5)]
A0 = RT.loc["全部"]
shape_rows = [
    ["每天的变动 ÷ 参照（平滑）", f"{SPR['ffn_vs_delta']:.2f}（÷ δ；成员 {mem_rng('ffn', 'delta')}）", f"{SPR['ntb_lo_vs_ww']:.2f} / {SPR['ntb_up_vs_ww']:.2f}（上下沿 ÷ WW 的；成员 {ntb_mem}）", "1"],
    ["5 个种子的分歧：中位数（delta 单位；不交易带取上下沿中较大的）", f"{A0['前馈成员分歧中位数']:.3f}", f"{A0['成员上下沿分歧中位数']:.3f}", f"WW 半宽中位数 {A0['WW半宽中位数']:.3f}"],
    ["分歧超过一个 WW 半宽的合约日", pc(SSH.loc['全部', 'spread_ffn_gt1']), pc(SSH.loc['全部', 'spread_ntb_gt1']), "—"],
    ["δ 在成员的带里的合约日（5 个平均）", "—", f"{pc(A0['成员带含δ'], 1)}（{pc(pts.min())}–{pc(pts.max())} 的天缩成一个点）", "100%"],
    ["带宽跟 WW 半宽的秩相关（5 个成员）", "—", f"{min(rho_m):.2f}–{max(rho_m):.2f}（{sum(r <= 0.09 for r in rho_m)} 个 ≤ 0.09）", "—"],
    [f"少拿的合约日：{rk} / {ki5}", f"{pc(RT.loc[rk, '前馈集成 少拿天数'])} / {pc(RT.loc[ki5, '前馈集成 少拿天数'])}",
     f"{pc(RT.loc[rk, 'NTB集成 少拿天数'])} / {pc(RT.loc[ki5, 'NTB集成 少拿天数'])}", f"{pc(RT.loc[rk, 'WW 少拿天数'])} / {pc(RT.loc[ki5, 'WW 少拿天数'])}"],
    [f"学出来的 delta − δ 的中位数：{rk} / {ki5}", f"{RT.loc[rk, '前馈学出的δ−δ 中位数']:+.3f} / {RT.loc[ki5, '前馈学出的δ−δ 中位数']:+.3f}", "—", "0（带的中心，按构造）"],
]
hw5 = HWT.loc[ki5]
sections.append(f"""
<h2>九、学出来的策略长什么样：平滑吗、合理吗（第 165、165b、165c 步）</h2>
<p class="note">做法照我们复现过的 Imaki 等 2021 图 3（学出来的带跟 WW 带比）、Buehler 等 2019 图 3（学出来的持仓跟模型 delta 比）。状态："2021 年以后"四组真实合约的每一天（{A0['合约日'] / 1e4:.1f} 万个），训练没见过的只占 {pc(SSH.loc['全部', 'share_uncovered'], 2)}。描述性，不计入试验次数。</p>
{img("shape.png", 640)}
<table class="wide"><tr><td class="lay" style="width: 360px">
{table(["", "前馈集成", "不交易带集成", "对称 WW 带"], shape_rows, cls="small wide", text_cols=4)}
<p class="note">人造网格上 {len(GRR)} 条曲线（训练覆盖到、离敲入线 3% 以外）只有 {int((GRR.tv_over_range > 2).sum())} 条总变差超过极差的 2 倍。少拿 = 实际持仓 &lt; δ。</p>
</td><td class="lay" style="padding-left: 12px">
<ul>
<li><b>平滑不是问题</b>：两个网络的输出都是平滑函数，每天的变动跟 δ、WW 带差不多。</li>
<li><b>前馈学出来的是一个压平了的 δ</b>：敲入线附近、敲入后的高点少拿，跌得很深时多拿。按价格分箱看 5 个种子形状一致，逐日看分歧约两个 WW 半宽。快到期、S/S0 ≤ 0.6 时收益是线性的，δ 和只拟合方差的回归都约等于 1，它仍拿约 1.06，是净多头（深跌区快到期这一档平均 {dv('前馈集成', DEEPX):+.1f}bp / 份）。</li>
<li><b>不交易带学出来的不是围着 δ 的带</b>：多数天带整个在 δ 一侧或缩成一个点；敲入后多数价格区间只允许少拿，跌得很深时有的成员反过来（中图）；宽窄跟 gamma 几乎无关；5 个带 {pc(A0['5个带无交集'])} 的天没有交集，集成是 5 个不同策略的平均。</li>
<li><b>为什么偏向下跌合约</b>（按恒等式把不含成本的损益差拆到各区域，第 165c 步）：下跌合约减上涨合约的差，不交易带 {gap('不交易带集成', None):.0f}bp / 份，快到敲入线（还没敲入、S/S0 约 0.77–0.9）占 {pc(gap('不交易带集成', APPR) / gap('不交易带集成', None))}、敲入后驼峰（0.7–1.0）占 {pc(gap('不交易带集成', HUMP) / gap('不交易带集成', None))}（0.9 以上抵掉一部分）；前馈 {gap('前馈集成', None):.0f}，两段占 {pc(gap('前馈集成', APPR) / gap('前馈集成', None))}、{pc(gap('前馈集成', HUMP) / gap('前馈集成', None))}。少拿在接着跌的合约里赚、在反弹的合约里亏，是方向暴露。全部合约平均：驼峰区少拿是亏的（{dv('不交易带集成', HUMP):+.1f}、{dv('前馈集成', HUMP):+.1f}）；不交易带不含成本的均值差有 {pc(share_2023m('不交易带集成'))} 来自 2023 年起息合约快到敲入线的那一段（2024 年初的敲入潮）。网络的 Gain 是负的（不交易带 {sg(100 * T.loc[ENS_N, 'gain'])}%、前馈 {sg(100 * T.loc[ENS_F, 'gain'])}%），不能说成"对冲做得更好"。</li>
<li><b>对推荐的影响</b>：按事先定的全样本口径，方向警示没触发，推荐不自动改；这个口径对集成不太适用（交集带多数天为空），分区域看 {rk}、{ki5} 少拿的天数（{pc(RT.loc[rk, 'NTB集成 少拿天数'])}、{pc(RT.loc[ki5, 'NTB集成 少拿天数'])}）超过 80%。要跟推荐一起说：不是一个"带"；单个种子不可靠；两个集成的成员逐日分歧都超过一个 WW 半宽；敲入附近少拿是方向暴露，不含成本的均值差一半以上来自 2023 年起息的合约。不想要这个形状，就用对称 WW 带或 LMKW。理论上的带为什么没学出来没查清（可能的原因见报告草稿第十节）。</li>
</ul>
</td></tr></table>
""")


# ───────────────────────── 第 11 页：参考文献（从 docs/最终报告_草稿.md 的"参考文献"一节生成） ─────────────────────────
def ref_page():
    md = (ROOT / "docs" / "最终报告_草稿.md").read_text(encoding="utf-8")
    body = md[md.index("## 参考文献"):md.index("## 待核清单")].splitlines()[1:]
    blocks, cur = [], None
    for ln in body:
        ln = ln.strip()
        if not ln or ln.startswith("（作者"):
            continue
        ln = re.sub(r"\*\*(.+?)\*\*", r"\1", ln)
        ln = re.sub(r"\*(.+?)\*", r"\1", ln).replace("`", "")
        if ln.startswith("- "):
            cur[1].append(ln[2:])
        else:
            cur = [ln.rstrip("：:"), []]
            blocks.append(cur)
    html = ["".join(f"<h3>{h}</h3><ul>" + "".join(f"<li>{x}</li>" for x in it) + "</ul>" for h, it in [b]) for b in blocks]
    n = sum(len(b[1]) for b in blocks)
    left, cnt = [], 0
    for b, h in zip(blocks, html):
        if cnt < n * 0.5:
            left.append(h)
            cnt += len(b[1])
        else:
            break
    right = html[len(left):]
    return f"""<h2>参考文献（读到什么程度）</h2>
<p class="note">作者、年份、题目按本地文件和首页；期刊名定稿前再核一遍。第一组的全文在 docs/papers/，其余几组本地没有全文。</p>
<table class="wide"><tr><td class="lay refs" style="width: 380px">{"".join(left)}</td>
<td class="lay refs" style="padding-left: 12px">{"".join(right)}</td></tr></table>"""


sections.append(ref_page())


# ───────────────────────── 排版（同 build_snowball_report.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

sections = [s.replace("−", "-") for s in sections]           # 冬青黑体没有 U+2212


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


SUBDIR = Path(tempfile.gettempdir()) / "final_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出雪球的对冲方法比较（初稿） · 711 只深市个股 · 主口径 = 手续费 + 冲击（Y = 0.2）+ 涨跌停不能交易 · 推荐由带教定"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "0123456789/ +-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
FONT_DIR, F_REG, F_BOLD = str(SUBDIR), "zh-regular.ttf", "zh-bold.ttf"
arch = pymupdf.Archive(str(FIG))
arch.add(FONT_DIR)
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
if os.environ.get("REPORT_MEASURE"):
    for k, html in enumerate(sections):
        story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
        more, filled = story.place(pymupdf.Rect(WHERE.x0, WHERE.y0, WHERE.x1, WHERE.y0 + 5000))
        print(f"第 {k + 1} 节：需要 {pymupdf.Rect(filled).height:.0f}pt，可用 {WHERE.height:.0f}pt")
tmp = Path(tempfile.gettempdir()) / "final_report_tmp.pdf"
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
    tw.append((34, PAGE.height - 14), FOOT_TXT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "final_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
