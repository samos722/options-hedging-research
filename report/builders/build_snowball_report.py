"""卖出个股雪球的对冲规则：10 页报告（不续作：每份雪球跟到敲出或到期、结束当天平仓）（数字全部读 outputs/report_snowball/tables，图读 outputs/report_snowball/figs）。

python -m src.report_snowball part 0 711 && … && python -m src.report_snowball merge     （回测，见 src/report_snowball.py）
python -m report.snowball_report_data && python -m report.snowball_report_figs && python -m report.build_snowball_report [A|B]
参数：推荐规则用 A（R：自适应拆单 γ6 + 条件）还是 B（A + 手续费带 = 48c）；不给时按第 48 步事先定的标准：B 通过就推荐 B。
版式照 report/build_call_report.py。需要 PyMuPDF。字体：macOS 用冬青黑体 / 黑体，Linux 用 Noto Sans CJK SC。
"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
RS = ROOT / "outputs" / "report_snowball"
TAB, FIG = RS / "tables", RS / "figs"
OUTFILE = ROOT / "report" / "exports" / "卖出个股雪球对冲规则研究.pdf"

DAILY = "每日对冲"
A = "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板"            # 程序里的规则名（报告里只显示 NAME）
B = "48c 手续费带 γ_b1000（按方向）+ 带外按 γ6 往带边靠"
D48 = "48d 手续费带 γ_b3000（按方向）+ 带外按 γ6 往带边靠"
INC = "现任：WW γ30 + 上限 5% + 强收 + 涨跌停推迟"
NAME = {A: "规则 A：R（自适应拆单 γ6 + 条件）", B: "规则 B：A + 手续费带（48c）", DAILY: "每日对冲（基准）",
        INC: "现任：WW γ30 + 强收 + 涨跌停推迟（上限 5%）", D48: "A + 手续费带 γ_b3000（48d）"}
SHOWN = {"拆单 50% + 上限 10% + 强收 + 涨跌停推迟": "拆单 50% + 强收 + 涨跌停推迟",
         "手续费带 γ_b1000 + 带外按 γ6 往带边靠 + 上限 10%": "手续费带 γ_b1000 + 慢速（不加条件）",
         "自适应拆单 γ6 + 上限 10%": "自适应拆单 γ6（不加条件）"}
CATS = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出",
        "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]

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
CR = rd("criteria.csv")
ATT = rd("attribution.csv")
RVD = rd("rv_daily_decomp.csv")
RA = rd("rule_attrib.csv").set_index("rule")
LIQ = rd("liquidity.csv")
LC = rd("limitcost.csv").set_index("rule")
EL = rd("elig.csv")
WIN = rd("windows_主口径.csv")
LT = rd("legs_by_outcome.csv")
YEARS = [str(y) for y in range(2018, 2026)] + ["last1y"]
YL = {y: ("近1年" if y == "last1y" else y) for y in YEARS}
S711, S7, S249 = "711 · 1 月起息", "711 · 7 月起息", "另外249 · 1 月起息"
SET_LABEL = {S711: "711 只 · 1 月开始", S7: "711 只 · 7 月开始", S249: "另外 249 只 · 1 月开始"}
SCEN = {"主口径": "默认", "只算手续费": "只算手续费", "整本账 3000 万": "整本账 3000 万"}


def crit(test, scen, sample, kind, col, rule=B):
    r = CR[(CR.test == test) & (CR.scenario == scen) & (CR["sample"] == sample) & (CR.kind == kind) & (CR.rule == rule)]
    return r.iloc[0][col]


B_PASS = bool(CR[(CR.test) & (CR.scenario == "主口径") & (CR.rule == B)].better.all())
REC_TAG = (sys.argv[1] if len(sys.argv) > 1 else ("B" if B_PASS else "A")).upper()
REC, ALT = (B, A) if REC_TAG == "B" else (A, B)
TAG = {A: "A", B: "B"}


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


def show(rule):
    return NAME.get(rule, SHOWN.get(rule, rule.replace(" + 上限 10%", "")))


def leg(rule, cat, col, sample="711", kind="1 月起息", scen="主口径"):
    r = LT[(LT["sample"] == sample) & (LT.kind == kind) & (LT.scenario == scen) & (LT.rule == rule) & (LT.cat == cat)]
    return r.iloc[0][col]


# 自检：分解各项相加 = 合计
for _, x in RVD.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.event + x.resid + x.delta_net - x.fee - x.impact - x.total) < 1e-6
for r, x in RA.iterrows():
    assert abs(x.exposure + x.fee_saved + x.impact_saved - x.gain) < 1e-6
for _, x in LT.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.event + x.resid + x.delta_net - x.fee - x.impact - x.pnl) < 1e-6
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
r_rec, r_alt, r_d, r_inc = FR.loc[REC], FR.loc[ALT], FR.loc[DAILY], FR.loc[INC]
ERR_D = r_d.err
qall = RVD[RVD.b == -1].iloc[0]
q0, q4 = RVD[RVD.b == 0].iloc[0], RVD[RVD.b == 4].iloc[0]
dB = RA.loc[B]
dA = RA.loc[A]

# ───────────────────────── 第 1 页：总结 ─────────────────────────
DESC_A = ("每天把缺口（持仓 − 目标）调掉一个比例 a，a 按成交额和波动定（自适应拆单 γ6：成交额越大、波动越大调得越快）；"
          "强收或炸板日，如果不调净 delta 会和当天涨跌同方向，就一次调到目标；涨跌停日，如果不调净 delta 会和当天涨跌同方向，就推迟到第二天；"
          "任何时候净 delta 不超过名义本金的 10%；敲出或到期当天全部平掉")
DESC_B = ("在规则 A 上加一条按手续费定的不交易带：缺口在带内不调；越出带后，每天把“到带边的距离”调掉同样的比例 a。"
          "带半宽 = (3λSΓ²/2γ)^(1/3)，λ 只用手续费、按要成交的方向取（卖万 7、买万 2），γ = 1000。强收 / 炸板日、涨跌停日、10% 上限和结束当天平仓同规则 A")
SMP3 = (("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"))
t_lo = crit(True, "主口径", "711", "1 月起息", "lo")
tests = [crit(True, "主口径", s_, k_, "vs") for s_, k_ in SMP3]
tails = [crit(True, "主口径", s_, k_, "d_cvar5") for s_, k_ in SMP3]
fee_fail = [(SET_LABEL[f"{s_} · {k_}"], crit(True, "只算手续费", s_, k_, "d_cvar5")) for s_, k_ in SMP3
            if crit(True, "只算手续费", s_, k_, "d_cvar5") < -5 or crit(True, "只算手续费", s_, k_, "err") > 0.02 or crit(True, "只算手续费", s_, k_, "vs") <= 0]
FEE_PASS = bool(CR[(CR.test) & (CR.scenario == "只算手续费") & (CR.rule == B)].better.all())
fee_txt = ("只算手续费时也通过" if FEE_PASS else "只算手续费时不通过：" + "、".join(f"{n_}的尾部 {sg(v_, 1)}" for n_, v_ in fee_fail) + "，超过 −5bp 的线")
kt = [[NAME[DAILY], "0", "—", "—", "0", "0", f0(r_d.cost), f0(r_d.trades), f0(r_d.nd, 1) + "%"]]
for r in (REC, ALT, INC):
    x = FR.loc[r]
    tag = "（推荐）" if r == REC else ("（备选）" if r == ALT else "（对照）")
    kt.append([NAME[r] + tag, sg(x.gain, 1), f"{int(x.pos)}/9", sg(x.worst, 1), sg(x.dcvar5),
               sg(LAST.loc[r].gain, 1), f0(x.cost), f0(x.trades), f0(x.nd, 1) + "%"])
L1, LKI, LM0, LKK = CATS[0], CATS[6], CATS[5], CATS[4]
wa, wb = WIN[WIN.rule == A].set_index("window"), WIN[WIN.rule == B].set_index("window")
bma = wb.gain - wa.gain
LIFE = leg(DAILY, "全部", "life")
sections.append(f"""
<h1>卖出个股雪球：什么时候可以少调仓</h1>
<p class="sub">711 只深市个股 · 一年期雪球（敲出线 100%、每月观察；敲入线 75%、每天观察；票息按起息日 vol 取公允值），卖方（发行人）· 每只股票每年 1 月第一个交易日卖出一份，<b>跟到敲出或到期，不续作</b>，结束当天平掉对冲 · 2018–2025 共 8 批，加近 1 年（2025-10-30 起息），共 9 批 · 每天尾盘按收盘价对冲 · 默认成本口径 = 手续费（买万 2 / 卖万 7）+ 冲击成本（Y = 0.2，每份 300 万）</p>
<h3>推荐规则：{NAME[REC]}</h3>
<p>{DESC_B if REC == B else DESC_A}。</p>
<ul>
<li>相对每日对冲，每份合约多赚 <b>{sg(r_rec.gain, 1)}bp</b>（合约平均存续 {f0(LIFE)} 个交易日），9 批全部为正，最差一批 {sg(r_rec.worst, 1)}；最差 5% 合约的平均好 {sg(r_rec.dcvar5)}bp；近 1 年 {sg(LAST.loc[REC].gain, 1)}。</li>
<li>{"相对规则 A" if REC == B else "为什么不推荐规则 B（48c）：B 相对 A"}：{sg(FR.loc[B].vsA, 1)}（9 批里 {int((bma > 0).sum())} 批更好，最差 5% 合约 {sg(st(S711, '主口径', B, 'vsA_cvar5'), 1)}）。按第 48 步事先定的标准（第 3 页），只看 2021 年以后起息的检验批次：711 只 1 月起息 {sg(tests[0], 1)}、7 月起息 {sg(tests[1], 1)}、另外 249 只 {sg(tests[2], 1)}，{"三条都通过" if B_PASS else "均值都为正，但最差 5% 合约相对 A 依次 " + " / ".join(sg(v_, 1) for v_ in tails) + "，有超过 −5bp 的线的，没有全部通过"}（第 10 页）；{fee_txt}。</li>
<li>钱从哪来（{NAME[REC].split('：')[0]}相对每日对冲）：敞口 {sg(RA.loc[REC].exposure, 1)}、省下的手续费 {sg(RA.loc[REC].fee_saved, 1)}、冲击 {sg(RA.loc[REC].impact_saved, 1)}。卖方大部分时候 long gamma，少调时持仓顺着刚才的走势，走势延续就赚（第 7 页）。规则 B（48c）比 A 多出来的 {sg(dB.gain - dA.gain, 1)} 里，省下的成本 {sg(dB.fee_saved + dB.impact_saved - dA.fee_saved - dA.impact_saved, 1)}、敞口 {sg(dB.exposure - dA.exposure, 1)}。</li>
</ul>
<h3>备选：{NAME[ALT]}</h3>
<p>{DESC_A if ALT == A else DESC_B}。平均 {sg(r_alt.gain, 1)}bp/份（9/9），最差 5% 合约 {sg(r_alt.dcvar5)}；{"这是第三阶段定下的雪球推荐规则，规则 B 只在它上面加了带。" if ALT == A else ""}</p>
{table(["", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "近 1 年", "交易成本", "调仓次数", "平均 |净 delta|"], kt, cls="wide", hl=hlrule)}
<p class="note">单位：每份合约从起息到平仓一共多少 bp（占名义本金），相对每日对冲；交易成本、调仓次数、净 delta 是绝对值（含平仓那笔）。“最差 5% 合约”：每批把合约按盈亏排序，最差 5% 的平均比每日对冲好多少。711 只、1 月起息、默认成本口径。“现任”是第二阶段的规则，放在这里作对照。</p>
<h3>另外三点</h3>
<ul>
<li><b>每日对冲本身每份 {sg(qall.total)}bp，由实现波动 vs 起息日 vol 决定</b>：卖方 long gamma，实现波动高于起息日 vol（定票息用的 vol）时赚（最高一档 {sg(q4.total)}），低于时亏（最低一档 {sg(q0.total)}），和卖出 call 正好相反（第 7 页）。</li>
<li><b>按结局拆开（第 8–9 页）</b>：{pct(leg(DAILY, L1, 'share'))} 在第 1 个月就敲出，每日对冲下每份 {sg(leg(DAILY, L1, 'pnl'))}bp；敲入后到期的占 {pct(leg(DAILY, LKI, 'share'))}，每份 {sg(leg(DAILY, LKI, 'pnl'))}bp；没敲入也没敲出、一直到期的只有 {pct(leg(DAILY, LM0, 'share'), 1)}，但每份 {sg(leg(DAILY, LM0, 'pnl'))}bp（付满票息，股价横盘，gamma 赚不回来）。两条规则在每一类上都比每日对冲多赚，敲入后再敲出的那类最多（规则 B 每份 {sg(leg(B, LKK, 'gain'))}bp）。</li>
<li><b>平仓和封板的代价都不大</b>：结束当天把对冲卖掉，每日对冲平均每份花 {f0(leg(DAILY, '全部', 'unwind'), 1)}bp；敲入后敲出的那类，结束前一天平均还拿着名义本金 {pct(leg(DAILY, LKK, 'q_end') / 100)} 的股票。卖方大部分时候涨了要卖、跌了要买，收盘涨停照样能卖、跌停照样能买：同一份合约假设封板也能成交再跑一遍，每日对冲每份只差 {sg(LC.loc[DAILY].cost, 1)}bp（卖出 call 报告里是每年 −104bp）。</li>
</ul>
<p class="note">页码：2 设定 · 3 方法 · 4 拆单和手续费带长什么样 · 5 各规则的收益、尾部和对冲误差 · 6 按起息批次对比 · 7 PnL 归因 · 8–9 按结局拆开 · 10 稳健性与成本</p>
""")

# ───────────────────────── 第 2 页：设定 ─────────────────────────
n_open = int(rd("legs_by_year.csv").set_index("window").loc["last1y", CATS[7]])
sections.append(f"""
<h2>一、设定</h2>
<table class="wide">
<tr><th style="width: 120px">项目</th><th>取值</th></tr>
<tr><td>标的</td><td>深市个股 711 只：2018–2025 每一年和近 1 年都有完整数据。日线前复权；涨跌停价用不复权价，主板 ST 期间按 5%。</td></tr>
<tr><td>检验样本：另外 249 只</td><td>同一份标的清单里、不在 711 只里的股票，<b>没用来设计规则，专门用来检验</b>。只算当年至少有 200 个交易日、起息前至少有 60 个交易日历史的年份：2019–2025 和近 1 年依次 87、117、144、175、204、229、241、249 只，共 8 批。</td></tr>
<tr><td>合约</td><td>一年期（252 个交易日）雪球，名义本金 300 万元，<b>卖方</b>（发行人）。<b>敲出</b>：起息后每 21 个交易日观察一次（第一次在第 21 天，没有锁定期），收盘 ≥ 期初价即敲出，付 票息 × 存续天数 ÷ 252。<b>敲入</b>：每天观察，收盘 ≤ 期初价的 75% 即敲入。<b>到期没敲出</b>：没敲入，付满一年票息；敲入了，持有人承担 max(1 − S/S0, 0)。损益不含本金。</td></tr>
<tr><td>票息</td><td>起息当天按当天的 vol（起息日 vol）取公允票息（四条腿现值 = 0，没有加发行人的利润），存续期内不变。个股 vol 高，票息也高：711 只 1 月起息的合约，票息中位数约 41%（年化）。</td></tr>
<tr><td>起息批次</td><td>每只股票在每年 1 月第一个交易日起息一份（2018–2025 共 8 批），加近 1 年（2025-10-30 起息），共 9 批；稳健性：7 月第一个交易日起息（2018-07 到 2024-07，7 批）。<b>每份跟到敲出或到期，不续作</b>：敲出后这只股票这一批就结束了。近 1 年那批到数据末尾（2026-10-29）只有 242 个交易日，没敲出的 {n_open} 份按模型价值记，不平仓。</td></tr>
<tr><td>定价与 greeks</td><td>Black–Scholes 有限差分（Crank–Nicolson），r = 2%、q = 0，参数里只有 vol 逐日更新。价值、delta、gamma、vega 按“vol 档 × 已过交易日 × S/S0 × 是否已敲入”查表（vol 网格 10%–100%，相邻两档插值；对票息线性），theta = V(第 d+1 天) − V(第 d 天)，同一张表。</td></tr>
<tr><td>估值 vol 与日波动</td><td>σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250（年化，只用当天收盘及以前的数据），每天更新，用来查表估值、算 delta。起息当天的 σ 就是定票息用的 vol，下称起息日 vol。日波动 = σ ÷ √252。</td></tr>
<tr><td>对冲目标</td><td>持股 = 查表 delta × 名义本金（份数）。障碍附近 delta 很大，对冲目标按 ±200% 名义本金封顶（只作用于对冲）。净 delta = 实际持股 − 目标，占名义本金。</td></tr>
<tr><td>成交</td><td>每天尾盘按收盘价成交；按手（100 股）取整；<b>收盘涨停买不进、跌停卖不出</b>（该方向顺延）。起息当天建仓；<b>敲出或到期当天收盘全部平仓</b>，卖不出时顺延到下一个交易日（最多 10 天）。</td></tr>
<tr><td>手续费</td><td>买入万 2，卖出万 7（含印花税）。</td></tr>
<tr><td>冲击成本</td><td>每笔冲击率 = Y · 日波动 · √φ · min(1, √(φ/0.1%))，φ = 这笔成交金额 ÷ 前 20 日均成交额（小单近似线性、大单按平方根，Bucci 等 2019）。Y = 0.2，取文献范围（0.2–0.6）的下端。</td></tr>
<tr><td>成本口径</td><td><b>默认成本口径</b> = 手续费 + 冲击（每份 300 万）。另报“只算手续费”和“整本账 3000 万”（每份 3000 万，冲击更大）。</td></tr>
</table>
<h3>比较的对冲规则（第 5 页）</h3>
{table(["规则族", "参数", "做法"], [
    ["每日对冲（基准）", "—", "每天收盘调到目标"],
    ["固定间隔", "每 2 / 3 / 5 天", "隔 k 天调一次，调到目标"],
    ["固定带", "±1% / 2% / 3% / 5%", "净 delta 超出带才调，调到带边"],
    ["WW 不交易带", "γ = 10 / 30 / 100 / 300，上限 10%", "半宽 (3λSΓ²/2γ)^(1/3)，越出调到带边；λ = 单边手续费（卖万 7、买万 2）+ 典型一笔（2% 名义本金）的冲击率"],
    ["拆单", "每天调掉缺口的 30% / 50% / 75%，上限 10%", "冲击随单量凹，分几天做更省"],
    ["自适应拆单", "γ = 6，上限 10%", "每天调掉缺口的 a = 1 − exp(−κ)，κ = √(γ·日波动·日均成交额·√0.1% ÷ (Y·名义本金))，截在 [0.05, 1]：成交额越大、波动越大，调得越快"],
    ["手续费带 + 慢速", "γ = 1000，上限 10%", "只用手续费（按方向）定带；越出带后每天把到带边的距离调掉 a（同自适应拆单），不加条件"],
    ["加条件", "见第 4 页", "现任、拆单 50%、规则 A、规则 B、48d：在上面几种之上加强收 / 炸板 / 涨跌停的处理"],
], cls="wide small", text_cols=3)}
<p class="note">所有规则在起息日建仓、在结束当天平仓，这两天不受规则约束。γ 是带宽或速度的旋钮，不代表偏好。“上限 10%”：任何时候 |净 delta| ≤ 名义本金的 10%，超出的部分照调。后面的表和图里规则名省略“+ 上限 10%”。</p>
""")

# ───────────────────────── 第 3 页：方法 ─────────────────────────
sections.append(f"""
<h2>二、方法：PnL 记账、归因和评价</h2>
<h3>逐日 PnL（每份合约，名义本金为 1，卖方）</h3>
<div class="box">
<p>日 PnL = 期权重估 + 股票盈亏 − 资金成本 − 手续费 − 冲击。<b>期权重估</b> = −(V<sub>t</sub> − V<sub>t−1</sub>)，V 是持有人一方的价值（四条腿合计，不含本金），负号是因为卖方在 V 涨时亏；结束当天 V 换成实际支付（敲出付票息、到期付满票息或收持有人亏的本金）。<b>股票盈亏</b> = q<sub>t−1</sub> × ΔS<sub>t</sub>（昨收持股 × 今天涨跌）。<b>资金成本</b>：对冲仓位按 r = 2% 融资，拆 greeks 时并入 theta。</p>
<p>期权重估按 greeks 拆开：−[ δ·ΔS + ½Γ·ΔS² + θ + ν·Δσ ] − 跳变 − 高阶残差。δ、Γ、θ、ν 都是前一天收盘的值；<b>跳变</b> = 敲入、敲出、到期当天价值的跳动里泰勒展开解释不了的部分；<b>高阶残差</b> = 其他日子的剩余。障碍附近 delta 变化很快，二阶展开解释不全，雪球的高阶残差比 call 大得多。</p>
<p><b>delta 净额</b> = 期权的 −δ·ΔS + 股票 q·ΔS = 昨天收盘的净 delta × 今天涨跌。少调仓的规则在这一项上比每日对冲多出来（或少掉）的部分，叫<b>敞口</b>。</p>
</div>
<p>所以 规则 − 每日对冲 = <b>敞口</b> + <b>省下的手续费</b> + <b>省下的冲击</b>（资金成本之差并入敞口）。gamma、theta、vega、跳变、残差各规则完全一样（同一条期权路径），规则改变不了它们。</p>
<h3>每份合约从起息到平仓</h3>
<p>从起息日收盘建仓算起，到敲出或到期当天收盘平仓为止，平仓那笔的手续费和冲击都算在里面。合约之间存续长短差很多：第 1 个月就敲出的只有 21 个交易日，走到到期的 252 个，平均 {f0(LIFE)} 个，所以下面的数都是<b>每份合约一共多少 bp</b>，不折成每年。</p>
<p class="note">研究日志第 41–50 步是按“敲出当天按新期初价续作、一年一个窗口、窗口结束时按模型价值记”算的；那一版放在 outputs/report_snowball/续作版/。两版里每批的第一份雪球在敲出前逐日一样，不同的是续作版把一年里的几份连在一起、敲出时不平仓。</p>
<h3>评价：一律相对每日对冲，同一份合约配对相减</h3>
<table class="wide">
<tr><th style="width: 150px">指标</th><th>定义</th></tr>
<tr><td>平均多赚</td><td>每批 711 份合约“规则 − 每日对冲”的平均，再对 9 批取平均（bp/份）。另报：为正的批次数、最差一批、按批算的 95% 区间、单份合约更好的比例。</td></tr>
<tr><td>最差 5% 合约（尾部）</td><td>每批按合约总 PnL 排序，取最差 5% 的平均；报规则与每日对冲之差，正 = 尾部更好。另报最差的那一批。</td></tr>
<tr><td>对冲误差</td><td>每份合约逐日 PnL 的标准差 × √天数（bp，整个存续期）。每日对冲 {f0(ERR_D)}bp，各规则在 {f0(FR.err.min())}–{f0(FR.err.max())}bp：大头是雪球本身的盈亏波动，各规则一样；少调仓留下的净 delta 让它变大。</td></tr>
<tr><td>交易成本、调仓次数、净 delta</td><td>手续费与冲击分开记，含建仓和平仓；平均 |净 delta| 占名义本金（存续期内）。</td></tr>
</table>
<h3>规则 B 替换规则 A 的标准（第 48 步，看结果之前定好）</h3>
<p>规则 B 只在规则 A 上加了一条带。第 48 步事先定的标准（原来按续作的窗口定，这里照搬到每批合约上）：只看 2021 年以后起息的检验批次（711 只 1 月起息 6 批、7 月起息 4 批、另外 249 只 6 批），默认成本口径下同时满足下面三条才推荐它：</p>
<ul>
<li>① <b>三种样本里都比规则 A 多赚</b>；</li>
<li>② <b>逐批稳定</b>：711 只 1 月起息的 6 个检验批次里至少 5 个更好，且按批算的 95% 区间下端 &gt; 0；</li>
<li>③ <b>尾部不变差</b>：三种样本里，最差 5% 合约的平均都不比规则 A 差 5bp 以上，对冲误差不比规则 A 高 2% 以上。</li>
</ul>
<p class="note">另报全部批次、只算手续费、整本账 3000 万（第 10 页）。2016–2017 年起息的两批没有参与规则 A、B 的设计，单独报告：规则 A {sg(EARLY.loc[A].gain, 1)}、规则 B {sg(EARLY.loc[B].gain, 1)}（bp/份，相对每日对冲）。</p>
""")

# ───────────────────────── 第 4 页：拆单和手续费带 ─────────────────────────
ex = pd.read_csv(RS / "example_000651_2020.csv", parse_dates=["date"], index_col="date")
ee = int(ex.end_idx.iloc[0])
exx = ex.iloc[: ee + 1]
ki_d = exx[exx.event == "KI"].index[0]
ndB = exx.c48 - exx.target
sections.append(f"""
<h2>三、拆单和手续费带长什么样</h2>
<table class="wide"><tr>
<td class="lay" style="width: 470px">{img("band_static.png", 465)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<p><b>规则 A</b>（每天收盘依次判断）：① 目标 = 查表 delta（±200% 封顶）；② 缺口 = 昨天的持仓 − 目标，今天调掉缺口的 a（a 按成交额和波动定，成交大的股票接近 1）；③ 强收或炸板日：如果不调，净 delta 和当天涨跌同方向 → 一次调到目标；④ 涨跌停日：如果不调，净 delta 和当天涨跌同方向 → 今天不调，第二天再调；⑤ |净 delta| &gt; 10% 时调回 10%；⑥ 敲出或到期当天全部平掉。</p>
<p><b>规则 B</b>：② 换成“缺口在带内不调；越出带后调掉 a × (|缺口| − 半宽)”，即每天往带边靠，不往目标靠。其余同规则 A。</p>
<p class="note">左图：vol 35%、公允票息时。上排：目标持股（查表 delta），实线未敲入、虚线已敲入；下排：规则 B 的手续费带（未敲入），画成“持仓 − 目标”。持仓多于目标时要卖（万 7），所以上沿比下沿宽。带宽跟着 gamma：离到期越近、越靠近敲入线越宽，1 个月时最宽约 10%，和上限差不多。敲出线、敲入线上的尖刺来自定价表在障碍处的 gamma（有限差分），回测用的是同一张表。</p>
</td></tr></table>
<table class="wide"><tr>
<td class="lay" style="width: 520px">{img("band_path.png", 515)}</td>
<td class="lay" style="font-size: 8.4px; padding-left: 8px">
<div class="box">
<p><b>三类日子</b>（和卖出 call 报告同一套定义）：</p>
<ul>
<li><b>强收</b>：上涨日收在当天振幅的最上面 20%，下跌日收在最下面 20%；要求 20 日均成交额 ≥ 1 亿、当天不是涨跌停。</li>
<li><b>炸板</b>：盘中碰到过涨停价或跌停价，收盘没封住。</li>
<li><b>涨跌停</b>：收盘涨停或跌停。</li>
</ul>
<p><b>为什么一个调完、一个推迟</b>：强收、炸板后第二天平均往回走，留着和当天同方向的净 delta 会亏；收盘涨跌停后第二天平均接着走，留着反而赚（研究日志第 37 步：涨停延续）。</p>
</div>
<p class="note">左图：格力电器 2020 年 1 月 2 日起息的一份（票息 {pct(ex.coupon.iloc[0], 1)}）。{ki_d.month} 月 {ki_d.day} 日疫情下跌中敲入，之后一直在期初价以下，{exx.index[ee].month} 月 {exx.index[ee].day} 日（第 {ee} 个交易日，第 {ee // 21} 个观察日）收盘回到期初价以上敲出，当天把对冲全部卖掉：前一天目标持股是名义本金的 {f0(exx.target.iloc[ee - 1])}%。每日对冲下这份赚 {f0(exx.pnl_daily.sum() * 1e4)}bp，规则 A {f0(exx.pnl_rec.sum() * 1e4)}、规则 B {f0(exx.pnl_c48.sum() * 1e4)}。格力成交额大，规则 A 几乎每天调完缺口（{int(exx.rec_traded.sum())} / {ee + 1} 天有成交）；规则 B 在带里不动（{int(exx.c48_traded.sum())} 天有成交）。敲出前的 11 月目标持股在 {f0(exx.loc[f'{exx.index[ee].year}-11-01':].target.iloc[:-1].min())}%–{f0(exx.loc[f'{exx.index[ee].year}-11-01':].target.max())}% 之间大幅摆动，规则 B 的缺口一度顶到 ±10% 上限。</p>
</td></tr></table>
""")

# ───────────────────────── 第 5 页：各规则 ─────────────────────────
order = FR.sort_values("gain", ascending=False)
ft = []
for rname, x in order.iterrows():
    ft.append([show(rname), {"拆单": "拆单", "手续费带": "手续费带", "加条件": "加条件", "基准": "基准", "固定间隔": "固定间隔", "固定带": "固定带", "WW 带": "WW 带"}[x.family],
               sg(x.gain, 1), f"{int(x.pos)}/9", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err),
               f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), f0(x.nd, 1) + "%"])
unc = FR[FR.family.isin(["固定间隔", "固定带", "WW 带", "拆单", "手续费带"])]
ev5, ww10 = FR.loc["每 5 天"], FR.loc["WW γ10 + 上限 10%"]
cond = FR[FR.family == "加条件"]
fbu = FR.loc["手续费带 γ_b1000 + 带外按 γ6 往带边靠 + 上限 10%"]
better_mean_unc = unc[unc.gain >= FR.loc[REC].gain - 1e-9]
sections.append(f"""
<h2>四、各对冲规则：收益、尾部和对冲误差</h2>
<table class="wide"><tr><td class="lay" style="width: 520px">{img("frontier.png", 515)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">默认成本口径，711 只 1 月起息，9 批；平均多赚、最差一批、最差 5% 合约相对每日对冲（bp/份），对冲误差、手续费、冲击、调仓、净 delta 是绝对值。左图横轴断开，固定间隔的两个点画在左边窄栏里。</p>
<ul style="font-size: 8.4px">
<li><b>不加条件的规则也都多赚</b>（{sg(unc.gain.min(), 1)} 到 {sg(unc.gain.max(), 1)}）：卖方 long gamma，少调就是让持仓顺着走势，走势延续就赚。但调得越少，尾部和误差越差：每 5 天平均最高（{sg(ev5.gain, 1)}），最差 5% 合约 {sg(ev5.dcvar5)}、误差多 {pct(ev5.err_rel)}；WW γ10 {sg(ww10.gain, 1)}，但尾部最差那一批 {sg(ww10.dcvar5_min)}。</li>
<li><b>加条件的 5 条（★）尾部都好</b>：平均 {sg(cond.gain.min(), 1)} 到 {sg(cond.gain.max(), 1)}，尾部 {sg(cond.dcvar5.min())} 到 {sg(cond.dcvar5.max())}，尾部最差一批都不低于 {sg(cond.dcvar5_min.min())}。规则 A、B 的误差只比每日对冲高 {pct(FR.loc[A].err_rel, 1)}、{pct(FR.loc[B].err_rel, 1)}。</li>
<li>平均和规则 B 一样多或更多的只有不加条件的 {"、".join(show(r_) for r_ in better_mean_unc.index)}，它们的尾部最差一批都不高于 {sg(better_mean_unc.dcvar5_min.max())}。只有带、不加条件（手续费带 + 慢速，{sg(fbu.gain, 1)}）平均和规则 A 差不多，但尾部 {sg(fbu.dcvar5)}、最差一批 {sg(fbu.dcvar5_min)}（规则 A：{sg(FR.loc[A].dcvar5)}、{sg(FR.loc[A].dcvar5_min)}）。</li>
</ul></td></tr></table>
{table(["规则", "类别", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "尾部最差一批", "对冲误差", "手续费", "冲击", "调仓次数", "|净 delta|"], ft,
       cls="wide small", hl=hlrule, text_cols=2)}
""")

# ───────────────────────── 第 6 页：按起息批次 ─────────────────────────
wt = []
for r in (REC, ALT):
    w = WIN[WIN.rule == r].set_index("window")
    wt.append([NAME[r] + "：多赚"] + [sg(w.loc[y].gain, 1) for y in YEARS] + [sg(FR.loc[r].gain, 1)])
    wt.append(["　最差 5% 合约"] + [sg(w.loc[y].dcvar5) for y in YEARS] + [sg(FR.loc[r].dcvar5)])
    wt.append(["　单份合约更好的比例"] + [pct(w.loc[y].better) for y in YEARS] + [pct(FR.loc[r].better)])
wt.append(["规则 B − 规则 A"] + [sg(bma.loc[y], 1) for y in YEARS] + [sg(FR.loc[B].vsA, 1)])
wd = WIN[WIN.rule == DAILY].set_index("window")
wt.append(["每日对冲本身的 PnL"] + [sg(wd.loc[y].pnl) for y in YEARS] + [sg(FR.loc[DAILY].pnl)])
neg_tail = [YL[y] for y in YEARS if wb.loc[y].dcvar5 < 0]
y_bmax, y_dmax = wb.gain.idxmax(), wd.pnl.idxmax()
sections.append(f"""
<h2>五、推荐规则和备选 vs 每日对冲：按起息批次</h2>
{img("windows.png", 760)}
{table(["起息", *[YL[y] for y in YEARS], "平均"], wt, cls="wide small", hl=lambda i, r: "hl" if i < 3 else ("hb" if i < 6 else ""))}
<ul>
<li>两条规则每一批都比每日对冲好：规则 A {sg(wa.gain.min(), 1)} 到 {sg(wa.gain.max(), 1)}，规则 B {sg(wb.gain.min(), 1)} 到 {sg(wb.gain.max(), 1)}；规则 B {"每一批都比规则 A 多" if (bma > 0).all() else f"有 {int((bma > 0).sum())} 批比规则 A 多"}（{sg(bma.min(), 1)} 到 {sg(bma.max(), 1)}）。</li>
<li>每日对冲本身的 PnL 逐批在 {sg(wd.pnl.min())} 到 {sg(wd.pnl.max())} 之间，正负由那一批的实现波动决定。规则多赚最多的是 {YL[y_bmax]} 年那批（{sg(wb.loc[y_bmax].gain, 1)}）{"，也是每日对冲本身赚得最多的一批" if y_bmax == y_dmax else f"；每日对冲本身赚得最多的是 {YL[y_dmax]} 年那批（{sg(wd.loc[y_dmax].pnl)}）"}。同一批的合约同一天起息，大盘行情相同，结局也接近（第 9 页），所以批与批之间差得多。</li>
<li>规则 B 的最差 5% 合约{"在 " + "、".join(neg_tail) + " 年那批比每日对冲略差" if neg_tail else "每一批都不比每日对冲差"}。单份合约约 {pct(1 - FR.loc[REC].better)} 比每日对冲差：规则的好处要靠很多份合约平均出来。</li>
</ul>
<p class="note">按批算的 95% 区间：规则 A 相对每日对冲 [{sg(FR.loc[A].lo, 1)}, {sg(FR.loc[A].hi, 1)}]，规则 B [{sg(FR.loc[B].lo, 1)}, {sg(FR.loc[B].hi, 1)}]；规则 B 相对规则 A [{sg(st(S711, '主口径', B, 'vsA_lo'), 1)}, {sg(2 * FR.loc[B].vsA - st(S711, '主口径', B, 'vsA_lo'), 1)}]。</p>
""")

# ───────────────────────── 第 7 页：PnL 归因 ─────────────────────────
rvt = []
for _, x in RVD.sort_values("b", key=lambda s_: s_.replace(-1, 99)).iterrows():
    k = int(x.b)
    lab = "全部" if k < 0 else f"{x.lo:.2f}–{x.hi:.2f}"
    gA = FR.loc[A].gain if k < 0 else x.gain_A
    gB = FR.loc[B].gain if k < 0 else x.gain_B
    rvt.append([lab, f0(x.n), sg(x.gamma), sg(x.theta), sg(x.vega), sg(x.event), sg(x.resid), sg(x.delta_net),
                sg(-(x.fee + x.impact)), sg(x.total), pct(x.ko), pct(x.ki), f0(x.life), sg(gA, 1), sg(gB, 1)])
rt = []
for rname in RA.sort_values("gain", ascending=False).index:
    x = RA.loc[rname]
    rt.append([show(rname), sg(x.delta_net, 1), sg(-x.fee, 1), sg(-x.impact, 1), sg(x.total, 1), sg(x.gain, 1), sg(x.exposure, 1),
               sg(x.gain_hi, 1), sg(x.gain_lo, 1)])
COMMON = qall.gamma + qall.theta + qall.vega + qall.event + qall.resid
mid = RVD[RVD.b.isin([1, 2, 3])]
sections.append(f"""
<h2>六、各对冲规则的 PnL 归因（greeks 分解）</h2>
<p><b>所有规则共同的部分</b>：每日对冲，按实现波动 ÷ 起息日 vol（σ0，定票息用的 vol）把合约五等分（bp/份）；实现波动 = 存续期内日收益的年化标准差。</p>
{table(["实现 / σ0", "合约数", "gamma", "theta（含资金）", "vega", "跳变", "高阶残差", "delta 净额", "手续费 + 冲击", "合计", "敲出占比", "敲入占比", "平均存续", "规则 A 多赚", "规则 B 多赚"], rvt,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[54, 32, 38, 54, 32, 30, 40, 42, 50, 38, 38, 38, 38, 44, 44])}
<ul>
<li><b>卖方 long gamma，实现波动越高越赚</b>：最低一档合计 {sg(q0.total)}，最高一档 {sg(q4.total)}。两头存续短一些（{f0(q0.life)}、{f0(q4.life)} 天，中间三档 {f0(mid.life.min())}–{f0(mid.life.max())} 天）。vega 同向（{sg(q0.vega)} / {sg(q4.vega)}）：估值 vol 跟着实现波动更新。</li>
<li><b>高阶残差为负</b>（{sg(qall.resid)}）：障碍附近 delta 一天变很多，二阶展开高估了卖方的 gamma 收益。<b>跳变</b> {sg(qall.event)}：敲入、敲出、到期当天价值的跳动。每日对冲的 delta 净额只有 {sg(qall.delta_net, 1)}，其中封板约 {sg(LC.loc[DAILY].cost, 1)}。</li>
</ul>
<table class="wide"><tr>
<td class="lay" style="width: 318px">{img("rule_decomp.png", 312)}</td>
<td class="lay" style="padding-left: 6px">
<p style="font-size: 8.4px"><b>各规则不同的部分</b>：gamma + theta + vega + 跳变 + 残差 = {sg(COMMON, 1)}，各规则相同；下表是其余三项和合计（bp/份）。</p>
{table(["规则", "delta净额", "手续费", "冲击", "合计", "多赚", "其中敞口", "实现&gt;σ0", "实现≤σ0"], rt, cls="wide small", hl=hlrule)}
<p class="note">“多赚”= 规则合计 − 每日对冲合计 = 敞口 + 省下的手续费 + 省下的冲击（左图三段）。最后两列：实现波动高于 / 不高于起息日 vol 的合约（{int(dA.n_hi)} / {int(dA.n_lo)} 份）各自的多赚。</p>
<ul style="font-size: 8.4px">
<li>雪球上所有少调的规则，钱都主要来自敞口（规则 A：{sg(dA.gain, 1)} 里 {sg(dA.exposure, 1)}；规则 B：{sg(dB.gain, 1)} 里 {sg(dB.exposure, 1)}）：long gamma 时不调完，持仓顺着走势，走势延续就赚。这和卖出 call 不同，那边不加条件的规则敞口接近 0。</li>
<li>两条规则在实现波动高、低两组都多赚（规则 B：{sg(dB.gain_hi, 1)} / {sg(dB.gain_lo, 1)}），实现波动高时多得多。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 8–9 页：按结局拆开 ─────────────────────────
ot = []
for c in CATS + ["全部"]:
    ot.append([c, f"{f0(leg(DAILY, c, 'n'))}（{pct(leg(DAILY, c, 'share'))}）", f0(leg(DAILY, c, "life")), pct(leg(DAILY, c, "coupon")),
               f0(leg(DAILY, c, "x_end"), 2), sg(leg(DAILY, c, "opt")), sg(leg(DAILY, c, "stock") + leg(DAILY, c, "fin")),
               sg(leg(DAILY, c, "gamma")), sg(leg(DAILY, c, "theta")), sg(leg(DAILY, c, "vega")), sg(leg(DAILY, c, "event") + leg(DAILY, c, "resid")),
               sg(leg(DAILY, c, "delta_net")), sg(-(leg(DAILY, c, "fee") + leg(DAILY, c, "impact"))), sg(leg(DAILY, c, "pnl")),
               sg(leg(DAILY, c, "pnl_cvar5")) if pd.notna(leg(DAILY, c, "pnl_cvar5")) else "—"])
tot_gB = leg(B, "全部", "gain_sum")
gt = []
for c in CATS + ["全部"]:
    gt.append([c, sg(leg(A, c, "gain"), 1), sg(leg(B, c, "gain"), 1), sg(leg(B, c, "gain") - leg(A, c, "gain"), 1), pct(leg(B, c, "better")),
               sg(leg(B, c, "exposure"), 1), sg(leg(B, c, "fee_saved"), 1), sg(leg(B, c, "impact_saved"), 1), pct(leg(B, c, "gain_sum") / tot_gB),
               pct(leg(DAILY, c, "q_end") / 100), f0(leg(DAILY, c, "unwind"), 1)])
c_ki_ko, c_m0 = CATS[4], CATS[5]
pn = {c: leg(DAILY, c, "pnl") for c in CATS}
neg_cats = [c for c in CATS if pn[c] < 0]
bma_cat = {c: leg(B, c, "gain") - leg(A, c, "gain") for c in CATS}
bneg = [c for c in CATS if bma_cat[c] < 0]
sections.append(f"""
<h2>七、按结局拆开（一）：每日对冲下每份合约的盈亏</h2>
{img("outcome.png", 760)}
{table(["结局", "份数（占比）", "存续天数", "票息", "结束 S/S0", "期权端", "股票 + 资金", "gamma", "theta", "vega", "跳变 + 残差", "delta 净额", "成本", "合计", "最差 5%"], ot,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[80, 62, 36, 34, 40, 44, 46, 36, 44, 32, 44, 40, 34, 38, 38])}
<p class="note">711 只 1 月起息，9 批共 {f0(leg(DAILY, '全部', 'n'))} 份，默认成本口径；单位是每份合约从起息到平仓一共多少 bp。票息是起息时的年化票息；“期权端”= 卖方在期权这一头的盈亏（敲出时付票息、到期付满票息为负，敲入后到期收持有人亏的本金为正）；“股票 + 资金”是对冲那一头；期权端 + 股票 + 资金 − 成本 = 合计。另一种拆法：gamma、theta（含资金成本）、vega、跳变 + 残差、delta 净额，减去成本（手续费 + 冲击，含平仓）也等于合计。“最差 5%”是这一类里最差 5% 份的平均（份数少于 20 不报）。</p>
<ul>
<li><b>每日对冲下，结局决定盈亏的符号</b>：敲出的四类依次 {" / ".join(sg(pn[c]) for c in CATS[:4])}（第 1 个月、第 2–3、4–6、7–12 个月）；敲入后敲出 {sg(pn[c_ki_ko])}、敲入后到期 {sg(pn[CATS[6]])}；没敲入也没敲出一直到期最差（{sg(pn[c_m0])}，付满票息，股价横盘，gamma 赚不回来）。为负的是：{"、".join(neg_cats)}。</li>
<li>期权这一头和对冲那一头几乎抵消：敲入后到期这一类，卖方从持有人那里收 {sg(leg(DAILY, CATS[6], 'opt'))}，对冲的股票和资金亏 {sg(leg(DAILY, CATS[6], 'stock') + leg(DAILY, CATS[6], 'fin'))}。对冲规则只改变“股票 + 资金”和成本这两列。</li>
</ul>
""")

lb = pd.read_csv(TAB / "legs_by_year.csv").set_index("window").reindex(YEARS)
yt = []
for y in YEARS:
    row = lb.loc[y]
    tot = row.sum()
    yt.append([YL[y], f0(tot)] + [pct(row[c] / tot) for c in CATS])
CS = ["第 1 月敲出", "第 2–3 月", "第 4–6 月", "第 7–12 月", "敲入后敲出", "到期未敲入", "到期已敲入", "未了结"]
xs, negs, ncell, nm0 = [], [], 0, []
for s_, k_ in SMP3:
    for scen in ("主口径", "只算手续费"):
        h = LT[(LT["sample"] == s_) & (LT.kind == k_) & (LT.scenario == scen) & (LT.rule == B)].set_index("cat")
        xs.append([SET_LABEL[f"{s_} · {k_}"], SCEN[scen]] + [sg(h.loc[c].gain) if c in h.index else "—" for c in CATS + ["全部"]])
        if scen == "主口径" and CATS[5] in h.index:
            nm0.append(int(h.loc[CATS[5]].n))
        for c in CATS:
            ncell += int(c in h.index)
            if c in h.index and h.loc[c].gain < 0:
                negs.append(f"{SET_LABEL[f'{s_} · {k_}']}、{SCEN[scen]}的“{CS[CATS.index(c)]}”（{sg(h.loc[c].gain)}，{int(h.loc[c].n)} 份）")
shr = (lb[CATS].T / lb[CATS].sum(axis=1)).T
ki_hi = [YL[y] for y in YEARS if shr.loc[y, CATS[6]] >= 0.3]
ko1_hi = [YL[y] for y in YEARS if shr.loc[y, CATS[0]] >= 0.5]
sections.append(f"""
<h2>七、按结局拆开（二）：两条规则相对每日对冲</h2>
{table(["结局", "A − 每日对冲", "B − 每日对冲", "B − A", "B 更好的比例", "B：敞口", "B：省手续费", "B：省冲击", "占 B 全部多赚", "结束前一天持股", "平仓成本"], gt,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[92] + [56] * 10)}
<p class="note">711 只 1 月起息、默认成本口径；每份合约从起息到平仓一共多少 bp。“占 B 全部多赚”= 这一类所有份的多赚之和 ÷ 全部份的多赚之和。最后两列是每日对冲：结束前一天的持股（占名义本金）、结束当天平仓的手续费 + 冲击（bp）。</p>
<ul>
<li><b>两条规则在每一类上都比每日对冲多赚</b>：敲入后敲出那类最多（规则 B 每份 {sg(leg(B, c_ki_ko, 'gain'))}，其中敞口 {sg(leg(B, c_ki_ko, 'exposure'))}）。份数最多的第 1 个月敲出贡献了规则 B 全部多赚的 {pct(leg(B, CATS[0], 'gain_sum') / tot_gB)}。</li>
<li>规则 B 比 A {"在每一类上都多" if not bneg else "多，例外是" + "、".join(f"“{c}”（{sg(bma_cat[c], 1)}，{f0(leg(DAILY, c, 'n'))} 份）" for c in bneg)}：股价长期横盘时，带内不调留下的净 delta 来回亏。</li>
<li>敲入以后股价在期初价下方，delta 大，结束前一天还拿着名义本金 {pct(leg(DAILY, c_ki_ko, 'q_end') / 100)}（敲入后敲出）到 {pct(leg(DAILY, CATS[6], 'q_end') / 100)}（敲入后到期）的股票，平仓那一笔花 {f0(leg(DAILY, c_ki_ko, 'unwind'), 1)}–{f0(leg(DAILY, CATS[6], 'unwind'), 1)}bp。</li>
</ul>
<h3>规则 B − 每日对冲，按结局：三种样本、两种成本口径（bp/份）</h3>
{table(["样本", "成本口径", *CS, "全部"], xs, cls="wide small", text_cols=2, widths=[110, 62] + [56] * 9)}
<p class="note">{f"{ncell} 格全部为正。" if not negs else f"{ncell} 格里只有" + "；".join(negs) + "为负，其余都为正。"}“到期未敲入”每组只有 {min(nm0)}–{max(nm0)} 份，数字跳得大；7 月起息的合约到数据末尾前都已了结。</p>
<h3>各批合约的结局占比（711 只 1 月起息）</h3>
{table(["起息", "份数", *CS], yt, cls="wide small", widths=[50, 40] + [70] * 8)}
<p class="note">同一批合约同一天起息，结局跟着那一年的行情走：{"、".join(ki_hi)} 年那批敲入后到期的占三成以上；{"、".join(ko1_hi)} 年那批第 1 个月就敲出的超过一半。近 1 年那批有 {pct(shr.loc['last1y', CATS[7]])} 到数据末尾（2026-10-29）还没了结。</p>
""")

# ───────────────────────── 第 10 页：稳健性与成本 ─────────────────────────
srows = []
for setting in (S711, S7, S249):
    for scen in ("主口径", "只算手续费", "整本账 3000 万"):
        h = ST[(ST.setting == setting) & (ST.scenario == scen)]
        if h.empty:
            continue
        ra, rb = h[h.rule == A].iloc[0], h[h.rule == B].iloc[0]
        srows.append([SET_LABEL[setting], SCEN[scen], sg(ra.gain, 1), ra.pos, sg(ra.dcvar5), sg(rb.gain, 1), rb.pos,
                      sg(rb.dcvar5), sg(rb.vsA, 1), rb.vsA_pos, sg(rb.vsA_cvar5, 1)])
crow = []
for scen in ("主口径", "只算手续费", "整本账 3000 万"):
    for s_, k_ in SMP3:
        g = lambda col: crit(True, scen, s_, k_, col)
        crow.append([SCEN[scen], SET_LABEL[f"{s_} · {k_}"], sg(g("vs"), 1), sg(g("lo"), 1) if (s_, k_) == ("711", "1 月起息") else "—",
                     f"{int(g('win_pos'))}/{int(g('n_win'))}", sg(g("d_cvar5"), 1), sg(g("err") * 100, 1) + "%", sg(g("trades") * 100) + "%", sg(g("d_cost"), 1),
                     "通过" if bool(CR[(CR.test) & (CR.scenario == scen) & (CR.rule == B)].better.all()) else "不通过"])
el = EL.set_index(["setting", "group"])
m711 = lambda col: crit(True, "主口径", "711", "1 月起息", col)
sections.append(f"""
<h2>八、稳健性与成本</h2>
{table(["样本", "成本口径", "A 多赚", "A 为正批次", "A 尾部", "B 多赚", "B 为正批次", "B 尾部", "B − A", "B 更好的批次", "B − A 尾部"], srows, cls="wide small", text_cols=2, widths=[110, 70] + [52] * 9)}
<p class="note">全部批次。多赚、尾部（最差 5% 合约的平均）都相对每日对冲（bp/份）；“B − A”是规则 B 相对规则 A。</p>
<h3>按第 3 页的标准：规则 B 相对规则 A，检验批次（2021 年以后起息）</h3>
{table(["成本口径", "样本", "B − A", "95% 区间下端", "更好的批次", "尾部", "对冲误差", "调仓次数", "交易成本", "该口径的结论"], crow, cls="wide small", text_cols=2, widths=[70, 110] + [56] * 8,
       hl=lambda i, r: "hl" if r[0] == "默认" else "")}
<div class="box"><b>结论</b>：默认成本口径下{"三条都通过" if B_PASS else "没有全部通过"}：① 三种样本都多赚（{" / ".join(sg(v_, 1) for v_ in tests)}）；② 711 只 1 月起息 {int(m711('n_win'))} 个检验批次里 {int(m711('win_pos'))} 个更好，区间下端 {sg(t_lo, 1)}；③ 尾部 {" / ".join(sg(v_, 1) for v_ in tails)}，对冲误差多 {pct(m711('err'), 1)}。整本账 3000 万{"也通过" if bool(CR[(CR.test) & (CR.scenario == "整本账 3000 万") & (CR.rule == B)].better.all()) else "不通过"}；{fee_txt}。规则 B 少调约 {pct(-m711('trades'))}，交易成本少 {f0(-m711('d_cost'), 1)}bp/份。</div>
<table class="wide"><tr><td class="lay" style="width: 440px">{img("liquidity.png", 435)}</td>
<td class="lay" style="padding-left: 8px; font-size: 8.2px">
<ul>
<li><b>流动性</b>：每日对冲的手续费在各档都是每份约 {f0(LIQ.fee_daily.mean())}bp；冲击从成交额最大一档的 {f0(LIQ.iloc[-1].impact_daily, 1)}bp 到最小一档的 {f0(LIQ.iloc[0].impact_daily, 1)}bp。规则 B 在各档多赚 {sg(LIQ.gain_B.min(), 1)} 到 {sg(LIQ.gain_B.max(), 1)}（成交额从小到大：{" → ".join(sg(v_, 1) for v_ in LIQ.gain_B)}）。</li>
<li><b>只看起息时是两融标的的合约</b>（个股场外期权的标的须在两融名单内）：711 只 1 月起息 {int(el.loc[(S711, '起息时是两融标的')].n)} 份，规则 B − A {sg(el.loc[(S711, '起息时是两融标的')].vsA, 1)}（全部 {sg(el.loc[(S711, '全部')].vsA, 1)}），尾部 {sg(el.loc[(S711, '起息时是两融标的')].vsA_cvar5, 1)}；7 月起息 {sg(el.loc[(S7, '起息时是两融标的')].vsA, 1)}；另外 249 只 {sg(el.loc[(S249, '起息时是两融标的')].vsA, 1)}。两条规则相对每日对冲的增益在两融标的上小一些（规则 B {sg(el.loc[(S711, '起息时是两融标的')].gain_B, 1)} vs 全部 {sg(el.loc[(S711, '全部')].gain_B, 1)}），B − A 基本不变。</li>
<li><b>封板</b>：同一份合约假设封板也能成交再跑一遍，各规则只差 {sg(LC.cost.max(), 1)} 到 {sg(LC.cost.min(), 1)}bp/份。</li>
</ul>
</td></tr></table>
""")


# ───────────────────────── 排版（同 build_call_report.py） ─────────────────────────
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


SUBDIR = Path(tempfile.gettempdir()) / "snowball_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = f"卖出个股雪球的对冲规则 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 推荐 = 规则 {TAG[REC]}"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "AB 0123456789/ +-−.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
FONT_DIR, F_REG, F_BOLD = str(SUBDIR), "zh-regular.ttf", "zh-bold.ttf"
arch = pymupdf.Archive(str(FIG))
arch.add(FONT_DIR)
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "snowball_report_tmp.pdf"
if os.environ.get("REPORT_MEASURE"):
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
    tw.append((34, PAGE.height - 14), FOOT_TXT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "snowball_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
import shutil
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB", "推荐 =", TAG[REC])
