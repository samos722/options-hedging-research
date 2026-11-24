"""把 711 只股票参数网格的图和表整理成一份 PDF（数字全部从 outputs/stocks/grid711/ 下的结果文件读取）。

需要 PyMuPDF：python3 -m report.build_grid711_pdf
"""
import csv
from collections import defaultdict
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "stocks" / "grid711"
OUTFILE = ROOT / "report" / "exports" / "711只_手续费_逐年稳健性_v11.pdf"   # 之前各版（_v1 … _v10）不再改动
YEARS = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "last1y"]
YL = {y: ("近1年" if y == "last1y" else y) for y in YEARS}
CHOSEN = {"snowball": "ww_g100+上限5.0%", "call": "ww_g30+上限5.0%+调到中心"}   # 与 grid711.choose() 的结果一致（下面会核对）
ST = {"snowball": "卖出雪球", "call": "卖出 call"}


def rows(name):
    with open(G / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def disp(rule):
    s = rule.replace("ww_g", "WW γ").replace("+上限", " + 上限 ").replace(".0%", "%")
    s = s.replace("+调到中心", "，触发后调到目标").replace("band_", "固定带宽 ").replace("_edge", "")
    s = s.replace("every_", "每 ").replace("d", " 天一次") if s.startswith("every_") else s
    return s.replace("daily", "每日对冲").replace("+", " + ")


def sg(v, nd=0):
    s = f"{float(v):+.{nd}f}"
    return "0" if float(s) == 0 else s


def tl(v):
    """尾部：刚好超过 −50 时保留一位小数，免得四舍五入成 −50。"""
    return sg(v, 1) if -51 < float(v) < -50 else sg(v)


yearly = rows("yearly.csv")
robust = rows("robust.csv")
drivers = rows("drivers.csv")
fee = rows("check_fee_band.csv")
lim = rows("check_limit_days.csv")

Y = defaultdict(dict)        # (structure, side, rule) -> window -> row
for r in yearly:
    Y[(r["structure"], int(r["side"]), r["rule"])][r["window"]] = r
R = {(r["structure"], int(r["side"]), r["rule"]): r for r in robust}


def choose(st, tail_max=50.0):
    h = [r for (s, side, rule), r in R.items() if s == st and side == -1 and rule != "daily"]
    ok = [r for r in h if float(r["dpnl_worst_year"]) > 0 and float(r["tail_chg_worst"]) >= -tail_max]
    return max(ok or h, key=lambda r: float(r["dpnl_worst_year"]))["rule"]


assert all(choose(st) == CHOSEN[st] for st in CHOSEN), "选中规则与图不一致，先重跑 python -m src.grid711"

sb, ca = R[("snowball", -1, CHOSEN["snowball"])], R[("call", -1, CHOSEN["call"])]
n_rules = {st: sum(1 for (s, side, _) in R if s == st and side == -1) - 1 for st in ST}
neg_years_call = [YL[w] for w in YEARS if float(Y[("call", -1, CHOSEN["call"])][w]["dpnl"]) < 0]
buy_call = R[("call", 1, "ww_g30")]


def drv(st, f):
    return [r for r in drivers if r["structure"] == st and r["feature"] == f]


vr_sb, vr_ca = drv("snowball", "vr5"), drv("call", "vr5")
fee_sb = {r["fee_band"]: r for r in fee if r["structure"] == "snowball" and r["rule"] == CHOSEN["snowball"]}
lim_sb = {r["day"]: r for r in lim if r["structure"] == "snowball" and r["rule"] == CHOSEN["snowball"]}
lim_ca = {r["day"]: r for r in lim if r["structure"] == "call" and r["rule"] == "ww_g30+上限5.0%"}
# 去掉"前一日涨跌停"那几天的暴露后，雪球逐年 = 省下的手续费 + 其余日子的暴露
sb_wo = {w: float(Y[("snowball", -1, CHOSEN["snowball"])][w]["dpnl"]) - float(lim_sb["前一日涨跌停"][w]) for w in YEARS}
lim_vals = [float(lim_sb["前一日涨跌停"][w]) for w in YEARS]
oth_vals = [float(lim_sb["其他"][w]) for w in YEARS]

CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 10px; color: #1b2a3a; line-height: 1.45;}
h1 {font-size: 20px; font-weight: bold; margin: 0 0 4px 0;}
h2 {font-size: 15px; font-weight: bold; margin: 0 0 6px 0;}
h3 {font-size: 11.5px; font-weight: bold; margin: 8px 0 3px 0;}
p {margin: 0 0 4px 0;}
.sub {color: #52514e; font-size: 10px; margin-bottom: 8px;}
.note {color: #52514e; font-size: 9px;}
ul {margin: 0 0 4px 0; padding-left: 14px;}
li {margin-bottom: 2px;}
table {border-collapse: collapse; margin: 4px 0 6px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9px; padding: 2px 5px;}
td {font-size: 9px; padding: 1.5px 5px; border-bottom: 0.5px solid #d5dce3;}
td.n {text-align: right;}
tr.hl td {background-color: #fde8dd;}
.small th, .small td {font-size: 7.5px; padding: 0.4px 4px; line-height: 1.15;}
table.wide {width: 100%;}
.bad {color: #b3261e; font-weight: bold;}
"""


def table(head, body, cls="", hl=None, text=False):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j and not text else f"<td>{c}</td>" for j, c in enumerate(r))
        out.append(f'<tr class="hl">{tds}</tr>' if hl and hl(i, r) else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def per_year_rows(st, rule):
    y = Y[(st, -1, rule)]
    return [[k] + [sg(y[w][c]) for w in YEARS] for k, c in
            (("相对每日对冲", "dpnl"), ("　其中：省下的手续费", "saved"), ("　其中：暴露损益", "expo"),
             ("尾部变化（总 P&L 的 CVaR5）", "tail_chg"))] + [["改进的合约占比"] + [f"{float(y[w]['better']):.0%}" for w in YEARS]]


sections = []

# ── 第二版的数据 ──
SR = {(r["structure"], int(r["side"]), r["base"], r["state"], r["mode"]): r for r in rows("state_rules_summary.csv")}
MS = {(r["structure"], int(r["side"]), r["base"], r["cond"], r["val"]): r for r in rows("micro_sweep_summary.csv")}
BF = {(r["structure"], int(r["side"]), r["base"], r["k"], r["limit_days"]): r for r in rows("bigmove_force_summary.csv")}
CG = {(r["structure"], int(r["side"]), r["rule"]): r for r in rows("clv_guard_summary.csv")}
RZ = {r["rule"]: r for r in rows("clv_realism_summary.csv")} if (G / "clv_realism_summary.csv").exists() else {}
IZ = {r["item"]: float(r["value"]) for r in rows("clv_intraday_summary.csv")}
B30 = "ww_g30+上限5.0%"
NEW = {"snowball": "ww_g30+上限5.0%|clv|z∞", "call": "ww_g30+上限5.0%+调到中心|clv|z2"}
OLD = {"snowball": "ww_g100+上限5.0%", "call": "ww_g30+上限5.0%+调到中心"}
cg = {st: (CG[(st, -1, NEW[st])], CG[(st, -1, OLD[st])]) for st in ST}
CA = {(r["structure"], int(r["side"]), r["rule"]): r for r in rows("clv_adv_summary.csv")}
CS = {(r["structure"], int(r["side"]), r["rule"]): r for r in rows("clv_short_summary.csv")}
CH = {(r["structure"], int(r["side"]), r["rule"]): r for r in rows("clv_holdout_summary.csv")}
V3 = {"snowball": ("ww_g30+上限5.0%|clv|z∞|adv1亿", CA), "call": ("daily|clv|z2|adv1亿|freeze", CS)}
V3_NAME = {"snowball": "WW γ30 + 上限 5% + 收盘位置（20 日均成交额 ≥ 1 亿）",
           "call": "每日对冲 + 有利的强收日不调（|涨跌| ≤ 2σ，20 日均成交额 ≥ 1 亿）"}
v3 = {st: V3[st][1][(st, -1, V3[st][0])] for st in ST}
v3h = {st: CH[(st, -1, V3[st][0])] for st in ST}
v1h = {"snowball": CH[("snowball", -1, "ww_g100+上限5.0%")], "call": CH[("call", -1, "ww_g30+上限5.0%+调到中心")]}
MECH = {r["term"]: r for r in rows("clv_mechanism.csv")}
BOARD = rows("clv_board.csv")
SIG = {(r["sample"], r["structure"], r["vs"]): r for r in rows("final_significance.csv")}
SHARP = {(r["sample"], r["structure"], r["rule"]): r for r in rows("clv_sharp_summary.csv")}
LC = {(r["structure"], r["limit"], r["rule"]): r for r in rows("clv_limitcheck_summary.csv")}
KT = {(int(r["side"]), r["rule"]): r for r in rows("ko_timing_summary.csv")}
FH = {(r["structure"], r["sched"], r["rule"]): r for r in rows("fee_history_summary.csv")}
CGRID = {(r["structure"], r["rule"]): r for r in rows("clv_grid_summary.csv")}
MENU = {(r["case"], r["rule"]): r for r in rows("clv_menu_summary.csv")}
CMKT = {(r["sample"], r["structure"], r["rule"]): r for r in rows("clv_mkt_summary.csv")}
IDX = rows("clv_index.csv")
FR = {(r["case"], r["structure"], r["rule"]): r for r in rows("final_rules_summary.csv")}
HALF = {(r["sample"], r["rule"]): r for r in rows("clv_halves_summary.csv")}
VR2 = {(r["case"], r["structure"], r["rule"]): r for r in rows("vwap_rules2_summary.csv")}
VR1 = {(r["sample"], r["structure"], r["rule"]): r for r in rows("vwap_rules_summary.csv")}
_fm = rows("vwap_fm_coefs.csv")


def _mt(col):
    v = [float(r[col]) for r in _fm]
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    return m, m / (sd / len(v) ** 0.5)


FM = {c: _mt(c) for c in ("clv", "dev")}
FE = {(r["structure"], r["rule"]): r for r in rows("final_exposure.csv")}
CC = {(r["case"], r["rule"]): r for r in rows("call_cap_summary.csv")}
FP = rows("final_position.csv")
SKIP = rows("final_skip_runs.csv")
SKS = {r["item"]: r["value"] for r in rows("final_skip_stats.csv")}
FPS = {(r["setting"], r["structure"], r["rule"]): r for r in rows("final_pricing_sens.csv")}
CSTK = {(r["strike"], r["rule"]): r for r in rows("call_strike.csv")}
OFAT = rows("final_ofat.csv")
GS = {(r["sample"], r["case"], r["rule"]): r for r in rows("final_gamma_sign.csv")}
FCAL = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_calendar.csv")}
CPN = {r["day"]: r for r in rows("calendar_panel.csv")}
CPART = {(r["sample"], r["rule"]): r for r in rows("call_partial.csv")}
XP = {r["structure"]: r for r in rows("final_xsec_placebo.csv")}
VT = {(r["terms"], r["rule"]): r for r in rows("variant_terms.csv")} if (G / "variant_terms.csv").exists() else {}
FD = {(r["structure"], r["rule"]): r for r in rows("final_decomp.csv")}
FDY = defaultdict(dict)       # (structure, rule) -> window -> row
for r in rows("final_decomp_years.csv"):
    FDY[(r["structure"], r["rule"])][r["window"]] = r
FDG = {r["rule"]: r for r in rows("final_decomp_gamma.csv")}
MA = {r["period"]: r for r in rows("mkt_autocorr.csv")}
FDR = {(r["structure"], r["feature"], int(r["bucket"])): r for r in rows("final_drivers.csv")}
IV = {(r["structure"], int(r["bucket"])): r for r in rows("final_drivers_iv.csv")}
PER = {r["structure"]: r for r in rows("final_persistence.csv")}
PS = {(r["sample"], r["structure"]): {k: (f"{float(v):.0%}" if k.startswith(("share", "median_pos")) else v) for k, v in r.items()} for r in rows("final_per_stock.csv")}
TP = rows("tick_panel.csv")
FT = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_tick.csv")}
CBE = {r["rule"]: r for r in rows("final_combo_early.csv") if r["scope"] == "全样本"}
EA = {(r["sample"], r["structure"], r["rule"], r["window"]): r for r in rows("final_early.csv")}
EAP = {r["year"]: r for r in rows("final_early_panel.csv")}
ECLV = rows("final_early_clv.csv")
EV = {(r["structure"], r["rule"], r["window"]): r for r in rows("final_early_vwap.csv")}
CVC = {(r["case"], r["rule"]): r for r in rows("call_vwap_cap.csv")}
VI = {r["item"]: r["value"] for r in rows("vwap_intraday_summary.csv")}
VDO = {r["dev"]: r for r in rows("final_early_vwap_dose.csv")}
CI = {r["item"]: r["value"] for r in rows("clv_intraday_summary.csv")}
VS = {(r["sample"], r["rule"]): f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}" for r in rows("vwap_shift.csv")}
CVB = rows("final_cond_vs_base.csv")
HOL = [float(FCAL[(smp, st, "长假前不用")]["dpnl"]) - float(FCAL[(smp, st, "最终")]["dpnl"]) for smp in ("711", "另外249") for st in ("snowball", "call")]
BDN = {(r["sample"], r["board"], r["window"]): r for r in rows("final_board_n.csv")}
ea_gain0 = {w: float(EA[("711", "snowball", "新规则", w)]["expo_idio"]) - float(EA[("711", "snowball", "ww_g30+上限5.0%", w)]["expo_idio"]) for w in ("2016", "2017")}
STC = {r["item"]: r["value"] for r in rows("check_st.csv")}
UD = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_updown.csv")}
FRI = rows("final_weekday.csv")[0]
EARN = {r["bucket"]: r for r in rows("final_earnings.csv")}
NLIM = {r["bucket"]: r for r in rows("final_nearlimit.csv")}
SH = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_shift.csv")}
SHC = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_shift_calendar.csv")}
SHC_T = {(r["sample"], r["rule"]): r for r in rows("final_shift_calendar.csv") if r["structure"] == "snowball"}


def idio_pos(st, rule):
    return sum(float(FDY[(st, rule)][w]["expo_idio"]) > 0 for w in YEARS)


def fd(st, rule, c):
    return float(FD[(st, rule)][c])
keep = {}
for st in ST:                                  # 近 1 年：14:30 版增益 / 收盘版增益
    rs = [(float(RZ[f"{b}|clv_1430_{z}"][st]) - float(RZ[b][st])) / (float(RZ[f"{b}|clv_final_{z}"][st]) - float(RZ[b][st]))
          for b in ("ww_g30+上限5.0%", "ww_g100+上限5.0%", "ww_g30+上限5.0%+调到中心") for z in ("z2", "z∞")]
    keep[st] = f"{min(rs):.0%}–{max(rs):.0%}"


def ds(r, nd=1):
    return f"{sg(r['diff'], nd)}（{r['years_pos']}/9）"


# ── 1 摘要 ──
sections.append(f"""
<h1>单合约 delta 对冲规则：711 只个股、只算手续费的逐年稳健性 · 第十一版</h1>
<p class="sub">深市 711 只个股 · 2018–2025 每个自然年 + 近 1 年 · 一年期雪球（KI 75% 每日观察、KO 100% 每月观察）与一年期 100% 欧式 call · 所有调仓在尾盘执行 · 2026-10-31</p>
<h3>设定</h3>
<p>9 个年度窗口都有完整数据的 711 只（平衡面板）；只算手续费（买入万 2、卖出万 7）；涨跌停先不处理；卖方视角（卖出雪球、卖出 call），相对每日尾盘对冲，单位是每份合约名义本金、每年的 bp。参数：卖出雪球 {n_rules['snowball']} 组、卖出 call {n_rules['call']} 组（第 4–5 页）。选规则的标准：9 年<b>每年</b>都比每日对冲好，且最差一年总 P&L 的 CVaR5 变差不超过 50bp。</p>
<h3>最终结论（第七至十一版，第 29–60 页；推导见第 13–28 页）</h3>
<ul>
<li><b>测过的微观条件里，唯一稳健的是收盘时的价格压力</b>：收盘被推到当天涨跌方向的极端（强收，或收在当天 VWAP 之上很多），次日会吐回一部分。规则只在这些日子动作：<b>要逆着当天涨跌成交的，当天做足；要顺着当天涨跌成交的，等一天</b>。</li>
<li><b>卖出雪球：WW γ30 + 上限 5%，强收日（成交额 ≥ 1 亿）若要逆向成交则调到目标。</b>相对每日对冲 {sg(FR[('711', 'snowball', '新规则')]['dpnl'])}bp/年、9/9 年为正、最差一年 {sg(FR[('711', 'snowball', '新规则')]['worst_year'])}、尾部 {sg(FR[('711', 'snowball', '新规则')]['tail_worst'])}（第一版 {sg(FR[('711', 'snowball', '第一版')]['dpnl'])} / {sg(FR[('711', 'snowball', '第一版')]['worst_year'])} / {sg(FR[('711', 'snowball', '第一版')]['tail_worst'])}）。用"收在 VWAP 之上 > 0.25σ"代替强收更好一些（没用过的 2016–2017 年也更好，第 56 页）。<b>稳妥版</b>（VWAP 触发 + 创业板 WW γ100 + 上限 2.5%）：1 月 / 7 月起息 × 两批股票四种设定下全样本尾部都在限额内（第 58–60 页；最紧的一种贴着线；没用过的 2016 年仍略负、尾部 {sg(CBE['VWAP · 创业板 γ100 + 2.5%']['tail_worst'])}）</li>
<li><b>卖出 call：每日对冲，强收日（|涨跌| ≤ 2σ、成交额 ≥ 1 亿）若要顺向成交则今天不调，但净 delta 不超过 5%。</b>{sg(FR[('711', 'call', '新规则')]['dpnl'])}bp/年、9/9 年为正、最差一年 {sg(FR[('711', 'call', '新规则')]['worst_year'])}、尾部 {sg(FR[('711', 'call', '新规则')]['tail_worst'])}（第一版最不坏 {sg(FR[('711', 'call', '第一版')]['dpnl'])} / {sg(FR[('711', 'call', '第一版')]['worst_year'])} / {sg(FR[('711', 'call', '第一版')]['tail_worst'])}）。</li>
<li><b>复核（第 54 页一览）：</b>另外 249 只、涨跌停约束、历史印花税、14:30 信息、7 月起息、定价口径、雪球与 call 的条款 / 期限、费率：711 只上 2018 年以后每个窗口都比每日对冲好。尾部超标集中在卖出雪球的创业板 / 小样本和 2016 年，另有卖出 call 在另外 249 只的短期限上（2020 年，样本小）；创业板改用 WW γ100 + 上限 2.5%（收盘位置触发）后创业板的尾部都在限额内（第 57 页）。</li>
<li><b>只取决于 gamma 的方向：</b>把 long γ 规则用在买入 call、short γ 规则用在买入雪球上，同样每年都比基准好——机制是收盘价格压力 × gamma 方向，与产品无关。</li>
<li><b>增益里哪些是微观的（第十一版）：</b>雪球 {sg(fd('snowball', '新规则', 'saved') + fd('snowball', '新规则', 'expo'))} ≈ 手续费 {sg(fd('snowball', '新规则', 'saved'))} + 个股部分 {sg(fd('snowball', '新规则', 'expo_idio'))} + 市场部分 {sg(fd('snowball', '新规则', 'expo_mkt'))}；call {sg(fd('call', '新规则', 'saved') + fd('call', '新规则', 'expo'))} ≈ {sg(fd('call', '新规则', 'saved'))} + {sg(fd('call', '新规则', 'expo_idio'))} + {sg(fd('call', '新规则', 'expo_mkt'))}。强收条件带来的是个股部分（每年为正），但它也砍掉一些市场部分，合计上雪球的条件 11 个窗口里 {sum(float(r['g30_cond_minus_base']) > 0 for r in CVB)} 个比自己的基准好，稳定改善的是最差一年和尾部；雪球的市场部分来自 WW 带宽让 gamma 跟着大盘趋势跑，是对大盘趋势的押注。不是存活偏差（方向部分只有约 3bp）。</li>
<li><b>从没用过的 2016–2017 年（第 55 页）：</b>条件带来的个股部分仍在（卖出 call {sg(EA[('711', 'call', '新规则', '2016')]['expo_idio'], 1)} / {sg(EA[('711', 'call', '新规则', '2017')]['expo_idio'], 1)}，卖出雪球比基准多 {sg(min(ea_gain0.values()))} 以上），但合计弱：卖出 call {sg(EA[('711', 'call', '新规则', '2016')]['dpnl'])} / {sg(EA[('711', 'call', '新规则', '2017')]['dpnl'])}，卖出雪球 2016 年 {sg(EA[('711', 'snowball', '新规则', '2016')]['dpnl'])}（震荡市里带宽的市场部分亏损，第一版同样为负）。</li>
<li><b>边界：</b>只适用于个股（指数上无效）；流动性好的股票上，每次强收后的反转在 2018–2020 年最强，2016–2017、2024–2025 年都弱一些（第 46 页），近年的增益靠更多股票过了成交额门槛才没变小，需要每年复核；成交额门槛 1 亿是看了结果后定的；收盘集合竞价里才形成的那部分压力决策时看不到。</li>
</ul>
<p class="note">gamma 的方向：卖出雪球大部分区域是 long γ，卖出 call 是 short γ。long γ 推迟调仓在趋势里赚、震荡里亏，short γ 相反。</p>
<p class="note"><b>顺序（页）：</b>2–3 合约与定价 · 4–5 调仓规则 · 6 第一版结论 · 7–11 图 1–4 · 12 两项检查 · 13–18 第二版：寻找条件 · 19–21 第三版：成交额筛选 · 22–23 第四版：机制 · 24 第五版：涨跌停约束 · 25–28 第六版：网格与菜单 · 29–31 第七版：最终规则 · 32 第八版：净 delta · 33–37 第九版：敏感性与平台 · 38–40 第十版：gamma 方向、截面安慰剂、条款 · 41–60 第十一版：增益拆解与各项复核（一览第 54 页，雪球稳妥版第 58–60 页） · 附录：全部参数逐年与口径。</p>
""")

# ── 2 合约条款与定价参数 ──
pz = {(r["kind"], r["key"]): float(r["value"]) for r in rows("pricing_summary.csv")}
with open(ROOT / "outputs" / "stocks" / "coupon_sens_summary.csv", encoding="utf-8") as f:
    cs = {r["coupon_method"]: r for r in csv.DictReader(f)}
sections.append(f"""
<h2>合约条款与定价参数</h2>
<h3>合约条款</h3>
{table(['', '雪球（卖出）', '欧式 call（卖出）'], [
    ['期限', '1 年 = 252 个交易日', '1 年'],
    ['敲出', '期初价 100%；每 21 个交易日观察一次（第 21、42、…、252 天收盘），无锁定期', '—'],
    ['敲入', '期初价 75%；每日收盘观察', '—'],
    ['行权价 / 亏损', '敲入且未敲出：到期亏 max(1 − 到期价 / 期初价, 0)', '行权价 100%（平值）'],
    ['票息', '年化票息 c，起息日定为公允票息（见下），存续期内固定。敲出：按实际存续付 c × 天数 / 252；到期未敲入未敲出：付 c', '—'],
    ['本金', '不计本金，只算票息和敲入风险', '名义本金 1'],
    ['起息与续作', '每个年度窗口首日收盘起息；敲出或到期当天收盘按新期初价、新票息续作，窗口内始终持有一份', '窗口首日起息；窗口约 243 个交易日，窗口内不到期'],
    ['窗口末', '未敲出的合约按模型价值计入当年盈亏', '按模型价值计入当年盈亏'],
], 'wide', text=True)}
<h3>定价参数</h3>
{table(['项目', '取值'], [
    ['模型', '雪球：Black–Scholes，op 库 PricingManager 有限差分（Crank–Nicolson，价格方向 2000 格、上界 4 倍期初价，每个交易日 4 个时间步）。call：Black–Scholes 解析解'],
    ['雪球的分解', 'DNT（到期前既未敲出也未敲入，到期付 c × T）+ OTU（首次敲出时付 c × t）+ DKOP − UOP（敲入且未敲出，到期付 −看跌）；敲入后只剩 OTU − UOP'],
    ['利率与分红', '无风险利率 r = 2%，分红 / 基差 q = 0，全程固定'],
    ['波动率', '唯一每天更新的参数：σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250（日收益年化标准差，只用当日及以前的收盘价；历史不足时按已有窗口重新归一）。不用隐含波动率，不加偏度和期限结构'],
    ['查表', '预先算好 vol（10%–100%，12 档）× 已过交易日（0–251）× 股价 / 期初（10%–300%，160% 以下 0.25% 步长、以上 1%）的 value、delta、gamma、vega；回测时 vol 线性插值、天数取整、价格线性插值。价值对票息是线性的，只建 c = 0 和 20% 两张表'],
    ['障碍附近', '有限差分在障碍节点上的 greeks 尖峰用同侧线性外推抹平；对冲目标的 delta 绝对值 cap 在 2 倍名义本金'],
    ['theta', '用同一张表 V(d + 1) − V(d)，与逐日重估一致'],
], 'wide', text=True)}
""")
sections.append(f"""
<h2>公允票息与样本里的合约</h2>
<h3>公允票息：起息日让四条腿 PV = 0 的票息</h3>
{table(['当日 vol', '20%', '30%', '40%', '50%', '60%', '80%'],
       [['公允票息（年化）', *[f"{pz[('fair_coupon', k)]:.1%}" for k in ('20%', '30%', '40%', '50%', '60%', '80%')]]])}
<ul>
<li>样本里起息（含续作）时的 vol：10% / 中位 / 90% 分位 = {pz[('issue_vol', 'p10')]:.0%} / {pz[('issue_vol', 'p50')]:.0%} / {pz[('issue_vol', 'p90')]:.0%}，对应票息 {pz[('issue_coupon', 'p10')]:.0%} / {pz[('issue_coupon', 'p50')]:.0%} / {pz[('issue_coupon', 'p90')]:.0%}。平均每个窗口持有 {pz[('freq', 'contracts_per_year')]:.1f} 份合约（敲出后续作）；{pz[('freq', 'ki_share')]:.0%} 的合约-年里至少有一次敲入，{pz[('freq', 'ko_any_share')]:.0%} 至少有一次敲出。</li>
<li><b>注意：这些票息远高于市场上个股雪球的报价。</b>它们是 BS、历史波动率、无偏度、不计本金下让 PV = 0 的结果：个股 vol 高（中位 {pz[('issue_vol', 'p50')]:.0%}），敲入看跌很贵，公允票息就很高。票息主要影响期权本身的盈亏；对规则之间的比较影响较小——此前在 240 只股票上把票息换成封顶 25%（平均 {float(cs['公允封顶25%']['avg_coupon']):.0f}%）或固定 15%，拐点仍是 WW γ100 + 上限 5%，前沿重合 {float(cs['固定15%']['front_overlap_with_base']):.0%}。在这 711 只的网格上还没有重做票息敏感性。</li>
</ul>
""")

# ── 3 调仓规则（一）：框架与四个规则族 ──
sections.append(f"""
<h2>调仓规则（一）：共同框架、四个规则族和一个例子</h2>
<h3>所有规则共用的框架</h3>
<ul>
<li><b>目标对冲 q*：</b>每天收盘按当日 vol 重算持仓的 delta，目标持股 = 持仓 delta 的反向（障碍附近 delta 绝对值 cap 在 2 倍名义本金），让组合 delta 为 0。</li>
<li><b>净 delta：</b>（实际持股 q − 目标 q*）× 股价，以名义本金的百分比表示。净 delta 为正 = 持股多于目标（偏多），为负 = 少于目标。</li>
<li><b>规则只回答一件事：今天收盘调不调、调到哪里。</b>所有成交都按当日收盘价，买入万 2、卖出万 7。</li>
<li><b>强制调仓日：</b>起息日和雪球敲出 / 到期后续作的当天，所有规则都调到目标。</li>
<li><b>基准"每日对冲"：</b>每天收盘把持股调到 q*，净 delta 始终为 0。下面每条规则都和它比。</li>
</ul>
<h3>四个规则族</h3>
{table(['规则族', '什么时候调', '调到哪里', '参数（本报告测的值）'], [
    ['每 k 天一次', '距上次调仓满 k 个交易日；中间无论涨跌多少都不动', '目标 q*', 'k = 2、3、5、10'],
    ['固定带宽 b', '净 delta 超出 ±b（占名义本金）', '带边：q* ± b（不是目标）', 'b = 1%、2%、3%、5%、8%'],
    ['WW γ', '净 delta 超出当天的 WW 带宽（见下页）', '带边', 'γ = 10、30、100、300、1000'],
    ['WW γ + 净 delta 上限 L', '先按 WW 判断；再把结果限制在 q* ± L 以内', '带边，且净 delta 绝对值 ≤ L', 'γ = 30、100、300；L = 2.5%、5%、7.5%、10%、15%'],
], 'wide', text=True)}
<h3>例子：同一天，不同规则怎么做</h3>
<p>某天收盘目标持股 q* = 50%（名义本金），实际持股 44%，净 delta = −6%，需要买入。</p>
{table(['规则', '今天的动作', '收盘后持股', '净 delta'], [
    ['每日对冲', '买入 6%', '50%', '0'],
    ['每 5 天一次', '距上次调仓不满 5 天：不动；满 5 天：买入 6%', '44% / 50%', '−6% / 0'],
    ['固定带宽 3%', '超出 3%：买到带边', '47%', '−3%'],
    ['WW γ30（当天买入一侧半宽 3.4%）', '超出：买到带边', '46.6%', '−3.4%'],
    ['WW γ30，当天 gamma 很大、半宽 8%', '没超出带宽：不动', '44%', '−6%'],
    ['同上 + 净 delta 上限 5%', '带内本不动，但 |−6%| > 5%：买到上限', '45%', '−5%'],
    ['WW γ30 + 上限 5% + 触发后调到目标', '超出带宽：买到目标', '50%', '0'],
], 'wide', text=True)}
""")

# ── 3 调仓规则（二）：微观条件与带宽实际有多宽 ──
bw = {(r["structure"], int(r["gamma_ra"]), r["fee_side"]): r for r in rows("ww_band_widths.csv")}
sections.append(f"""
<h2>调仓规则（二）：WW 带宽、叠加的微观条件，以及带实际有多宽</h2>
<h3>WW（Whalley–Wilmott）带宽是什么</h3>
<ul>
<li>有比例手续费时，渐近最优的对冲是"不交易带"：净 delta 在带内就不动，超出才调，而且只调回带边——调回带边的交易量最少。</li>
<li>带的半宽（份数）=（3/2 × 费率 × S × Γ² / γ）的 1/3 次方，每天按当日 gamma 重算。费率越高、gamma 越大，带越宽；γ 是风险厌恶系数，γ 越大带越窄，越接近每日对冲。</li>
<li>买入一侧用万 2、卖出一侧用万 7，所以需要卖出时的带宽约是买入时的 1.5 倍（7/2 的 1/3 次方 ≈ 1.52）。</li>
<li>"净 delta 上限"是在 WW 之外再加一道硬约束：gamma 很大时 WW 带会很宽，上限保证净 delta 不超过 L。</li>
</ul>
<h3>在 WW γ30 + 上限 5% 上叠加的微观条件（每次只加一个）</h3>
{table(['条件', '具体做法', '想法'], [
    ['大波动强制对冲', '当天 |涨跌| > 2.5 × 日波动（定价 vol / √252）：收盘直接调到目标', '大波动后不再承担暴露'],
    ['最多 3 天 / 5 天', '距上次调仓满 3 / 5 个交易日：调到目标，不管是否超出带宽', '限制暴露持续的时间'],
    ['上限随 vol 缩放', '上限 = 5% × (30% / 当日 vol)，倍数限制在 0.5–3：vol 高时收紧，vol 低时放宽', '让一天的风险大致相同'],
    ['触发后调到目标', '超出带宽时调到目标 q*，而不是带边', '净 delta 小；交易次数反而少，但每次成交量大'],
    ['long γ 带宽放宽 1.5 倍', '持仓是 long gamma 时带宽 × 1.5，short gamma 时 ÷ 1.5', 'long gamma 推迟调仓在趋势里赚'],
    ['long γ 带宽收窄 1.5 倍', '与上一条相反：long gamma ÷ 1.5，short gamma × 1.5', '对照'],
    ['近敲入强制（只对雪球）', '未敲入且股价 / 期初 < 77.25%（敲入线 75% 上方 3% 以内）：每天调到目标', '敲入线附近 delta 跳变大'],
    ['敲出区每日对冲（只对雪球）', '未敲入且股价 / 期初 ≥ 95%：上限设为 0，即每天调到目标', '敲出观察日前后 delta 变化快'],
], 'wide', text=True)}
<h3>WW 带的实际半宽（占名义本金，卖方逐日计算的 25% / 中位 / 75% 分位）</h3>
{table(['γ', '雪球 · 买入一侧', '雪球 · 卖出一侧', 'call · 买入一侧', 'call · 卖出一侧'], [
    [str(g), *[f"{float(bw[(st, g, fs)]['p25']):.1f} / <b>{float(bw[(st, g, fs)]['p50']):.1f}</b> / {float(bw[(st, g, fs)]['p75']):.1f}%"
               for st in ('snowball', 'call') for fs in ('买入一侧（万2）', '卖出一侧（万7）')]] for g in (10, 30, 100, 300, 1000)], 'wide')}
<ul>
<li>雪球的 gamma 更大，带也更宽：WW γ30 的中位半宽约 {float(bw[('snowball', 30, '买入一侧（万2）')]['p50']):.1f}%（买入）/ {float(bw[('snowball', 30, '卖出一侧（万7）')]['p50']):.1f}%（卖出），所以 5% 上限经常起作用。</li>
<li>call 的带窄：WW γ300 的半宽中位只有 {float(bw[('call', 300, '买入一侧（万2）')]['p50']):.1f}–{float(bw[('call', 300, '卖出一侧（万7）')]['p50']):.1f}%，2.5% 以上的上限几乎从不触发，所以附录 B 里 WW γ300 加不同上限的结果完全相同。</li>
</ul>
""")

sections.append(f"""
<h2>结论</h2>
<ul>
<li><b>卖出雪球：{disp(CHOSEN['snowball'])}</b>，9 年每年都改进，平均 {sg(sb['dpnl_mean'])}bp/年，最差一年 {sg(sb['dpnl_worst_year'])}bp。其中省下的手续费只有 {float(sb['saved']):.0f}bp，其余是暴露损益。</li>
<li><b>卖出 call：没有每年都改进的规则。</b>最不坏的 {disp(CHOSEN['call'])} 平均 {sg(ca['dpnl_mean'])}bp，{len(neg_years_call)} 年为负（{'、'.join(neg_years_call)}）——维持每日对冲。</li>
<li>两种对冲下总 P&L 的分布几乎重合：规则只改变几十 bp，总 P&L 分布宽达 ±3000bp（主要由实现 vol 与定价 vol 之差决定）。单份合约改进还是变差，几乎完全由暴露损益决定：短期<b>趋势</b>还是<b>反转</b>，乘上 gamma 的方向。</li>
<li>两项检查：卖出更贵带来的偏多不是原因；但价格路径里涨跌停后的延续（每年约 {float(lim_sb['前一日涨跌停']['n_days']):.0f} 天）贡献了雪球暴露收益里最稳定的部分。去掉这几天后，雪球最差一年只剩 {sg(min(sb_wo.values()))}bp。</li>
</ul>
<h3>选中规则逐年（bp/年）</h3>
<p class="sub">相对每日对冲；尾部变化 = 该规则下 711 只股票总 P&L 的 CVaR5 减去每日对冲的 CVaR5（负 = 尾部变差）。</p>
{table(['', *[YL[w] for w in YEARS]], [[f"<b>{ST['snowball']}：{disp(CHOSEN['snowball'])}</b>", *[''] * len(YEARS)]] + per_year_rows('snowball', CHOSEN['snowball']) + [[f"<b>{ST['call']}：{disp(CHOSEN['call'])}</b>", *[''] * len(YEARS)]] + per_year_rows('call', CHOSEN['call']), 'wide')}
""")


def fig(name, width, title, notes):
    lis = "".join(f"<li>{n}</li>" for n in notes)
    return f'<h2>{title}</h2><img src="{name}" style="width: {width}px"/><ul>{lis}</ul>'


sections.append(fig("fig1_pnl_distribution.png", 700, "图 1　每份合约-年的总 P&L：每日对冲 vs 优化后", [
    "左：两种对冲下总 P&L 的分布几乎完全重合。中：最差 10% 的分位数放大后也重合——卖出雪球 CVaR5 −2144 → −2153bp，卖出 call −1309 → −1318bp。",
    f"右：逐份合约的差（优化后 − 每日对冲）。雪球均值 {sg(sb['dpnl_mean'])}bp，66% 的合约-年改进，5% 分位 −135bp；call 均值 {sg(ca['dpnl_mean'])}bp，改进和变差各一半。",
    "规则的差别只有几十 bp，而总 P&L 的分布宽达 ±3000bp：对冲后的盈亏主要是\"实现 vol vs 定价 vol\"，对冲规则改变不了它。"]))

sections.append(fig("fig2_by_year.png", 760, "图 2　逐年：优化后相对每日对冲", [
    "箱 = 25–75% 分位，须 = 5–95% 分位，点 = 均值。每个年份都是同一批 711 只股票。",
    f"卖出雪球每年的均值和中位数都在 0 以上，最好的是 2020、2024（+88、+82bp），最差的 2025 也有 {sg(Y[('snowball', -1, CHOSEN['snowball'])]['2025']['dpnl'])}bp。",
    f"卖出 call 的均值在 0 上下跳：{'、'.join(neg_years_call)} 为负，2025 为正（+22bp）。省下的手续费每年只有 5–7bp，抵不过暴露损益的波动。"]))

sections.append(fig("fig3_cases_snowball.png", 560, "图 3a　卖出雪球：变差最多与改进最多的合约-年", [
    "每份合约两行：上为股价（相对年初），下为累计省下的手续费（蓝）与累计暴露损益（橙）。省下的手续费全年只有约 20bp，好坏完全由暴露损益决定。",
    "改进最多（+600bp 左右）：全年涨 92%–430%、VR5 1.13–1.52，暴露收益在几段连续大涨里一段段攒下来。雪球卖方大部分时候是 long gamma，推迟调仓在趋势里赚。",
    "变差最多（−400bp 左右）：来回震荡、VR5 0.75–0.78，暴露损益一路慢慢亏——long gamma 推迟调仓在反转里亏。"]))

sections.append(fig("fig3_cases_call.png", 560, "图 3b　卖出 call：变差最多与改进最多的合约-年", [
    "call 卖方是 short gamma，方向和雪球相反：推迟调仓在反转里赚、在趋势里亏。",
    "变差最多（约 −180bp）：先大跌再大涨等趋势段里逐步亏损。改进最多（约 +185bp）：VR5 0.71–1.05，震荡上行。",
    "单份合约的差不到雪球的一半：这条规则触发后调回目标而不是带边，留下的净 delta 本身就小。"]))

sections.append(fig("fig4_drivers.png", 770, "图 4　按路径特征分五档：省下的手续费、暴露损益与合计", [
    f"VR5（5 日收益方差 / 5 × 日收益方差，>1 趋势、<1 反转）是最强的区分：卖出雪球最低一档 {sg(vr_sb[0]['dpnl'])}bp、最高一档 {sg(vr_sb[-1]['dpnl'])}bp；卖出 call 正好相反，{sg(vr_ca[0]['dpnl'])} → {sg(vr_ca[-1]['dpnl'])}bp。",
    "全年涨跌、实现 / 定价 vol、大波动天数和雪球改进同向，本质上也是趋势的表现。各档省下的手续费几乎一样，差别全在暴露损益。",
    "这些都是事后特征，用来解释哪些合约改进或变差，不能事先用来选规则。"]))

fs = fee_sb
sections.append(f"""
<h2>两项检查</h2>
<h3>1. 卖出更贵（万 7）会不会让持仓偏多，赚的是"偏多 × 上涨"？</h3>
<p>把 WW 带宽两侧都按平均费率定宽（去掉偏多），并把暴露损益拆成"平均净 delta × 全年涨跌"（偏多 / 偏空）和其余（择时）：</p>
{table(['规则', '带宽费率', '省下的手续费', '暴露损益', '其中：偏多×涨跌', '其中：择时', '平均净 delta（bp 名义本金）'],
       [[f"{ST[r['structure']]}：{disp(r['rule'])}", '按方向（万2/万7）' if r['fee_band'] == 'asym' else '平均费率（两侧等宽）',
         *[sg(r[c], 1) for c in ('saved', 'expo', 'beta', 'timing', 'mean_net_delta')]] for r in fee], 'small')}
<p>雪球（{disp(CHOSEN['snowball'])}）两侧等宽后暴露损益 {sg(fs['sym']['expo'], 1)}bp（原 {sg(fs['asym']['expo'], 1)}bp），"偏多 × 涨跌"只有 {float(fs['sym']['beta']):.0f}–{float(fs['asym']['beta']):.0f}bp：不是费率不对称造成的，几乎全是择时。</p>
<h3>2. 涨跌停：回测不处理涨跌停，但价格路径里仍有封板后的延续</h3>
<p>把暴露损益按"当天之前一个交易日的状态"拆开（每份合约-年平均，bp）：</p>
{table(['规则', '日子', '每年天数', '合计', *[YL[w] for w in YEARS]],
       [[f"{ST[r['structure']]}：{disp(r['rule'])}", r['day'], f"{float(r['n_days']):.0f}", sg(r['expo'], 1),
         *[sg(r[w]) for w in YEARS]] for r in lim if r['rule'] in (CHOSEN['snowball'], 'ww_g30+上限5.0%')],
       cls='small', hl=lambda i, r: r[1] == '前一日涨跌停')}
<ul>
<li>卖出雪球：前一日涨跌停的日子每年只有约 {float(lim_sb['前一日涨跌停']['n_days']):.0f} 天，却贡献 {sg(lim_sb['前一日涨跌停']['expo'], 1)}bp，9 年每年为正（{sg(min(lim_vals))} ~ {sg(max(lim_vals))}）；其余约 {float(lim_sb['其他']['n_days']):.0f} 天贡献 {sg(lim_sb['其他']['expo'], 1)}bp，逐年在 {sg(min(oth_vals))} ~ {sg(max(oth_vals))} 之间。</li>
<li>去掉前一日涨跌停那几天，雪球逐年为：{'、'.join(f"{YL[w]} {sg(v)}" for w, v in sb_wo.items())}——仍为正，但最差一年只剩 {sg(min(sb_wo.values()))}bp。所以"每年都改进"有相当一部分来自涨跌停后的延续，不全是微观条件本身。</li>
<li>卖出 call（WW γ30 + 上限 5%）正好相反：这几天每年亏 {sg(max(float(lim_ca['前一日涨跌停'][w]) for w in YEARS))} ~ {sg(min(float(lim_ca['前一日涨跌停'][w]) for w in YEARS))}bp。</li>
<li>另：买入 call 的一方是 long gamma，WW γ30 平均 {sg(buy_call['dpnl_mean'])}bp，{buy_call['years_pos']}/9 年为正，与上面的机制一致。</li>
</ul>
""")


# ── 第二版：寻找有显著作用的条件 ──
def cond_rows():
    out = []
    for lab, key, src, note in [
        ("收盘位置（弱收 ≤ 0.4 延续 / 强收 > 0.8 反转）", ("clv", "both"), "SR", "显著：short γ 提高均值，long γ 降低对趋势的依赖"),
        ("20 日实现 vol / 定价 vol（< 0.7 延续 / > 1.4 反转）", ("rv", "both"), "SR", "很小"),
        ("前 5 天与今天同向且 > 2σ（反转）", ("mom5", "both"), "SR", "short γ 小幅为正，尾部变差"),
        ("安慰剂：与收盘位置同样多的日子，随机分配", ("placebo", "both"), "SR", "没有效果（对照）"),
        ("大波动强制 2.5σ（含涨跌停日）", ("2.5σ", "含涨跌停"), "BF", "效果全部来自涨跌停日"),
        ("大波动强制 2.5σ（不含涨跌停日）", ("2.5σ", "不含涨跌停"), "BF", "去掉涨跌停日后为 0 或负"),
        ("long γ 带宽放宽 1.5 倍", ("longγ带宽倍数", "1.5倍"), "MS", "押趋势；尾部变差"),
        ("上限随 vol 缩放（参考 vol 45%）", ("上限随vol缩放", "参考45%"), "MS", "≈ 0"),
        ("最多 5 天必须调仓", ("最多k天", "5天"), "MS", "≈ 0 或负"),
        ("触发后调到目标", ("触发后调到目标", "-"), "MS", "long γ 明显变差"),
        ("近敲入强制（敲入线上方 3%）", ("近敲入强制", "3%"), "MS", "≈ 0"),
        ("敲出区每日对冲（上限 0）", ("敲出区上限", "0.0%"), "MS", "变差")]:
        cells = []
        for st, side in (("call", -1), ("snowball", -1)):
            if src == "SR":
                r = SR.get((st, side, B30, *key))
            elif src == "BF":
                r = BF.get((st, side, B30, *key))
            else:
                r = MS.get((st, side, B30, *key))
            cells.append(ds(r) if r else "—")
        out.append([lab, *cells, note])
    return out


sections.append(f"""
<h2>第二版：寻找有显著作用的条件——方法与总表</h2>
<h3>方法（先简单、再加复杂度）</h3>
<ul>
<li><b>第一步，先不看对冲规则：</b>推迟调仓的暴露损益 ≈ 留着的净 delta × 之后的涨跌，所以一个条件要有用，先要在收盘时的状态下看到稳定的"次日延续"或"次日反转"。逐个状态、逐年测（图 5）。</li>
<li><b>第二步，变成调仓条件：</b>每天收盘按状态给出"明日预期方向"。未调仓的净 delta 与它相反 → 调到目标；相同 → 保留（仍受净 delta 上限约束）。对 long γ 和 short γ 自动适用。</li>
<li><b>第三步，配对比较：</b>与同一条基准规则逐份合约比较，看 9 年里几年为正、年间 t 值、最差一年和尾部；再扫阈值看效果是否平滑变化（图 6），并用"同样多的日子随机分配"的安慰剂做对照。</li>
<li><b>第四步，相对每日对冲：</b>看能否过第一版的选规则标准（每年都比每日对冲好、尾部变差不超过 50bp），并检验收盘前能否看到（第 18 页）。</li>
</ul>
<h3>总表：叠加在 WW γ30 + 上限 5% 上，相对它的年均差（bp/年，括号内为 9 年中为正的年数）</h3>
{table(['条件', '卖出 call（short γ）', '卖出雪球（long γ）', '结论'], cond_rows(), 'wide', text=True, hl=lambda i, r: i == 0)}
<p class="note">涨跌停日的状态都记为 0（先不处理涨跌停）。大波动强制的两行用于说明：回测不加涨跌停成交约束，但涨跌停后的延续仍在价格里，会混进看似微观的条件。</p>
""")

sections.append(fig("fig5_clv_continuation.png", 760, "图 5　收盘位置与次日延续 / 反转（与对冲规则无关）", [
    "横轴：收盘价在当天最高–最低之间的位置，按当天涨跌方向对齐——1 = 收在涨跌方向的极端（强收），0 = 把当天的涨跌几乎全部回吐（弱收）。纵轴：次日顺当天方向的涨跌，单位 σ。点为 9 个年份。",
    "左：强收次日偏反转（9 年中 8 年为负），弱收偏延续（9/9 年为正）。右：去掉当天 711 只的截面平均后，强收的反转基本不变（个股自身的效应），弱收的延续大部分消失（主要是市场整体的延续）。",
    "强收的反转在按成交额、振幅分档后都还在，而且在成交额大的股票上更强，不是小盘股或价格离散造成的。"]))

sections.append(fig("fig6_clv_dose.png", 780, "图 6　阈值扫描：效果随阈值平滑变化", [
    "每格：在基准上加收盘位置条件后的年均差（bp/年）与为正年数。行越往下，越多的日子算作弱收（调到目标）；列越往左，越多的日子算作强收（保留）。",
    "两个 short γ 的持仓（卖出 call、买入雪球）：整张表都为正、多数格 8–9/9 年为正，且越往左下越大——这是真实效应的样子，不是某一个阈值碰巧好。",
    "long γ（卖出雪球）：相对基准的均值接近 0；它的作用在下一页——不改变平均，但让各年份更平均、尾部明显变好。"]))

def cg_rows(st):
    keys = [k for k in CG if k[0] == st and k[1] == -1]
    keys = sorted(keys, key=lambda k: -float(CG[k]["worst_year"]))
    out = []
    for k in keys:
        r = CG[k]
        name = k[2].replace("|clv|z∞", " + 收盘位置").replace("|clv|z2", " + 收盘位置（≤2σ）").replace("|clv|z1.5", " + 收盘位置（≤1.5σ）").replace("|clv|z1", " + 收盘位置（≤1σ）")
        out.append([disp(name), sg(r["dpnl"]), f"{r['years_pos']}/9", sg(r["worst_year"]), sg(r["tail_worst"]), "是" if r["passes"] == "True" else ""])
    return out


sections.append(fig("fig7_clv_years.png", 760, "图 7　逐年相对每日对冲：第一版 vs 加收盘位置条件", [
    f"卖出雪球：平均从 {sg(cg['snowball'][1]['dpnl'])} 到 {sg(cg['snowball'][0]['dpnl'])}bp，最差一年从 {sg(cg['snowball'][1]['worst_year'])} 到 {sg(cg['snowball'][0]['worst_year'])}bp，尾部从 {sg(cg['snowball'][1]['tail_worst'])} 到 {sg(cg['snowball'][0]['tail_worst'])}bp。它让出了 2019、2024 两个趋势年的一部分，补到了 2025、近 1 年——对趋势的依赖变小。",
    f"卖出 call：平均从 {sg(cg['call'][1]['dpnl'])} 到 {sg(cg['call'][0]['dpnl'])}bp，最差一年从 {sg(cg['call'][1]['worst_year'])} 到 {sg(cg['call'][0]['worst_year'])}bp。不加 |涨跌| ≤ 2σ 的保护时，2024 年 1–2 月小盘股急跌、9–10 月急涨的日子里强收后继续走，条件在这些日子亏钱。"]))

sections.append(f"""
<h2>加收盘位置条件后的候选规则（相对每日对冲，bp/年，按最差一年排序）</h2>
<p><b>卖出雪球</b></p>
{table(['规则', '平均', '为正年数', '最差一年', '尾部（最差一年）', '过第一版标准'], cg_rows('snowball'), 'small wide', text=False, hl=lambda i, r: r[0] == disp(NEW['snowball'].replace('|clv|z∞', ' + 收盘位置')))}
<p><b>卖出 call</b></p>
{table(['规则', '平均', '为正年数', '最差一年', '尾部（最差一年）', '过第一版标准'], cg_rows('call'), 'small wide', text=False, hl=lambda i, r: r[0] == disp(NEW['call'].replace('|clv|z2', ' + 收盘位置（≤2σ）')))}
<p class="note">尾部 = 711 只股票总 P&L 的 CVaR5 减去每日对冲的 CVaR5，取 9 年中最差的一年。第一版标准：每年都比每日对冲好，且尾部变差不超过 50bp。</p>
""")

sections.append(f"""
<h2>收盘前能看到吗：可实现性检验</h2>
<h3>1. 5 分钟线（最近 {IZ['n_days']:.0f} 个交易日，{IZ['n_stock_days']:.0f} 个股票-日）：14:55 的状态与收盘后的状态</h3>
<ul>
<li>收盘后给出方向的日子里，14:55 给出<b>相同方向 {IZ['same_dir_1455']:.0%}</b>、相反方向 {IZ['opp_dir_1455']:.1%}，其余在 14:55 还是中性。最后一根 K 线（含收盘集合竞价）主要是把一部分中性变成强收 / 弱收。</li>
<li>但收盘集合竞价才变成强收的日子（{IZ['strong_auction_only_n']:.0f} 个），次日去市场后的反转是 {sg(IZ['strong_auction_only_next_resid_bp'], 1)}bp，14:55 就已强收的是 {sg(IZ['strong_visible_1455_next_resid_bp'], 1)}bp：效应有一部分出在收盘集合竞价里，决策时看不到。样本只有 {IZ['n_days']:.0f} 天，只作参考。</li>
</ul>
<h3>2. 30 分钟线（近 1 年）：只用 14:30 的信息重跑对冲（真实决策在 14:57 左右，所以这是下限）</h3>
{table(['规则（近 1 年）', '卖出 call：收盘版增益', '卖出 call：14:30 版增益', '卖出雪球：收盘版增益', '卖出雪球：14:30 版增益'],
       [[disp(b) + (' + 收盘位置（≤2σ）' if z == 'z2' else ' + 收盘位置'),
         sg(float(RZ[f"{b}|clv_final_{z}"]['call']) - float(RZ[b]['call'])),
         sg(float(RZ[f"{b}|clv_1430_{z}"]['call']) - float(RZ[b]['call'])),
         sg(float(RZ[f"{b}|clv_final_{z}"]['snowball']) - float(RZ[b]['snowball'])),
         sg(float(RZ[f"{b}|clv_1430_{z}"]['snowball']) - float(RZ[b]['snowball']))]
        for b in ('ww_g30+上限5.0%', 'ww_g100+上限5.0%', 'ww_g30+上限5.0%+调到中心') for z in ('z2', 'z∞')]
       + [["每日对冲 + 有利的强收日不调" + (" （成交额 ≥ 1 亿）" if g == "z2adv" else ""), sg(RZ[f"daily|clv_final_{g}"]['call']),
           sg(RZ[f"daily|clv_1430_{g}"]['call']), sg(RZ[f"daily|clv_final_{g}"]['snowball']), sg(RZ[f"daily|clv_1430_{g}"]['snowball'])]
          for g in ("z2", "z2adv")]
       + [["WW γ30 + 上限 5% + 收盘位置（成交额 ≥ 1 亿）",
           sg(float(RZ['ww_g30+上限5.0%|clv_final_z∞adv']['call']) - float(RZ['ww_g30+上限5.0%']['call'])),
           sg(float(RZ['ww_g30+上限5.0%|clv_1430_z∞adv']['call']) - float(RZ['ww_g30+上限5.0%']['call'])),
           sg(float(RZ['ww_g30+上限5.0%|clv_final_z∞adv']['snowball']) - float(RZ['ww_g30+上限5.0%']['snowball'])),
           sg(float(RZ['ww_g30+上限5.0%|clv_1430_z∞adv']['snowball']) - float(RZ['ww_g30+上限5.0%']['snowball']))]], 'wide')}
<p class="note">增益 = 加条件后相对同一基准、相对每日对冲之差（bp，卖方）。14:30 版：14:30 价相对昨收定方向，14:30 为止的最高 / 最低算位置。只用 14:30 的信息时，卖出 call 的增益保留约 {keep['call']}，卖出雪球约 {keep['snowball']}；实际决策更接近收盘，保留的应更多。</p>
""")


# ── 第三版 ──
def yr_row(lab, r):
    return [lab, sg(r["dpnl"]), f"{r['years_pos']}/{r.get('n_years') or 9}", sg(r["worst_year"]), sg(r["tail_worst"]),
            *[("" if r[f"y{w}"] in ("", "nan") else sg(r[f"y{w}"])) for w in YEARS]]


V3_HEAD = ['规则', '平均', '为正年数', '最差一年', '尾部', *[YL[w] for w in YEARS]]
sections.append(f"""
<h2>第三版：按成交额筛选，short γ 用每日对冲做基准</h2>
<ul>
<li><b>按成交额筛选：</b>卖出雪球加收盘位置条件后的增益随成交额单调上升（20 日均成交额 < 1 亿的股票为负、> 10 亿约 +40bp），与"强收后的反转在小成交额股票上几乎没有"一致。于是只在 20 日均成交额 ≥ 1 亿（昨日为止，事先可知）的日子用条件。门槛 1 亿 / 3 亿 / 10 亿都测了，1 亿最好。</li>
<li><b>short γ 的基准：</b>卖出 call 的 WW 类基准在 2018、2024 年本身就亏，条件只能少亏。改用最保守的基准——每天都调到目标，只在"有利的强收日"（推迟的那一笔正好押在次日反转上）不调——2024 年也为正。</li>
</ul>
<h3>711 只（主样本），相对每日对冲（bp/年）</h3>
{table(V3_HEAD, [yr_row("<b>卖出雪球：" + V3_NAME['snowball'] + "</b>", v3['snowball']),
                 yr_row("　对照：WW γ30 + 上限 5% + 收盘位置（不筛成交额）", CA[("snowball", -1, "ww_g30+上限5.0%|clv|z∞|adv0")]),
                 yr_row("　对照：第一版 " + disp(OLD['snowball']), CA[("snowball", -1, "ww_g100+上限5.0%")]),
                 yr_row("<b>卖出 call：" + V3_NAME['call'] + "</b>", v3['call']),
                 yr_row("　对照：同上，不筛成交额", CS[("call", -1, "daily|clv|z2|adv0|freeze")]),
                 yr_row("　对照：第一版最不坏 " + disp(OLD['call']), CS[("call", -1, "ww_g30+上限5.0%+调到中心")])], 'small wide')}
<h3>换一批股票（另外 249 只，2019 年起；条件的设计没有用到它们）</h3>
{table(V3_HEAD, [yr_row("<b>卖出雪球：" + V3_NAME['snowball'] + "</b>", v3h['snowball']),
                 yr_row("　对照：第一版 " + disp(OLD['snowball']), v1h['snowball']),
                 yr_row("<b>卖出 call：" + V3_NAME['call'] + "</b>", v3h['call']),
                 yr_row("　对照：第一版最不坏 " + disp(OLD['call']), v1h['call'])], 'small wide')}
<p class="note">尾部 = 总 P&L 的 CVaR5 减去每日对冲的 CVaR5，取各年中最差的一年。卖出 call 新规则的收益几乎全来自"不追强收"（暴露 +20bp），省下的手续费只有约 3bp。安慰剂（同样多的日子随机不调）为 {sg(SR[('call', -1, 'daily', 'placebo', 'freeze')]['diff'])}bp、{SR[('call', -1, 'daily', 'placebo', 'freeze')]['years_pos']}/9 年为正。</p>
""")

sections.append(fig("fig8_cases_call.png", 600, "图 8a　卖出 call 新规则：相对每日对冲的分布与个案", [
    "上：每份合约-年的差。0 附近的尖峰是成交额 < 1 亿、条件几乎不生效的股票；其余大体向右偏。",
    "下：变差最多的三份（约 −500bp）都在急涨急跌的单边段里亏——强收后继续走；改进最多的三份在来回震荡里赚。橙点是条件生效（不调仓）的日子。"]))
sections.append(fig("fig8_cases_snowball.png", 600, "图 8b　卖出雪球新规则：相对第一版规则的分布与个案", [
    "上：相对第一版 WW γ100 + 上限 5% 的差，均值约 +19bp，61% 的合约-年改进。",
    "下：变差最多的是持续单边上涨（第一版的规则在趋势里赚得更多），改进最多的是冲高回落、来回震荡的股票——新规则少押趋势、多做反转。"]))


# ── 第四版：机制、细化与显著性 ──
sections.append(f"""
<h2>第四版：机制与板块</h2>
<h3>1. 机制：收盘时的价格压力（5 分钟线，最近 {float(MECH['n_days']['coef']):.0f} 个交易日、{float(MECH['n_obs']['coef']):.0f} 个股票-日，逐日截面回归）</h3>
{table(['次日去市场的涨跌（bp）对…回归', '系数', 't'], [[MECH[k]['term'], sg(MECH[k]['coef'], 3), sg(MECH[k]['t'], 1)]
       for k in ('昨收 → 14:55 的涨跌', '最后 5 分钟（含收盘集合竞价）的涨跌')], 'wide')}
<ul>
<li>次日吐回最后 5 分钟涨跌的约 {-float(MECH['最后 5 分钟（含收盘集合竞价）的涨跌']['coef']):.0%}；14:55 之前的涨跌（标准差 {float(MECH['sd_pre_bp']['coef']):.0f}bp，是最后 5 分钟的 {float(MECH['sd_pre_bp']['coef']) / float(MECH['sd_auc_bp']['coef']):.0f} 倍）几乎不反转。强收的反转主要来自收盘时把价格推到当天极端的那一下。</li>
<li>对规则的含义：我们在收盘成交，强收日的收盘价被推向了当天涨跌的方向。short γ 这时要追着买（涨）或卖（跌）——等一天更划算；long γ 这时要反向卖出（涨）或买入（跌）——正好在被推高 / 压低的价格上成交，所以立即调到目标。弱收日反过来。</li>
</ul>
<h3>2. 板块：强收日次日去市场的延续度（σ）</h3>
{table(['板块', '强收日数', '延续度', '为负年数', '年间 t'], [[r['board'], f"{float(r['n']):.0f}", sg(r['c1r'], 3), f"{r['neg_years']}/{r['n_years']}", sg(r['t'], 1)] for r in BOARD], 'wide')}
<p class="note">创业板最强、中小板次之、主板最弱。</p>
"""
)
sections.append(f"""
<h2>第四版（续）：细化与显著性</h2>
<h3>3. 细化没有帮助：保持原条件</h3>
<ul>
<li>强收的反转在"前 5 天同向延续 > 2σ"、"连续同向 ≥ 4 天"时更强，在"20 日实现 vol / 定价 vol < 0.7"时几乎没有。但把它们加进条件后：只去掉低实现 vol 的强收，卖出 call {sg(SHARP[('711', 'call', 'daily|V1')]['dpnl'])}bp（原 {sg(SHARP[('711', 'call', 'daily|V0')]['dpnl'])}），卖出雪球 {sg(SHARP[('711', 'snowball', 'ww_g30+上限5.0%|V1')]['dpnl'])}bp（原 {sg(SHARP[('711', 'snowball', 'ww_g30+上限5.0%|V0')]['dpnl'])}）；要求前 5 天同向，卖出 call 降到 {sg(SHARP[('711', 'call', 'daily|V2')]['dpnl'])}bp——单日更准，但生效的日子少得多，总增益反而小。</li>
</ul>
<h3>4. 显著性（逐年：均值、年间 t、几年更好、全为正的符号检验 p）</h3>
{table(['样本', '规则', '对照', '逐年均值（bp）', '年间 t', '更好的年数', '符号检验 p'],
       [[r['sample'], ('卖出雪球新规则' if r['structure'] == 'snowball' else '卖出 call 新规则'), r['vs'], sg(r['mean']), sg(r['t'], 1),
         f"{r['better']}/{r['n_years']}", f"{float(r['p_sign']):.3f}"] for r in rows('final_significance.csv')], 'wide')}
<p class="note">年份之间并不完全独立，股票之间更不独立（同一天一起涨跌），所以以年为单位计算最保守。测试过的条件变体有几十个，存在多重检验的问题；另外 249 只股票上的结果是对此最直接的检验。</p>
""")


# ── 第五版：复核与其他条件 ──
def lc_row(st, rule, lab):
    a, b = LC[(st, '无约束', rule)], LC[(st, '有约束', rule)]
    return [lab, sg(a['dpnl']), f"{a['years_pos']}/9", sg(a['worst_year']), sg(a['tail_worst']),
            sg(b['dpnl']), f"{b['years_pos']}/9", sg(b['worst_year']), sg(b['tail_worst'])]


sections.append(f"""
<h2>第五版：加涨跌停约束复核，以及另外两个条件</h2>
<h3>1. 加上涨跌停成交约束（涨停买不进、跌停卖不出，顺延到能成交的那天；每日对冲也同样受约束）</h3>
<p>不测任何涨跌停规则，只检查新规则的优势是否依赖"涨跌停日也能按收盘价成交"。卖出 call 新规则会把买入推迟一天，推迟到的那天若涨停实际买不进。</p>
{table(['相对每日对冲（bp/年）', '无约束：平均', '为正年数', '最差一年', '尾部', '有约束：平均', '为正年数', '最差一年', '尾部'],
       [lc_row('snowball', 'new', '卖出雪球新规则'), lc_row('snowball', 'ww_g100+上限5.0%', '卖出雪球第一版 WW γ100 + 上限 5%'),
        lc_row('call', 'new', '卖出 call 新规则'), lc_row('call', 'ww_g30+上限5.0%+调到中心', '卖出 call 第一版最不坏')], 'wide')}
<h3>2. 雪球离敲出观察日的天数（没有作用）</h3>
<p>观察日前后 delta 变化快，所以测"离下一个观察日 ≤ k 天、未敲入、股价 / 期初 ≥ x 时调到目标"（k = 1/2/3，x = 90%/95%）。卖出雪球一侧，叠加在新规则上相对新规则为 {sg(min(float(KT[(-1, f'新规则|观察日前{k}天|≥{x}')]['diff']) for k in (1, 2, 3) for x in ('90%', '95%')), 1)} ~ {sg(max(float(KT[(-1, f'新规则|观察日前{k}天|≥{x}')]['diff']) for k in (1, 2, 3) for x in ('90%', '95%')), 1)}bp/年，9 年中只有 {min(int(KT[(-1, f'新规则|观察日前{k}天|≥{x}')]['years_pos']) for k in (1, 2, 3) for x in ('90%', '95%'))}–{max(int(KT[(-1, f'新规则|观察日前{k}天|≥{x}')]['years_pos']) for k in (1, 2, 3) for x in ('90%', '95%'))} 年为正。</p>
<h3>3. 隔夜跳空占当天涨跌的比例（只是收盘位置的旁证）</h3>
<p>当天的涨跌大部分来自隔夜跳空时，去市场后次日偏延续，但很弱（9 年中 6 年为正）。值得注意的是：由跳空造成的强收不反转——与"反转来自收盘时的价格压力"一致，跳空不是收盘压力。所以它不单列为条件。</p>
<h3>4. 仍然可能让结论出错的地方</h3>
<ul>
<li>成交额门槛（1 亿）是看了结果后定的；另外 249 只股票上同样成立，但门槛本身没有独立检验过。</li>
<li>收盘集合竞价里才形成的那部分强收，决策时看不到；只用 14:30 的信息，卖出雪球新规则的增益只保留约一半。</li>
<li>只算手续费，没有计入冲击成本。</li>
<li>印花税：主口径全程按卖出万 7。2023-08-28 之前印花税是千分之一，卖出实际约万 12。按当时的税率分段重跑：每日对冲的手续费卖出雪球 {float(FH[('snowball', '按印花税分段', 'daily')]['daily_fee']):.0f}bp、卖出 call {float(FH[('call', '按印花税分段', 'daily')]['daily_fee']):.0f}bp（全程万 7 时 {float(FH[('snowball', '全程万7', 'daily')]['daily_fee']):.0f} / {float(FH[('call', '全程万7', 'daily')]['daily_fee']):.0f}）；卖出雪球新规则 {sg(FH[('snowball', '按印花税分段', '新规则')]['dpnl'])}bp、最差一年 {sg(FH[('snowball', '按印花税分段', '新规则')]['worst_year'])}，卖出 call 新规则 {sg(FH[('call', '按印花税分段', '新规则')]['dpnl'])}bp、最差一年 {sg(FH[('call', '按印花税分段', '新规则')]['worst_year'])}——结论不变，略强。</li>
<li>股票都是存活到现在的（不含退市股）。</li>
</ul>
""")




# ── 第六版 ──
def grid_rows(st):
    keys = sorted({k[1].replace("|clv", "") for k in CGRID if k[0] == st},
                  key=lambda b: -float(CGRID[(st, b + "|clv")]["worst_year"]))
    out = []
    for b in keys:
        c = CGRID[(st, b + "|clv")]
        a = CGRID.get((st, b))
        out.append([disp(b), *( [sg(a["dpnl"]), sg(a["worst_year"]), sg(a["tail_worst"])] if a else ["0", "0", "0"]),
                    sg(c["dpnl"]), sg(c["worst_year"]), sg(c["tail_worst"]), "是" if c["passes"] == "True" else ""])
    return out


GHEAD = ['基准规则', '不加：平均', '最差一年', '尾部', '加条件：平均', '最差一年', '尾部', '过标准']
sections.append(f"""
<h2>第六版：加条件后的参数网格（卖出雪球）</h2>
<p>条件同第三版（收盘位置，成交额 ≥ 1 亿）；相对每日对冲，bp/年；按加条件后的最差一年排序。</p>
{table(GHEAD, grid_rows('snowball'), 'small wide')}
<p class="note">条件让每一条基准都更好（平均、最差一年、尾部同时改善）。带宽可以放宽：不加条件时 WW γ10 的尾部 {sg(CGRID[('snowball', 'ww_g10')]['tail_worst'])}bp，加条件后 {sg(CGRID[('snowball', 'ww_g10|clv')]['tail_worst'])}bp。</p>
""")

sections.append(f"""
<h2>第六版：加条件后的参数网格（卖出 call）</h2>
<p>条件同第三版（收盘位置，|涨跌| ≤ 2σ，成交额 ≥ 1 亿）；每日对冲用"有利的强收日不调"，其余用 both 模式。</p>
{table(GHEAD, grid_rows('call'), 'small wide')}
<p class="note">卖出 call 仍然是以每日对冲为基准最好；带宽越宽越差——short γ 推迟调仓本身就亏，条件只能少亏。</p>
""")


def menu_row(rule, lab):
    out = [lab]
    for case in ("711·无约束", "711·有涨跌停约束", "另外249·无约束"):
        r = MENU[(case, rule)]
        out += [f"{sg(r['dpnl'])} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}"]
    return out


def real_row(base, lab):
    k_f, k_e = f"{base}|clv_final_z∞adv", f"{base}|clv_1430_z∞adv"
    return [lab, sg(RZ[base]["snowball"]), sg(RZ[k_f]["snowball"]) if k_f in RZ else "", sg(RZ[k_e]["snowball"]) if k_e in RZ else ""]


MLAB = [("激进：WW γ10 + 上限 7.5% + 收盘位置", "ww_g10+上限7.5%"), ("平衡：WW γ10 + 上限 5% + 收盘位置", "ww_g10+上限5.0%"),
        ("第三版：WW γ30 + 上限 5% + 收盘位置", "ww_g30+上限5.0%"), ("保守：WW γ100 + 上限 2.5% + 收盘位置", "ww_g100+上限2.5%")]
sections.append(f"""
<h2>第六版：卖出雪球的规则菜单（从激进到保守）</h2>
<p>每格：相对每日对冲的 平均 / 最差一年 / 尾部（bp/年）。按交易台能承受的尾部选。</p>
{table(['规则', '711 只', '711 只，加涨跌停约束', '另外 249 只'],
       [menu_row(r, r) for r, _ in MLAB] + [menu_row('ww_g100+上限5.0%', '对照：第一版 WW γ100 + 上限 5%（不加条件）')], 'wide', text=True)}
<h3>近 1 年：只用 14:30 的信息时（相对每日对冲，bp）</h3>
{table(['规则', '不加条件', '加条件（收盘版）', '加条件（14:30 版）'], [real_row(b, r) for r, b in MLAB] + [[ '对照：第一版 WW γ100 + 上限 5%', sg(RZ['ww_g100+上限5.0%']['snowball']), '', '']], 'wide', text=False)}
<ul>
<li>激进一档在另外 249 只上尾部 {sg(MENU[('另外249·无约束', MLAB[0][0])]['tail_worst'])}bp，超过 50bp 的标准；平衡、第三版、保守三档在三种情形下都过标准。</li>
<li>上限 5% 时 γ10 与 γ30 差别很小（平坦区域），所以第三版的选择与"平衡"一档基本等价；平衡一档多押一些趋势、平均高约 4bp、尾部略差。</li>
<li>只用 14:30 的信息时，加条件的增益保留约 35–50%，但每一档都仍高于第一版的规则。</li>
</ul>
""")


def idx_rows():
    agg = defaultdict(list)
    names = []
    for r in IDX:
        if r["rule"] == "daily":
            continue
        agg[(r["structure"], r["rule"], r["name"])].append(float(r["vs_daily"]))
        agg[(r["structure"], r["rule"], "_all")].append(float(r["vs_daily"]))
        if r["name"] not in names:
            names.append(r["name"])
    out = []
    for st, rule in sorted({(k[0], k[1]) for k in agg}, key=lambda k: (k[0] != "snowball", k[1])):
        lab = ("卖出雪球" if st == "snowball" else "卖出 call") + "：" + (
            "每日对冲 + 有利的强收日不调" if rule.startswith("每日") else disp(rule.replace("+收盘位置", "")) + (" + 收盘位置" if "收盘位置" in rule else ""))
        al = agg[(st, rule, "_all")]
        out.append([lab, *[sg(sum(agg[(st, rule, n)]) / len(agg[(st, rule, n)])) for n in names], sg(sum(al) / len(al)),
                    f"{sum(v > 0 for v in al) / len(al):.0%}"])
    return names, out


_cols, _rows = idx_rows()
sections.append(f"""
<h2>第六版：指数对照，以及"个股自己的强收"</h2>
<h3>1. 6 个宽基指数（2010 年起每个有完整数据的自然年 + 近 1 年；相对每日对冲，bp/年）</h3>
{table(['规则', *_cols, '合计', '为正占比'], _rows, 'small wide', text=False)}
<p class="note">卖出雪球加条件后在多数指数上变差——指数层面强收后主要是延续，反转是个股自身的效应。条件只用于个股合约。</p>
<h3>2. 只算"大盘没有同向强收"的个股强收（没有帮助）</h3>
<p>全样本面板里，个股强收那天若中证 1000 也同向强收（约 6 成），次日几乎不反转。但只保留"大盘没有同向强收"的强收后，卖出 call 新规则从 {sg(CMKT[('711', 'call', 'daily|V0')]['dpnl'])} 降到 {sg(CMKT[('711', 'call', 'daily|V4')]['dpnl'])}bp，卖出雪球最差一年从 {sg(CMKT[('711', 'snowball', 'ww_g30+上限5.0%|V0')]['worst_year'])} 降到 {sg(CMKT[('711', 'snowball', 'ww_g30+上限5.0%|V4')]['worst_year'])}bp。原因：面板统计包含了成交额小、大波动的日子；只看规则实际生效的日子（成交额 ≥ 1 亿、|涨跌| ≤ 2σ），大盘同向强收时个股强收也反转，而且贡献了约 6 成的收益。保持原条件。</p>
""")


# ── 第七版 ──
def fr_row(case, lab):
    out = [lab]
    for st in ("snowball", "call"):
        for rule in ("新规则", "第一版"):
            r = FR.get((case, st, rule))
            out.append(f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}" if r and int(r['n_years']) > 1
                       else (sg(r['dpnl']) if r else ""))
    return out


sections.append(f"""
<h2>第七版：最终规则（简化：只在强收日动作）</h2>
<ul>
<li><b>卖出雪球：</b>WW γ30 + 上限 5%；强收日（收盘位置 > 0.8、20 日均成交额 ≥ 1 亿、非涨跌停）若要逆着当天涨跌成交（long γ 通常如此）→ 直接调到目标。</li>
<li><b>卖出 call：</b>每日对冲；强收日（同上，且 |涨跌| ≤ 2σ）若要顺着当天涨跌成交（short γ 通常如此）→ 今天不调，明天照常；不调时净 delta 仍不超过 5%（超出的部分照调）。不设上限时单份合约最大净 delta 可达 41%，见第 32 页。</li>
<li>弱收那一侧去掉了：卖出雪球只用"强收 → 调到目标"就拿到了几乎全部增益（见下页）；卖出 call 本来就只在强收日动作。</li>
</ul>
<p>每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年）；近 1 年两行只有一个窗口，只列平均。</p>
{table(['情形', '卖出雪球：新规则', '卖出雪球：第一版', '卖出 call：新规则', '卖出 call：第一版'],
       [fr_row('711', '711 只'), fr_row('711·涨跌停约束', '711 只，加涨跌停成交约束'), fr_row('711·历史印花税', '711 只，按历史印花税'),
        fr_row('另外249', '另外 249 只（2019 年起）'), fr_row('711·近1年·收盘信息', '近 1 年，用收盘信息'), fr_row('711·近1年·14:30 信息', '近 1 年，只用 14:30 的信息')], 'wide', text=True)}
<p class="note">第一版：卖出雪球 WW γ100 + 上限 5%；卖出 call WW γ30 + 上限 5% 触发后调到目标（第一版里最不坏的）。</p>
""")


def half_row(rule, lab):
    out = [lab]
    for smp in ("711", "另外249"):
        r = HALF[(smp, rule)]
        out.append(f"{sg(r['dpnl'])} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
    return out


def vw_row(case_key, rule, lab, src="VR2"):
    out = [lab]
    for smp in ("711", "另外249"):
        r = (VR2 if src == "VR2" else VR1)[(smp, case_key, rule)]
        out.append(f"{sg(r['dpnl'])} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
    return out


sections.append(f"""
<h2>第七版：只用一半就够；收盘相对 VWAP 的偏离</h2>
<h3>1. 卖出雪球的条件拆成两半（相对每日对冲：平均 / 最差一年 / 尾部）</h3>
{table(['规则', '711 只', '另外 249 只'], [half_row('ww_g30+上限5.0%', 'WW γ30 + 上限 5%（不加条件）'),
       half_row('ww_g30+上限5.0%|force', '+ 只用"强收 → 调到目标"'), half_row('ww_g30+上限5.0%|freeze', '+ 只用"弱收 → 保留"'),
       half_row('ww_g30+上限5.0%|both', '+ 两者都用')], 'wide', text=True)}
<h3>2. 收盘相对当天 VWAP 的偏离：收盘压力的另一种量法（需要成交量，新拉了不复权日线）</h3>
<p>偏离 = 顺当天涨跌方向 ln(收盘 / VWAP) / 日波动。逐日截面回归，次日去市场的涨跌对两者：偏离的系数 {sg(FM['dev'][0], 3)}（t {sg(FM['dev'][1], 1)}），收盘位置的系数 {sg(FM['clv'][0], 3)}（t {sg(FM['clv'][1], 1)}）——控制偏离后，收盘位置不再带反转信息。偏离是更直接的量法；VWAP 在盘中可得（均价线）。</p>
{table(['相对每日对冲：平均 / 最差一年 / 尾部', '711 只', '另外 249 只'],
       [vw_row('snowball', 'ww_g30+上限5.0%|强收', '卖出雪球：强收日调到目标', 'VR1'),
        *[vw_row('snowball', f'ww_g30+上限5.0%|VWAP>{t}σ', f'卖出雪球：收在 VWAP 之上 > {t}σ 时调到目标') for t in ('0', '0.1', '0.25', '0.42')],
        vw_row('call', 'daily|强收', '卖出 call：强收日不调', 'VR1'),
        *[vw_row('call', f'daily|VWAP>{t}σ', f'卖出 call：收在 VWAP 之上 > {t}σ 时不调') for t in ('0.1', '0.25', '0.42')]], 'wide', text=True)}
<ul>
<li>卖出雪球：0.25σ 最好，比强收的最差一年高约 7bp（另外 249 只上高约 10bp）；只用 14:30 的信息时近 1 年 {sg(VR2[('711·近1年·14:30 信息', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['dpnl'])}bp（收盘信息 {sg(VR2[('711·近1年·收盘信息', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['dpnl'])}，不加条件 {sg(VR2[('711·近1年·收盘信息', 'snowball', 'ww_g30+上限5.0%')]['dpnl'])}）。</li>
<li>卖出 call：VWAP 版平均更高，但尾部明显变差（short γ 怕尾部），所以仍用强收；收在 VWAP 之上 > 0.25σ 可作为平均更高、尾部更大的备选。</li>
</ul>
""")

sections.append(f"""
<h2>执行说明（给交易台，第七版的简化规则）</h2>
<h3>每个交易日 14:55 前后，对每份合约</h3>
{table(['步骤', '卖出雪球（long γ）', '卖出 call（short γ）'], [
    ['1. 算目标对冲', '按当日 vol 重算 delta，目标持股 q* = 持仓 delta 的反向（障碍附近 cap 在 2 倍名义本金）', '同左'],
    ['2. 基准动作', 'WW γ30 带宽（买入一侧按万 2、卖出一侧按万 7 定宽），净 delta 超出带宽才调、调到带边；任何时候 |净 delta| ≤ 5%', '调到目标'],
    ['3. 是否"强收日"', '非涨跌停；20 日均成交额（到昨天为止）≥ 1 亿；用当前价、当天最高 / 最低算收盘位置（顺当天涨跌方向）> 0.8。也可用"当前价在当天均价（VWAP）之上，顺方向超过 0.25 × 日波动"', '同左（用收盘位置），另加 |今天涨跌| ≤ 2 × 日波动（定价 vol / √252）'],
    ['4. 强收日的动作', '要逆着今天涨跌成交（涨了卖、跌了买）：直接调到目标——正好在被推高 / 压低的价格上成交', '要顺着今天涨跌成交（涨了买、跌了卖）：今天不调，明天照常调到目标；但 |净 delta| 不超过 5%，超出的部分今天照调'],
    ['5. 其余日子', '按第 2 步', '按第 2 步'],
], 'wide', text=True)}
<ul>
<li>起息日、雪球敲出 / 到期续作日：一律调到目标。所有成交在收盘集合竞价完成（尾盘对冲）。</li>
<li>只用于个股合约；指数产品上无效。</li>
<li>（第十一版补充）尾部限额紧时，卖出雪球第 2 步可改用 WW γ100（全部股票），其余不变：起息日换到 7 月、另外 249 只上也守住 50bp 尾部（第 45 页）；但按板块细分仍可能超标（另外 249 只的创业板 / 主板、711 只 7 月起息的创业板，第 49、57 页）。成交额门槛固定 1 亿，不随市场缩放（测过，缩放更差）；每年复核一次强收后的次日反转（第 46 页）。卖出雪球第 3 步优先用 VWAP 版（收在当天 VWAP 之上、顺方向超过 0.25 × 日波动）：没用过的 2016–2017 年也比收盘位置版好（第 56 页）。创业板雪球若尾部限额紧，改用 WW γ100 + 上限 2.5% + 条件（第 57 页）。这两条（VWAP 触发 + 只在创业板上用 WW γ100 + 上限 2.5%，主板仍 WW γ30 + 上限 5%）合起来就是卖出雪球的稳妥版：基准条款下两种起息日 × 两批股票、以及五种条款 × 两批股票（自然年窗口），全样本尾部都在限额内（第 58–60 页；最紧的一种贴着线；没用过的 2016–2017 年尾部 {sg(CBE['VWAP · 创业板 γ100 + 2.5%']['tail_worst'])}，略超）。</li>
<li>预期效果（2018 年以来，每份合约每年，相对每日对冲）：卖出雪球 {sg(FR[('711', 'snowball', '新规则')]['dpnl'])}bp、最差一年 {sg(FR[('711', 'snowball', '新规则')]['worst_year'])}bp；卖出 call {sg(FR[('711', 'call', '新规则')]['dpnl'])}bp、最差一年 {sg(FR[('711', 'call', '新规则')]['worst_year'])}bp。只用 14:30 的信息时（近 1 年）分别约 {sg(FR[('711·近1年·14:30 信息', 'snowball', '新规则')]['dpnl'])} 和 {sg(FR[('711·近1年·14:30 信息', 'call', '新规则')]['dpnl'])}bp。</li>
</ul>
""")


# ── 第八版：风险与位置 ──
def cc_row(rule, lab):
    out = [lab]
    for case in ("711", "711·涨跌停约束", "另外249"):
        r = CC[(case, rule)]
        out.append(f"{sg(r['dpnl'])} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
    r = CC[("711", rule)]
    out.append(f"{float(r['max_nd_p95']):.0f}% / {float(r['max_nd_max']):.0f}%")
    return out


sections.append(f"""
<h2>第八版：最终规则留下多大的净 delta；增益落在哪个价格位置</h2>
<h3>1. 卖出 call：不设上限时偶尔会留下很大的净 delta</h3>
<p>强收日不调，若当天波动较大、或连续几天都是强收日，没调的那部分会累积。下表：相对每日对冲的 平均 / 最差一年 / 尾部（bp/年），以及单份合约最大净 delta 的 95% 分位 / 最大（占名义本金，711 只）。</p>
{table(['卖出 call', '711 只', '711 只，涨跌停约束', '另外 249 只', '最大净 delta'],
       [cc_row('新规则', '强收日不调（不设上限）'), cc_row('新规则+上限15.0%', '+ 上限 15%'), cc_row('新规则+上限10.0%', '+ 上限 10%'),
        cc_row('新规则+上限5.0%', '<b>+ 上限 5%（最终）</b>'), cc_row('新规则+上限2.5%', '+ 上限 2.5%'),
        cc_row('新规则+最多连续1天', '改为最多连续 1 天不调'), cc_row('新规则+最多连续2天', '改为最多连续 2 天不调')], 'wide', text=True)}
<p class="note">上限比"最多连续 k 天"更能控制敞口。最终规则（上限 5%）下平均 |净 delta| 为 {float(FE[('call', '新规则')]['mean_abs']):.2f}% 名义本金（第一版 {float(FE[('call', '第一版')]['mean_abs']):.2f}%），每份合约-年约有 {float(SKS['skip_days_per_cy']):.0f} 个不调的日子（最长连续 {float(SKS['max_run']):.0f} 天），连续不调 1 天的占 {float([r for r in SKIP if r['run_days'] == '1'][0]['share']):.0%}、2 天的占 {float([r for r in SKIP if r['run_days'] == '2'][0]['share']):.0%}。卖出雪球的规则本来就守 5% 上限（平均 |净 delta| {float(FE[('snowball', '新规则')]['mean_abs']):.2f}%，第一版 {float(FE[('snowball', '第一版')]['mean_abs']):.2f}%）。</p>
<h3>2. 卖出雪球：增益落在哪个价格位置（新规则相对 WW γ30 + 上限 5%，按前一天收盘的位置，每份合约-年 bp）</h3>
{table(['是否敲入', '股价 / 期初', '每年天数', '增益', '占比', '为正年数'],
       [[r['ki'], r['pos'], f"{float(r['days_per_cy']):.1f}", sg(r['gain_per_cy'], 2), f"{float(r['share']):.0%}", f"{r['years_pos']}/9"] for r in FP], 'wide', text=False)}
<p class="note">增益主要在未敲入、股价在敲出线附近及以上（90% 以上，合计约 8 成），以及敲入后回到 80–100% 的区域——都是雪球 long γ 大、delta 变化快的地方。</p>
""")


# ── 第九版：敏感性与逐年 / 个案 ──
def fps_rows():
    out = []
    for tag in ("基准（公允票息、加权 HV）", "票息封顶 25%", "票息固定 15%", "只用 HV60", "只用 HV120"):
        row = [tag]
        for st in ("snowball", "call"):
            for rule in ("新规则", "第一版"):
                r = FPS.get((tag, st, rule))
                row.append(f"{sg(r['dpnl'])} / {r['years_pos']}/9 / {sg(r['worst_year'])} / {sg(r['tail_worst'])}" if r else "—")
        out.append(row)
    return out


sections.append(f"""
<h2>第九版：定价参数与行权价的敏感性</h2>
<p>对冲目标来自定价模型，所以票息假设和波动率估计会改变每天的目标持股。每种设定下最终规则、第一版、每日对冲都重跑一遍。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），711 只。</p>
{table(['设定', '卖出雪球：新规则', '卖出雪球：第一版', '卖出 call：新规则', '卖出 call：第一版'], fps_rows(), 'wide', text=True)}
<h3>卖出 call 换行权价（call 不受票息影响）</h3>
{table(['行权价', '每日对冲的手续费', '新规则：平均 / 为正年数 / 最差一年 / 尾部', '第一版'],
       [[f"{float(k):.0%}", f"{float(CSTK[(k, '新规则')]['daily_fee']):.0f}bp",
         f"{sg(CSTK[(k, '新规则')]['dpnl'])} / {CSTK[(k, '新规则')]['years_pos']}/9 / {sg(CSTK[(k, '新规则')]['worst_year'])} / {sg(CSTK[(k, '新规则')]['tail_worst'])}",
         f"{sg(CSTK[(k, '第一版')]['dpnl'])} / {CSTK[(k, '第一版')]['years_pos']}/9 / {sg(CSTK[(k, '第一版')]['worst_year'])} / {sg(CSTK[(k, '第一版')]['tail_worst'])}"]
        for k in ('0.9', '1.0', '1.1')], 'wide', text=True)}
<p class="note">新规则在每种设定下都 9/9 年为正、尾部变差不超过 20bp；第一版在每种设定下都不如新规则。</p>
""")

sections.append(fig("fig9_final_years.png", 760, "图 9　最终规则逐年相对每日对冲（711 只）", [
    "卖出雪球：每一年都比第一版好，弱的年份（2018、2021–2023、2025）提升最多。",
    f"卖出 call：第一版在 2018、2022、2024 年为负；新规则每年都为正，最好的是近 1 年（{sg(FR[('711', 'call', '新规则')]['ylast1y'])}bp）。卖出雪球最好的是 2020 年（{sg(FR[('711', 'snowball', '新规则')]['y2020'])}bp），近 1 年 {sg(FR[('711', 'snowball', '新规则')]['ylast1y'])}bp。"]))
sections.append(fig("fig10_final_cases_snowball.png", 600, "图 10a　卖出雪球最终规则：相对第一版的分布与个案", [
    "变差最多的是持续单边上涨的合约（第一版押趋势、赚得更多）；改进最多的是冲高回落、来回震荡的合约。橙点是强收日（条件生效）。"]))
sections.append(fig("fig10_final_cases_call.png", 600, "图 10b　卖出 call 最终规则（上限 5%）：相对每日对冲的分布与个案", [
    "0 附近的尖峰是成交额 < 1 亿、条件不生效的股票。变差最多的在急涨急跌的单边段里（强收后继续走）；加了 5% 上限后最差的一份约 −400bp（不设上限时约 −540bp）。"]))


def ofat_rows(st):
    lab = {"强收阈值": lambda v: f"收盘位置 > {float(v):g}", "成交额门槛": lambda v: "不设" if float(v) == 0 else f"≥ {float(v) / 1e8:g} 亿",
           "|涨跌| 保护": lambda v: "不设" if float(v) > 10 else f"≤ {float(v):g}σ"}
    final = {"强收阈值": 0.8, "成交额门槛": 1e8, "|涨跌| 保护": 2.0}
    out = []
    for prm in ("强收阈值", "成交额门槛", "|涨跌| 保护"):
        vals = sorted({float(r["value"]) for r in OFAT if r["structure"] == st and r["param"] == prm})
        for v in vals:
            cells = []
            for smp in ("711", "另外249"):
                r = [x for x in OFAT if x["structure"] == st and x["param"] == prm and float(x["value"]) == v and x["sample"] == smp][0]
                cells.append(f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
            name = lab[prm](v) + ("（最终）" if abs(v - final[prm]) < 1e-9 else "")
            out.append([prm, name, *cells])
    return out


sections.append(f"""
<h2>第九版：三个"看了结果才定"的参数——平台还是尖峰</h2>
<p>一次只改一个参数，其余保持最终值。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年）。</p>
<h3>卖出雪球</h3>
{table(['参数', '取值', '711 只', '另外 249 只'], ofat_rows('snowball'), 'small wide', text=True)}
<h3>卖出 call</h3>
{table(['参数', '取值', '711 只', '另外 249 只'], ofat_rows('call'), 'small wide', text=True)}
<p class="note">最终取值附近的邻值都过标准（每年都比每日对冲好、尾部变差不超过 50bp），是平台而不是尖峰。例外：卖出 call 完全不设 |涨跌| 保护时有一年为负、成交额门槛提到 3 亿时另外 249 只上有一年约为 0、不设成交额门槛时最差一年接近 0；卖出雪球成交额门槛提到 2 亿以上时，另外 249 只上尾部略超 50bp。卖出 call 的 |涨跌| 保护放到 2.5–3σ 平均更高，2σ 偏保守。</p>
""")


def gs_row(case, rule, lab):
    out = [lab]
    for smp in ("711", "另外249"):
        r = GS[(smp, case, rule)]
        out.append(f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
    return out


def fcal_row(st, rule, lab):
    out = [lab]
    for smp in ("711", "另外249"):
        r = FCAL[(smp, st, rule)]
        out.append(f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}")
    return out


sections.append(f"""
<h2>第十版：规则只取决于 gamma 的方向；日历</h2>
<h3>1. 把两条规则换到另一方（相对每日对冲：平均 / 为正年数 / 最差一年 / 尾部）</h3>
{table(['持仓与规则', '711 只', '另外 249 只'],
       [gs_row('买入 call（long γ）', 'WW γ30 + 上限 5%', '买入 call（long γ）：WW γ30 + 上限 5%（基准）'),
        gs_row('买入 call（long γ）', 'long γ 规则', '　+ long γ 规则（强收日逆向成交 → 调到目标）'),
        gs_row('买入雪球（short γ）', 'WW γ30 + 上限 5% 调到目标', '买入雪球（short γ）：WW γ30 + 上限 5%，调到目标（基准）'),
        gs_row('买入雪球（short γ）', 'short γ 规则', '　+ short γ 规则（每日对冲，强收日顺向成交 → 不调，上限 5%）')], 'wide', text=True)}
<p class="note">两种产品、两种方向上都是同一个规律：long γ 在强收日立即逆向成交，short γ 在强收日不追。买入雪球一侧在另外 249 只上尾部偏大（敲入线附近 short γ 的单次损失大），平均和最差一年仍然改善。</p>
<h3>2. 日历：长假前不用条件</h3>
<p>规则生效的强收日里，次日去市场的延续度：普通日子 {sg(CPN['普通日子']['c1r'], 3)}σ（{CPN['普通日子']['neg_years']}/{CPN['普通日子']['n_years']} 年为负）；月末 {sg(CPN['月末']['c1r'], 3)}σ；指数调样日（6 月、12 月第二个周五）{sg(CPN['指数调样日']['c1r'], 3)}σ（{CPN['指数调样日']['neg_years']}/{CPN['指数调样日']['n_years']}）；<b>长假前 {sg(CPN['长假前']['c1r'], 3)}σ（只有 {CPN['长假前']['neg_years']}/{CPN['长假前']['n_years']} 年为负）——长假前的强收不反转</b>。所以测"长假前不用条件"（休市安排事先公布）：</p>
{table(['规则', '711 只', '另外 249 只'],
       [fcal_row('snowball', '最终', '卖出雪球：最终规则'), fcal_row('snowball', '长假前不用', '　+ 长假前不用条件'),
        fcal_row('call', '最终', '卖出 call：最终规则'), fcal_row('call', '长假前不用', '　+ 长假前不用条件')], 'wide', text=True)}
<p class="note">长假前不用条件只多 {min(HOL):.1f}–{max(HOL):.1f}bp，作为可选的小调整；它的另一个好处是不会把没调的敞口带过长假。指数调样日的反转虽然强，但一年只有两天，对结果几乎没有影响。</p>
<h3>3. 卖出 call：强收日只少调一部分（按风险偏好选）</h3>
{table(['强收日的做法', '711 只：平均 / 最差一年 / 尾部', '单份合约标准差', '平均 / 标准差', '另外 249 只：平均 / 最差一年 / 尾部'],
       [[lab, f"{sg(CPART[('711', r)]['dpnl'])} / {sg(CPART[('711', r)]['worst_year'])} / {sg(CPART[('711', r)]['tail_worst'])}",
         f"{float(CPART[('711', r)]['sd']):.0f}", f"{float(CPART[('711', r)]['mean_over_sd']):.2f}",
         f"{sg(CPART[('另外249', r)]['dpnl'])} / {sg(CPART[('另外249', r)]['worst_year'])} / {sg(CPART[('另外249', r)]['tail_worst'])}"]
        for r, lab in (("新规则", "完全不调（最终规则）"), ("强收日仍调 25%", "仍调基准那笔的 25%"), ("强收日仍调 50%", "仍调基准那笔的 50%"))], 'wide', text=True)}
<p class="note">增益与风险同比例缩小（平均 / 标准差都约 0.3），所以"调多少"只是押注大小的旋钮，不影响效率。</p>
""")

sections.append(f"""
<h2>第十版（续）：截面安慰剂——效应是不是个股自己的</h2>
<p>每个交易日把 711 只股票的"强收日"标记在股票之间随机打乱：当天的强收家数不变，但每只股票拿到的是别的股票的标记（方向仍按自己当天的涨跌）。若效应只是"某些日子"的市场效应，打乱后增益会保留；若是个股自己的收盘压力，增益应消失。</p>
{table(['相对每日对冲（bp/年）', '真实标记：平均 / 最差一年', '截面打乱：平均 / 为正年数 / 最差一年', '基准规则（不加条件）'],
       [['卖出雪球（WW γ30 + 上限 5% 上加条件）', f"{sg(XP['snowball']['real_dpnl'])} / {sg(XP['snowball']['real_worst'])}",
         f"{sg(XP['snowball']['placebo_dpnl'])} / {XP['snowball']['placebo_years_pos']}/9 / {sg(XP['snowball']['placebo_worst'])}", sg(FR[('711', 'snowball', '第一版')]['dpnl']) + "（第一版）；WW γ30 + 上限 5% 本身 " + sg(CA[('snowball', -1, 'ww_g30+上限5.0%')]['dpnl'])],
        ['卖出 call（每日对冲上加条件）', f"{sg(XP['call']['real_dpnl'])} / {sg(XP['call']['real_worst'])}",
         f"{sg(XP['call']['placebo_dpnl'])} / {XP['call']['placebo_years_pos']}/9 / {sg(XP['call']['placebo_worst'])}", "0（每日对冲本身）"]], 'wide', text=True)}
<ul>
<li>卖出 call：打乱后增益完全消失（{sg(XP['call']['placebo_dpnl'])}bp，9 年中 {XP['call']['placebo_years_pos']} 年为正）。</li>
<li>卖出雪球：打乱后比它的基准 WW γ30 + 上限 5%（{sg(CA[('snowball', -1, 'ww_g30+上限5.0%')]['dpnl'])}）还低——随机地强制调仓只会砍掉 long γ 的趋势收益；真实标记则比基准高。</li>
<li>结论：增益来自每只股票自己当天的收盘压力，不是"某些日子"整体的效应。</li>
</ul>
""")


if VT:
    TERMS = {"ki80": "敲入 80% / 敲出 100%", "ko103": "敲入 75% / 敲出 103%"}
    sections.append(f"""
<h2>第十版（续）：其他雪球条款</h2>
<p>用与基准表相同的方法（op 库 BS 有限差分、公允票息）给另外两种常见条款建了定价表，重跑卖出雪球的最终规则。基准条款（敲入 75% / 敲出 100%）的结果见第 29 页。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），711 只。</p>
{table(['条款', '最终规则', '第一版 WW γ100 + 上限 5%', '有过敲入的合约-年占比'],
       [[TERMS[t], f"{sg(VT[(t, '新规则')]['dpnl'])} / {VT[(t, '新规则')]['years_pos']}/9 / {sg(VT[(t, '新规则')]['worst_year'])} / {sg(VT[(t, '新规则')]['tail_worst'])}",
         f"{sg(VT[(t, '第一版')]['dpnl'])} / {VT[(t, '第一版')]['years_pos']}/9 / {sg(VT[(t, '第一版')]['worst_year'])} / {sg(VT[(t, '第一版')]['tail_worst'])}",
         f"{float(VT[(t, '新规则')]['ki_share']):.0%}"] for t in TERMS], 'wide', text=True)}
""")


# ── 第十一版：增益拆解、改进多 / 变差的合约-年、最小价位 ──
DEC = [("snowball", "ww_g30+上限5.0%", "卖出雪球：WW γ30 + 上限 5%（基准，不加条件）"), ("snowball", "新规则", "卖出雪球：最终规则"),
       ("call", "新规则", "卖出 call：最终规则")]
sb_mkt_neg = [YL[w] for w in YEARS if float(FDY[("snowball", "ww_g30+上限5.0%")][w]["expo_mkt"]) < 0]
sections.append(f"""
<h2>第十一版：增益从哪来——手续费、个股、市场</h2>
<p>相对每日对冲 = 省下的手续费 + 暴露损益；暴露损益 = Σ 昨日净 delta × 今日涨跌（每日对冲的净 delta ≡ 0）。再拆两种方式：
（1）<b>方向</b> = 全年平均净 delta × 全年涨跌（样本只有存活股票，若规则平均偏多，会沾上存活偏差），其余是<b>择时</b>；
（2）把每天的涨跌拆成<b>市场部分</b>（当年 beta × 711 只等权收益）和<b>个股部分</b>。单位 bp/年，711 只。</p>
{table(['', '相对每日对冲', '省下的手续费', '暴露损益', '其中：方向', '去掉每年平均涨跌后的暴露', '暴露：市场部分', '暴露：个股部分', '个股部分为正年数'],
       [[lab, sg(fd(st, r, 'saved') + fd(st, r, 'expo'), 1), sg(fd(st, r, 'saved'), 1), sg(fd(st, r, 'expo'), 1), sg(fd(st, r, 'beta'), 1),
         sg(fd(st, r, 'expo_detrended'), 1), sg(fd(st, r, 'expo_mkt'), 1), sg(fd(st, r, 'expo_idio'), 1), f"{idio_pos(st, r)}/9"]
        for st, r, lab in DEC], 'wide', text=True)}
<img src="fig12_final_decomp.png" style="width: 760px"/>
<ul>
<li><b>不是存活偏差：</b>方向部分只有 {sg(fd('snowball', '新规则', 'beta'), 1)}bp（雪球）/ {sg(fd('call', '新规则', 'beta'), 1)}bp（call），去掉每年平均涨跌后暴露损益几乎不变——不是靠"只留存活股票"的上涨漂移。</li>
<li><b>雪球 WW 带宽本身的暴露收益几乎全是市场部分</b>（{sg(fd('snowball', 'ww_g30+上限5.0%', 'expo_mkt'))} vs 个股 {sg(fd('snowball', 'ww_g30+上限5.0%', 'expo_idio'))}）：long γ 少调仓 = 让 gamma 跟着大盘趋势跑，大盘单边的年份赚得多，{'、'.join(sb_mkt_neg) or '没有年份'}为负。这部分是对大盘趋势的押注，不是微观条件带来的。带宽相对每日对冲赚的是 gamma ×（多日方差 − 每日方差之和），而 711 只等权的市场收益自相关很弱（2018 年以来一阶自相关 {float(MA['全样本']['ac1']):.3f}、5 日方差比 {float(MA['全样本']['vr5']):.2f}、10 日 {float(MA['全样本']['vr10']):.2f}），所以它主要来自几段大行情，不能指望每年都有。</li>
<li><b>强收条件带来的是个股部分：</b>雪球从 {sg(fd('snowball', 'ww_g30+上限5.0%', 'expo_idio'))} 提到 {sg(fd('snowball', '新规则', 'expo_idio'))}，call {sg(fd('call', '新规则', 'expo_idio'))}，都是 9 年每年为正；雪球的市场部分同时略降（强收日调到目标，砍掉一些趋势敞口）。所以按<b>合计</b>看，雪球的条件并不是每年都比自己的基准多赚：2016–2025 加近 1 年共 11 个窗口里，γ30 有 {sum(float(r['g30_cond_minus_base']) > 0 for r in CVB)} 个、γ100 有 {sum(float(r['g100_cond_minus_v1']) > 0 for r in CVB)} 个更好，2024 年大盘急跌急涨时少赚 {sg(next(r for r in CVB if r['window'] == '2024')['g30_cond_minus_base'])}；它稳定改善的是最差一年和尾部。</li>
<li>所以只看微观、可复现的部分：雪球 手续费 + 个股 ≈ {sg(fd('snowball', '新规则', 'saved') + fd('snowball', '新规则', 'expo_idio'))}bp/年，call ≈ {sg(fd('call', '新规则', 'saved') + fd('call', '新规则', 'expo_idio'))}bp/年；雪球另外的 {sg(fd('snowball', '新规则', 'expo_mkt'))}bp 取决于大盘有没有趋势。</li>
</ul>
""")


def gsw(g, cond):
    r = FDG[f"WW γ{g} + 上限 5%" + (" + 条件" if cond else "")]
    return [("　+ 强收条件" if cond else f"WW γ{g} + 上限 5%"), sg(float(r['saved']) + float(r['expo_idio']) + float(r['expo_mkt'])), sg(r['saved']),
            f"{sg(r['expo_idio'])}（{r['idio_years_pos']}/9，最差 {sg(r['idio_worst'])}）", f"{sg(r['expo_mkt'])}（最差 {sg(r['mkt_worst'])}）",
            f"{r['total_years_pos']}/9 · {sg(r['total_worst'])}", f"{float(r['sd_total']):.0f}"]


sections.append(f"""
<h2>第十一版（续）：卖出雪球换带宽——条件的个股部分在每种带宽下都在</h2>
<p>WW γ 越小带越宽。每种带宽各跑"不加条件"和"加强收条件"（强收日逆向成交 → 调到目标，成交额 ≥ 1 亿）。bp/年，711 只。</p>
{table(['规则', '相对每日对冲', '省下的手续费', '暴露：个股部分（为正年数，最差一年）', '暴露：市场部分（最差一年）', '合计：为正年数 · 最差一年', '与每日对冲之差的标准差'],
       [gsw(g, c) for g in (10, 30, 100, 300) for c in (False, True)], 'wide', text=True)}
<ul>
<li>不加条件时，个股部分在每种带宽下都接近 0、一半年份为负；加条件后提到 {sg(FDG['WW γ300 + 上限 5% + 条件']['expo_idio'])} 到 {sg(FDG['WW γ10 + 上限 5% + 条件']['expo_idio'])}，<b>每种带宽都 9/9 年为正</b>，而且与每日对冲之差的标准差变小。</li>
<li>市场部分随带宽变宽而变大（γ300 {sg(FDG['WW γ300 + 上限 5%']['expo_mkt'])} → γ10 {sg(FDG['WW γ10 + 上限 5%']['expo_mkt'])}）。想少押大盘趋势，就用窄一些的带（γ100 / γ300），平均少一些，个股部分仍然保留。</li>
</ul>
""")


DRF = ["vr5", "ret_y", "vol_ratio", "n_strong", "tick_sd", "adv"]
sections.append(f"""
<h2>第十一版（续）：最终规则改进多 / 变差的合约-年</h2>
<img src="fig11_final_drivers.png" style="width: 640px"/>
<p class="sub">按特征分五档（每档约 1280 份合约-年），柱 = 省下的手续费 / 暴露损益，线 = 合计，相对每日对冲（bp/年）。前三个是路径特征，后三个是股票特征；这里都取合约-年窗口内的值（平均 / 天数），都是事后的，只用来描述。数字在 outputs/stocks/grid711/final_drivers.csv。</p>
<ul>
<li><b>卖出雪球：</b>越是趋势的年份改进越多（5 日方差比最高档 {sg(FDR[('snowball', 'vr5', 4)]['dpnl'])}，最震荡一档 {sg(FDR[('snowball', 'vr5', 0)]['dpnl'])}、{float(FDR[('snowball', 'vr5', 0)]['neg_share']):.0%} 的合约-年变差），这是第 41 页的市场部分；股票特征里只有成交额最高一档明显更好。</li>
<li><b>卖出 call：</b>方向相反，越震荡越好（{sg(FDR[('call', 'vr5', 0)]['dpnl'])} vs 趋势档 {sg(FDR[('call', 'vr5', 4)]['dpnl'])}）——强收后的反转在震荡里更完整；成交额越大（{sg(FDR[('call', 'adv', 0)]['dpnl'])} → {sg(FDR[('call', 'adv', 4)]['dpnl'])}）、一跳 / σ 越小（{sg(FDR[('call', 'tick_sd', 4)]['dpnl'])} → {sg(FDR[('call', 'tick_sd', 0)]['dpnl'])}）改进越多。</li>
<li>变差的合约-年在每一档都有（雪球约 {min(float(FDR[('snowball', f, b)]['neg_share']) for f in DRF for b in range(5)):.0%}–{max(float(FDR[('snowball', f, b)]['neg_share']) for f in DRF for b in range(5)):.0%}、call 约 {min(float(FDR[('call', f, b)]['neg_share']) for f in DRF for b in range(5)):.0%}–{max(float(FDR[('call', f, b)]['neg_share']) for f in DRF for b in range(5)):.0%}）：单份合约一年里改进还是变差主要看运气，规则的好处在平均和逐年上。</li>
<li>按定价 vol 分五档：卖出 call 从 {sg(IV[('call', 0)]['dpnl'])}（vol {float(IV[('call', 0)]['lo']):.0%}–{float(IV[('call', 0)]['hi']):.0%}）到 {sg(IV[('call', 4)]['dpnl'])}（{float(IV[('call', 4)]['lo']):.0%} 以上），卖出雪球从 {sg(IV[('snowball', 0)]['dpnl'])} 到 {sg(IV[('snowball', 4)]['dpnl'])}；<b>每一档至少 {min(int(r['years_pos']) for r in IV.values())}/9 年为正</b>——高 vol 的股票上增益更大，但低 vol 上也成立。</li>
<li><b>按股票看</b>（每只股票 9 年平均）：卖出 call 为正的股票占 {PS[('711', 'call')]['share_pos']}（第一版 {PS[('711', 'call')]['share_pos_v1']}；另外 249 只 {PS[('另外249', 'call')]['share_pos']}），卖出雪球占 {PS[('711', 'snowball')]['share_pos']}（第一版 {PS[('711', 'snowball')]['share_pos_v1']}；另外 249 只 {PS[('另外249', 'snowball')]['share_pos']}）。单只股票为正的年份比例中位数 call {PS[('711', 'call')]['median_pos_years']}、雪球 {PS[('711', 'snowball')]['median_pos_years']}——单份合约一年接近抛硬币，多数标的长期是赚的。前后两半（2018–2021 vs 2022–2025）的股票排序持续性很弱（秩相关 call {float(PER['call']['spearman']):.2f}、雪球 {float(PER['snowball']['spearman']):.2f}）；按前一半分五档，后一半最差档到最好档 call {sg(PER['call']['q1'])} → {sg(PER['call']['q5'])}、雪球 {sg(PER['snowball']['q1'])} → {sg(PER['snowball']['q5'])}，每档都为正。按过去表现挑标的用处不大，成交额过门槛的都用。</li>
</ul>
""")

tq = {int(float(r["bucket"])): r for r in TP if r["kind"] == "quintile" and r["feature"] == "tick_sd"}
aq = {int(float(r["bucket"])): r for r in TP if r["kind"] == "quintile" and r["feature"] == "adv"}
tx = {int(float(r["bucket"])): r for r in TP if r["kind"] == "cross"}
fm = {r["feature"]: r for r in TP if r["kind"] == "fm"}
TH = [("0.02", "一跳/σ ≤ 0.02"), ("0.03", "一跳/σ ≤ 0.03"), ("0.05", "一跳/σ ≤ 0.05"), ("不限（最终）", "一跳/σ ≤ inf")]


def ftc(smp, st, rule):
    r = FT[(smp, st, rule)]
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}"


sections.append(f"""
<h2>第十一版（续）：最小价位——反转强弱不同，但不需要再加条件</h2>
<p>A 股最小价位 0.01 元。一跳占日波动 σ 的比例（一跳 / σ，用昨收的不复权价和昨天的 σ，事先可知）在样本里从 0.0002 到 0.4。规则生效的强收日（成交额 ≥ 1 亿、|涨跌| ≤ 2σ、非涨跌停），次日相对市场的延续度：</p>
{table(['一跳 / σ 五档', '区间', '天数', '次日延续（bp）', '次日延续（σ）', '为负年数'],
       [[f"第 {b + 1} 档", f"{float(tq[b]['lo']):.4f}–{float(tq[b]['hi']):.4f}", f"{int(float(tq[b]['n'])):,}", sg(tq[b]['c1bp'], 1), sg(tq[b]['c1r'], 3),
         f"{int(float(tq[b]['neg_years']))}/{int(float(tq[b]['n_years']))}"] for b in range(5)], 'wide')}
{table(['次日延续（bp），按三分位交叉', '成交额：低', '成交额：中', '成交额：高'],
       [[lab, *[sg(tx[a * 3 + b]['c1bp'], 1) for b in range(3)]] for a, lab in ((0, '一跳 / σ：小'), (1, '一跳 / σ：中'), (2, '一跳 / σ：大'))], 'wide', text=True)}
<p class="note">每天截面回归（两个变量都标准化）：log 一跳/σ 每 1 个标准差 {sg(fm['log 一跳/σ']['c1bp'], 1)}bp（t = {float(fm['log 一跳/σ']['c1r']):.1f}），log 成交额 {sg(fm['log 成交额']['c1bp'], 1)}bp（t = {float(fm['log 成交额']['c1r']):.1f}），两者各自有效。成交额五档从 {sg(aq[0]['c1bp'], 1)} 到 {sg(aq[4]['c1bp'], 1)}bp。</p>
<ul>
<li><b>不是买卖价差反弹：</b>若反转只是收盘价落在卖一 / 买一上的反弹，跳价越大（相对价格）反弹应越强；实际正相反，一跳 / σ 大的股票反转弱得多（{sg(tq[4]['c1bp'], 1)} vs {sg(tq[0]['c1bp'], 1)}bp）。跳价大时"强收"常常只是收在最高价那一跳上，压力本身就小。</li>
</ul>
<h3>只在一跳 / σ 小的股票上用条件（每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部，bp/年）</h3>
{table(['一跳 / σ 上限', '卖出雪球 711 只', '卖出雪球 另外 249 只', '卖出 call 711 只', '卖出 call 另外 249 只'],
       [[lab, ftc('711', 'snowball', r), ftc('另外249', 'snowball', r), ftc('711', 'call', r), ftc('另外249', 'call', r)] for lab, r in TH], 'wide', text=True)}
<p class="note"><b>不加这个条件。</b>大跳价股票上的反转虽弱，仍然为正、足以覆盖手续费：以 0.03 为界去掉它们，卖出 call 平均下降（{sg(FT[('711', 'call', '一跳/σ ≤ inf')]['dpnl'])} → {sg(FT[('711', 'call', '一跳/σ ≤ 0.03')]['dpnl'])}）；卖出雪球平均几乎不变而尾部变差（{sg(FT[('711', 'snowball', '一跳/σ ≤ inf')]['tail_worst'])} → {sg(FT[('711', 'snowball', '一跳/σ ≤ 0.03')]['tail_worst'])}），因为强收日调到目标本身也在减少敞口。</p>
""")




def shc(tab, smp, st, rule):
    r = tab[(smp, st, rule)]
    bad = float(r["tail_worst"]) < -50
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if bad else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


SHR = [("snowball", "新规则", "卖出雪球：最终规则（WW γ30 + 上限 5% + 条件）"), ("snowball", "WW γ100 + 上限 5% + 条件", "卖出雪球：WW γ100 + 上限 5% + 条件（窄一些的带）"),
       ("snowball", "ww_g30+上限5.0%", "卖出雪球：WW γ30 + 上限 5%（不加条件）"), ("snowball", "第一版", "卖出雪球：第一版 WW γ100 + 上限 5%"),
       ("call", "新规则", "卖出 call：最终规则"), ("call", "第一版", "卖出 call：第一版")]
sh_last = SH[("另外249", "snowball", "新规则")]
gap = [float(T[(smp, "snowball", "新规则")]["dpnl"]) - float(T[(smp, "snowball", "WW γ100 + 上限 5% + 条件")]["dpnl"]) for T in (SH, SHC) for smp in ("711", "另外249")]
sections.append(f"""
<h2>第十一版（续）：起息日换到 7 月</h2>
<p>前面所有窗口都从 1 月起息。这里改为每年 7 月第一个交易日起息、持有一年（2018-07 → 2019-06，…，2024-07 → 2025-06，共 7 个窗口），同一组规则重跑，看逐年结果是不是自然年起点的巧合。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年）；尾部超过 −50bp 的标红。</p>
{table(['规则', '711 只 · 1 月起息', '711 只 · 7 月起息', '另外 249 只 · 1 月起息', '另外 249 只 · 7 月起息'],
       [[lab, shc(SHC, '711', st, r), shc(SH, '711', st, r), shc(SHC, '另外249', st, r), shc(SH, '另外249', st, r)] for st, r, lab in SHR], 'wide', text=True)}
<ul>
<li><b>两条最终规则换起息日后仍然每个窗口都比每日对冲好</b>（7/7），平均都好于第一版（另外 249 只上卖出雪球的最差一年和尾部不如第一版）。</li>
<li>唯一的例外是尾部：卖出雪球最终规则在另外 249 只上，2024-07 起息的窗口（含 2024 年 9 月底的急涨）尾部 {sg(sh_last['tail_worst'])}bp，超过 50bp 的标准。不加条件的同一带宽是 {sg(SH[('另外249', 'snowball', 'ww_g30+上限5.0%')]['tail_worst'])}，条件已经在改善它；问题在带宽。这个窗口里变差最多的 5 份合约有 4 份是 301 开头的创业板新股。</li>
<li><b>窄一些的带（WW γ100 + 上限 5% + 同一条件）在四种设定下都通过。</b>尾部每种设定都好于第一版；平均和最差一年在三种设定下更好，另外 249 只 · 7 月起息时与第一版持平。代价是平均比 γ30 低 {min(gap):.0f}–{max(gap):.0f}bp。尾部限额紧时用它——但按板块再细分，它在另外 249 只的创业板 / 主板上仍超标（第 49 页）。</li>
</ul>
""")


DY = rows("final_decay.csv")
DYA = [dict(r, year=r["year"] + "（未用过）", call_events="", call_abs_nd="") for r in rows("final_early_panel.csv")] + DY   # 2016–2017 只有面板列
AR = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_advrel.csv")}


def dyc(r, c, nd=1):
    return "—" if r.get(c, "") in ("", "nan") else sg(r[c], nd)


sections.append(f"""
<h2>第十一版（续）：效应随年份怎么变——有没有在变弱</h2>
<p>左半：与规则无关的面板统计——每个规则生效的强收日（成交额 ≥ 1 亿、|涨跌| ≤ 2σ、非涨跌停），次日相对市场的延续（bp，负 = 反转）；"流动性好"= 成交额 ≥ 5 亿。右半：卖出 call 最终规则在回测里逐笔归因——每次"今天不调"留下的净 delta 与次日涨跌的乘积（暴露损益，含市场部分）。711 只。</p>
{table(['年份', '每只每年规则生效天数', '成交额 ≥ 1 亿的占比', '强收占比', '次日延续：全部（bp）', '次日延续：流动性好（bp）', 'call：每只每年不调天数', '平均没调的净 delta', '每次不调的损益（bp）', '全年暴露损益（bp）'],
       [[("2026（1–10 月）" if r['year'] == '2026' else r['year']), f"{float(r['rule_days']):.0f}", f"{float(r['adv_share']):.0%}", f"{float(r['strong_share']):.0%}",
         sg(r['rev_rule'], 1), sg(r['rev_liquid'], 1), ("—" if r['call_events'] in ('', 'nan') else f"{float(r['call_events']):.0f}"),
         ("—" if r['call_abs_nd'] in ('', 'nan') else f"{float(r['call_abs_nd']):.1%}"), dyc(r, 'call_per_event', 2), dyc(r, 'call_expo', 1)] for r in DYA], 'wide')}
<ul>
<li><b>每次的反转 2018–2020 年最强：</b>流动性好的股票上，2018–2020 年约 {sg(min(float(r['rev_liquid']) for r in DY[:3]))} 到 {sg(max(float(r['rev_liquid']) for r in DY[:3]))}bp；之前的 2016–2017 年（{sg(EAP['2016']['rev_liquid'])} / {sg(EAP['2017']['rev_liquid'])}bp）和 2024–2025 年（{sg(DY[6]['rev_liquid'])} / {sg(DY[7]['rev_liquid'])}bp）都弱一些，2026 年前 10 个月 {sg(DY[8]['rev_liquid'])}bp。所以更像是 2018–2020 年偏强，而不是从高位一路变弱。</li>
<li><b>每年的增益没有跟着变小</b>，因为规则生效的天数翻了一倍多（2018 → 2025 年，每只每年 {float(DY[0]['rule_days']):.0f} → {float(DY[7]['rule_days']):.0f} 天）：强收占比一直在 40% 左右，多出来的是成交额 ≥ 1 亿的股票-日（{float(DY[0]['adv_share']):.0%} → {float(DY[7]['adv_share']):.0%}）。新进门槛的股票反转偏弱，所以"全部"比"流动性好"弱。</li>
<li>回测里每次不调的损益 {'、'.join(r['year'] for r in DY if r['call_per_event'] not in ('', 'nan') and float(r['call_per_event']) < 0.25)} 年较低（{' / '.join(sg(r['call_per_event'], 2) for r in DY if r['call_per_event'] not in ('', 'nan') and float(r['call_per_event']) < 0.25)}bp），其余年份 {sg(min(float(r['call_per_event']) for r in DY if r['call_per_event'] not in ('', 'nan') and float(r['call_per_event']) >= 0.25), 2)} ~ {sg(max(float(r['call_per_event']) for r in DY if r['call_per_event'] not in ('', 'nan')), 2)}bp，没有趋势性下降。<b>需要每年复核：</b>若每次的反转继续变小，增益会跟着变小。</li>
<li><b>门槛要不要跟着市场成交额走？测了，不要。</b>把门槛换成随市场缩放（1 亿 × 当天成交额中位数 / 2018 年的中位数，使通过率保持在 2018 年的水平）或截面分位，增益都下降：卖出 call {sg(AR[('711', 'call', '固定 1 亿（最终）')]['dpnl'])} → {sg(AR[('711', 'call', '随市场缩放')]['dpnl'])}（截面 30% / 50% 分位 {sg(AR[('711', 'call', '截面 30% 分位')]['dpnl'])} / {sg(AR[('711', 'call', '截面 50% 分位')]['dpnl'])}），卖出雪球 {sg(AR[('711', 'snowball', '固定 1 亿（最终）')]['dpnl'])} → {sg(AR[('711', 'snowball', '随市场缩放')]['dpnl'])}、尾部 {sg(AR[('711', 'snowball', '固定 1 亿（最终）')]['tail_worst'])} → {sg(AR[('711', 'snowball', '随市场缩放')]['tail_worst'])}；另外 249 只上也一样。多进来的股票-日每次赚得少，但仍然赚。固定 1 亿保留。（这一项的“固定 1 亿”用参数扫描那套强收定义重算，与第 29 页差不到 1bp。）</li>
</ul>
""")


RK = {(r["sample"], r["structure"], r["rule"]): r for r in rows("final_risk.csv")}


def rkc(smp, st, rule):
    r = RK[(smp, st, rule)]
    return [sg(r["mean_diff"]), f"{sg(r['dsd_mean'])}（{sg(r['dsd_min'])} ~ {sg(r['dsd_max'])}）", f"{float(r['sd_diff']):.0f}", f"{float(r['corr']):+.2f}"]


sections.append(f"""
<h2>第十一版（续）：风险那一侧——总 P&L 的波动变了多少</h2>
<p>每个窗口里，每份合约总 P&L 的标准差：规则减每日对冲（每日对冲本身约 {float(RK[('711', 'snowball', '新规则')]['sd_daily']):.0f}bp（雪球）/ {float(RK[('711', 'call', '新规则')]['sd_daily']):.0f}bp（call））。"相关"是规则与每日对冲之差和每日对冲总 P&L 的相关：负 = 规则在每日对冲亏的时候赚。bp/年，自然年窗口平均（711 只 9 个、另外 249 只 8 个）。</p>
{table(['规则', '711：平均增益', '711：标准差变化（最小 ~ 最大）', '711：与每日对冲之差的标准差', '711：相关', '249：平均增益', '249：标准差变化', '249：差的标准差', '249：相关'],
       [[lab, *rkc('711', st, r), *rkc('另外249', st, r)] for st, r, lab in SHR], 'wide', text=True)}
<ul>
<li><b>卖出 call 的增益几乎不带额外风险：</b>总 P&L 的标准差平均只变 {float(RK[('711', 'call', '新规则')]['dsd_mean']):+.1f}bp，规则的增益与每日对冲的 P&L 略负相关。</li>
<li><b>卖出雪球的每条带宽规则都让标准差多出约 {min(float(RK[('711', 'snowball', r)]['dsd_mean']) for r in ('新规则', 'WW γ100 + 上限 5% + 条件', 'ww_g30+上限5.0%', '第一版')):.0f} ~ {max(float(RK[('711', 'snowball', r)]['dsd_mean']) for r in ('新规则', 'WW γ100 + 上限 5% + 条件', 'ww_g30+上限5.0%', '第一版')):.0f}bp（约 3%）</b>——这是带宽让 gamma 跟着趋势跑的代价（第 41 页的市场部分）。条件本身几乎不加风险：最终规则的标准差只比它的基准多 {float(RK[('711', 'snowball', '新规则')]['dsd_mean']) - float(RK[('711', 'snowball', 'ww_g30+上限5.0%')]['dsd_mean']):.1f}bp，平均却多 {float(RK[('711', 'snowball', '新规则')]['mean_diff']) - float(RK[('711', 'snowball', 'ww_g30+上限5.0%')]['mean_diff']):.1f}bp。WW γ100 + 条件与第一版风险相当，平均多 {float(RK[('711', 'snowball', 'WW γ100 + 上限 5% + 条件')]['mean_diff']) - float(RK[('711', 'snowball', '第一版')]['mean_diff']):.1f}bp。</li>
</ul>
""")


SC = rows("final_scan.csv")
SC2 = {r["item"]: float(r["value"]) for r in rows("final_scan_days.csv")}


def scan_cell(r):
    lo, hi, b = float(r["lo"]), float(r["hi"]), int(r["bucket"])
    f = (lambda v: f"{v:.0f}") if r["feature"] == "streak" else (lambda v: f"{v:.2f}")
    rng = f"≤ {f(hi)}" if b == 0 else f"≥ {f(lo)}" if b == 4 else f"{f(lo)} ~ {f(hi)}"
    return f"{rng}：{sg(r['rev'], 1)}（{r['neg_years']}/{r['n_years']}）"


scan_feats = list(dict.fromkeys(r["feature"] for r in SC))
scan_max = max(float(r["rev"]) for r in SC)
sections.append(f"""
<h2>第十一版（续）：还有没有该排除的强收日</h2>
<p>前面的经验：只是"反转弱一些"的日子，排除了反而少赚（最小价位、成交额门槛都是这样），因为它们仍然赚、足以覆盖手续费。要改进规则，得找到<b>不反转</b>的日子。把规则生效的强收日按事先可知的特征分五档，每格：区间：次日相对市场的延续 bp（为负年数）。711 只。</p>
{table(['特征', '第 1 档', '第 2 档', '第 3 档', '第 4 档', '第 5 档'],
       [[next(r['label'] for r in SC if r['feature'] == f), *[scan_cell(r) for r in SC if r['feature'] == f]] for f in scan_feats], 'small wide', text=True)}
<ul>
<li><b>每个特征的每一档都反转</b>（最弱的一档也有 {sg(scan_max, 1)}bp）。前 5 / 20 日同向涨了很多、换手放大、连涨的强收反转最强（"延续一段后的强收"），但只排除弱档不会改进（第 23 页的细化也是同样结论）。强收后第 2–3 天只再反转约 {sg(SC2['d23'], 1)}bp（第 1 天 {sg(SC2['d1'], 1)}），{'、'.join(k[4:] for k, v in SC2.items() if k.startswith('d23_') and v > 0)} 年还为正，所以不调的那笔也不必多拿几天。</li>
<li>测过的日子里唯一不反转的是长假前（{sg(CPN['长假前']['c1r'], 3)}σ，第 38 页），排除它只多 {min(HOL):.1f}–{max(HOL):.1f}bp。</li>
<li>财报披露日前后的强收同样反转：披露当天 {sg(EARN['披露当天']['rev'], 1)}bp、之后 1–2 天 {sg(EARN['披露后 1–2 天']['rev'], 1)}bp、之前 1–3 天 {sg(EARN['披露前 1–3 天']['rev'], 1)}bp（其余日子 {sg(EARN['10 天内没有披露']['rev'], 1)}bp），不是该排除的日子。离涨跌停越近反转越强（当天涨跌超过限幅的 85%：{sg(NLIM['> 85%']['rev'], 1)}bp，其中上涨日 {sg(NLIM['> 85%']['rev_up'], 1)}bp）。</li>
<li>结论：在"强收日"这个条件里，事先可知的特征已经没有可以排除的部分；规则保持最简单的形式。</li>
</ul>
<h3>只用在上涨日 / 只用在下跌日 / 周五不用（每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部）</h3>
{table(['做法', '卖出 call · 711 只', '卖出 call · 另外 249 只', '卖出雪球 · 711 只', '卖出雪球 · 另外 249 只'],
       [[lab, *[f"{sg(UD[(smp, st, lab)]['dpnl'])} / {UD[(smp, st, lab)]['years_pos']}/{UD[(smp, st, lab)]['n_years']} / {sg(UD[(smp, st, lab)]['worst_year'])} / {sg(UD[(smp, st, lab)]['tail_worst'])}" for st in ('call', 'snowball') for smp in ('711', '另外249')]]
        for lab in ('两边（最终）', '只在上涨日', '只在下跌日', '周五不用条件')], 'wide', text=True)}
<p class="note"><b>只用一边：</b>面板里上涨日的强收反转更强，但只用一边时平均都更低（唯一例外：另外 249 只上雪球只用下跌日 {sg(UD[('另外249', 'snowball', '只在下跌日')]['dpnl'])} vs {sg(UD[('另外249', 'snowball', '两边（最终）')]['dpnl'])}，但最差一年 {sg(UD[('另外249', 'snowball', '只在下跌日')]['worst_year'])}、尾部 {sg(UD[('另外249', 'snowball', '只在下跌日')]['tail_worst'])}）。两半的增益来自不同的日子。卖出 call 只用下跌日（省下的是更贵的卖出费）平均少约 {float(UD[('711', 'call', '两边（最终）')]['dpnl']) - float(UD[('711', 'call', '只在下跌日')]['dpnl']):.0f}bp，但尾部比每日对冲还好（711 只 {sg(UD[('711', 'call', '只在下跌日')]['tail_worst'])}），最差一年只有 {sg(UD[('711', 'call', '只在下跌日')]['worst_year'], 1)}——风险偏好低时可选。<b>周五：</b>强收反转较弱（次日 {sg(FRI['rev'], 1)}bp，9 年中 {FRI['neg_years']} 年为负；周一到周四 {sg(FRI['rev_other_min'], 1)} ~ {sg(FRI['rev_other_max'], 1)}bp）。周五不用条件，call 平均几乎不变、雪球平均高 {float(UD[('711', 'snowball', '周五不用条件')]['dpnl']) - float(UD[('711', 'snowball', '两边（最终）')]['dpnl']):.1f}bp，但 711 只上两者的最差一年都变差（雪球 {sg(UD[('711', 'snowball', '两边（最终）')]['worst_year'])} → {sg(UD[('711', 'snowball', '周五不用条件')]['worst_year'])}），所以不改。</p>
""")


BD = {(r["sample"], r["board"], r["structure"], r["rule"]): r for r in rows("final_board.csv")}
_CN = {(r["sample"], r["kind"], r["scope"], r["rule"]): r for r in rows("final_chinext.csv")}
cn100_fail = [f"{'另外 249 只' if k[0] == '另外249' else '711 只'} · {k[1]} {sg(r['tail_worst'])}" for k, r in _CN.items()
              if k[2] == "只看创业板" and k[3] == "WW γ100 + 上限 5.0% + 条件" and float(r["tail_worst"]) < -50]


def bdc(smp, b, st, rule):
    r = BD[(smp, b, st, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


bd_n = {(s, b): BD[(s, b, "snowball", "新规则")]["n_codes"] for s in ("711", "另外249") for b in ("主板", "创业板")}
sections.append(f"""
<h2>第十一版（续）：按板块——创业板的雪球尾部</h2>
<p>主板（000 / 001 / 002 / 003）与创业板（300 / 301，2020-08 起涨跌幅 20%）分开算。自然年窗口；每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（板块内 CVaR5 之差，最差一年），尾部超过 −50bp 的标红。</p>
{table(['规则', f"711 · 主板（{bd_n[('711', '主板')]} 只）", f"711 · 创业板（{bd_n[('711', '创业板')]} 只）", f"另外 249 · 主板（{bd_n[('另外249', '主板')]} 只）", f"另外 249 · 创业板（{bd_n[('另外249', '创业板')]} 只）"],
       [[lab, *[bdc(s, b, st, r) for s in ("711", "另外249") for b in ("主板", "创业板")]] for st, r, lab in SHR], 'wide', text=True)}
<ul>
<li><b>卖出 call：</b>两个板块都成立，创业板增益更大（{sg(BD[('711', '创业板', 'call', '新规则')]['dpnl'])} vs {sg(BD[('711', '主板', 'call', '新规则')]['dpnl'])}）。另外 249 只的主板只有 {bd_n[('另外249', '主板')]} 只，有一年略负。</li>
<li><b>卖出雪球：</b>主板上最终规则的平均和最差一年都最好；尾部在 711 只上与 γ100 + 条件并列最好，另外 249 只的主板上几条带宽规则都在 {sg(min(float(BD[('另外249', '主板', 'snowball', r)]['tail_worst']) for r in ('新规则', 'WW γ100 + 上限 5% + 条件', 'ww_g30+上限5.0%', '第一版')))} ~ {sg(max(float(BD[('另外249', '主板', 'snowball', r)]['tail_worst']) for r in ('新规则', 'WW γ100 + 上限 5% + 条件', 'ww_g30+上限5.0%', '第一版')))}（只有 98 只）。<b>创业板上带宽规则的尾部大多超标</b>（第一版 {sg(BD[('711', '创业板', 'snowball', '第一版')]['tail_worst'])} / {sg(BD[('另外249', '创业板', 'snowball', '第一版')]['tail_worst'])}；只有 711 只上的 WW γ100 + 条件 {sg(BD[('711', '创业板', 'snowball', 'WW γ100 + 上限 5% + 条件')]['tail_worst'])} 在限额内），最差的是 2021、2025 年。711 只上条件让它比自己的基准好（{sg(BD[('711', '创业板', 'snowball', 'ww_g30+上限5.0%')]['tail_worst'])} → {sg(BD[('711', '创业板', 'snowball', '新规则')]['tail_worst'])}），但另外 249 只的创业板上没有（{sg(BD[('另外249', '创业板', 'snowball', 'ww_g30+上限5.0%')]['tail_worst'])} → {sg(BD[('另外249', '创业板', 'snowball', '新规则')]['tail_worst'])}；第一版 {sg(BD[('另外249', '创业板', 'snowball', '第一版')]['tail_worst'])} vs γ100 + 条件 {sg(BD[('另外249', '创业板', 'snowball', 'WW γ100 + 上限 5% + 条件')]['tail_worst'])}）。</li>
<li>板块内样本小：创业板的 CVaR5 只由每年最差的几份合约决定（711 只里 {BDN[('711', '创业板', '2018')]['k_cvar5']} 份；另外 249 只的创业板 2019–2021 年只有 {BDN[('另外249', '创业板', '2019')]['n']}–{BDN[('另外249', '创业板', '2021')]['n']} 只，{BDN[('另外249', '创业板', '2019')]['k_cvar5']}–{BDN[('另外249', '创业板', '2021')]['k_cvar5']} 份），尾部数字噪声大。实际做法：创业板雪球若尾部限额紧，WW γ100 + 条件在四种设定里有两种超标（{'、'.join(cn100_fail)}，第 57 页）；把上限收紧到 2.5% 才在两批股票、两种起息日上都守住（第 57 页）。</li>
</ul>
""")


CT = {(r["sample"], r["tenor"], r["rule"]): r for r in rows("call_tenor.csv")}
CTN = {(r["sample"], r["window"]): r["n"] for r in rows("call_tenor_n.csv")}


def ctc(smp, ten, rule):
    r = CT[(smp, ten, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


TEN = ["3 个月", "6 个月", "1 年（基准）"]
sections.append(f"""
<h2>第十一版（续）：卖出 call 的期限</h2>
<p>一年期之外，测 3 个月和 6 个月的平值 call：到期当日收盘按平值续作（一年窗口里分别是 4 份、2 份接续的合约），规则不变。短期限 gamma 更大、越近到期越集中。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），尾部超过 −50bp 的标红。</p>
{table(['期限', '711 只：最终规则', '711 只：第一版', '另外 249 只：最终规则', '另外 249 只：第一版'],
       [[t, ctc('711', t, '新规则'), ctc('711', t, '第一版'), ctc('另外249', t, '新规则'), ctc('另外249', t, '第一版')] for t in TEN], 'wide', text=True)}
<ul>
<li><b>期限越短增益越大</b>（711 只：3 个月 {sg(CT[('711', '3 个月', '新规则')]['dpnl'])}、6 个月 {sg(CT[('711', '6 个月', '新规则')]['dpnl'])}、一年 {sg(CT[('711', '1 年（基准）', '新规则')]['dpnl'])}），每年为正、尾部不变差——gamma 越大，强收日没调的那笔越大。</li>
<li>另外 249 只上平均同样更大，但尾部在 2020 年超标（3 个月 {sg(CT[('另外249', '3 个月', '新规则')]['tail_worst'])}、6 个月 {sg(CT[('另外249', '6 个月', '新规则')]['tail_worst'])}）：那一年这批股票只有 {CTN[('另外249', '2020')]} 只，CVaR5 由 {-(-int(CTN[('另外249', '2020')]) // 20)} 份合约决定；2022 年以后规则反而让尾部变好。3 个月的 call 在 2021 年平均约为 0（7/8 年为正）。第一版在短期限上同样有尾部问题（3 个月 {sg(CT[('另外249', '3 个月', '第一版')]['tail_worst'])}）。</li>
<li>做法不变：短期限 call 同样每日对冲、强收日顺向不调、净 delta 上限 5%。</li>
</ul>
""")


FE = {(r["sample"], r["structure"], r["fees"], r["rule"]): r for r in rows("final_fees.csv")}
FEES = ["0.5/5.5", "1/6", "2/7", "3/8", "5/10"]


def fec(smp, st, f, rule):
    r = FE[(smp, st, f, rule)]
    return f"{sg(r['dpnl'])} / {r['years_pos'].split('.')[0]}/{r['n_years'].split('.')[0]} / {sg(r['worst_year'])} / {sg(r['tail_worst'])}"


fe249_tail = min(float(r["tail_worst"]) for k, r in FE.items() if k[0] == "另外249" and k[3] in ("新规则", "WW γ100 + 上限 5% + 条件") and r["tail_worst"] not in ("", "nan"))
sections.append(f"""
<h2>第十一版（续）：手续费水平的敏感性</h2>
<p>买入 / 卖出费率（bp）换成 0.5 / 5.5（大机构：佣金约 0.5bp + 印花税 5bp）、1 / 6、2 / 7（基准）、3 / 8、5 / 10；WW 带宽按各自的费率定宽。711 只；每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年）。</p>
{table(['买入 / 卖出（bp）', '每日对冲全年手续费：call / 雪球', '卖出 call：最终规则', '卖出 call：第一版', '卖出雪球：最终规则', '卖出雪球：WW γ100 + 条件', '卖出雪球：第一版'],
       [[f + ("（基准）" if f == "2/7" else ""), f"{float(FE[('711', 'call', f, 'daily')]['daily_cost']):.0f} / {float(FE[('711', 'snowball', f, 'daily')]['daily_cost']):.0f}",
         fec('711', 'call', f, '新规则'), fec('711', 'call', f, '第一版'), fec('711', 'snowball', f, '新规则'),
         fec('711', 'snowball', f, 'WW γ100 + 上限 5% + 条件'), fec('711', 'snowball', f, '第一版')] for f in FEES], 'wide', text=True)}
<ul>
<li><b>卖出 call 的增益几乎与费率无关</b>（{sg(FE[('711', 'call', '0.5/5.5', '新规则')]['dpnl'])} → {sg(FE[('711', 'call', '5/10', '新规则')]['dpnl'])}）——它来自不追强收（暴露），省下的手续费只有 {float(FE[('711', 'call', '0.5/5.5', '新规则')]['saved']):.0f}–{float(FE[('711', 'call', '5/10', '新规则')]['saved']):.0f}bp。</li>
<li><b>卖出雪球的增益随费率上升</b>（{sg(FE[('711', 'snowball', '0.5/5.5', '新规则')]['dpnl'])} → {sg(FE[('711', 'snowball', '5/10', '新规则')]['dpnl'])}），每种费率下都 9/9 年为正、尾部在限额内。</li>
<li>每日对冲本身一年的手续费：基准下 call 约 {float(FE[('711', 'call', '2/7', 'daily')]['daily_cost']):.0f}bp、雪球约 {float(FE[('711', 'snowball', '2/7', 'daily')]['daily_cost']):.0f}bp。雪球最终规则的增益（{sg(FE[('711', 'snowball', '2/7', '新规则')]['dpnl'])}）比全部手续费还多，因为大部分来自暴露损益（第 41 页）。</li>
<li>另外 249 只在每种费率下也都 8/8 年为正，最终规则与 WW γ100 + 条件的尾部最差 {sg(fe249_tail)}。</li>
</ul>
""")


T2 = {(r["sample"], r["rule"]): r for r in rows("variant_t2.csv")} if (G / "variant_t2.csv").exists() else {}
KOD = {(r["sample"], r["rule"]): r for r in rows("variant_kod.csv")} if (G / "variant_kod.csv").exists() else {}
KOD3 = {(r["sample"], r["rule"]): r for r in rows("variant_kod3m.csv")} if (G / "variant_kod3m.csv").exists() else {}


def t2c(tab, smp, rule):
    r = tab[(smp, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


if T2:
    T2R = [("新规则", "最终规则（WW γ30 + 上限 5% + 条件）"), ("WW γ100 + 上限 5% + 条件", "WW γ100 + 上限 5% + 条件"), ("第一版", "第一版 WW γ100 + 上限 5%")]
    sections.append(f"""
<h2>第十一版（续）：两年期雪球；敲出每日观察</h2>
<p>市场上两年期雪球也常见。用与基准表相同的方法（op 库 BS 有限差分、公允票息）给两年期（敲入 75% 每日、敲出 100% 每月观察）建了定价表，重跑卖出雪球。窗口仍是一年：两年期合约在窗口内不会到期（敲出后才续作新合约），窗口末按市值计。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年）。</p>
{table(['规则', '一年期 · 711 只', '两年期 · 711 只', '一年期 · 另外 249 只', '两年期 · 另外 249 只'],
       [[lab, t2c(SHC_T, '711', r), t2c(T2, '711', r), t2c(SHC_T, '另外249', r), t2c(T2, '另外249', r)] for r, lab in T2R], 'wide', text=True)}
<p class="note">两年期的公允票息中位数 {float(T2[('711', '新规则')]['coupon_median']):.1%}，有过敲入的合约-年占 {float(T2[('711', '新规则')]['ki_share']):.0%}，平均每份合约-年敲出 {float(T2[('711', '新规则')]['ko_per_year']):.2f} 次。</p>
{('<h3>敲出每日观察（一年期，敲入 75%）</h3>' + table(['规则', '711 只 · 锁定 3 个月后每日观察', '另外 249 只 · 锁定 3 个月', '711 只 · 从第 1 天起（极端）', '另外 249 只 · 从第 1 天起'],
     [[lab, t2c(KOD3, '711', r), t2c(KOD3, '另外249', r), t2c(KOD, '711', r), t2c(KOD, '另外249', r)] for r, lab in T2R], 'wide', text=True)
   + f'<p class="note">市场上常见的是锁定 3 个月（63 个交易日）后每日观察敲出。"从第 1 天起"没有锁定期，股价一收在起息价之上就敲出、当日续作（每份合约-年平均敲出 {float(KOD[("711", "新规则")]["ko_per_year"]):.0f} 次），只作极端情形。每日观察时股价一碰敲出线就敲出，不会停在敲出线上方（锁定期内除外）；月度观察下增益约 8 成落在 S/S0 ≥ 90% 的区域（第 32 页）。</p>') if (KOD and KOD3) else ''}
""")


FDD = {(r["structure"], r["rule"]): r for r in rows("final_daily.csv")}
same20 = (f"（同一段时间最终规则只亏 {sg(FDD[('snowball', '新规则')]['w20_2'], 1)}）" if FDD[('snowball', '新规则')]['w20_2_from'] == FDD[('snowball', '稳妥版')]['w20_1_from'] else "")
DCASE = [("snowball", "新规则", "卖出雪球：最终规则"), ("snowball", "稳妥版", "卖出雪球：稳妥版（第 58 页）"), ("snowball", "WW γ100 + 上限 5% + 条件", "卖出雪球：WW γ100 + 条件"), ("snowball", "第一版", "卖出雪球：第一版"),
         ("call", "新规则", "卖出 call：最终规则"), ("call", "第一版", "卖出 call：第一版")]


def ddc(st, rule, k, i):
    r = FDD[(st, rule)]
    return f"{sg(r[f'w{k}_{i}'], 1)}（{r[f'w{k}_{i}_from'][2:]} ~ {r[f'w{k}_{i}_to'][5:]}）"


sections.append(f"""
<h2>第十一版（续）：规则什么时候亏——逐日看</h2>
<p>每个交易日，711 只每份合约"规则 − 每日对冲"的当日损益差取平均（= 每只一份、同时持有时整本账的平均，bp）。自然年窗口 2018–2025（不含近 1 年，所以"全年"一列与其他页的 9 窗口平均略有不同）。</p>
<img src="fig13_final_daily.png" style="width: 700px"/>
{table(['规则', '全年', '最差一天', '最差 5 天', '最差 20 天', '第二差 20 天'],
       [[lab, sg(FDD[(st, r)]['total_per_year']), f"{sg(FDD[(st, r)]['worst_day'], 1)}（{FDD[(st, r)]['worst_day_date']}）", ddc(st, r, 5, 1), ddc(st, r, 20, 1), ddc(st, r, 20, 2)]
        for st, r, lab in DCASE], 'wide', text=True)}
<ul>
<li><b>卖出雪球的增益是跳着来的</b>：大行情（2019 年初、2020 年 2 月、2024 年 2 月）里一下子赚很多，就是第 41 页的市场部分；最差的一天和最差的 5 天都从 {FDD[('snowball', '新规则')]['w5_1_from']} 起（国庆后第一天冲高、次日起急跌，5 天 {sg(FDD[('snowball', '新规则')]['w5_1'])}bp）；最差的 20 天是 {FDD[('snowball', '新规则')]['w20_1_from']} ~ {FDD[('snowball', '新规则')]['w20_1_to'][5:]}（{sg(FDD[('snowball', '新规则')]['w20_1'])}bp，约为全年平均的 {abs(float(FDD[('snowball', '新规则')]['w20_1']) / float(FDD[('snowball', '新规则')]['total_per_year'])):.0%}）。</li>
<li><b>卖出 call 平稳上升，最大的回撤在 2024 年 1–2 月小盘股急跌</b>：20 天 {sg(FDD[('call', '新规则')]['w20_1'])}bp，超过一年的平均增益——强收在低位的股票没有反弹、继续跌，"不追"那笔卖出反而亏。当年全年仍为正。</li>
<li>卖出雪球稳妥版：最差一天 {sg(FDD[('snowball', '稳妥版')]['worst_day'], 1)}、最差 5 天 {sg(FDD[('snowball', '稳妥版')]['w5_1'], 1)}，比最终规则小；最差 20 天 {sg(FDD[('snowball', '稳妥版')]['w20_1'], 1)}（{FDD[('snowball', '稳妥版')]['w20_1_from']} 起），反而比最终规则的 {sg(FDD[('snowball', '新规则')]['w20_1'], 1)} 略大{same20}——它改善的主要是合约之间的尾部，不是整本账的 20 天回撤。</li>
<li>同时做很多份时，回撤集中在全市场单边急跌 / 急涨的几周里；这是市场层面的风险，本报告没有加市场层面的开关。</li>
</ul>
""")


def rcell(r, ny=None):
    """平均 / 为正年数 / 最差一年 / 尾部；尾部超过 −50 加粗。"""
    if r is None:
        return "—"
    n = r.get("n_years") or ny or "9"
    n = str(n).split(".")[0]
    pos = str(r["years_pos"]).split(".")[0]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {pos}/{n} / {sg(r['worst_year'])} / {tail}"


def one(r):
    return sg(r["dpnl"]) if r is not None else "—"


def eone(r):
    t = f'<span class="bad">{tl(r["tail"])}</span>' if float(r["tail"]) < -50 else sg(r["tail"])
    return f"{sg(r['dpnl'])} · {t}"


ROB = [
    ("基准：711 只，自然年窗口", rcell(FR[('711', 'snowball', '新规则')]), rcell(FR[('711', 'call', '新规则')]), "29"),
    ("另外 249 只（条件设计没用到）", rcell(FR[('另外249', 'snowball', '新规则')]), rcell(FR[('另外249', 'call', '新规则')]), "29"),
    ("加涨跌停成交约束", rcell(FR[('711·涨跌停约束', 'snowball', '新规则')]), rcell(FR[('711·涨跌停约束', 'call', '新规则')]), "29"),
    ("按历史印花税（2023-08 前卖出万 12）", rcell(FR[('711·历史印花税', 'snowball', '新规则')]), rcell(FR[('711·历史印花税', 'call', '新规则')]), "29"),
    ("只用 14:30 的信息（近 1 年，只有平均）", one(FR[('711·近1年·14:30 信息', 'snowball', '新规则')]) + "（收盘信息 " + one(FR[('711·近1年·收盘信息', 'snowball', '新规则')]) + "）",
     one(FR[('711·近1年·14:30 信息', 'call', '新规则')]) + "（收盘信息 " + one(FR[('711·近1年·收盘信息', 'call', '新规则')]) + "）", "29"),
    ("票息封顶 25%", rcell(FPS[('票息封顶 25%', 'snowball', '新规则')]), rcell(FPS.get(('票息封顶 25%', 'call', '新规则'))), "33"),
    ("票息固定 15%", rcell(FPS[('票息固定 15%', 'snowball', '新规则')]), rcell(FPS.get(('票息固定 15%', 'call', '新规则'))), "33"),
    ("波动率只用 HV60", rcell(FPS[('只用 HV60', 'snowball', '新规则')]), rcell(FPS.get(('只用 HV60', 'call', '新规则'))), "33"),
    ("波动率只用 HV120", rcell(FPS[('只用 HV120', 'snowball', '新规则')]), rcell(FPS.get(('只用 HV120', 'call', '新规则'))), "33"),
    ("雪球敲入 80% / call 行权价 90%", rcell(VT.get(('ki80', '新规则'))), rcell(CSTK[('0.9', '新规则')]), "40 / 33"),
    ("雪球敲出 103% / call 行权价 110%", rcell(VT.get(('ko103', '新规则'))), rcell(CSTK[('1.1', '新规则')]), "40 / 33"),
    ("雪球两年期 / call 6 个月", rcell(T2.get(('711', '新规则'))) if T2 else "—", rcell(CT[('711', '6 个月', '新规则')]), "52 / 50"),
    ("call 3 个月", "—", rcell(CT[('711', '3 个月', '新规则')]), "50"),
    ("雪球敲出每日观察（锁定 3 个月）：711 只 / 另外 249 只", rcell(KOD3.get(('711', '新规则'))) + "<br/>" + rcell(KOD3.get(('另外249', '新规则'))), "—", "52"),
    ("起息日换到 7 月：711 只", rcell(SH[('711', 'snowball', '新规则')]), rcell(SH[('711', 'call', '新规则')]), "45"),
    ("起息日换到 7 月：另外 249 只", rcell(SH[('另外249', 'snowball', '新规则')]), rcell(SH[('另外249', 'call', '新规则')]), "45"),
    ("费率 0.5 / 5.5bp", rcell(FE[('711', 'snowball', '0.5/5.5', '新规则')]), rcell(FE[('711', 'call', '0.5/5.5', '新规则')]), "51"),
    ("费率 5 / 10bp", rcell(FE[('711', 'snowball', '5/10', '新规则')]), rcell(FE[('711', 'call', '5/10', '新规则')]), "51"),
    ("没用过的年份 2016 / 2017（711 只；平均 · 尾部）", " / ".join(eone(EA[('711', 'snowball', '新规则', w)]) for w in ('2016', '2017')),
     " / ".join(eone(EA[('711', 'call', '新规则', w)]) for w in ('2016', '2017')), "55"),
    ("只看主板 / 只看创业板（另外 249 只）", rcell(BD[('另外249', '主板', 'snowball', '新规则')]) + "<br/>" + rcell(BD[('另外249', '创业板', 'snowball', '新规则')]),
     rcell(BD[('另外249', '主板', 'call', '新规则')]) + "<br/>" + rcell(BD[('另外249', '创业板', 'call', '新规则')]), "49"),
    ("call 3 个月 / 6 个月（另外 249 只）", "—", rcell(CT[('另外249', '3 个月', '新规则')]) + "<br/>" + rcell(CT[('另外249', '6 个月', '新规则')]), "50"),
    ("只看主板 / 只看创业板（711 只）", rcell(BD[('711', '主板', 'snowball', '新规则')]) + "<br/>" + rcell(BD[('711', '创业板', 'snowball', '新规则')]),
     rcell(BD[('711', '主板', 'call', '新规则')]) + "<br/>" + rcell(BD[('711', '创业板', 'call', '新规则')]), "49"),
]
rob_fail = [lab for lab, a, b, _ in ROB if "class=\"bad\"" in a + b]
nonfull = [lab for lab, a, b, _ in ROB for cell in (a, b) for part in cell.split("<br/>")
           if part.count(" / ") >= 3 and part.split(" / ")[1].split("/")[0] != part.split(" / ")[1].split("/")[1]]
nonfull = list(dict.fromkeys(nonfull))
sections.append(f"""
<h2>第十一版（续）：所有复核一览（两条最终规则）</h2>
<p>每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），尾部超过 −50bp 的标红。卖出雪球 = WW γ30 + 上限 5% + 条件；卖出 call = 每日对冲 + 条件 + 上限 5%。</p>
{table(['复核', '卖出雪球', '卖出 call', '页'], [list(r) for r in ROB], 'small wide', text=True)}
<ul>
<li><b>不是每个窗口都为正的：</b>{'；'.join(nonfull)}；以及没用过的 2016 年的卖出雪球（第一版也为负，原因是带宽的市场部分；条件带来的个股增量两年都为正，第 55 页）。</li>
<li><b>尾部超标（标红）的：</b>{'；'.join(rob_fail) if rob_fail else '没有'}。多数是卖出雪球的带宽在急涨急跌 / 小样本上；WW γ100 + 条件能缓解（第 45 页），但守不住每个子样本（第 49 页）；创业板改用 WW γ100 + 上限 2.5%（收盘位置触发）后，创业板的尾部在四种设定下都在限额内（第 57 页）；换成 VWAP 触发的稳妥版，另外 249 只 · 7 月起息的创业板仍略超（第 58 页）。</li>
</ul>
""")


EAR = [("call", "新规则", "卖出 call：最终规则"), ("call", "第一版", "卖出 call：第一版"),
       ("snowball", "新规则", "卖出雪球：最终规则"), ("snowball", "WW γ100 + 上限 5% + 条件", "卖出雪球：WW γ100 + 条件"),
       ("snowball", "ww_g30+上限5.0%", "卖出雪球：WW γ30 + 上限 5%（不加条件）"), ("snowball", "第一版", "卖出雪球：第一版")]


def eac(st, rule, w):
    r = EA[("711", st, rule, w)]
    return f"{sg(r['dpnl'])}（手续费 {sg(r['saved'])} · 市场 {sg(r['expo_mkt'])} · 个股 {sg(r['expo_idio'])}）· 尾部 {sg(r['tail'])}"


ea_gain = {w: float(EA[("711", "snowball", "新规则", w)]["expo_idio"]) - float(EA[("711", "snowball", "ww_g30+上限5.0%", w)]["expo_idio"]) for w in ("2016", "2017")}
sections.append(f"""
<h2>第十一版（续）：从没用过的年份——2016、2017</h2>
<p>前面所有的条件设计和参数选择都只看了 2018 年以后。2016（2 月起，波动率从那时才有）和 2017 年从没进过任何一步，是真正的"样本外年份"。711 只里有数据的 {EA[('711', 'call', '新规则', '2016')]['n_codes']} / {EA[('711', 'call', '新规则', '2017')]['n_codes']} 只；每格：相对每日对冲（其中 手续费 · 暴露的市场部分 · 个股部分）· 尾部，bp/年。</p>
{table(['规则', '2016', '2017'], [[lab, eac(st, r, '2016'), eac(st, r, '2017')] for st, r, lab in EAR], 'wide', text=True)}
<p class="note">面板：规则生效的强收日次日相对市场的延续，2016 年 {sg(EAP['2016']['rev_rule'], 1)}bp、2017 年 {sg(EAP['2017']['rev_rule'], 1)}bp（流动性好的 {sg(EAP['2016']['rev_liquid'], 1)} / {sg(EAP['2017']['rev_liquid'], 1)}），比 2018–2019 年（{sg(DY[0]['rev_rule'], 1)} / {sg(DY[1]['rev_rule'], 1)}）弱，与 2024–2025 年相近。</p>
<ul>
<li><b>条件带来的个股部分在这两年里仍然都在：</b>卖出 call {sg(EA[('711', 'call', '新规则', '2016')]['expo_idio'])} / {sg(EA[('711', 'call', '新规则', '2017')]['expo_idio'])}，卖出雪球比不加条件的基准多 {sg(ea_gain['2016'])} / {sg(ea_gain['2017'])}——和 2018 年以后的量级一样。</li>
<li><b>合计弱，是因为市场部分：</b>卖出 call 这两年的市场部分为负（{sg(EA[('711', 'call', '新规则', '2016')]['expo_mkt'])} / {sg(EA[('711', 'call', '新规则', '2017')]['expo_mkt'])}），合计只剩 {sg(EA[('711', 'call', '新规则', '2016')]['dpnl'])} / {sg(EA[('711', 'call', '新规则', '2017')]['dpnl'])}。卖出雪球 2016 年所有带宽规则都为负（第一版 {sg(EA[('711', 'snowball', '第一版', '2016')]['dpnl'])}）：熔断后来回震荡，带宽让 gamma 跟着趋势跑的市场部分亏了 {sg(EA[('711', 'snowball', 'ww_g30+上限5.0%', '2016')]['expo_mkt'])}（不加条件的基准）；条件把它从 {sg(EA[('711', 'snowball', 'ww_g30+上限5.0%', '2016')]['dpnl'])} 拉到 {sg(EA[('711', 'snowball', '新规则', '2016')]['dpnl'])}，窄一些的 WW γ100 + 条件约为 {sg(EA[('711', 'snowball', 'WW γ100 + 上限 5% + 条件', '2016')]['dpnl'])}。</li>
<li>这正是第 41 页的拆法给出的预期：可复现的是手续费 + 个股部分；雪球带宽的市场部分取决于大盘有没有趋势，可以整年为负。另外 249 只在这两年只有 {EA[('另外249', 'call', '新规则', '2016')]['n_codes']} / {EA[('另外249', 'call', '新规则', '2017')]['n_codes']} 只，不单列。</li>
</ul>
<p class="note">机制上为什么这两年弱、以及换成 VWAP 偏离作触发的结果，见下一页。</p>
""")

sections.append(f"""
<h2>第十一版（续）：2016–2017 年为什么弱——收盘位置在极端处失灵，VWAP 偏离没有</h2>
<p>成交额 ≥ 1 亿、|涨跌| ≤ 2σ 的股票-日，按收盘位置分档，次日相对市场的延续（bp，负 = 反转）：</p>
{table(['收盘位置（顺当天涨跌方向）', *[r['clv'] for r in ECLV]], [['2016', *[sg(r['y2016'], 1) for r in ECLV]], ['2017', *[sg(r['y2017'], 1) for r in ECLV]], ['2018 年以后', *[sg(r['y2018_plus'], 1) for r in ECLV]]], 'wide')}
<p class="note">次日相对市场的延续（bp，负 = 反转），成交额 ≥ 1 亿、|涨跌| ≤ 2σ。2018 年以后反转随收盘位置单调变强、收在极端（> 0.95）最强；2016–2017 年收在极端的几乎不反转，反转集中在 0.6–0.95。不是数据问题（复权价与不复权价算出的收盘位置一致）。这解释了这两年为什么弱；但按这两年去改阈值就是在拟合样本外，所以不改。</p>
<h3>用收盘相对 VWAP 的偏离（&gt; 0.25σ）作触发</h3>
<p>VWAP 偏离的剂量反应在 2016–2017 年仍是偏离越大反转越强（2016 年 0–0.25σ 与 0.25–0.5σ 两档相近；顺方向偏离 &gt; 0.5σ 次日 {sg(VDO['> 0.5']['y2016'], 1)} / {sg(VDO['> 0.5']['y2017'], 1)}bp，2018 年以后 {sg(VDO['> 0.5']['y2018_plus'], 1)}bp），收盘位置却在极端处失灵。VWAP 版是 2018 年以后就找到的替代（第 30 页：面板回归里它包含了收盘位置的信息），这里用没用过的两年检验它。每格：相对每日对冲 · 尾部（bp/年）。</p>
{table(['规则', '2016', '2017', '2018 年以后（平均 / 为正年数 / 最差一年 / 尾部）'],
       [['卖出雪球：收盘位置版（最终规则）', *[f"{sg(EV[('snowball', '新规则', w)]['dpnl'])} · {sg(EV[('snowball', '新规则', w)]['tail'])}" for w in ('2016', '2017')],
         f"{sg(FR[('711', 'snowball', '新规则')]['dpnl'])} / {FR[('711', 'snowball', '新规则')]['years_pos']}/9 / {sg(FR[('711', 'snowball', '新规则')]['worst_year'])} / {sg(FR[('711', 'snowball', '新规则')]['tail_worst'])}"],
        ['卖出雪球：VWAP 版', *[f"{sg(EV[('snowball', 'VWAP 版', w)]['dpnl'])} · {sg(EV[('snowball', 'VWAP 版', w)]['tail'])}" for w in ('2016', '2017')],
         f"{sg(VR2[('711', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['dpnl'])} / {VR2[('711', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['years_pos']}/9 / {sg(VR2[('711', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['worst_year'])} / {sg(VR2[('711', 'snowball', 'ww_g30+上限5.0%|VWAP>0.25σ')]['tail_worst'])}"],
        ['卖出 call：收盘位置版（最终规则）', *[f"{sg(EV[('call', '新规则', w)]['dpnl'])} · {sg(EV[('call', '新规则', w)]['tail'])}" for w in ('2016', '2017')],
         f"{sg(CVC[('711', '强收+上限5%')]['dpnl'])} / {CVC[('711', '强收+上限5%')]['years_pos']}/9 / {sg(CVC[('711', '强收+上限5%')]['worst_year'])} / {sg(CVC[('711', '强收+上限5%')]['tail_worst'])}"],
        ['卖出 call：VWAP 版（上限 5%）', *[f"{sg(EV[('call', 'VWAP 版', w)]['dpnl'])} · {sg(EV[('call', 'VWAP 版', w)]['tail'])}" for w in ('2016', '2017')],
         f"{sg(CVC[('711', 'VWAP>0.25σ+上限5%')]['dpnl'])} / {CVC[('711', 'VWAP>0.25σ+上限5%')]['years_pos']}/9 / {sg(CVC[('711', 'VWAP>0.25σ+上限5%')]['worst_year'], 1)} / {sg(CVC[('711', 'VWAP>0.25σ+上限5%')]['tail_worst'])}"]], 'wide', text=True)}
<p class="note"><b>卖出雪球：VWAP 版的平均和最差一年在三段时间里都更好</b>（尾部差不多），可以作为首选触发；7 月起息时也更好（711 只 {VS[('711', 'VWAP 版')]} vs {VS[('711', '新规则')]}），但另外 249 只上的尾部问题一样在（{VS[('另外249', 'VWAP 版')]}，第一版 {VS[('另外249', '第一版')]}），那是带宽的问题。<b>卖出 call：</b>VWAP 版平均在三段时间里都更高，但 2018 年以后最差一年约为 0、尾部更差；收盘位置版更稳，仍作默认，VWAP 版是"平均更高、稍冒险"的选项。</p>
<p class="note"><b>收盘前能看到吗（最近约 {int(float(VI['n_days']))} 个交易日的 5 分钟线）：</b>收盘后触发 VWAP 条件的股票-日里，{float(VI['final_seen_at_1455']):.0%} 在 14:55 已经触发（同方向）。次日相对市场的延续：收盘版 {sg(VI['final_next_resid_bp'], 1)}bp，14:55 版 {sg(VI['1455_next_resid_bp'], 1)}bp，只在收盘集合竞价里才触发的 {sg(VI['auction_only_next_resid_bp'], 1)}bp；同期收盘位置版只有 {sg(CI['strong_final_next_resid_bp'], 1)} / {sg(CI['strong_1455_next_resid_bp'], 1)}bp。</p>
""")



CN = {(r["sample"], r["kind"], r["scope"], r["rule"]): r for r in rows("final_chinext.csv")}
CC2 = {(r["sample"], r["kind"], r["scope"], r["rule"]): r for r in rows("call_chinext.csv")}
cc2_cost = [float(CC2[(smp, kind, "只看创业板", "最终规则")]["dpnl"]) - float(CC2[(smp, kind, "只看创业板", "创业板上限 2.5%")]["dpnl"]) for smp in ("711", "另外249") for kind in ("1 月起息", "7 月起息")]
CNR = ["WW γ30 + 上限 5.0% + 条件", "WW γ30 + 上限 2.5% + 条件", "WW γ100 + 上限 5.0% + 条件", "WW γ100 + 上限 2.5% + 条件"]
CNK = [(smp, kind) for smp in ("711", "另外249") for kind in ("1 月起息", "7 月起息")]


def cnc(smp, kind, scope, rule):
    r = CN[(smp, kind, scope, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


cn_best = "WW γ100 + 上限 2.5% + 条件"
cn_tails = [float(CN[(smp, kind, "只看创业板", cn_best)]["tail_worst"]) for smp, kind in CNK]
cn_costs = [float(CN[(smp, kind, "只看创业板", "WW γ30 + 上限 5.0% + 条件")]["dpnl"]) - float(CN[(smp, kind, "只看创业板", cn_best)]["dpnl"]) for smp, kind in CNK]
cn_neg = [f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK if int(CN[(smp, kind, "只看创业板", cn_best)]["years_pos"]) < int(CN[(smp, kind, "只看创业板", cn_best)]["n_years"])]
sections.append(f"""
<h2>第十一版（续）：创业板的雪球——换更紧的上限</h2>
<p>创业板涨跌幅 20%、波动更高，同样 5% 的净 delta 上限在急涨急跌时允许的单日损失更大。只在创业板上换更窄的带 / 更紧的上限（都加同一个强收条件），自然年与 7 月起息、两批股票。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），尾部超过 −50bp 的标红。</p>
<h3>只看创业板</h3>
{table(['规则', *[f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK]], [[r, *[cnc(smp, kind, '只看创业板', r) for smp, kind in CNK]] for r in CNR], 'wide', text=True)}
<h3>全样本：主板用最终规则，创业板用表中这一条</h3>
{table(['创业板用', *[f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK]], [[r, *[cnc(smp, kind, '全样本：主板最终规则 + 创业板用这一条', r) for smp, kind in CNK]] for r in CNR], 'wide', text=True)}
<ul>
<li><b>创业板用 WW γ100 + 上限 2.5% + 条件</b>，创业板上的尾部在四种设定下都在限额内（{sg(min(cn_tails))} ~ {sg(max(cn_tails))}），代价是创业板上平均少 {min(cn_costs):.0f}–{max(cn_costs):.0f}bp；{('；'.join(cn_neg) + ' 有一年略负') if cn_neg else '每个窗口都为正'}。</li>
<li>全样本（主板仍用最终规则）：711 只上尾部变好（1 月起息 {sg(CN[('711', '1 月起息', '全样本：主板最终规则 + 创业板用这一条', 'WW γ30 + 上限 5.0% + 条件')]['tail_worst'])} → {sg(CN[('711', '1 月起息', '全样本：主板最终规则 + 创业板用这一条', cn_best)]['tail_worst'])}，7 月起息 {sg(CN[('711', '7 月起息', '全样本：主板最终规则 + 创业板用这一条', 'WW γ30 + 上限 5.0% + 条件')]['tail_worst'])} → {sg(CN[('711', '7 月起息', '全样本：主板最终规则 + 创业板用这一条', cn_best)]['tail_worst'])}）；另外 249 只 · 1 月起息不变（{sg(CN[('另外249', '1 月起息', '全样本：主板最终规则 + 创业板用这一条', cn_best)]['tail_worst'])}，由主板决定），7 月起息仍 {sg(CN[('另外249', '7 月起息', '全样本：主板最终规则 + 创业板用这一条', cn_best)]['tail_worst'])}（创业板用 γ100 + 上限 5% 时 {sg(CN[('另外249', '7 月起息', '全样本：主板最终规则 + 创业板用这一条', 'WW γ100 + 上限 5.0% + 条件')]['tail_worst'])}）。CVaR 不能按板块拆开相加：那个窗口里最差的合约主板、创业板都有。只看全样本时，创业板用 γ100 + 上限 5% 的平均更高；上限 2.5% 的好处在创业板自己的尾部。</li>
<li>这是按事先可知的板块定风险参数，不是新的条件：创业板上带宽规则的平均本来就低、尾部大，收紧上限是在用平均换尾部。</li>
<li><b>卖出 call 上同样的做法</b>（创业板上"不调"的净 delta 上限 2.5%）：只看创业板时尾部 {' / '.join(sg(CC2[(smp, kind, '只看创业板', '创业板上限 2.5%')]['tail_worst']) for smp, kind in CNK)}（最终规则 {' / '.join(sg(CC2[(smp, kind, '只看创业板', '最终规则')]['tail_worst']) for smp, kind in CNK)}），代价是创业板上平均少 {min(cc2_cost):.0f}–{max(cc2_cost):.0f}bp。全样本上 call 的最终规则本来就都在限额内（{sg(min(float(CC2[(smp, kind, '全样本', '最终规则')]['tail_worst']) for smp, kind in CNK))} 以上），所以 call 不必改；只单独做创业板 call 时可选。</li>
</ul>
""")


CB = {(r["sample"], r["kind"], r["scope"], r["rule"]): r for r in rows("final_combo.csv")}
C14 = {r["rule"]: r for r in rows("combo_1430.csv")}
CTM = {(r["terms"], r["sample"], r["rule"]): r for r in rows("combo_terms.csv")}
CPF = {(r["sample"], r["rule"]): r for r in rows("combo_profile.csv")}
CY = {(r["sample"], r["rule"]): r for r in rows("combo_years.csv")}
SOFT = [r for r in rows("combo_soft.csv") if r["sample"] == "另外249" and r["kind"] == "7 月起息"]
soft_t = [float(r["tail_worst"]) for r in SOFT if r["rule"].startswith("斜坡")]
hard_t = [float(r["tail_worst"]) for r in SOFT if r["rule"].startswith("硬阈值")]
soft_other_ok = all(float(r["tail_worst"]) >= -50 for r in rows("combo_soft.csv") if not (r["sample"] == "另外249" and r["kind"] == "7 月起息"))
COF = {(r["sample"], r["kind"], r["param"], round(float(r["th"]), 2), round(float(r["cap"]), 3)): r for r in rows("combo_ofat.csv")}
COFR = [("VWAP 阈值", 0.1, 0.025, "VWAP 阈值 0.1σ"), ("VWAP 阈值", 0.25, 0.025, "VWAP 阈值 0.25σ（稳妥版）"), ("VWAP 阈值", 0.42, 0.025, "VWAP 阈值 0.42σ"),
        ("创业板上限", 0.25, 0.02, "创业板上限 2%"), ("创业板上限", 0.25, 0.03, "创业板上限 3%"), ("创业板上限", 0.25, 0.05, "创业板上限 5%")]


cap_gain = [float(COF[(smp, kind, "创业板上限", 0.25, 0.05)]["dpnl"]) - float(COF[(smp, kind, "创业板上限", 0.25, 0.02)]["dpnl"]) for smp, kind in CNK]


def cof(smp, kind, prm, th, cap):
    r = COF[(smp, kind, prm, round(th, 2), round(cap, 3))]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"
CFE = rows("combo_fees.csv")
cfe_better = all(float(r["worst_year"]) > float(FE[(r["sample"], "snowball", r["fees"], "新规则")]["worst_year"]) for r in CFE)
CTT = ["基准", "ki80", "ko103", "t2", "kod3m"]
CTL = {r["terms"]: r["label"] for r in rows("combo_terms.csv")}


def ctc2(t, smp, rule):
    r = CTM[(t, smp, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"
CBE = {r["rule"]: r for r in rows("final_combo_early.csv") if r["scope"] == "全样本"}
CBR = ["收盘位置 · 创业板同规则", "收盘位置 · 创业板 γ100 + 2.5%", "VWAP · 创业板同规则", "VWAP · 创业板 γ100 + 2.5%"]
CBL = {"收盘位置 · 创业板同规则": "收盘位置触发，创业板同规则（= 最终规则）", "收盘位置 · 创业板 γ100 + 2.5%": "收盘位置触发，创业板 WW γ100 + 上限 2.5%",
       "VWAP · 创业板同规则": "VWAP 触发，创业板同规则", "VWAP · 创业板 γ100 + 2.5%": "<b>VWAP 触发，创业板 WW γ100 + 上限 2.5%（稳妥版）</b>"}


def cbc(smp, kind, scope, rule):
    r = CB[(smp, kind, scope, rule)]
    tail = f'<span class="bad">{tl(r["tail_worst"])}</span>' if float(r["tail_worst"]) < -50 else sg(r["tail_worst"])
    return f"{sg(r['dpnl'])} / {r['years_pos']}/{r['n_years']} / {sg(r['worst_year'])} / {tail}"


cb_best = "VWAP · 创业板 γ100 + 2.5%"
cb_full_tails = [float(CB[(smp, kind, "全样本", cb_best)]["tail_worst"]) for smp, kind in CNK]
cb_cn_fail = [f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK if float(CB[(smp, kind, "只看创业板", cb_best)]["tail_worst"]) < -50]
cb_cost = [float(CB[(smp, kind, "全样本", "VWAP · 创业板同规则")]["dpnl"]) - float(CB[(smp, kind, "全样本", cb_best)]["dpnl"]) for smp, kind in CNK]
_G100 = {("711", "1 月起息"): SHC[("711", "snowball", "WW γ100 + 上限 5% + 条件")], ("711", "7 月起息"): SH[("711", "snowball", "WW γ100 + 上限 5% + 条件")],
         ("另外249", "1 月起息"): SHC[("另外249", "snowball", "WW γ100 + 上限 5% + 条件")], ("另外249", "7 月起息"): SH[("另外249", "snowball", "WW γ100 + 上限 5% + 条件")]}
g100_wy = [float(_G100[k]["worst_year"]) for k in CNK]
cb_wy = [float(CB[(smp, kind, "全样本", cb_best)]["worst_year"]) for smp, kind in CNK]
g100_worse = all(float(_G100[k]["dpnl"]) < float(CB[(k[0], k[1], "全样本", cb_best)]["dpnl"]) and float(_G100[k]["worst_year"]) < float(CB[(k[0], k[1], "全样本", cb_best)]["worst_year"]) for k in CNK)
sections.append(f"""
<h2>第十一版（续）：卖出雪球的稳妥版——VWAP 触发 + 创业板收紧上限</h2>
<p>两个分别找到的改进放在一起：触发用收盘相对 VWAP 的偏离（第 56 页），创业板改用 WW γ100 + 上限 2.5%（第 57 页）；主板一律 WW γ30 + 上限 5%。每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），尾部超过 −50bp 的标红。</p>
<h3>全样本</h3>
{table(['做法', *[f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK]], [[CBL[r], *[cbc(smp, kind, '全样本', r) for smp, kind in CNK]] for r in CBR], 'wide', text=True)}
<h3>只看创业板</h3>
{table(['做法', *[f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK]], [[CBL[r], *[cbc(smp, kind, '只看创业板', r) for smp, kind in CNK]] for r in CBR], 'wide', text=True)}
<ul>
<li><b>稳妥版在四种设定下全样本尾部都在限额内</b>（{sg(min(cb_full_tails))} ~ {sg(max(cb_full_tails))}；最紧的另外 249 只 · 7 月起息贴着线，VWAP 阈值换一档就超标，第 60 页），每个窗口都为正，最差一年都比最终规则好；平均比只换 VWAP 触发少 {min(cb_cost):.0f}–{max(cb_cost):.0f}bp。此前同样四种设定都通过的 WW γ100 + 条件（第 45 页），平均和最差一年在四种设定下都{'不如' if g100_worse else '并不都不如'}稳妥版（最差一年 {' / '.join(sg(x) for x in g100_wy)} vs {' / '.join(sg(x) for x in cb_wy)}）。</li>
<li>只看创业板时，{('、'.join(cb_cn_fail) + ' 的尾部仍略超') if cb_cn_fail else '尾部都在限额内'}——创业板本身样本小、行情急。</li>
<li><b>只用 14:30 的信息（近 1 年，30 分钟线）：</b>稳妥版 {sg(C14['稳妥版 · 14:30 信息']['dpnl'])}（用收盘信息 {sg(C14['稳妥版 · 收盘信息']['dpnl'])}），最终规则 {sg(C14['最终规则 · 14:30 信息']['dpnl'])}（{sg(C14['最终规则 · 收盘信息']['dpnl'])}），第一版 {sg(C14['第一版']['dpnl'])}；稳妥版和最终规则的尾部与每日对冲相当或更好（最差 {sg(min(float(r['tail']) for r in C14.values() if r['rule'] != '第一版'), 1)}；第一版 {sg(C14['第一版']['tail'])}）。</li>
<li>两个改进都是事先有理由的（VWAP 偏离是收盘压力更直接的量法；创业板涨跌幅 20%），不是看着这张表挑出来的。<b>没用过的 2016–2017 年（711 只）：</b>稳妥版两年平均 {sg(CBE['VWAP · 创业板 γ100 + 2.5%']['dpnl'])}（最终规则 {sg(CBE['收盘位置 · 创业板同规则']['dpnl'])}），较差的 2016 年 {sg(CBE['VWAP · 创业板 γ100 + 2.5%']['worst_year'])}（{sg(CBE['收盘位置 · 创业板同规则']['worst_year'])}），尾部 {sg(CBE['VWAP · 创业板 γ100 + 2.5%']['tail_worst'])}（{sg(CBE['收盘位置 · 创业板同规则']['tail_worst'])}）——比最终规则好，但 2016 年仍略负、尾部仍略超：那一年所有带宽规则都在市场部分上亏（第 55 页）。</li>
</ul>
""")

sections.append(f"""
<h2>第十一版（续）：卖出雪球稳妥版——其他条款、逐年</h2>
<p>稳妥版（VWAP 触发 + 创业板 WW γ100 + 上限 2.5%，主板 WW γ30 + 上限 5%）与最终规则，在另外四种常见条款上（定价表与基准同一方法）。自然年窗口；每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部（bp/年），尾部超过 −50bp 的标红。</p>
{table(['条款', '稳妥版 · 711 只', '最终规则 · 711 只', '稳妥版 · 另外 249 只', '最终规则 · 另外 249 只'],
       [[CTL[t], ctc2(t, '711', '稳妥版'), ctc2(t, '711', '新规则'), ctc2(t, '另外249', '稳妥版'), ctc2(t, '另外249', '新规则')] for t in CTT], 'wide', text=True)}
<p class="note">稳妥版在每种条款、两批股票上都每个窗口为正、尾部在限额内（最差 {sg(min(float(CTM[(t, smp, '稳妥版')]['tail_worst']) for t in CTT for smp in ('711', '另外249')))}）；最终规则在另外 249 只的敲入 80% 和每日观察敲出上尾部刚好超线。稳妥版的最差一年 {sum(float(CTM[(t, smp, '稳妥版')]['worst_year']) > float(CTM[(t, smp, '新规则')]['worst_year']) for t in CTT for smp in ('711', '另外249'))}/{2 * len(CTT)} 次好于最终规则，平均少 {min(float(CTM[(t, smp, '新规则')]['dpnl']) - float(CTM[(t, smp, '稳妥版')]['dpnl']) for t in CTT for smp in ('711', '另外249')):.0f}–{max(float(CTM[(t, smp, '新规则')]['dpnl']) - float(CTM[(t, smp, '稳妥版')]['dpnl']) for t in CTT for smp in ('711', '另外249')):.0f}bp。</p>
<h3>逐年（基准条款，相对每日对冲 bp/年）</h3>
{table(['', *[YL[w] for w in YEARS]], [[f"{lab} · {'另外 249 只' if smp == '另外249' else '711 只'}", *[('—' if CY[(smp, lab)].get('y' + w, '') in ('', 'nan') else sg(CY[(smp, lab)]['y' + w])) for w in YEARS]] for smp in ('711', '另外249') for lab in ('稳妥版', '最终规则')], 'wide')}
""")

sections.append(f"""
<h2>第十一版（续）：卖出雪球稳妥版——参数、风险、费率</h2>
<h3>两个参数一次改一个（全样本；每格：相对每日对冲的 平均 / 为正年数 / 最差一年 / 尾部，尾部超过 −50bp 的标红）</h3>
{table(['参数', *[f"{'另外 249 只' if smp == '另外249' else '711 只'} · {kind}" for smp, kind in CNK]],
       [[lab, *[cof(smp, kind, prm, th, cap) for smp, kind in CNK]] for prm, th, cap, lab in COFR], 'wide', text=True)}
<p class="note">创业板上限从 2% 放到 5%，平均多 {min(cap_gain):.0f}–{max(cap_gain):.0f}bp（与稳妥版相对只换 VWAP 的代价同量级），最差一年差不多；最紧的设定上 3% 的尾部 {tl(COF[('另外249', '7 月起息', '创业板上限', 0.25, 0.03)]['tail_worst'])}（刚过线）、5% 反而 {sg(COF[('另外249', '7 月起息', '创业板上限', 0.25, 0.05)]['tail_worst'])}——这一维没有清楚的最优，2.5% 是偏保守的选择。<b>VWAP 阈值不是平台：</b>在最紧的设定（另外 249 只 · 7 月起息）上换成 0.1σ 或 0.42σ，尾部就超标（{tl(COF[('另外249', '7 月起息', 'VWAP 阈值', 0.1, 0.025)]['tail_worst'])} / {tl(COF[('另外249', '7 月起息', 'VWAP 阈值', 0.42, 0.025)]['tail_worst'])}）；其他三种设定在所有取值下都通过。所以"四种设定都在限额内"在那一种上是贴着线的。改成按偏离大小只走一部分的软触发（4 种斜坡，0–0.75σ 之间）也不行：那个设定上尾部 {tl(min(soft_t))} ~ {tl(max(soft_t))}；其他三种设定{'都通过' if soft_other_ok else '也有超标'}。稳妥版在那个设定上确实比最终规则好（{tl(SH[('另外249', 'snowball', '新规则')]['tail_worst'])} → 各种变体 {tl(min(soft_t + hard_t))} ~ {tl(max(soft_t + hard_t))}），但能不能守住 50bp 取决于参数。</p>
<h3>其他侧面（基准条款，自然年窗口）</h3>
{table(['', '稳妥版 · 711 只', '最终规则 · 711 只', '稳妥版 · 另外 249 只', '最终规则 · 另外 249 只'],
       [['每份合约总 P&L 标准差比每日对冲多（bp，窗口平均）', *[f"{float(CPF[(smp, r)]['dsd']):+.0f}" for smp in ('711', '另外249') for r in ('稳妥版', '最终规则')]],
        ['全部窗口平均为正的股票占比（711 只 9 个、另外 249 只 8 个窗口）', *[f"{float(CPF[(smp, r)]['share_pos']):.0%}" for smp in ('711', '另外249') for r in ('稳妥版', '最终规则')]],
        ['只看主板：平均 / 最差一年 / 尾部', *[f"{sg(CPF[(smp, r)]['main_dpnl'])} / {sg(CPF[(smp, r)]['main_worst'])} / " + (f'<span class="bad">{tl(CPF[(smp, r)]["main_tail"])}</span>' if float(CPF[(smp, r)]['main_tail']) < -50 else sg(CPF[(smp, r)]['main_tail'])) for smp in ('711', '另外249') for r in ('稳妥版', '最终规则')]]], 'wide', text=True)}
<p class="note">稳妥版加的风险更少、赚钱的股票略多，主板上平均和最差一年也更好。另外 249 只的主板只有 {CPF[('另外249', '稳妥版')]['main_n']} 只，两条规则在那里的尾部都超标（CVaR 不能按板块相加，所以全样本仍在限额内）。</p>
<p class="note"><b>费率</b>（买入 / 卖出 0.5 / 5.5 到 5 / 10bp，带宽按各自费率定宽）：稳妥版在每种费率、两批股票上都每个窗口为正，尾部 {sg(min(float(r['tail_worst']) for r in CFE))} ~ {sg(max(float(r['tail_worst']) for r in CFE))}；最差一年在每种费率下都{'好于' if cfe_better else '并不都好于'}最终规则（第 51 页）。</p>
""")


def appendix(st, letter):
    keys = sorted((k for k in R if k[0] == st and k[1] == -1 and k[2] != "daily"),
                  key=lambda k: -float(R[k]["dpnl_worst_year"]))
    body = []
    for k in keys:
        r, y = R[k], Y[k]
        body.append([disp(k[2]), *[sg(y[w]["dpnl"]) for w in YEARS], sg(r["dpnl_mean"]), sg(r["dpnl_worst_year"]),
                     f"{r['years_pos']}/9", f"{float(r['saved']):.0f}", sg(r["tail_chg_worst"])])
    head = ["规则", *[YL[w] for w in YEARS], "平均", "最差一年", "为正年数", "省下手续费", "尾部变化（最差年）"]
    return (f"<h2>附录 {letter}　{ST[st]}：全部参数逐年相对每日对冲（bp/年，按最差一年排序）</h2>"
            + table(head, body, "small", hl=lambda i, row: row[0] == disp(CHOSEN[st]))
            + ('<p class="note">参数：每 k 天一次（k = 2/3/5/10）；固定带宽 1/2/3/5/8%（触发后调到带边）；WW γ = 10/30/100/300/1000；'
               'WW γ30/100/300 × 净 delta 上限 2.5/5/7.5/10/15%；在 WW γ30 + 上限 5% 上叠加：|涨跌| > 2.5σ 强制对冲、最多 3/5 天不调、'
               '上限随 vol 缩放（参考 vol 30%）、触发后调到目标、long γ 带宽放宽 / 收窄 1.5 倍，雪球另加近敲入（3% 内）强制对冲、敲出区（S/S0 ≥ 95%）每日对冲。</p>' if letter == "A" else "")
            + '<p class="note">尾部变化 = 该规则下 711 只股票总 P&L 的 CVaR5 减去每日对冲的 CVaR5，取 9 年中最差的一年（负 = 尾部变差）。高亮行为选中的规则。</p>')


sections.append(appendix("snowball", "A"))
sections.append(appendix("call", "B"))
sections.append(f"""
<h2>口径</h2>
<ul>
<li>合约：每个年度窗口首日起息，雪球敲出或到期后在同一收盘续作，窗口内始终持仓；只有 vol 每日更新（0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250），障碍附近对冲目标 cap 在 ±2 倍 delta。</li>
<li>相对每日对冲（dpnl）= 该规则全年 P&L − 每日对冲全年 P&L = 省下的手续费 + 暴露损益；暴露损益 = Σ 净 delta × 当日涨跌（扣资金成本）。</li>
<li>CVaR5 = 711 只股票中最差 5% 合约的平均 P&L。VR5 = 窗口内 5 日收益方差 / (5 × 日收益方差)。</li>
<li>WW = Whalley–Wilmott 不交易带，带宽随 gamma 和费率变化（买卖两侧按各自费率）；"上限"= 净 delta 绝对值上限（占名义本金），超过即调回带边。</li>
<li>涨跌停日按 主板 ±10%、创业板 2020-08-24 起 ±20% 判断，ST 股的 ±5% 没有单列。用不复权价估计，711 只里约 {int(float(STC['st_limit_days']))} 个 ST 涨跌停的股票-日（{float(STC['share']):.2%}，{int(float(STC['stocks_with_3plus']))} 只股票）。把它们也当作涨跌停日（状态记 0）重跑：卖出 call {float(STC['call_orig']):.2f} → {float(STC['call_excl']):.2f}，卖出雪球 {float(STC['snowball_orig']):.2f} → {float(STC['snowball_excl']):.2f}bp/年，可以忽略。</li>
<li>代码：src/grid711.py（第一版：网格、选规则、图、两项检查）；第二版以后的脚本列在 README 第〇节；本报告：report/build_grid711_pdf.py。结果文件在 outputs/stocks/grid711/。</li>
</ul>
""")

# ── 排版：每节从新页开始，内容超出时自动续页 ──
arch = pymupdf.Archive(str(G))
arch.add("/System/Library/Fonts")
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 32, -36, -40)
writer = pymupdf.DocumentWriter(str(OUTFILE))
for html in sections:
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more = 1
    while more:
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
writer.close()

# 页脚
doc = pymupdf.open(str(OUTFILE))
font = pymupdf.Font(fontfile="/System/Library/Fonts/Hiragino Sans GB.ttc")
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((36, PAGE.height - 18), "711 只个股 · 只算手续费 · 不处理涨跌停 · 卖方视角", font=font, fontsize=8)
    tw.append((PAGE.width - 60, PAGE.height - 18), f"{i + 1} / {len(doc)}", font=font, fontsize=8)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
doc.saveIncr()
print(OUTFILE, len(doc), "页")
