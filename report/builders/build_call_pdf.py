"""卖出 call：24 条对冲规则放在一起比（成本–风险前沿 + 一组评价指标）。数字全部从 outputs/stocks/grid711/call_compare/figs/ 下的结果文件读取。

先跑 python -m src.call_compare、python -m src.call_placebo、python -m src.mv_delta build，再从头运行 report/卖出call_对冲规则对比.ipynb（画图、写 figs/*.csv，最后一格调用本脚本；需要 PyMuPDF）。
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
FD = ROOT / "outputs" / "stocks" / "grid711" / "call_compare" / "figs"
OUTFILE = ROOT / "report" / "exports" / "卖出call_对冲规则对比_前沿与评价指标.pdf"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=0):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


def pct(v, nd=0):
    return f"{f(v):.{nd}%}"


SUM = rows(FD / "summary.csv")
S = {r["rule"]: r for r in SUM if r["sample"] == "711" and r["kind"] == "1 月起息"}
S11 = {r["rule"]: r for r in rows(FD / "summary_11.csv")}
RB = {(r["sample"], r["kind"], r["rule"]): r for r in rows(FD / "robust.csv")}
BK = {r["rule"]: r for r in rows(FD / "book_stats.csv")}
SH = rows(FD / "sharpe.csv")[0]
WM = [r for r in rows(FD / "window_metrics.csv") if r["sample"] == "711" and r["kind"] == "1 月起息" and r["window"] in W18]
PICK = [r["rule"] for r in rows(FD / "ce_pick.csv")]
FD_ = {(r["sample"], r["kind"], r["what"]): r for r in rows(FD / "f_dist_stats.csv")}
FY = rows(FD / "f_years.csv")
FT = rows(FD / "f_trading.csv")[0]
FB = rows(FD / "f_book.csv")[0]
FG = rows(FD / "f_groups.csv")
FPD = rows(FD / "f_pair_deciles.csv")
CAP = rows(FD.parent / "checks" / "cap_summary.csv")[0]
M = ("711", "1 月起息")
WL = {w: ("近1年" if w == "last1y" else w) for w in ["2016", "2017"] + W18}
dd_, ff_, xx_ = FD_[M + ("每日对冲",)], FD_[M + ("最终规则",)], FD_[M + ("差",)]
QD = [f(ff_[k]) - f(dd_[k]) for k in ("p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99")]
QMIN, QMAX = min(QD), max(QD)
pos_, neg_ = f(FD_[M + ("变好比例",)]["mean"]), f(FD_[M + ("变差比例",)]["mean"])
PD_ = rows(FD.parent / "placebo_draws.csv")
PW_ = rows(FD.parent / "placebo_windows.csv")
PL = {k: [f(r["dpnl"]) for r in PD_ if r["kind"] == k] for k in ("随机挪动", "匹配安慰剂")}
PLT = {k: sum(f(r["n_trades"]) for r in PD_ if r["kind"] == k) / max(1, sum(1 for r in PD_ if r["kind"] == k)) for k in ("随机挪动", "匹配安慰剂", "最终规则")}
PI_ = [f(r["prem_int"]) for r in rows(FD / "prem_int.csv") if (r["sample"], r["kind"]) == ("711", "1 月起息") and r["window"] in W18]
PI = sum(PI_) / len(PI_)
PLW = {}
for r in PW_:
    PLW.setdefault((r["kind"], r["window"]), []).append(f(r["dpnl"]))
plw = {k: sum(v) / len(v) for k, v in PLW.items()}

FIN, V1, PLA, DLY = "最终规则", "第一版：WW γ30 + 上限 5%", "安慰剂：强收日随机挪动", "每日对冲"
NO_SIGNAL = [r for r in S if r not in (FIN, DLY, PLA)]
best_other = max(NO_SIGNAL, key=lambda r: f(S[r]["dpnl"]))
fin, v1, pla, dly = S[FIN], S[V1], S[PLA], S[DLY]
err_rel = f(fin["err_ann"]) / f(dly["err_ann"]) - 1
CIW0 = {(r["rule"], r["scope"]): r for r in rows(FD.parent / "checks" / "ci_windows.csv")}
ns_ci_pos = [r for r in NO_SIGNAL if f(CIW0[(r, "9 个窗口")]["lo"]) > 0]
PASS0 = sorted([r for r in S if r != DLY and f(CIW0[(r, "9 个窗口")]["lo"]) > 0 and int(f(S[r]["win_pos"])) >= 8 and f(S[r]["d_cvar5"]) >= 0], key=lambda r: -f(S[r]["dpnl"]))
big_mean = sorted(NO_SIGNAL, key=lambda r: -f(S[r]["dpnl"]))[:3]
best_c1 = max((r for r in S if r != DLY), key=lambda r: f(S[r]["d_cvar1"]))
WWR = [r for r in S if r.startswith("WW γ")]
SHORTN = lambda r: r.replace("：WW γ30 + 上限 5%", "").replace("：强收日随机挪动", "")
RANKM = {"多赚": ("dpnl", 1), "为正窗口": ("win_pos", 1), "最差窗口": ("worst", 1), "多赚 / 波动": ("ir", 1), "变差的合约": ("share_neg", -1),
         "亏损侧波动": ("d_down", -1), "最差 5%": ("d_cvar5", 1), "回撤": ("d_maxdd", 1), "确定性等价": ("dce30", 1)}
top_m = [k for k, (c, sgn) in RANKM.items() if all(sgn * f(S[FIN][c]) >= sgn * f(S[r][c]) - 1e-9 for r in S if r not in (DLY,))]
not_top = [k for k in RANKM if k not in top_m]


def dv(rule):
    """每个窗口 方差差（bp²/1e4），再平均：确定性等价 = 多赚 − γ/2 × dv。"""
    h = [r for r in WM if r["rule"] == rule]
    return sum((f(r["sd"]) ** 2 - (f(r["sd"]) - f(r["d_sd"])) ** 2) / 1e4 for r in h) / len(h)


g_cross = 2 * (f(fin["dpnl"]) - f(v1["dpnl"])) / (dv(FIN) - dv(V1))       # 第一版的确定性等价追上最终规则的 γ
ww = [r for r in S if r.startswith("WW γ")]
fam_cost = {}
for fam in ("WW 带宽", "固定带宽", "部分调整", "每 k 天"):
    fam_cost[fam] = [r for r in S if S[r]["family"] == fam]


def near_cost(err_cap):
    """对冲误差不超过 err_cap 时，每一类里手续费最低的那条。"""
    out = {}
    for fam, rs in fam_cost.items():
        ok = [r for r in rs if f(S[r]["err_ann"]) <= err_cap]
        if ok:
            out[fam] = min(ok, key=lambda r: f(S[r]["cost"]))
    return out


sh0 = {k[4:]: f(v) for k, v in SH.items() if k.startswith("sh0_")}
mn = {k[5:]: f(v) for k, v in SH.items() if k.startswith("mean_") and k != "mean_daily"}
sd_ = {k[3:]: f(v) for k, v in SH.items() if k.startswith("sd_") and k != "sd_daily"}
nc = near_cost(f(dly["err_ann"]) + 10)
ww_min_err = min(f(S[r]["err_ann"]) for r in ww)
yrs = {r["rule"]: r for r in rows(FD / "years_dpnl.csv")}
BANDS = [r for r in S if S[r]["family"] in ("WW 带宽", "固定带宽")]
bpos = {w: sum(1 for r in BANDS if f(yrs[r][w]) > 0) for w in ["2016", "2017"] + W18}
SR = rows(FD.parent / "checks" / "same_risk.csv")
SRB = {(r["sample"], r["kind"], r["family"]): r for r in rows(FD.parent / "checks" / "same_risk_best.csv")}
WWHI = [r for r in SR if r["rule"] in ("WW γ100", "WW γ300", "WW γ1000")]
rng_ = lambda k: (min(f(r[k]) for r in WWHI), max(f(r[k]) for r in WWHI))
SR_CASES = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]
SR_FIN = [next(r for r in SR if (r["sample"], r["kind"]) == c and r["rule"] == FIN) for c in SR_CASES]
EK_ERR = min(f(r["err_pct"]) for r in SR if r["family"] == "每 k 天")

CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 10.5px; color: #1b2a3a; line-height: 1.5;}
h1 {font-size: 21px; font-weight: bold; margin: 0 0 4px 0;}
h2 {font-size: 15px; font-weight: bold; margin: 0 0 6px 0;}
h3 {font-size: 12px; font-weight: bold; margin: 8px 0 3px 0;}
p {margin: 0 0 4px 0;}
.sub {color: #52514e; font-size: 10px; margin-bottom: 8px;}
.note {color: #52514e; font-size: 9px;}
.big {font-size: 11px;}
.small td, .small th {font-size: 8.2px; padding: 0.6px 5px; line-height: 1.35;}
ul {margin: 0 0 4px 0; padding-left: 14px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 6px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9px; padding: 3px 6px;}
td {font-size: 9px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3;}
td.n {text-align: right;}
"""


def table(head, body, text_cols=1, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for r in body:
        out.append("<tr>" + "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r)) + "</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def page(title, img=None, width=760, bullets=(), pre="", post=""):
    lis = "".join(f"<li>{b}</li>" for b in bullets)
    im = f'<img src="{img}" style="width: {width}px"/>' if img else ""
    return f"<h2>{title}</h2>{pre}{im}<ul>{lis}</ul>{post}"


def row(rule, name=None):
    r = S[rule]
    return [name or rule, sg(r["dpnl"], 1), f"{int(f(r['win_pos']))}/9", sg(r["worst"]), f"{f(r['cost']):.1f}", f"{f(r['err_ann']):.0f}",
            sg(r["d_down"]), sg(r["d_cvar5"]), sg(r["dce30"]), pct(r["share_neg"])]


sections, KEYS = [], []


def add(key, html):
    KEYS.append(key)
    sections.append(html)

# ── 1. 一页结论 ──
SHOW = [DLY, FIN, V1, PLA, "固定带宽 2%", "WW γ1000", "WW γ30", "部分调整 75%", "每 2 天"]
body = [row(r, "每日对冲（参照）" if r == DLY else r) for r in SHOW]
body[0][2], body[0][9] = "—", "—"
add("summary", f"""
<h1>卖出 call：24 条对冲规则放在一起比</h1>
<p class="sub">711 只深市个股 · 卖出 1 年期平值 call · 每天收盘按收盘价对冲 · 收盘涨跌停时不能成交 · 只算手续费（买入万 2、卖出万 7）· 每份合约 300 万元、按手取整 · 除注明外是 2018–2025 年和近 1 年共 9 个窗口的平均</p>
{table(["", "比每日对冲多赚（bp/年）", "为正的窗口", "最差窗口", "手续费", "对冲误差", "亏损侧波动变化", "最差 5% 合约变化", "确定性等价 γ30", "变差的合约"],
       body, text_cols=1)}
<ul>
<li class="big"><b>最终规则最稳，而且几乎没有多承担风险</b>：比每日对冲多赚 {sg(fin['dpnl'], 1)}bp，9 个窗口都为正（最差 {sg(fin['worst'], 1)}）；亏损一侧的波动小 {abs(f(fin['d_down'])):.0f}bp，最差 5% 合约好 {sg(fin['d_cvar5'])}bp，确定性等价（γ = 30）多 {sg(fin['dce30'])}bp。代价是对冲误差多 {pct(err_rel)}；最差 1% 合约 {sg(fin['d_cvar1'], 1)}bp（第 §score§、§limits§ 页）。</li>
<li class="big"><b>和每日对冲逐项比（第 §vs_table§–§vs_groups§ 页）</b>：损益分布几乎重合、整体右移；同一份合约配对 {pos_:.0%} 变好、{neg_:.0%} 变差，每日对冲时最差的 10% 合约也多赚 {f(FPD[0]['mean']):+.0f}bp；整本账 {int(f(FB['years_pos']))}/{int(f(FB['n_years']))} 年、{f(FB['month_pos']):.0%} 的月份为正。</li>
<li class="big"><b>不加强收条件的少调仓规则</b>：同风险下（对冲误差多不超过 2%、最差 5% 合约不变差）多赚最多的是 WW γ100–1000，{rng_('dpnl')[0]:+.0f} 到 {rng_('dpnl')[1]:+.0f}bp，大致就是省下的手续费，区间含 0（第 §same_risk§ 页）。调得少的平均更高（{'、'.join(SHORTN(r) + ' ' + sg(S[r]['dpnl']) for r in big_mean)}bp），但风险也大：部分调整 25% 最差 5% 合约每年多亏 {abs(f(S['部分调整 25%']['d_cvar5'])):.0f}bp、固定带宽 20% {abs(f(S['固定带宽 20%']['d_cvar5'])):.0f}bp。主评价标准三条都满足的是 {'、'.join(SHORTN(r) for r in PASS0)}（第 §check_crit§ 页）。</li>
<li class="big"><b>增益来自强收这个条件</b>：把强收日换成同样多的随机日子（其余条件、方向规则都一样，交易笔数 {PLT['匹配安慰剂']:.0f} vs {PLT['最终规则']:.0f}），20 次平均 {sum(PL['匹配安慰剂']) / 20:+.1f}bp（{min(PL['匹配安慰剂']):+.1f} ~ {max(PL['匹配安慰剂']):+.1f}）；只打乱强收标记，20 次平均 {sum(PL['随机挪动']) / 20:+.1f}bp（第 §placebo§ 页）。</li>
<li class="big"><b>Sharpe 不能用</b>：按模型价卖出时每日对冲的年损益平均是 {f(SH['mean_daily']):.0f}bp，Sharpe 为负。多加波动会把 Sharpe 往 0 拉：每 20 天调一次标准差翻倍、尾部差得多，Sharpe 却最高（{sh0['每 20 天']:.2f}，最终规则 {sh0['最终规则']:.2f}）（第 §sharpe§ 页）。</li>
</ul>
""")

# ── 2. 规则和指标 ──
add("rules", f"""
<h2>比的是哪些规则、用哪些尺子</h2>
<h3>规则（全部每天收盘决定、按收盘价成交；期权条款、手续费、定价模型都一样，只换对冲规则）</h3>
{table(["类别", "做法", "参数"], [
    ["每日对冲（参照）", "每天收盘把股票仓位调到目标 delta", "—"],
    ["每 k 天", "每 k 个交易日调一次，调到目标", "k = 2、3、5、10、20"],
    ["固定带宽", "净 delta 超过名义本金 x% 才调，调回目标", "x = 1、2、3、5、10、20"],
    ["WW 带宽", "Whalley–Wilmott 不交易带：半宽 =（3 × 费率 × S × Γ² / 2γ）的立方根，买卖两侧按各自费率；超出时调到带边", "γ = 3、10、30、100、300、1000（γ 越大带越窄）"],
    ["部分调整", "每天把离目标的缺口调掉一定比例", "25%、50%、75%"],
    ["第一版", "WW γ30 + 净 delta 上限 5%，触发后调回目标（之前报告里卖出 call 的第一版规则）", "—"],
    ["最终规则", "每天调到目标；强收日（收盘位置 > 0.8、20 日均成交额 ≥ 1 亿、非涨跌停、|涨跌| ≤ 2σ）若要顺着当天涨跌成交，今天不调，净 delta 仍不超过 5%", "—"],
    ["安慰剂：随机挪动", "最终规则，但强收日标记随机打乱到别的日子（天数、方向个数不变）；比较表里挪 1 次，第 §placebo§ 页挪 20 次", "—"],
    ["安慰剂：匹配", "最终规则，但强收日换成同样多的随机日子（满足其余条件、只是收盘位置不够极端），方向规则相同；第 §placebo§ 页抽 20 次", "—"]], text_cols=3, cls="small")}
<h3>尺子（每个指标先在窗口里对 711 份合约算，再对 9 个窗口平均）</h3>
{table(["指标", "怎么算", "好的方向"], [
    ["比每日对冲多赚", "规则全年损益 − 每日对冲全年损益（同一份合约，bp 名义本金）", "越大越好"],
    ["为正的窗口 / 最差窗口", "9 个窗口里平均多赚为正的个数；最差那个窗口的平均多赚", "越多 / 越高越好"],
    ["多赚 / 波动", "多赚的平均 ÷ 多赚在合约间的标准差（同一份合约配对比较的信息比率）", "越大越好"],
    ["变差的合约", "多赚 < 0 的合约占比", "越小越好"],
    ["手续费、交易次数", "每份合约一年的手续费（bp）和交易笔数（含起息建仓）", "手续费越少越好"],
    ["对冲误差", "每份合约逐日损益的标准差 × √交易日数（年化 bp），学术上衡量对冲质量的常用尺子", "越小越好"],
    ["逐日误差 Gain", "1 − Σ 逐日损益² ÷ 每日对冲的 Σ 逐日损益²（Hull–White 2017 的指标）", "越大越好"],
    ["标准差变化", "合约年损益在合约间的标准差，规则 − 每日对冲", "越小越好"],
    ["亏损侧波动变化", "√平均（min（年损益, 0）²），规则 − 每日对冲：只算亏钱的那一侧", "越小越好"],
    ["最差 5% / 1% 合约变化", "最差 5%（1%）合约的平均年损益，规则 − 每日对冲（CVaR）", "越大越好"],
    ["回撤变化", "每份合约年内累计损益的最大回撤，规则 − 每日对冲", "越大越好（回撤更小）"],
    ["确定性等价", "平均 − γ/2 × 方差（损益按名义本金比例），规则 − 每日对冲；γ 是风险厌恶系数", "越大越好"],
    ["市场 / 个股部分", "多赚 = 省下的手续费 + 净 delta × 涨跌（拆成当年 beta × 711 只等权收益 和 其余）+ 资金成本", "看来源"],
    ["整本账", "每天所有合约“规则 − 每日对冲”的平均，累计；最大回撤、为正的年数、和当年损益的相关", "回撤越小越好"]], text_cols=3, cls="small")}
""")

# ── 最终规则 vs 每日对冲：详细对比 ──


def trio(lab, k, nd=0, diff=True):
    a_, b_ = f(dd_[k]), f(ff_[k])
    return [lab, f"{a_:.{nd}f}", f"{b_:.{nd}f}", sg(b_ - a_, nd) if diff else ""]


ov = [trio("平均", "mean"), trio("中位数", "p50"), trio("标准差（合约之间）", "sd"), trio("偏度", "skew", 2),
      trio("最差 1% 分位", "p1"), trio("5% 分位", "p5"), trio("25% 分位", "p25"), trio("75% 分位", "p75"), trio("95% 分位", "p95"),
      trio("99% 分位", "p99"), trio("最差 5% 合约的平均（CVaR）", "cvar5"), trio("最差 1% 合约的平均", "cvar1"), trio("最差的一份", "min"),
      trio("最好的一份", "max")]
ov2 = [["手续费（bp/年）", f"{f(FT['cost_d']):.1f}", f"{f(FT['cost_f']):.1f}", sg(f(FT['cost_f']) - f(FT['cost_d']), 1)],
       ["交易笔数（/年）", f"{f(FT['trades_d']):.0f}", f"{f(FT['trades_f']):.0f}", sg(f(FT['trades_f']) - f(FT['trades_d']))],
       ["平均留着的 |净 delta|", "0", f"{f(FT['avg_nd']):.2f}%", ""],
       ["逐日损益的波动（bp/天）", f"{f(FT['sd_day_d']):.1f}", f"{f(FT['sd_day_f']):.1f}", sg(f(FT['sd_day_f']) - f(FT['sd_day_d']), 1)],
       ["年内最大回撤（每份合约平均）", f"{f(FT['maxdd_d']):.0f}", f"{f(FT['maxdd_f']):.0f}", sg(f(FT['maxdd_f']) - f(FT['maxdd_d']))],
       ["整本账 2016–2025 累计", f"{f(FB['total_d']):.0f}", f"{f(FB['total_f']):.0f}", sg(f(FB['total_f']) - f(FB['total_d']))],
       ["整本账累计曲线的最大回撤", f"{f(FB['dl_maxdd']):.0f}", f"{f(FB['fn_maxdd']):.0f}", sg(f(FB['fn_maxdd']) - f(FB['dl_maxdd']))]]
rb2 = []
for smp, kd, lab in (("711", "7 月起息", "711 只 · 7 月起息"), ("另外249", "1 月起息", "另外 249 只 · 1 月起息")):
    a_, b_, x_ = FD_[(smp, kd, "每日对冲")], FD_[(smp, kd, "最终规则")], FD_[(smp, kd, "差")]
    rb2.append([lab, f"{f(a_['mean']):.0f} → {f(b_['mean']):.0f}", f"{f(a_['sd']):.0f} → {f(b_['sd']):.0f}",
                f"{f(a_['cvar5']):.0f} → {f(b_['cvar5']):.0f}", sg(x_["mean"], 1), sg(x_["p50"], 1),
                f"{f(FD_[(smp, kd, '变好比例')]['mean']):.0%} / {f(FD_[(smp, kd, '变差比例')]['mean']):.0%}"])
_r2 = ov2 + [["", "", "", ""]] * (len(ov) - len(ov2))
wide = ('<table class="small"><tr><th>每份合约一年的总损益（bp）</th><th>每日对冲</th><th>最终规则</th><th>差</th>'
        '<th>交易与整本账</th><th>每日对冲</th><th>最终规则</th><th>差</th></tr>'
        + "".join("<tr>" + f"<td>{a_[0]}</td>" + "".join(f'<td class="n">{c}</td>' for c in a_[1:])
                  + f'<td style="padding-left: 14px;">{b_[0]}</td>' + "".join(f'<td class="n">{c}</td>' for c in b_[1:]) + "</tr>"
                  for a_, b_ in zip(ov, _r2)) + "</table>")
add("vs_table", f"""
<h2>最终规则 vs 每日对冲：数字放在一起</h2>
<p class="sub">711 只 1 月起息，2018–2025 和近 1 年 9 个窗口的合约合在一起（{int(f(dd_['n']))} 份合约-年）。合在一起算的标准差、分位数包含了年份之间的差别，所以和其他页“先在窗口内算、再平均”的数字不完全一样；平均数相同。</p>
{wide}
<p class="note">同一份合约配对：最终规则 − 每日对冲 平均 {sg(xx_['mean'], 1)}、中位数 {sg(xx_['p50'], 1)}；{pos_:.0%} 的合约变好、{neg_:.0%} 变差，其余完全一样。</p>
{table(["其他样本（合约合在一起）", "平均", "标准差", "最差 5%", "配对平均差", "配对中位数差", "变好 / 变差"], rb2, text_cols=1, cls="small")}
<ul>
<li>两者的损益分布几乎一样宽（标准差 {f(dd_['sd']):.0f} vs {f(ff_['sd']):.0f}），最终规则整体往右移了约 {f(xx_['mean']):.0f}bp：1% 到 99% 各档分位数之差在 {QMIN:+.0f} 到 {QMAX:+.0f}bp 之间，最差 5% 合约的平均好 {sg(f(ff_['cvar5']) - f(dd_['cvar5']))}，最差 1% 合约的平均 {sg(f(ff_['cvar1']) - f(dd_['cvar1']))}。</li>
<li>代价是一点点逐日波动（{f(FT['sd_day_d']):.1f} → {f(FT['sd_day_f']):.1f}bp/天）；整本账的逐日损益与每日对冲的相关 {f(FB['corr_daily']):.3f}、波动之比 {f(FB['ratio_sd']):.3f}。</li>
</ul>
""")

add("vs_dist", page("损益分布：两条几乎重合，整体右移", "f_dist.png", 760, [
    f"左：每份合约一年的总损益。平均 {f(dd_['mean']):.0f} → {f(ff_['mean']):.0f}，中位数 {f(dd_['p50']):.0f} → {f(ff_['p50']):.0f}；曲线是平滑后的密度（核密度估计），横轴只画到 0.5%–99.5% 分位，表里的数字用的是全部合约。损益已计入期权费利息。平均仍为负，有两个来源，都与对冲规则无关：一是期权费按模型价收、没有波动率溢价（2018 年以后实际波动平均略高于定价波动，vol 上升的年份亏得多）；二是收盘涨跌停时不能成交，连续涨停时补不上 delta（和不加这条约束相比，每日对冲平均多亏约 100bp）。",
    f"右：同一分位数上两者之差。1% 到 99% 各档之差在 {QMIN:+.0f} 到 {QMAX:+.0f}bp 之间；最差 1% 那一档 {sg(f(ff_['p1']) - f(dd_['p1']))}。",
    "注意分位数之差比较的是两个分布，不是同一份合约；同一份合约的配对比较在下一页。"]))

dec = FPD
add("vs_pair", page("同一份合约配对：坏合约上也多赚", "f_pair.png", 760, [
    f"左：横轴是这份合约每日对冲时的结果，纵轴是最终规则多赚多少。按每日对冲的结果分 10 档：最差的 10% 合约平均多赚 {f(dec[0]['mean']):+.1f}bp，最好的 10% 多赚 {f(dec[-1]['mean']):+.1f}bp，中间各档 {min(f(r['mean']) for r in dec[1:-1]):+.1f} 到 {max(f(r['mean']) for r in dec[1:-1]):+.1f}。规则不是只在好合约上锦上添花。",
    f"右：配对差的分布。{pos_:.0%} 变好、{neg_:.0%} 变差；中位数 {sg(xx_['p50'], 1)}，5% 分位 {sg(xx_['p5'])}、95% 分位 {sg(xx_['p95'])}，偏度 {f(xx_['skew']):+.2f}（多赚那一侧的尾巴更长）。最差的一份合约 {sg(xx_['min'])}bp。"]))

yt = [[WL[r["window"]], f"{f(r['mean_d']):.0f}", f"{f(r['mean_f']):.0f}", sg(r["diff"], 1), sg(r["med_diff"], 1),
       f"{f(r['share_pos']):.0%} / {f(r['share_neg']):.0%}", f"{f(r['cvar5_d']):.0f} → {f(r['cvar5_f']):.0f}",
       f"{f(r['cost_d']):.1f} → {f(r['cost_f']):.1f}", f"{f(r['trades_d']):.0f} → {f(r['trades_f']):.0f}", f"{f(r['strong']):.0f}",
       sg(r["saved"], 1), sg(r["idio_s"], 1), sg(r["market"], 1)] for r in FY]
add("vs_years", page("逐年：分布、来源、明细", "f_years.png", 660, [], post=table(
    ["窗口", "每日对冲平均", "最终规则平均", "差", "差的中位数", "变好 / 变差", "最差 5%", "手续费", "交易笔数", "强收日", "省下手续费", "个股：强收次日", "市场部分"],
    yt, text_cols=1, cls="small")
    + f"<p class='note'>每个窗口 {int(f(FY[2]['n']))} 份合约（2016、2017 年 {int(f(FY[0]['n']))}、{int(f(FY[1]['n']))} 份）。“个股：强收次日”每年都是最大的来源；市场部分有正有负（{min(f(r['market']) for r in FY):+.1f} 到 {max(f(r['market']) for r in FY):+.1f}）。差的中位数在 2017、2018 年为 0：那两年与每日对冲完全一样的合约占 {1 - f(FY[1]['share_pos']) - f(FY[1]['share_neg']):.0%}、{1 - f(FY[2]['share_pos']) - f(FY[2]['share_neg']):.0%}（强收日少）。</p>"))

add("vs_trading", page("交易和持仓", "f_trading.png", 760, [
    f"最终规则一年少做 {f(FT['trades_d']) - f(FT['trades_f']):.0f} 笔（{f(FT['trades_d']):.0f} → {f(FT['trades_f']):.0f}），手续费 {f(FT['cost_d']):.1f} → {f(FT['cost_f']):.1f}bp，换手少 {1 - f(FT['turnover_f']) / f(FT['turnover_d']):.0%}。",
    f"平均只留 {f(FT['avg_nd']):.2f}% 名义本金的净 delta。每份合约一年约 {f(CAP['skip']):.0f} 个不调的日子，缺口中位数 {f(CAP['gap_p50']):.1f}%；只有 {f(CAP['capped']):.1f} 天（{f(CAP['capped_share']):.0%}）超过 5%、被上限截住（超出部分照调）。{f(CAP['share_contract_capped']):.0%} 的合约一年里至少被截住一次，所以“碰到过上限”的比例看起来高。",
    f"每份合约年内的最大回撤 {f(FT['maxdd_d']):.0f} → {f(FT['maxdd_f']):.0f}bp：{f(FT['maxdd_better']):.0%} 的合约回撤变小、{f(FT['maxdd_worse']):.0%} 变大。",
    f"每日对冲也不是每天都交易：一是按手取整（每份合约 300 万元、100 股一手，一手中位数约占名义本金 0.035%），目标股数变化不到半手的日子不调；二是停牌，{f(FT['short_window_share']):.1%} 的合约比当年满额少 5 个交易日以上（最少的只有 {int(f(FT['min_days']))} 天）；三是目标 delta 恰好不变的日子不用调，深度虚值（delta = 0）{int(f(FT['flat_zero']))} 天、深度实值（delta = 1）{int(f(FT['flat_one']))} 天，占全部交易日的 {f(FT['flat_share']):.1%}。"]))

add("vs_book", page("整本账：两条曲线和两者之差", "f_book.png", 760, [
    f"左：整本账（每天所有合约平均）的累计损益，2016–2025 年每日对冲 {f(FB['total_d']):+.0f}、最终规则 {f(FB['total_f']):+.0f}bp。两条曲线形状几乎一样：逐日损益的相关 {f(FB['corr_daily']):.3f}，波动之比 {f(FB['ratio_sd']):.3f}。",
    f"中：两者之差，{int(f(FB['years_pos']))}/{int(f(FB['n_years']))} 年为正，平均每年 {sg(FB['per_year'], 1)}bp；最大回撤 {f(FB['max_dd']):.1f}bp（谷底 {FB['dd_end']}），最差的连续 20 个交易日 {f(FB['worst_20d']):.1f}bp。",
    f"右：{int(f(FB['n_months']))} 个月里 {f(FB['month_pos']):.0%} 为正，平均每月 {sg(FB['month_mean'], 1)}bp；最差的两个月 {FB['worst_m1']}（{f(FB['worst_m1_v']):.1f}）、{FB['worst_m2']}（{f(FB['worst_m2_v']):.1f}），最好的 {FB['best_m']}（{sg(FB['best_m_v'], 1)}）。逐日看 {f(FB['day_pos']):.0%} 的交易日为正，最差的一天 {f(FB['worst_day']):.1f}bp（{FB['worst_day_date']}）。"]))

gs_ = [r for r in FG if r["group"] == "g_strong"]
gv_ = [r for r in FG if r["group"] == "g_vol"]
add("vs_groups", page("在哪些合约上效果大", "f_groups.png", 760, [
    f"左：按一年里强收日的天数分 5 组。最少的 20%（平均 {f(gs_[0]['strong']):.0f} 天）只多赚 {sg(gs_[0]['mean'], 1)}，最多的 20%（平均 {f(gs_[-1]['strong']):.0f} 天）多赚 {sg(gs_[-1]['mean'], 1)}。强收日少的合约，规则动作的机会就少。",
    f"右：按当年股票自身的波动分 3 组（每个窗口内分）。低 / 中 / 高波动分别多赚 {sg(gv_[0]['mean'], 1)} / {sg(gv_[1]['mean'], 1)} / {sg(gv_[2]['mean'], 1)}；高波动的股票强收日也更多（平均 {f(gv_[2]['strong']):.0f} 天 vs {f(gv_[0]['strong']):.0f} 天）。",
    "这两种分组都用了事后才知道的信息（全年的强收日天数、全年的波动），只用来看规则在哪类合约上起作用，不是选股条件。"]))

# ── 3. 评分卡 ──
add("score", page("评分卡：24 条规则 × 16 个指标", "c_score.png", 640, [
    "每一列单独按 23 条规则排名上色，颜色越深越好；格子里是数值。每日对冲是参照行（不上色）。交易次数、市场 / 个股部分只是描述，不上色。",
    f"最终规则在“{'、'.join(top_m)}”上排在最前面；{('不是最前的有：' + '、'.join(not_top) + '（多赚最多的是 ' + SHORTN(big_mean[0]) + ' ' + sg(S[big_mean[0]]['dpnl']) + 'bp，但区间含 0、尾部差得多）') if not_top else ''}。它不占优的还有手续费（{f(fin['cost']):.0f}bp，接近每日对冲）、对冲误差（{f(fin['err_ann']):.0f} vs 每日对冲 {f(dly['err_ann']):.0f}）和最差 1%（{sg(fin['d_cvar1'], 1)}bp，最好的 {SHORTN(best_c1)} 是 {sg(S[best_c1]['d_cvar1'], 1)}）。",
    f"第一版是另一个“几乎不差”的：多赚 {sg(v1['dpnl'], 1)}、6/9 个窗口为正，标准差和亏损侧波动都略小。"]))

# ── 4. 成本–风险前沿 ──
add("fcost", page("经典前沿：手续费 vs 对冲误差", "c_frontier_cost.png", 760, [
    "学术上比较对冲规则的标准画法（Hodges–Neuberger、Whalley–Wilmott 等）：横轴是对冲误差，纵轴是期望成本，越靠左下越好。每条线是一类规则从“调得勤”到“调得少”。",
    f"<b>误差在约 {ww_min_err:.0f}bp 以上时，WW 带宽这条线最靠左下</b>：同样的误差交的手续费最少，与理论一致；误差更小的一端 WW 没有点，那里是固定带宽 1–2%。对冲误差不超过每日对冲 +10bp 时，每类最省的分别是："
    + "、".join(f"{fam} {r.replace('固定带宽 ', '').replace('WW ', '').replace('部分调整 ', '').replace('每 ', '').replace(' 天', ' 天')}（{f(S[r]['cost']):.1f}bp）" for fam, r in nc.items()) + "（每 k 天里没有一条在这个范围内）。",
    f"每日对冲一年手续费 {f(dly['cost']):.1f}bp，最省的规则也只能省十几 bp；最终规则 {f(fin['cost']):.1f}bp，不在这条前沿上（固定带宽 2% 更省、误差更小）。它的好处不在手续费，这张图看不到，要看下一页。"]))

# ── 5. 收益–风险前沿（全部）──
lose = [r for r in NO_SIGNAL if f(S[r]["dpnl"]) < 0]
add("fall", page("收益–风险前沿：纵轴换成“比每日对冲多赚”", "c_frontier_gain_all.png", 760, [
    "纵轴是全部损益的差（省下的手续费 + 留着净 delta 的盈亏 + 资金成本），左上最好。",
    f"不加强收条件的 {len(NO_SIGNAL)} 条里有 {len(lose)} 条比每日对冲少赚。收盘涨跌停不能成交时，少调仓的规则平均多半是多赚的，但调得越少，误差和尾部越差（第 §tail§ 页）；它们的大盘部分都是亏的（第 §attr§ 页）。",
    f"最终规则在左上角：误差和每日对冲差不多（多 {pct(err_rel)}），多赚 {sg(fin['dpnl'], 1)}bp。"]))

# ── 6. 四把尺子 ──
add("four", page("换四种风险尺子，看每日对冲附近的 13 条", "c_frontier_gain.png", 620, [
    "四张图纵轴相同，横轴分别是：对冲误差、合约年损益的标准差变化、亏损一侧的波动变化、最差 5% 合约多亏多少（都是越小越好）。离每日对冲很远的 11 条（更少调仓的那些）两个方向都更差，不放进来。",
    f"<b>最终规则在四张图里都在左上</b>：标准差几乎不变（{sg(fin['d_sd'], 1)}），亏损一侧和最差 5% 都更好（{sg(fin['d_down'], 1)} / 最差 5% 少亏 {f(fin['d_cvar5']):.0f}bp）。安慰剂（随机挪动）多赚 {sg(pla['dpnl'], 1)}，落在每日对冲附近，远低于最终规则。"]))

# ── 6b. 同风险下比 ──
FAM_SHOW = [("最终规则", "最终规则"), ("WW 带宽", "WW 带宽"), ("部分调整", "部分调整"), ("第一版", "第一版"), ("固定带宽", "固定带宽"), ("每 k 天", "每 k 天")]


def _cell(c, fam):
    r = SRB.get(c + (fam,))
    if r is None:
        return "没有"
    nm = r["rule"].replace("：WW γ30 + 上限 5%", "")
    return f"{nm}：{sg(r['dpnl'], 1)} [{f(r['lo']):+.1f}, {f(r['hi']):+.1f}]，{int(f(r['win_pos']))}/{int(f(r['n_win']))}"


srt = [[lab] + [_cell(c, fam) for c in SR_CASES] for fam, lab in FAM_SHOW]
add("same_risk", f"""
<h2>同风险下比：不增加风险的规则里谁多赚</h2>
<p class="sub">对冲文献比较规则时，是在相同风险下比（Zakamouline 2005、Clewlow–Hodges 1997）。少调仓多赚、风险也变大，只是沿着前沿走；不增加风险还多赚，才算前沿往上移。这里事先定"不增加风险"为两条同时满足：对冲误差比每日对冲多不超过 2%；最差 5% 合约不变差。表里是每一类规则中满足这两条、多赚最多的那条：多赚（bp/年）[按窗口算的 95% 区间]，为正窗口。</p>
{table(["规则类别", "711 只 · 1 月起息（9 个窗口）", "711 只 · 7 月起息（7 个）", "另外 249 只（8 个）"], srt, text_cols=4)}
<ul>
<li><b>最终规则在三种设定下都多赚最多</b>，区间都不含 0，每个窗口都为正。</li>
<li><b>WW γ100–1000 不增加风险，多赚 {rng_('dpnl')[0]:+.0f} 到 {rng_('dpnl')[1]:+.0f}bp，但区间含 0。</b>拆开看（三种设定、三个 γ）：省下的手续费 {rng_('saved')[0]:.0f}–{rng_('saved')[1]:.0f}，大盘部分 {rng_('market')[0]:+.0f} 到 {rng_('market')[1]:+.0f}，个股部分 {rng_('idio')[0]:+.0f} 到 {rng_('idio')[1]:+.0f}。大盘部分稳定为负（大盘日度延续，short γ 留着的净 delta 逆着行情），个股部分稳定为正（个股回调），两者大致抵消，剩下的接近省下的手续费。这和理论一致：少调仓比每日对冲多赚的期望 = 省下的手续费 + 收益自相关带来的那部分（Lo–Wang 1995、Cornalba 等 2002）。所以带宽没有害处、能省一点手续费，只是每日对冲一年的手续费总共才 {f(dly['cost']):.0f}bp，省下的这点被大盘、个股两部分的年际波动盖住，9 个窗口测不出来。</li>
<li><b>每 k 天没有一条能不增加风险</b>（每 2 天的对冲误差就多 {EK_ERR:.0%}）；部分调整只有 75% 在 711 只 1 月起息满足。调得很少的规则平均更高，但对冲误差多一到四成，是沿着前沿往风险大的方向走。</li>
</ul>
<p class="note">脚本 src/call_same_risk.py，结果 checks/same_risk.csv。2% 和"最差 5% 不变差"是读文献后补的口径，不是设计规则时用的。</p>
""")

# ── 7. 确定性等价 ──
cer = {r: S[r] for r in PICK}
add("ce", page("确定性等价：把风险厌恶程度写明", "c_ce.png", 760, [
    "确定性等价 = 平均 − γ/2 × 方差，是“均值–方差”框架下比较规则的标准做法：γ = 0 只看平均，γ 越大越看重方差。确定性等价的差不受期权费定多少影响（第 §sharpe§ 页说明 Sharpe 为什么不行）。",
    f"最终规则在 γ = 10 / 30 / 100 时分别多 {sg(fin['dce10'])} / {sg(fin['dce30'])} / {sg(fin['dce100'])}bp（{int(f(fin['dce10_pos']))} / {int(f(fin['dce30_pos']))} / {int(f(fin['dce100_pos']))} 个窗口为正）。",
    f"第一版的方差略小于每日对冲，γ 越大越占便宜，要到 γ ≈ {g_cross:.0f} 才追上最终规则。γ = {g_cross:.0f} 时，一份合约损益标准差 {f(dly['sd']):.0f}bp 的风险折价是 {g_cross / 2 * (f(dly['sd']) / 1e4) ** 2:.0%} 名义本金，是很极端的风险厌恶。"]))

# ── 8. Sharpe ──
add("sharpe", page("为什么不用 Sharpe", "c_sharpe.png", 760, [
    f"期权费按模型价（HV 加权）收，不加价（损益已计入期权费利息）。这时每日对冲的合约年损益平均 {f(SH['mean_daily']):.0f}bp、合约间标准差 {f(SH['sd_daily']):.0f}bp；每个窗口算 Sharpe 再平均是 {sh0['每日对冲']:.2f}。",
    f"<b>均值为负时，多加波动会把 Sharpe 往 0 拉</b>：每 20 天调一次标准差翻倍（{sd_['每 20 天']:.0f}bp），平均只比每日对冲{'多赚' if mn['每 20 天'] > f(SH['mean_daily']) else '多亏'} {abs(mn['每 20 天'] - f(SH['mean_daily'])):.0f}bp，Sharpe 却从 {sh0['每日对冲']:.2f} 变成 {sh0['每 20 天']:.2f}，比最终规则（{sh0['最终规则']:.2f}）还“好”。WW γ3 是 {sh0['WW γ3']:.2f}。",
    f"期权费多收约 {f(SH['cross_每 20 天']):.0f}bp 以后，每 20 天的 Sharpe 才落到每日对冲下面。也就是说，Sharpe 的排序取决于期权费怎么定，而期权费和对冲规则无关。",
    "最终规则的标准差和每日对冲几乎一样，所以它在任何期权费下 Sharpe 都略高；但这是巧合，不能当成一般的比较方法。"]))

# ── 9. 归因 ──
add("attr", page("多赚 / 少赚的钱从哪来", "c_attr.png", 760, [
    "绿色是省下的手续费，黄色是净 delta × 大盘那部分涨跌（市场部分），橙色是净 delta × 个股自己那部分涨跌（个股部分），灰色是净 delta 的资金成本。黑色菱形是合计。",
    f"少调仓的规则都省了手续费。净 delta 的大盘部分都是亏的（WW {min(f(S[r]['market']) for r in ww):.0f} 到 {max(f(S[r]['market']) for r in ww):.0f}bp，每 20 天 {sg(S['每 20 天']['market'])}）：short gamma 没调的那截净 delta 逆着刚走完的行情，大盘接着走就亏。个股部分在“收盘涨跌停不能成交”的约束下是赚的（例如每 20 天 {sg(S['每 20 天']['idio'])}）：每日对冲在涨跌停日同样调不了仓，少调仓的规则不再吃“涨跌停后接着走”的亏；不加这条约束时，这部分是亏的。",
    f"最终规则的 {sg(fin['dpnl'], 1)}bp 里，个股部分 {sg(fin['idio'], 1)}（几乎全在强收次日：{sg(fin['idio_strong'], 1)}）、手续费 {sg(fin['saved'], 1)}、市场部分 {sg(fin['market'], 1)}。它只在强收日留着净 delta，第二天个股往回走时赚，不押大盘方向。"]))

# ── 安慰剂 ──
add("placebo", page("增益是不是来自“强收”：两种安慰剂各抽 20 次", "c_placebo.png", 760, [
    f"<b>随机挪动</b>：把强收标记打乱到别的日子。20 次平均 {sum(PL['随机挪动']) / 20:+.1f}bp（{min(PL['随机挪动']):+.1f} ~ {max(PL['随机挪动']):+.1f}），一年 {PLT['随机挪动']:.0f} 笔交易，比最终规则（{PLT['最终规则']:.0f} 笔）多：挪到的日子方向常对不上，真正不调的日子少。",
    f"<b>匹配安慰剂</b>：天数、方向规则、成交额 / 涨跌停 / |涨跌| 条件都和最终规则一样，只是不要求收盘位置 > 0.8。交易 {PLT['匹配安慰剂']:.0f} 笔，和最终规则几乎一样；20 次平均 {sum(PL['匹配安慰剂']) / 20:+.1f}bp（{min(PL['匹配安慰剂']):+.1f} ~ {max(PL['匹配安慰剂']):+.1f}），每一次都远低于最终规则的 {sg(fin['dpnl'], 1)}。",
    f"所以同样少做这么多笔、同样只在“顺势那笔”上不做，不挑强收日只能赚到几 bp，甚至亏钱。2016 年是例外：匹配安慰剂 {plw[('匹配安慰剂', '2016')]:+.1f}，比最终规则（{plw[('最终规则', '2016')]:+.1f}）还高，那一年随便哪天顺势不追都有利；2020、2024 年匹配安慰剂亏得最多（{plw[('匹配安慰剂', '2020')]:+.1f}、{plw[('匹配安慰剂', '2024')]:+.1f}）。"]))

# ── 10–11. 逐年 ──
yrs = {r["rule"]: r for r in rows(FD / "years_dpnl.csv")}
fy = {w: f(yrs[FIN][w]) for w in W18}
add("years", page("逐年：每份合约比每日对冲多赚多少", "c_years.png", 760, [
    f"最终规则 2016–2025 年和近 1 年每个窗口都为正，2018 以后最少 {min(fy.values()):+.0f}、最多 {max(fy.values()):+.0f}bp；2016、2017 年（设计规则时没看过）是 {f(yrs[FIN]['2016']):+.0f}、{f(yrs[FIN]['2017']):+.0f}。",
    "WW 带宽和固定带宽（共 12 条）的正负随年份翻，每年为正的条数：" + "、".join(f"{'近1年' if w == 'last1y' else w} {bpos[w]}" for w in ['2016', '2017'] + W18) + "。逐年的正负主要随大盘部分翻（第 §attr§ 页）；平均下来大约就是省下的手续费（第 §same_risk§ 页），不是稳定的优势。",
    f"颜色到 ±40bp 封顶，格子里是实际数值。右边一列是 2018 以后 9 个窗口里为正的个数。"]))
tl = {r["rule"]: r for r in rows(FD / "years_cvar5.csv")}
ft = {w: f(tl[FIN][w]) for w in W18}
add("tail", page("逐年：最差 5% 合约（尾部）变好还是变差", "c_years_tail.png", 760, [
    f"最终规则 2018 以后 {sum(1 for v in ft.values() if v > 0)}/9 个窗口尾部更好，其中 {sum(1 for v in ft.values() if abs(v) < 2)} 个窗口几乎持平（变化不到 2bp），明显更好的是 {sum(1 for v in ft.values() if v >= 2)} 个；最差的一年 {min(ft.values()):+.1f}bp。2016、2017 年是 {f(tl[FIN]['2016']):+.0f}、{f(tl[FIN]['2017']):+.0f}。",
    f"调得很少的规则（每 k 天、部分调整 25–50%、固定带宽 10–20%）尾部几乎每年都更差，调得越少差得越多；WW 带宽和固定带宽 1–5% 的最差 5% 反而略好（平均 {min(f(S[r]['d_cvar5']) for r in WWR + ['固定带宽 1%', '固定带宽 2%', '固定带宽 3%', '固定带宽 5%']):+.0f} 到 {max(f(S[r]['d_cvar5']) for r in WWR + ['固定带宽 1%', '固定带宽 2%', '固定带宽 3%', '固定带宽 5%']):+.0f}bp）。",
    "颜色到 ±60bp 封顶。"]))

# ── 12. 分布 ──
add("dist", page("单份合约：分布和变好 / 变差的比例", "c_dist.png", 760, [
    f"最终规则：{pct(fin['share_pos'])} 的合约变好、{pct(fin['share_neg'])} 变差（其余的合约这一年规则没有动作，与每日对冲完全一样）；中间 50% 的合约在 {f(fin['p25']):+.0f} 到 {f(fin['p75']):+.0f}bp 之间，5%–95% 在 {f(fin['p5']):+.0f} 到 {f(fin['p95']):+.0f}bp 之间。",
    "其他规则变好 / 变差各占一半左右，分布的宽度随调仓变少迅速变大：单份合约上它们更像是在赌行情。",
    "所以推介时说“整本账每年更好”，不说“每份合约都更好”。"]))

# ── 13. 交易与逐日误差 ──
add("activity", page("交易量、留着的净 delta、逐日误差", "c_activity.png", 760, [
    f"左：交易越少，平均留着没对冲的净 delta 越多。最终规则一年 {f(fin['n_trades']):.0f} 笔（每日对冲 {f(dly['n_trades']):.0f} 笔），平均只留 {f(fin['avg_abs_nd']):.2f}% 名义本金。",
    f"右：Hull–White 的 Gain（逐日损益平方和比每日对冲少多少）。没有一条规则比每日对冲更稳，最终规则 {pct(fin['hw_gain'], 1)}，第一版 {pct(v1['hw_gain'], 1)}，固定带宽 1% {pct(S['固定带宽 1%']['hw_gain'], 1)}。",
    "这说明逐日看，最终规则的风险和每日对冲基本一样（略高一点点），多赚不是靠多承担逐日波动换来的。"]))

# ── 14. 整本账 ──
b = BK[FIN]
BD = [r for r in rows(FD.parent / "book_daily.csv") if r["sample"] == "711" and r["kind"] == "1 月起息" and r["window"] != "last1y"
      and "2024-09-20" <= r["date"][:10] <= "2024-10-15"]
oct24 = {k: sum(f(r[k]) - f(r[DLY]) for r in BD) for k in (FIN, "WW γ30", "部分调整 75%", "固定带宽 2%")}
dd_oct = [r for r in S if BK.get(r) and "2024-09-20" <= BK[r]["dd_end"] <= "2024-10-15"]
add("book", page("整本账：所有合约加在一起，逐日累计", "c_book.png", 760, [
    f"最终规则 2016–2025 年 {int(f(b['years_pos']))}/{int(f(b['n_years']))} 年为正，平均每年 {sg(b['per_year'], 1)}bp，最大回撤 {f(b['max_dd']):.1f}bp（谷底 {b['dd_end']}），约等于 {f(b['dd_over_year']):.1f} 年的平均增益。",
    f"增益和当年整本账损益（每日对冲）的相关（10 个年份）：最终规则 {f(b['corr_book']):+.2f}（去掉 2016 年 {f(b['corr_book_ex16']):+.2f}，按排名 {f(b['corr_book_rank']):+.2f}），基本不相关；第一版 {f(BK[V1]['corr_book']):+.2f}、WW γ1000 {f(BK['WW γ1000']['corr_book']):+.2f}、固定带宽 2% {f(BK['固定带宽 2%']['corr_book']):+.2f}（去掉 2016 年 {f(BK[V1]['corr_book_ex16']):+.2f} / {f(BK['WW γ1000']['corr_book_ex16']):+.2f} / {f(BK['固定带宽 2%']['corr_book_ex16']):+.2f}）：它们是每日对冲本身赚钱的年份多赚。",
    f"2024 年 9 月 20 日到 10 月 15 日（国庆前后急涨急跌）是 {len(dd_oct)} 条规则的最大回撤所在，包括全部 WW 带宽和部分调整：这几周 WW γ30 {oct24['WW γ30']:+.0f}bp、部分调整 75% {oct24['部分调整 75%']:+.0f}bp；最终规则 {oct24[FIN]:+.1f}bp，固定带宽 2% {oct24['固定带宽 2%']:+.1f}bp。"]))

# ── 15. 稳健性 ──
cases = [("711", "1 月起息", "711 只 · 1 月起息"), ("711", "7 月起息", "711 只 · 7 月起息"), ("另外249", "1 月起息", "另外 249 只 · 1 月起息")]
rb = []
for smp, kd, lab in cases:
    rs = {k[2]: v for k, v in RB.items() if k[0] == smp and k[1] == kd}
    nf = max((r for r in rs if r not in (FIN, DLY, PLA)), key=lambda r: f(rs[r]["dpnl"]))
    rb.append([lab, f"{sg(rs[FIN]['dpnl'], 1)}（{int(f(rs[FIN]['win_pos']))}/{int(f(rs[FIN]['n_win']))}）", sg(rs[FIN]["worst"], 1), sg(rs[FIN]["d_cvar5"]),
               f"{nf}：{sg(rs[nf]['dpnl'], 1)}（{int(f(rs[nf]['win_pos']))}/{int(f(rs[nf]['n_win']))}，最差窗口 {sg(rs[nf]['worst'])}，误差 {f(rs[nf]['err_ann']):.0f}）",
               sg(rs[PLA]["dpnl"], 1)])
s11 = S11[FIN]
add("robust", page("稳健性：换起息月、换一批股票", "c_robust.png", 760, [
    "三张图是同一种收益–风险前沿（横轴对冲误差），分别是 711 只 1 月起息、7 月起息和设计时没用过的另外 249 只。",
    f"三种情形下，误差和每日对冲差不多的规则里最终规则多赚最多；7 月起息和 249 只里，调得很少的规则平均更高（图中右上角）。把 2016、2017 也算上（11 个窗口），711 只 1 月起息平均 {sg(s11['dpnl'], 1)}bp，{int(f(s11['win_pos']))}/{int(f(s11['n_win']))} 个窗口为正。"],
    post=table(["情形", "最终规则多赚（为正窗口）", "最差窗口", "最差 5% 合约变化", "其余规则里多赚最多的", "安慰剂"], rb, text_cols=1)
    + f"<p class='note'>“其余规则里多赚最多的”在 7 月起息和 249 只里是调得很少的规则：平均为正，但对冲误差比每日对冲大三成以上、最差窗口亏得多。每 20 天在 711 只 1 月起息、249 只里分别是 {sg(S['每 20 天']['dpnl'])}、{sg(RB[('另外249', '1 月起息', '每 20 天')]['dpnl'])}；固定带宽 20% 在 711 只 1 月起息的 9 个窗口里 {sg(S['固定带宽 20%']['dpnl'], 1)}，含 2016–2017 的 11 个窗口里 {sg(S11['固定带宽 20%']['dpnl'])}（2016 年 {sg(yrs['固定带宽 20%']['2016'])}）。误差 = 对冲误差（年化 bp）。</p>"))

# ── 补充检验 ──
CK = FD.parent / "checks"
CIW = {(r["rule"], r["scope"]): r for r in rows(CK / "ci_windows.csv")}
CIB = {(r["rule"], r["block"]): r for r in rows(CK / "ci_book_bootstrap.csv")}
crit = []
for rname in S:
    if rname == DLY:
        continue
    r, c = S[rname], CIW[(rname, "9 个窗口")]
    ok = f(c["lo"]) > 0 and int(f(r["win_pos"])) >= 8 and f(r["d_cvar5"]) >= 0
    crit.append((f(r["dpnl"]), [rname, sg(r["dpnl"], 1), f"[{f(c['lo']):+.1f}, {f(c['hi']):+.1f}]", f"{int(f(r['win_pos']))}/9",
                                sg(r["d_cvar5"]), "通过" if ok else "—"]))
crit = [x for _, x in sorted(crit, key=lambda t: -t[0])][:9]
n_pass = sum(1 for rname in S if rname != DLY and f(CIW[(rname, "9 个窗口")]["lo"]) > 0 and int(f(S[rname]["win_pos"])) >= 8 and f(S[rname]["d_cvar5"]) >= 0)
PASS = sorted([r for r in S if r != DLY and f(CIW[(r, "9 个窗口")]["lo"]) > 0 and int(f(S[r]["win_pos"])) >= 8 and f(S[r]["d_cvar5"]) >= 0], key=lambda r: -f(S[r]["dpnl"]))
CI_ONLY = sorted([r for r in S if r != DLY and r not in PASS and f(CIW[(r, "9 个窗口")]["lo"]) > 0], key=lambda r: -f(S[r]["dpnl"]))
c8, b20, b60 = CIW[(FIN, "8 个窗口（去掉近 1 年）")], CIB[(FIN, "20")], CIB[(FIN, "60")]
add("check_crit", f"""
<h2>补充检验 · 主评价标准与置信区间</h2>
<p class="sub">事先写明"比每日对冲好"的三条，同时满足才算：① 配对多赚为正，按窗口算的 95% 区间不含 0；② 9 个窗口里至少 8 个为正；③ 最差 5% 合约不变差。其余尺子只作描述。</p>
{table(["规则（按多赚排序，前 9 条）", "多赚（bp/年）", "95% 区间（9 个窗口，t 分布）", "为正窗口", "最差 5% 合约变化", "三条都满足"], crit, text_cols=1)}
<ul>
<li>三条都满足的有 {n_pass} 条：{'、'.join(SHORTN(r) + '（' + sg(S[r]['dpnl'], 1) + 'bp，' + str(int(f(S[r]['win_pos']))) + '/9，最差 5% ' + sg(S[r]['d_cvar5']) + '）' for r in PASS)}。{('区间不含 0、但没满足另外两条的：' + '、'.join(SHORTN(r) + '（' + str(int(f(S[r]['win_pos']))) + '/9，最差 5% ' + sg(S[r]['d_cvar5']) + '）' for r in CI_ONLY) + '。') if CI_ONLY else ''}其余规则的区间都含 0。</li>
<li>同一年里的合约高度相关（同一段行情），所以把每个窗口当成一个观测，而不是把 6399 份合约当独立样本。去掉与 2025 年重叠的近 1 年，8 个窗口是 {sg(c8['mean'], 1)}，区间 [{f(c8['lo']):+.1f}, {f(c8['hi']):+.1f}]。</li>
<li>换一种做法：整本账逐日损益（2018–2025）分块 bootstrap，块长 20 / 60 个交易日，每年 {sg(b20['mean'], 1)}bp，区间 [{f(b20['lo']):+.1f}, {f(b20['hi']):+.1f}] / [{f(b60['lo']):+.1f}, {f(b60['hi']):+.1f}]，1 万次里没有一次 ≤ 0。</li>
</ul>
<p class="note">脚本 src/call_check_ci.py。</p>
""")

SPS = {(r["scope"], r["mean_block"]): r for r in rows(CK / "spa_summary.csv")}
SPT = {(r["rule"], r["mean_block"]): r for r in rows(CK / "spa_rules_test.csv")}
SPR = rows(CK / "spa_rules.csv")
GRP = {r["rule"]: r["group"] for r in SPR}
NGRP = {g: sum(1 for r in SPR if r["group"] == g) for g in "ABCDEF"}
NALL = sum(NGRP.values())
ALL_ = f"全部 {NALL} 条"
rej = lambda b, g: sum(1 for (nm, bb), r in SPT.items() if bb == b and GRP[nm] == g and r["stepm"] == "True")
SCOPES = [(ALL_, ALL_), ("只含 call_compare 22 条", "只含本报告的 22 条"), ("只含不加强收条件的规则", "只含不加强收条件的 26 条")]
pfmt = lambda p: "< 0.001" if f(p) < 0.001 else f"{f(p):.3f}"
spt_ = [[lab] + [f"{SPS[(sc, b)]['best'].replace('阈值 ', '')}（t {f(SPS[(sc, b)]['best_t']):.1f}）；p {'&lt; 0.001' if f(SPS[(sc, b)]['p_c']) < 0.001 else '= ' + pfmt(SPS[(sc, b)]['p_c'])}；StepM {int(f(SPS[(sc, b)]['n_stepm']))} 条"
                for b in ("5", "20", "60")] for sc, lab in SCOPES]
GRID_BEST = max((r for r in SPR if r["group"] == "C"), key=lambda r: f(r["dpnl"]))
add("check_spa", f"""
<h2>补充检验 · 试过这么多规则，挑出来的是不是运气（SPA / StepM）</h2>
<p class="sub">在同一份数据上试了很多规则再挑最好的，最好的那条会因为运气看起来更好。文献的做法是把试过的规则全放进来一起检验：Hansen (2005) 的 SPA 检验"最好的那条是否真的比每日对冲好"，Romano–Wolf (2005) 的 StepM 逐步找出所有显著更好的规则（族错误率 5%）。单位是每天所有合约"规则 − 每日对冲"的平均（2018-01 至 2026-10，{SPS[(ALL_, '20')]['n_days']} 个交易日），按整日做平稳 bootstrap 4000 次，平均块长 5 / 20 / 60 天。</p>
<p class="sub">规则全集 {NALL} 条：本报告的 {NGRP['A']} 条（不含安慰剂）；条带 + 上限、条带 + 强收条件 {NGRP['B']} 条；强收阈值网格 {NGRP['C']} 条（收盘位置 0.6 / 0.7 / 0.8 / 0.9 × 成交额 0.5 / 1 / 2 亿 × |涨跌| ≤ 1.5 / 2 / 3σ 或不限）；规则变体 {NGRP['D']} 条（顺势那笔做 25 / 50%、各种上限、只用一侧）；宏观条件 {NGRP['E']} 条；新因子第二轮 {NGRP['F']} 条（+ 近期涨跌停）。</p>
{table(["检验的规则集合", "块长 5 天", "块长 20 天", "块长 60 天"], spt_, text_cols=4, cls="small")}
<ul>
<li><b>算上挑选的代价，强收这一类规则仍然显著。</b>{NALL} 条一起检验，SPA 的 p 值在三种块长下都 &lt; 0.001（4000 次里没有一次达到）。StepM 认定显著更好的有 {int(f(SPS[(ALL_, '5')]['n_stepm']))} 条，全部带强收条件：阈值网格 {rej('5', 'C')}/{NGRP['C']}、变体 {rej('5', 'D')}/{NGRP['D']}、宏观 {rej('5', 'E')}/{NGRP['E']}、新因子 {rej('5', 'F')}/{NGRP['F']}、条带 + 强收条件 {rej('5', 'B')}/6，本报告的 22 条里只有最终规则（t = {f(SPT[(FIN, '5')]['t']):.1f}，第一步临界值 {f(SPS[(ALL_, '5')]['crit_step1']):.2f}）。</li>
<li><b>效应不卡在某一组阈值上</b>：阈值网格 47 条全部显著。放宽阈值平均更高（{GRID_BEST['rule'].replace('阈值 ', '')} {sg(GRID_BEST['dpnl'], 1)}bp），但不据此改规则：在同一份数据上再挑一次，就又是一次挑选。</li>
<li><b>不加强收条件的规则没有一条站得住</b>：只检验这 26 条时，SPA 的 p 值是 {pfmt(SPS[('只含不加强收条件的规则', '5')]['p_c'])} / {pfmt(SPS[('只含不加强收条件的规则', '20')]['p_c'])} / {pfmt(SPS[('只含不加强收条件的规则', '60')]['p_c'])}（块长 5 / 20 / 60），StepM 在块长 5、20 时 0 条。块长越长 t 越大（逐日差略有负自相关），所以块长 5 是保守的那个；Newey–West t 与 bootstrap 一致（最终规则 4.3–5.1）。</li>
<li><b>这个检验回答不了"以后还有没有"</b>：它只看 2018 以后，假设这段时间里效应不变。效应在 2016–2017 年和 2024 年都不显著（第 §check_size§ 页），这一点 SPA 修正不了。更早研究里试过的合约年龄、vega / theta、北向资金、成交量过滤等没有放进来；SPA 的性质是加入更差的规则几乎不改变结论。</li>
</ul>
<p class="note">脚本 src/call_spa.py（build 逐日序列，test 检验）；A–E 组的逐份合约总和与 call_compare、macro_rules 完全一致（差 &lt; 1e-12 bp）。p 值用的是 SPA_c；SPA_l、SPA_u 在全部规则和只含 22 条时同样 &lt; 0.001。</p>
""")

SZB = [r for r in rows(CK / "size_event_bins.csv") if r["period"] == "2018 以后"]
SZR = {(r["period"], r["spec"]): r for r in rows(CK / "size_event_reg.csv")}
SZY = rows(CK / "size_event_years.csv")
SZD = rows(CK / "size_placebo_draws.csv")
SZW = rows(CK / "size_placebo_windows.csv")
spl = [f(r["dpnl"]) for r in SZD if r["kind"] == "涨跌幅匹配安慰剂"]
spm = sum(f(r["matched"]) for r in SZD if r["kind"] == "涨跌幅匹配安慰剂") / len(spl)
sps = sum(f(r["strong"]) for r in SZD if r["kind"] == "涨跌幅匹配安慰剂") / len(spl)
spw = {}
for r in SZW:
    if r["kind"] == "涨跌幅匹配安慰剂":
        spw.setdefault(r["window"], []).append(f(r["dpnl"]))
hi_bins = [f(r["xrev_bp"]) for r in SZB if r["albin"] == ">0.8"]
r1, r2, r3 = SZR[("2018 以后", "只控制年份")], SZR[("2018 以后", "控制涨跌幅档 + 年份")], SZR[("2016–2017", "控制涨跌幅档 + 年份")]
sig_years = [r["year"] for r in SZY if f(r["t"]) > 2]
add("check_size", page("补充检验 · 是收盘位置，还是“涨得多就回调”", "c_check_size.png", 760, [
    f"疑问：收盘位置 > 0.8 的日子当天平均涨跌更大（243 vs 150bp），而涨跌越大第二天越容易回调本身是已知效应。左图把满足其余条件的日子按当天 |涨跌|/σ 分 4 档：每一档里收盘位置越极端，第二天回调越多；> 0.8 那一组在各档都是 {min(hi_bins):+.0f} 到 {max(hi_bins):+.0f}bp，和涨跌幅几乎无关。0.6–0.8 那一组也有一点，0.8 不是断崖。",
    f"回归（按日聚类标准误）：收盘位置 > 0.8 的系数只控制年份时 {f(r1['coef_hi_bp']):+.1f}bp（t = {f(r1['t']):.1f}），再控制涨跌幅档后 {f(r2['coef_hi_bp']):+.1f}bp（t = {f(r2['t']):.1f}）。右图逐年：t > 2 的只有 {sig_years[0]}–{sig_years[-1]} 年；2016–2017 年合起来 {f(r3['coef_hi_bp']):+.1f}（t = {f(r3['t']):.1f}），2024 年为 {f([r for r in SZY if r['year'] == '2024'][0]['ctrl_coef_bp']):+.1f}。",
    f"规则层面的<b>涨跌幅匹配安慰剂</b>：强收日换成同样多、|涨跌| 档逐档匹配的随机日子，20 次平均 {sum(spl) / len(spl):+.1f}bp（{min(spl):+.1f} ~ {max(spl):+.1f}），最终规则 {sg(fin['dpnl'], 1)}（高涨跌幅档可抽的日子不够，平均匹配上 {spm:.0f} / {sps:.0f} 天）。2016、2017 年安慰剂是 {sum(spw['2016']) / 20:+.1f}、{sum(spw['2017']) / 20:+.1f}。脚本 src/call_check_size.py。"]))

SIM = {r["rule"]: r for r in rows(CK / "sim_summary.csv")}
_sd = [f(r["strong_days"]) for r in rows(CK / "sim_contracts.csv") if r["rule"] == DLY]
SIM_STRONG = sum(_sd) / len(_sd)
sim_show = ["每 2 天", "每 5 天", "每 20 天", "固定带宽 2%", "固定带宽 5%", "固定带宽 20%", "WW γ3", "WW γ30", "WW γ1000", "部分调整 50%", V1, FIN]
simt = [[("第一版" if n == V1 else n), sg(SIM[n]["dpnl"], 1), sg(SIM[n]["saved"], 1), sg(SIM[n]["exposure"], 1), f"{f(SIM[n]['exposure_t']):+.1f}",
         f"{f(SIM[n]['err_ann']):.0f}", sg(S[n]["dpnl"], 1), sg(f(S[n]["market"]) + f(S[n]["idio"]), 1)] for n in sim_show]
add("check_sim", f"""
<h2>补充检验 · 用模拟的随机游走价格跑同一个引擎</h2>
<p class="sub">6399 条几何布朗运动路径（σ 在 30–60% 均匀抽，每天 48 个日内步取最高 / 最低 / 收盘），定价、对冲、手续费、期权费利息与真实回测完全一样；收盘位置条件只保留"> 0.8 且 |涨跌| ≤ 2σ"。理论预期：价格没有自相关时，少调仓的规则多赚 ≈ 省下的手续费，留着的净 delta 平均不赚不亏。</p>
{table(["规则", "模拟：多赚", "模拟：省手续费", "模拟：敞口损益", "敞口的 t 值", "模拟：对冲误差", "真实：多赚", "真实：敞口损益"], simt, text_cols=1, cls="small")}
<ul>
<li><b>引擎复现了理论</b>：模拟里每一条少调仓的规则都是"多赚 ≈ 省下的手续费"，敞口损益都在 0 附近（|t| &lt; 1.5）；"手续费–对冲误差"前沿上 WW 带宽最省。每日对冲平均 {f(SIM[DLY]['mean_pnl']):.0f}bp，手续费 {f(SIM[DLY]['cost']):.1f}bp，和 Leland 公式的粗算（约 22bp）一致。</li>
<li><b>最终规则在模拟里只多赚省下的手续费</b>（{sg(SIM[FIN]['dpnl'], 1)}，敞口 {sg(SIM[FIN]['exposure'], 1)}）。真实数据上的 {sg(fin['dpnl'], 1)} 里，敞口部分 {sg(f(fin['market']) + f(fin['idio']), 1)}：这份增益不是引擎造出来的，来自真实价格的性质。</li>
<li>真实数据上，少调仓规则的敞口在大盘部分亏、个股部分赚（收盘涨跌停不能成交时），模拟里都是 0：这些都来自真实价格（第 §attr§ 页）。</li>
</ul>
<p class="note">模拟里收盘位置 > 0.8 的日子更多（一年约 {SIM_STRONG:.0f} 天，真实 {f(CAP['strong']):.1f} 天），所以最终规则省的手续费也更多。脚本 src/call_check_sim.py。</p>
""")

VS = {r["variant"]: r for r in rows(CK / "variants_summary.csv") if r["period"] == "2018 以后"}
vb = f(VS[FIN]["dpnl"])
disc = {s_: 1 - f(VS[f"判断误差 {s_}σ"]["dpnl"]) / vb for s_ in ("0.1", "0.2", "0.3", "0.5")}
up, dn = VS["只用上涨那侧"], VS["只用下跌那侧"]
add("check_exec", page("补充检验 · 判断误差、上涨 / 下跌两侧、规则变体", "c_check_exec.png", 760, [
    f"<b>判断误差</b>：实盘要在收盘前几分钟判断。用“判断价 = 收盘价 × exp(ε)”模拟，ε 的标准差取日波动的 0.1 / 0.2 / 0.3 / 0.5 倍，收盘位置和 2σ 条件按判断价重算，成交仍按收盘价，每档抽 5 次。增益分别打折 {disc['0.1']:.0%} / {disc['0.2']:.0%} / {disc['0.3']:.0%} / {disc['0.5']:.0%}，每档都 9/9 个窗口为正。收盘前约 3 分钟大致对应 0.1–0.2 倍。这个模型是随机误差，没有反映收盘集合竞价本身的那一下价格压力；如果回调的正是那一部分，实盘打折会更多。",
    f"<b>两侧</b>：只在“跌且收在低点”的日子不调 {sg(dn['dpnl'], 1)}（{int(f(dn['win_pos']))}/9，最差 1% {sg(dn['d_cvar1'], 1)}），只在“涨且收在高点”的日子不调 {sg(up['dpnl'], 1)}（{int(f(up['win_pos']))}/9，最差 1% {sg(up['d_cvar1'], 1)}）。按事件算上涨一侧回调更强，但对冲损益上下跌一侧贡献更大、尾部更好（事件更多、跌后更接近 gamma 最大的位置，原因未单独验证）。两侧都用均值最高。",
    f"<b>变体</b>：顺势那笔做 25% / 50% 只有 {sg(VS['顺势那笔做 25%']['dpnl'], 1)} / {sg(VS['顺势那笔做 50%']['dpnl'], 1)}，完全不做最好；上限 3% / 8% / 不设分别 {sg(VS['上限 3%']['dpnl'], 1)} / {sg(VS['上限 8%']['dpnl'], 1)} / {sg(VS['不设上限']['dpnl'], 1)}，最差 1% 从 {sg(VS['上限 3%']['d_cvar1'], 1)} 变到 {sg(VS['不设上限']['d_cvar1'], 1)}，5% 不在断崖上；上限按 vol 缩放 {sg(VS['上限按 vol 缩放']['dpnl'], 1)}，差别不大。都没有据此改规则。脚本 src/call_check_variants.py。"]))

# ── 16. 局限与口径 ──
add("limits", f"""
<h2>要如实说的地方</h2>
<ul>
<li><b>信号用的是收盘价本身</b>：强收日要用当天的收盘、最高、最低价判断，再按同一个收盘价成交。实盘要在收盘前几分钟按当时的价格判断。按随机误差模拟，增益打折 {disc['0.1']:.0%}–{disc['0.5']:.0%}（第 §check_exec§ 页）；如果回调的正是收盘集合竞价推出来的那部分，实盘看不到，打折会更多。</li>
<li><b>不是每一把尺子都赢</b>：最终规则的对冲误差比每日对冲多 {pct(err_rel)}，逐日 Gain {pct(fin['hw_gain'], 1)}；手续费只比每日对冲少 {f(fin['saved']):.1f}bp。最差 1% 合约 {sg(fin['d_cvar1'], 1)}bp。它赢在稳定（9/9 个窗口、区间不含 0）、尾部 5%、亏损一侧和整本账；平均多赚不是最高。</li>
<li><b>{pct(fin['share_neg'])} 的合约变差</b>；整本账最大回撤 {f(b['max_dd']):.1f}bp（2024 年 2 月）。</li>
<li><b>强收条件的几个阈值（收盘位置 0.8、成交额 1 亿、|涨跌| ≤ 2σ）都是在这批数据上研究出来的</b>，成交额门槛 1 亿是看了结果后定的；推介材料第 10 页里附近的取值也有效，但不是事先定的。</li>
<li><b>效应在变弱</b>：控制涨跌幅后，收盘位置的次日回调只在 {sig_years[0]}–{sig_years[-1]} 年显著，2024 年约为 0，2016–2017 年也不显著（第 §check_size§ 页）。规则在这些年份仍为正，但不能指望以后每年都有 2018–2023 年的幅度。</li>
<li><b>确定性等价、标准差、最差 5% 都按“单份合约”算</b>（合约之间的离散）。一整本账里个股部分会互相抵消，对持有整本账的人来说，用 γ 算出来的风险是高估的；整本账的风险看第 §book§ 页。</li>
<li><b>窗口不是完全独立的</b>：近 1 年与 2025 年窗口重叠两个月，“9/9”“11/11”里有这一段重复。</li>
<li><b>调得很少的规则平均比最终规则还高</b>（{'、'.join(SHORTN(r) + ' ' + sg(S[r]['dpnl']) for r in big_mean)}，第 1、§robust§ 页），但区间含 0，对冲误差、尾部和最差窗口都差得多，不能当成更好的规则。</li>
<li><b>收盘涨跌停不能成交</b>（带教 2026-11-01）让每日对冲平均多亏约 100bp，也让少调仓的规则从少赚变成多赚；结论对连续涨跌停的处理很敏感。</li>
<li>只比了这一种合约（1 年期平值 call，卖方）和这些规则族；每类规则只取了几个参数，前沿是这些点连起来的，不是每一类的最优。</li>
</ul>
<h2>口径</h2>
<ul class="note">
<li>定价：BS 解析解，只有 vol 每日更新（HV20 / 60 / 120 / 250 按 0.15 / 0.25 / 0.30 / 0.30 加权），r = 2%；期权费按模型价收，不加价。每年 1 月（或 7 月）起息，窗口内一直有仓位。价格用前复权（个股分红调整期初价格）；每份合约名义 300 万元，对冲股数按手（100 股）取整；收盘涨停买不进、收盘跌停卖不出（按不复权价精确判断涨跌停价），其余按可以交易。</li>
<li>资金：股票仓位付 r = 2% 的资金成本，收进来的期权费记 r = 2% 的利息（每天 r × 前一天收盘的期权价值）。期权费利息对同一份合约的所有规则都一样，只影响损益的绝对水平（每日对冲平均约 {sg(PI)}bp/年），不影响规则之间的差。</li>
<li>2018 以后 = 2018–2025 和近 1 年（2025-10-30 至 2026-10-30，与 2025 年窗口重叠两个月）共 9 个窗口；7 月起息 7 个窗口；另外 249 只 8 个窗口。2016、2017 年分别有 568、650 只股票（另一些当时行情不够），2016 年从 2 月开始。</li>
<li>市场部分 = 净 delta × 涨跌里“当年 beta × 711 只等权收益”那一部分，其余是个股部分。归因各项加起来等于总差（误差 &lt; 1e-7 bp）。</li>
<li>24 条规则的比较里，安慰剂（随机挪动）只挪了一次（推介材料里是两次的平均），所以数字和推介材料略有不同（{sg(pla['dpnl'], 1)} vs −1.0）；第 §placebo§ 页两种安慰剂各抽 20 次（src/call_placebo.py）。</li>
<li>脚本：src/call_compare.py（24 条规则）、src/call_placebo.py、src/call_check_*.py、report/卖出call_对冲规则对比.ipynb（图）、report/build_call_pdf.py。</li>
</ul>
""")

PAGE_NO = {k: i + 1 for i, k in enumerate(KEYS)}
for i, html in enumerate(sections):
    for k, v in PAGE_NO.items():
        html = html.replace(f"§{k}§", str(v))
    assert "§" not in html, html[:80]
    sections[i] = html
arch = pymupdf.Archive(str(FD))
arch.add("/System/Library/Fonts")
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -38)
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
doc = pymupdf.open(str(OUTFILE))
font = pymupdf.Font(fontfile="/System/Library/Fonts/Hiragino Sans GB.ttc")
for i, pg in enumerate(doc):
    pg.wrap_contents()
    tw = pymupdf.TextWriter(pg.rect)
    tw.append((36, PAGE.height - 16), "711 只深市个股 · 卖出 1 年期平值 call · 只算手续费 · 每天收盘按收盘价对冲 · 卖方视角", font=font, fontsize=8)
    tw.append((PAGE.width - 60, PAGE.height - 16), f"{i + 1} / {len(doc)}", font=font, fontsize=8)
    tw.write_text(pg, color=(0.36, 0.42, 0.48))
n_pages = len(doc)
doc.subset_fonts()                                   # 只嵌入用到的字，否则每页带整套中文字体
tmp = OUTFILE.with_suffix(".tmp.pdf")
doc.save(str(tmp), garbage=4, deflate=True)
doc.close()
tmp.replace(OUTFILE)
print(OUTFILE, n_pages, "页", "（每节一页）" if n_pages == len(sections) else f"！有 {n_pages - len(sections)} 节溢出，页码引用会错")
