"""给带教的一页总结（2026-11-01）。数字全部从三份报告的结果文件读取：
卖出 call 对比（outputs/stocks/grid711/call_compare/）、T+几（.../tplus/）、宏观条件（.../macro/）。

python -m report.build_onepage_pdf   （需要 PyMuPDF）
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "stocks" / "grid711"
OUTFILE = ROOT / "report" / "exports" / "一页总结_给带教.pdf"


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=1):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


S = {r["rule"]: r for r in rows(G / "call_compare" / "figs" / "summary.csv") if r["sample"] == "711" and r["kind"] == "1 月起息"}
CI = {r["rule"]: r for r in rows(G / "call_compare" / "checks" / "ci_windows.csv") if r["scope"] == "9 个窗口"}
BC = {(r["band"], r["version"]): r for r in rows(G / "call_compare" / "checks" / "band_combo_summary.csv") if r["sample"] == "711" and r["kind"] == "1 月起息"}
MR = {(r["sample"], r["kind"], r["structure"], r["variant"]): r for r in rows(G / "macro" / "rules_summary.csv")}
EK = {(r["structure"], int(r["k"])): r for r in rows(G / "tplus" / "everyk_summary.csv")}
TOL = rows(G / "tplus" / "skip_tolerance.csv")
WWHI = [r for r in rows(G / "call_compare" / "checks" / "same_risk.csv") if r["rule"] in ("WW γ100", "WW γ300", "WW γ1000")]
wwr = lambda k: (min(f(r[k]) for r in WWHI), max(f(r[k]) for r in WWHI))
CASES = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]


def tol(st, gs):
    r = [x for x in TOL if x["grouping"] == "全部" and x["st"] == st and x["gs"] == gs][0]
    return f"{int(f(r['天数_B25']))}（最差年份 {int(f(r['最差年份_B25']))}）"


fin, dly = S["最终规则"], S["每日对冲"]


def crow(name, r, lo, hi, note):
    return [name, sg(r["dpnl"]), f"[{f(lo):+.1f}, {f(hi):+.1f}]", f"{int(f(r['win_pos']))}/9", sg(r["d_cvar5"], 0), f"{f(r['n_trades']):.0f}", note]


call_rows = [
    ["每日对冲（基准）", f"平均 {f(dly['mean']):.0f}", "", "", "", f"{f(dly['n_trades']):.0f}", "期权费按模型价、无波动率溢价；连续涨停补不上 delta"],
    crow("<b>最终规则</b>：每日对冲，收盘位置 &gt; 0.8 时顺势那笔不追（守 5%）", fin, CI["最终规则"]["lo"], CI["最终规则"]["hi"], "最稳；7 月起息 / 另外 249 只同样成立"),
    crow("固定带宽 1% + 同一强收条件", BC[("固定带宽 1%", "条带 + 强收条件")], BC[("固定带宽 1%", "条带 + 强收条件")]["lo"], BC[("固定带宽 1%", "条带 + 强收条件")]["hi"], "与最终规则相同，交易少约 4 成"),
    crow("固定带宽 2% + 同一强收条件", BC[("固定带宽 2%", "条带 + 强收条件")], BC[("固定带宽 2%", "条带 + 强收条件")]["lo"], BC[("固定带宽 2%", "条带 + 强收条件")]["hi"], "略低一点，交易少约 6 成"),
    crow("部分调整 75%（每天调掉缺口的 75%）", S["部分调整 75%"], CI["部分调整 75%"]["lo"], CI["部分调整 75%"]["hi"], "也满足主评价标准，但只有一半的增益"),
    crow("WW 带宽 γ30（不加条件）", S["WW γ30"], CI["WW γ30"]["lo"], CI["WW γ30"]["hi"], "平均为正、尾部略好，但逐年不稳"),
    crow("固定带宽 20%（调得很少）", S["固定带宽 20%"], CI["固定带宽 20%"]["lo"], CI["固定带宽 20%"]["hi"], "平均最高但区间含 0、尾部差，是在赌行情"),
]
wave = [MR[(a, b, "call", "+ 行业涨跌停潮")] for a, b in CASES]
sbf = [MR[(a, b, "snowball", "最终规则")] for a, b in CASES]
sbl = [MR[(a, b, "snowball", "+ 所有非系统性涨跌停")] for a, b in CASES]
cmin = min(f(EK[("call", k)]["dpnl"]) for k in range(2, 8))
cmax = max(f(EK[("call", k)]["dpnl"]) for k in range(2, 8))
smin = min(f(EK[("snowball", k)]["dpnl"]) for k in range(2, 8))
smax = max(f(EK[("snowball", k)]["dpnl"]) for k in range(2, 8))
st5 = [abs(f(EK[("snowball", k)]["d_cvar5"])) for k in range(2, 8)]

CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 9.2px; color: #1b2a3a; line-height: 1.42;}
h1 {font-size: 17px; font-weight: bold; margin: 0 0 2px 0;}
h3 {font-size: 10.5px; font-weight: bold; margin: 5px 0 2px 0; color: #1b2a3a;}
p {margin: 0 0 3px 0;}
.sub {color: #52514e; font-size: 8.4px; margin-bottom: 4px;}
ul {margin: 0 0 2px 0; padding-left: 12px;}
li {margin-bottom: 1.5px;}
table {border-collapse: collapse; margin: 2px 0 3px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 8.2px; padding: 1.5px 5px;}
td {font-size: 8.2px; padding: 1px 5px; border-bottom: 0.5px solid #d5dce3;}
td.n {text-align: right;}
.ask {background-color: #eef4fb; padding: 3px 6px; margin-top: 3px;}
"""


def table(head, body, text_cols=1):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for r in body:
        out.append("<tr>" + "".join(f'<td class="n">{c}</td>' if 0 < j < len(r) - 1 and j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r)) + "</tr>")
    return f'<table><tr>{h}</tr>{"".join(out)}</table>'


html = f"""
<h1>个股场外期权的对冲规则：一页总结</h1>
<p class="sub">
样本：711 只深市个股，另 249 只、7 月起息作检验。合约：卖出 1 年期平值 call（short γ）、卖出雪球（KI 75% 每日观察、KO 100% 每月观察，大部分时间 long γ）。<br/>
交易：每天收盘按收盘价对冲；只算手续费（买入万 2、卖出万 7）；前复权（分红调整期初价格）；每份合约 300 万元，按手取整；收盘涨停买不进、跌停卖不出。<br/>
指标：比每日对冲每年多赚（bp 名义本金），2018–2025 和近 1 年共 9 个窗口的平均。
</p>
<h3>1. 卖出 call：每日对冲为主，只在“收盘价被推过头”的那一天不追</h3>
{table(["规则", "多赚", "95% 区间", "为正窗口", "最差 5% 合约", "交易笔数/年", "说明"], call_rows, text_cols=1)}
<ul>
<li><b>钱从哪来</b>：收盘位置 &gt; 0.8（收在当天振幅的极端）的股票，第二天个股部分平均往回走约 0.04σ，控制涨跌幅后仍成立（t ≈ 8）。不追那一笔正好吃到这点回吐；安慰剂、随机游走模拟都没有；试过的 95 条规则一起做多重检验（SPA）仍显著。这一效应只在 2018–2023 年显著，2016–2017 年和 2024 年都没有。</li>
<li><b>只用条带，同风险下只多赚几 bp</b>：不增加风险的 WW γ100–1000 多赚 {wwr('dpnl')[0]:+.0f} 到 {wwr('dpnl')[1]:+.0f}bp，约等于省下的手续费（大盘部分为负、个股部分为正，相互抵消），区间含 0；调得更少的平均更高，但风险也更大。条带加强收条件与最终规则差不多，只是交易少。</li>
</ul>
<h3>2. 卖出雪球：WW γ30 + 5% 上限，强收日把逆势那笔调到目标</h3>
<ul>
<li><b>雪球最终规则</b>：比每日对冲多赚 {sg(sbf[0]['dpnl'])}（{int(f(sbf[0]['win_pos']))}/9 个窗口为正；7 月起息 {sg(sbf[1]['dpnl'])}，另外 249 只 {sg(sbf[2]['dpnl'])}）。</li>
<li><b>再加“涨跌停日推迟”</b>（本股收盘涨跌停、非全市场性的，留着不调、守 5% 上限）：比雪球最终规则再多 {' / '.join(sg(x['vs_final']) for x in sbl)}bp，三种设定下区间都不含 0，尾部不变。这是目前最稳的一条补充。</li>
</ul>
<h3>3. 带教参考思路 1（T+1…T+7）与宏观条件</h3>
<ul>
<li><b>走势</b>：涨跌停之后接着走（t+1 +0.6σ，持续到 t+7）；大涨大跌、收盘位置 &gt; 0.8 之后往回走；其他日子没有规律。整天不调几乎不省手续费，只换来敞口，风险按 √h 增大。</li>
<li><b>容忍天数</b>（单次不调的 5% 分位亏损 ≤ 25bp）：卖出 call {tol('call', 'short γ')} 天，卖出雪球 long γ 时 {tol('snowball', 'long γ')} 天。gamma 越小越能等，涨跌停日都是 0 天。</li>
<li><b>每 k 天对冲</b>：卖出 call 随 k 忽正忽负（{cmin:+.0f} 到 {cmax:+.0f}）、尾部差。卖出雪球多赚 {smin:+.0f} 到 {smax:+.0f}，但最差 5% 合约每年多亏 {min(st5):.0f}–{max(st5):.0f}bp。</li>
<li><b>宏观</b>：只有“同行业 ≥ 10% 同向涨跌停、本股没有涨跌停”的日子有用（call 也不追：比最终规则再多 {' / '.join(sg(x['vs_final']) for x in wave)}bp，两种设定区间不含 0）。市场波动、成交、融资、北向（2024-08 后无数据）、大盘趋势、龙虎榜、公告都没有稳定作用。</li>
</ul>
<div class="ask"><b>需要您拍板的三件事</b>
<ul>
<li>卖出 call 想少下单的话，用“固定带宽 1–2% + 强收条件”替代最终规则？两者损益、尾部几乎一样，交易少 4–6 成。</li>
<li>“行业涨跌停潮日也不追”（call）和“涨跌停日推迟”（雪球）要不要加进最终规则？前者每年 +3 到 +5bp、日子少；后者 +9bp、稳健。</li>
<li>最大的风险不在对冲规则：连续涨停时补不上 delta（每日对冲平均因此多亏约 100bp），以及波动率变化（几百 bp）。这两样要靠定价（波动率溢价）或风控（限额、对冲工具）来管，是否要往这个方向做？</li>
</ul></div>
<p class="sub">详细报告：卖出 call 对比（30 页）、T+几（11 页）、宏观条件（8 页）。局限：强收用当天收盘价判断，实盘提前几分钟判断会打折（模拟 5–29%）；阈值在这批数据上定；只算手续费。</p>
"""

arch = pymupdf.Archive(str(ROOT / "report"))
arch.add("/System/Library/Fonts")
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (30, 24, -30, -26)
writer = pymupdf.DocumentWriter(str(OUTFILE))
story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
more, n = 1, 0
while more:
    dev = writer.begin_page(PAGE)
    more, _ = story.place(WHERE)
    story.draw(dev)
    writer.end_page()
    n += 1
writer.close()
doc = pymupdf.open(str(OUTFILE))
doc.subset_fonts()
tmp = OUTFILE.with_suffix(".tmp.pdf")
doc.save(str(tmp), garbage=4, deflate=True)
doc.close()
tmp.replace(OUTFILE)
print(OUTFILE, n, "页")
