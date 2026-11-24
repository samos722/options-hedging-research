"""T+几：最多能容忍几天不对冲（带教参考思路 1）。数字全部从 outputs/stocks/grid711/tplus/ 下的结果文件读取。

先跑 python -m src.tplus_stats、python -m src.tplus_skip、python -m src.tplus_everyk、python -m src.tplus_sim，
再从头运行 report/T+几_容忍天数.ipynb（画图，最后一格调用本脚本；需要 PyMuPDF）。
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "stocks" / "grid711" / "tplus"
FD = D / "figs"
OUTFILE = ROOT / "report" / "exports" / "T+几_容忍天数.pdf"


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=0):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


OV = {(r["period"], r["cat"], int(r["h"])): r for r in rows(D / "tplus_overall.csv")}
TL = {int(r["h"]): r for r in rows(D / "tplus_tails.csv") if r["period"] == "2018 以后"}
VRS = {int(r["year"]): r for r in rows(D / "tplus_vr_years.csv")}
VRM = {int(r["year"]): r for r in rows(D / "tplus_vr_market.csv")}
EV = rows(D / "skip_events.csv")
TOL = rows(D / "skip_tolerance.csv")
EK = {(r["structure"], int(r["k"])): r for r in rows(D / "everyk_summary.csv")}
EKW = {(r["structure"], int(r["k"]), r["window"]): r for r in rows(D / "everyk_windows.csv")}
SIM = {(r["structure"], int(r["k"])): r for r in rows(D / "sim_everyk_summary.csv")}
P18 = "2018 以后"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
WALL = ["2016", "2017"] + W18


def ov(cat, h, col="cont_sigma", per=P18):
    return f(OV[(per, cat, h)][col])


def ev(st, gs, h, grouping="全部", col="mean", **kw):
    for r in EV:
        if r["period"] == P18 and r["grouping"] == grouping and r["st"] == st and r["gs"] == gs and int(r["h"]) == h and \
                all(r.get(k) == v for k, v in kw.items()):
            return f(r[col])
    raise KeyError((st, gs, h, grouping, kw))


def tol(st, gs, grouping="全部", B=25, worst=False, **kw):
    for r in TOL:
        if r["grouping"] == grouping and r["st"] == st and r["gs"] == gs and all(r.get(k) == v for k, v in kw.items()):
            return int(f(r[f"{'最差年份' if worst else '天数'}_B{B}"]))
    raise KeyError((st, gs, grouping, kw))


def td(st, gs, B=25, grouping="全部", **kw):
    return f"{tol(st, gs, grouping, B, **kw)}（{tol(st, gs, grouping, B, True, **kw)}）"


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
.quote {color: #1b2a3a; font-size: 11px; padding-left: 8px; border-left: 2px solid #2a78d6; margin: 4px 0 8px 0;}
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


sections, KEYS = [], []


def add(key, html):
    KEYS.append(key)
    sections.append(html)


CL, SL, SS = ("call", "short γ"), ("snowball", "long γ"), ("snowball", "short γ")
ck = {k: f(EK[("call", k)]["dpnl"]) for k in range(2, 8)}
sk = {k: f(EK[("snowball", k)]["dpnl"]) for k in range(2, 8)}
s5_all = sum(1 for w in WALL if f(EKW[("snowball", 5, w)]["dpnl"]) > 0)
best_k = max(sk, key=sk.get)

# ── 1. 结论 ──
add("summary", f"""
<h1>T+几：最多能容忍几天不对冲</h1>
<p class="sub">带教参考思路 1 · 711 只深市个股 · 卖出 1 年期平值 call（short γ）与卖出雪球（KI 75% / KO 100%，大部分时间 long γ）· 每天收盘按收盘价对冲 · 只算手续费（买入万 2、卖出万 7）· 除注明外是 2018 年以后（2018–2025 和近 1 年）</p>
<ul>
<li class="big"><b>t+1 到 t+7 的走势取决于 t 日是哪类日子</b>（第 §cont§ 页）：
  <ul>
  <li><b>涨跌停之后接着走</b>：t+1 同向 {ov('涨跌停', 1):+.2f}σ，t+2 最多 {ov('涨跌停', 2):+.2f}σ，到 t+7 还有 {ov('涨跌停', 7):+.2f}σ。</li>
  <li><b>大涨大跌（&gt; 2σ、未涨跌停）之后往回走，而且越往后回得越多</b>：t+7 为 {ov('大涨大跌 >2σ', 7):+.2f}σ。</li>
  <li><b>收盘位置 &gt; 0.8 之后往回走约 {ov('收盘位置 >0.8', 1):+.2f}σ</b>，一直持续到 t+7。</li>
  <li><b>其他日子基本没有规律</b>（个股部分在 ±0.01σ 以内）。</li>
  </ul>
  大盘多日的方差比逐年翻：有的年份有趋势，有的年份往回走。</li>
<li class="big"><b>整天不调几乎不省手续费，买到的只是敞口</b>（第 §skip§ 页）：
  <ul>
  <li>卖出 call 每次"不调 h 天"只省 {ev(*CL, 1, col='S'):.2f}–{ev(*CL, 7, col='S'):.2f}bp：这笔交易迟早要做。</li>
  <li>敞口的波动按 √h 变大：5% 分位从 {ev(*CL, 1, col='p5'):.0f}bp（1 天）到 {ev(*CL, 7, col='p5'):.0f}bp（7 天）。</li>
  <li>平均敞口损益很小：short γ {ev(*CL, 1, col='X'):+.1f} 到 {ev(*CL, 7, col='X'):+.1f}bp，long γ {ev(*SL, 1, col='X'):+.1f} 到 {ev(*SL, 7, col='X'):+.1f}bp。</li>
  </ul></li>
<li class="big"><b>容忍天数</b>：单次"不调 h 天"的 5% 分位亏损不超过 25bp 的最大 h，括号里是最差的一年（第 §tol§ 页）。
  <ul>
  <li>卖出 call：{td(*CL)} 天。gamma 损益 &lt; 2bp 时 {td(*CL, grouping='按 gamma 大小', gb='Γ 损益 <2bp')}，&gt; 8bp 时 {td(*CL, grouping='按 gamma 大小', gb='>8bp')}。</li>
  <li>卖出雪球 long γ 时：{td(*SL)} 天。gamma 损益 &lt; 2bp 时 {td(*SL, grouping='按 gamma 大小', gb='Γ 损益 <2bp')}。</li>
  <li>涨跌停日、大涨大跌日：都是 0 天。</li>
  </ul></li>
<li class="big"><b>把 t+k 直接做成"每 k 天对冲一次"，全年回测</b>（第 §everyk§ 页）：
  <ul>
  <li>卖出 call：结果随 k 忽正忽负（{min(ck.values()):+.0f} 到 {max(ck.values()):+.0f}bp/年），最差 5% 合约每年多亏 {min(abs(f(EK[('call', k)]['d_cvar5'])) for k in range(2, 8)):.0f}–{max(abs(f(EK[('call', k)]['d_cvar5'])) for k in range(2, 8)):.0f}bp。</li>
  <li>卖出雪球：反而多赚 {min(sk.values()):+.0f} 到 {max(sk.values()):+.0f}bp/年。每 5 天在 2016–2025 和近 1 年 {s5_all}/11 个窗口为正。</li>
  <li>雪球的代价是尾部：最差 5% 合约每年多亏 {abs(f(EK[('snowball', 2)]['d_cvar5'])):.0f}–{abs(f(EK[('snowball', 7)]['d_cvar5'])):.0f}bp。</li>
  <li>用随机游走模拟价格跑同一个引擎，雪球的这份增益只剩省下的手续费：它来自真实价格的延续，不是引擎或合约结构造出来的。</li>
  </ul></li>
<li class="big"><b>所以"t+几"的答案取决于 gamma 方向和风险预算</b>：
  <ul>
  <li>short γ（卖出 call）：按风险预算基本是 0 天；每 k 天平均忽正忽负、尾部差得多。所以仍是每日对冲，唯一有依据的例外是收盘位置 &gt; 0.8 的那一天（见卖出 call 对比报告）。</li>
  <li>long γ（卖出雪球）按单次风险预算只有 0–2 天，但全年平均看，少调仓明显多赚、尾部明显变差。能容忍几天，要由交易台的风险限额来定。</li>
  </ul></li>
</ul>
""")

# ── 2. 做法 ──
add("method", f"""
<h2>带教的思路，和这里怎么做</h2>
<p class="quote">带教原话：1.看一下统计学上，t+1到t+7的走势，这个t+几是我们能容忍不对冲的最大的天数</p>
<h3>为什么"走势"决定能不能不对冲</h3>
<ul>
<li>t 日股价动了 ΔS，期权的 delta 跟着变了 Γ·ΔS。不调的话，整本账多出这一截净 delta：short γ 时它和 t 日涨跌<b>反号</b>，long γ 时<b>同号</b>。</li>
<li>之后 h 天，这截净 delta 的盈亏 ≈ 净 delta × t+1…t+h 的累计涨跌。所以：
  <ul>
  <li>t+1…t+h 往回走时，short γ 不调赚、long γ 不调亏；</li>
  <li>接着走时反过来；</li>
  <li>没有规律时平均不赚不亏，只多承担风险。</li>
  </ul></li>
<li>省下的手续费很少：按比例收费时，那笔调仓迟早要做，只有 t+1…t+h 里方向反过来、少调了来回的那部分才省钱。</li>
</ul>
<h3>三步</h3>
{table(["", "看什么", "怎么算"], [
    ["1. 走势统计", "t+1…t+7 接着走还是往回走、风险多大", "每个交易日 t：sign(t 日涨跌) × (r_t+1 + … + r_t+h) / σ_t 的平均；同号比例；|累计涨跌| 的分位数；方差比 VR(h)。按 t 日类型分：涨跌停 / 大涨大跌 &gt; 2σ / 收盘位置 &gt; 0.8（且成交额 ≥ 1 亿、|涨跌| ≤ 2σ）/ 其他。原始涨跌和个股部分（减 711 只等权大盘）"],
    ["2. 不对冲 h 天", "一次“不调 h 天”比每日对冲多赚多少、最差多少", "从每日对冲的状态出发，t … t+h−1 不调，t+h 收盘调回。省下的手续费 + 敞口损益 + 资金成本。每个交易日都当一次起点，h = 1…7；按 gamma 方向、gamma 大小（一天 1σ 的 gamma 损益 ½|Γ|S²σ²）、t 日类型分组"],
    ["3. 每 k 天对冲一次", "把 t+k 直接当规则，一整年下来怎样", "k = 2…7，和每日对冲比：多赚、来源（手续费 / 大盘 / 个股）、最差 5% 合约、逐年"]], text_cols=3, cls="small")}
<h3>"容忍天数"的定义</h3>
<p>单次"不调 h 天"的 5% 分位亏损不超过风险预算 B 的最大 h（从 1 天起连续满足）；B = 5 / 10 / 25 / 50bp 名义本金。2018 年以后合在一起算一个，再逐年各算、取最差那一年。和之前的版本（src/skip_days.py）相比：样本换成 711 只、逐年看，尾部用实际分位数而不是正态近似，gamma 大小按这批合约的分布重新分档。</p>
<p class="note">卖出 call 的一天 gamma 损益中位数约 3bp，卖出雪球 long γ 时约 9bp。雪球在敲入后、接近敲出时会变成 short γ，单独列出。</p>
""")

# ── 3. VR ──
vr_tr = [y for y in range(2016, 2027) if f(VRM[y]["vr5"]) > 1.03]
vr_rv = [y for y in range(2016, 2027) if f(VRM[y]["vr5"]) < 0.97]
add("vr", page("t+1…t+7 的走势（一）：方差比，逐年", "t_vr.png", 740, [
    "方差比 VR(h) = h 日涨跌的方差 ÷ (h × 1 日涨跌的方差)。= 1 是随机游走；&gt; 1 是有趋势，不调对 long γ 有利、对 short γ 不利；&lt; 1 是往回走，反过来。",
    f"<b>个股</b>（左）：多数年份略小于 1，往回走一点，比如 2025 年 VR(7) = {f(VRS[2025]['vr7']):.2f}；2024 年是例外，VR(3) = {f(VRS[2024]['vr3']):.2f}。",
    f"<b>大盘</b>（右）：VR(5) &gt; 1.03 的年份是 {'、'.join(map(str, vr_tr))}，&lt; 0.97 的是 {'、'.join(map(str, vr_rv))}。趋势年和回头年交替出现，没有一个每年都成立的“t+几”。",
    "这正是带宽类规则在大盘部分时赚时亏的原因（卖出 call 对比报告第 16 页）：留着的净 delta 押的就是这个方差比。"]))

# ── 4. 延续还是回头 ──
cats = ["涨跌停", "大涨大跌 >2σ", "收盘位置 >0.8", "其他日子", "全部日子"]
ct = [[c, f"{f(OV[(P18, c, 1)]['n']) / 1e4:.1f} 万"] + [f"{ov(c, h):+.3f}" for h in (1, 2, 3, 5, 7)] + [f"{ov(c, 1, 'p_same'):.1%}"] for c in cats]
add("cont", page("t+1…t+7 的走势（二）：接着走还是往回走", "t_cont.png", 760, [
    f"<b>涨跌停之后接着走</b>：同号比例 {ov('涨跌停', 1, 'p_same'):.0%}，t+2 最多。个股部分更强（t+2 {ov('涨跌停', 2, 'cont_sigma_idio'):+.2f}σ）：不是大盘带的，是这只股票自己的延续。",
    f"<b>大涨大跌、收盘位置 &gt; 0.8 之后往回走</b>，个股部分在 t+1 就有 {ov('大涨大跌 >2σ', 1, 'cont_sigma_idio'):+.3f}σ / {ov('收盘位置 >0.8', 1, 'cont_sigma_idio'):+.3f}σ，之后几天继续往回。",
    f"<b>其他日子</b>：原始涨跌略微接着走（t+3 {ov('其他日子', 3):+.3f}σ，来自大盘），个股部分接近 0。"],
    post=table(["t 日类型", "样本", "t+1", "t+2", "t+3", "t+5", "t+7", "t+1 同号比例"], ct, text_cols=2, cls="small")
    + "<p class='note'>数值 = sign(t 日涨跌) × t+1…t+h 的累计涨跌 ÷ t 日的日波动 σ，2018 年以后所有股票-日的平均；&gt; 0 接着走，&lt; 0 往回走。竖线为 95% 区间。</p>"))

# ── 5. 风险 ──
add("tail", page("t+1…t+7 的走势（三）：风险随 h 变大", "t_tail.png", 520, [
    f"|t+1…t+h 的累计涨跌| 的 99% 分位：1 天 {f(TL[1]['q99']):.1f}σ，3 天 {f(TL[3]['q99']):.1f}σ，7 天 {f(TL[7]['q99']):.1f}σ；按 √h 推算 7 天是 {f(TL[1]['q99']) * f(TL[7]['sqrt_h']):.1f}σ，几乎一样。",
    "尾部大致按 √h 变大，没有因为“几天连着走”变得更肥。所以不调的天数加倍，风险约放大 1.4 倍。",
    "风险预算是线性给的（每次最多亏多少 bp），风险按 √h 涨，所以容忍天数对预算非常敏感：预算翻 2 倍，可以多容忍约 4 倍的天数。"]))

# ── 6. 不对冲 h 天 ──
sk_rows = []
for key, lab in ((CL, "卖出 call（short γ）"), (SL, "卖出雪球：long γ 时"), (SS, "卖出雪球：short γ 时")):
    for h in (1, 3, 5, 7):
        sk_rows.append([lab if h == 1 else "", f"{h}", f"{ev(*key, h, col='S'):.2f}", f"{ev(*key, h, col='X'):+.2f}", f"{ev(*key, h):+.2f}",
                        f"{ev(*key, h, col='sd'):.0f}", f"{ev(*key, h, col='p5'):.0f}", f"{ev(*key, h, col='p1'):.0f}"])
add("skip", page("不对冲 h 天：省下的手续费 vs 敞口（每次事件）", "t_skip.png", 600, [
    "<b>省下的手续费几乎为 0</b>：t+h 那天还是要调回去，只省掉了中间来回的那部分。",
    f"<b>平均敞口很小</b>：卖出 call 不调 h 天平均 {ev(*CL, 1, col='X'):+.1f} 到 {ev(*CL, 7, col='X'):+.1f}bp，卖出雪球 long γ 时 {ev(*SL, 1, col='X'):+.1f} 到 {ev(*SL, 7, col='X'):+.1f}bp。收盘涨跌停不能成交时，每日对冲自己在涨跌停日也调不了仓，所以“不调”相对每日对冲的差别主要在非涨跌停的日子。",
    "<b>尾部远大于平均</b>：平均只有零点几到几 bp，5% 分位却是几十到上百 bp。所以“能容忍几天”本质上是风险预算问题，不是省钱的问题。"],
    post=table(["", "h（天）", "省下的手续费", "敞口损益", "合计（平均）", "标准差", "5% 分位", "1% 分位"], sk_rows, text_cols=1, cls="small")
    + "<p class='note'>单位 bp 名义本金，每次事件；2018 年以后所有起点合在一起。</p>"))

# ── 7. 按日子类型 ──
add("skip_cat", page("不对冲 h 天：按 t 日是哪类日子", "t_skip_cat.png", 760, [
    f"<b>涨跌停日后</b>：卖出 call 不调 1 天平均 {ev(*CL, 1, grouping='按日子类型', cat='涨跌停'):+.1f}bp、7 天 {ev(*CL, 7, grouping='按日子类型', cat='涨跌停'):+.0f}bp（收盘涨跌停当天本来就成交受限）；卖出雪球 long γ 时不调 1 天平均赚 {ev(*SL, 1, grouping='按日子类型', cat='涨跌停'):.0f}bp、3 天 {ev(*SL, 3, grouping='按日子类型', cat='涨跌停'):.0f}bp。这就是之前雪球涨跌停规则（推迟 1 天）的来源；5% 分位仍有 {ev(*SL, 1, grouping='按日子类型', cat='涨跌停', col='p5'):.0f}bp，要守净 delta 上限。",
    f"<b>收盘位置 &gt; 0.8 后</b>：卖出 call 不调 1 天平均 {ev(*CL, 1, grouping='按日子类型', cat='收盘位置 >0.8'):+.2f}bp，是最终规则（强收日不追）的来源；卖出雪球 long γ 时是 {ev(*SL, 1, grouping='按日子类型', cat='收盘位置 >0.8'):+.2f}bp，应该调到位。",
    f"<b>其他日子</b>：不调的平均损益接近 0（call 1 天 {ev(*CL, 1, grouping='按日子类型', cat='其他日子'):+.2f}bp），只有风险。"]))

# ── 8. 容忍天数 ──
add("tol", page("容忍天数表", "t_tol.png", 760, [
    "单次“不调 h 天”的 5% 分位亏损不超过风险预算 B 的最大 h。括号里是逐年各算、最差的那一年，更保守。",
    f"<b>gamma 越小越能等</b>：一天的 gamma 损益 &lt; 2bp 时，卖出 call 在 B = 25bp 下可以等 {td(*CL, grouping='按 gamma 大小', gb='Γ 损益 <2bp')} 天；&gt; 8bp 时只有 {td(*CL, grouping='按 gamma 大小', gb='>8bp')}。卖出雪球 long γ 时大部分事件在 &gt; 8bp 档，0 天。",
    "<b>涨跌停日、大涨大跌日都是 0 天</b>：风险太大，不论方向是否有利，都要先守净 delta 上限。",
    "表的用法：给定交易台每次事件能接受的亏损 B，查当前 gamma 大小和当天类型，得到最多能等几天。它只管风险，不管平均赚亏，平均赚亏见第 §skip_cat§ 页。"]))

# ── 9. 每 k 天 ──
ekt = []
for st, lab in (("call", "卖出 call"), ("snowball", "卖出雪球")):
    for k in range(2, 8):
        r, sm = EK[(st, k)], SIM[(st, k)]
        ekt.append([lab if k == 2 else "", f"每 {k} 天", sg(r["dpnl"], 1), f"{int(f(r['win_pos']))}/9", sg(r["saved"], 1), sg(r["market"], 1), sg(r["idio"], 1),
                    sg(r["d_cvar5"]), f"{f(r['err_ratio']):+.0%}", sg(sm["dpnl"], 1), sg(sm["exposure"], 1)])
add("everyk", page("把 t+k 做成规则：每 k 天对冲一次，全年回测", "t_everyk.png", 760, [
    f"<b>卖出 call</b>（左）：结果随 k 忽正忽负（{min(ck.values()):+.0f} 到 {max(ck.values()):+.0f}bp/年）。大盘部分都亏；个股部分在“收盘涨跌停不能成交”的约束下是赚的（每日对冲在涨跌停日同样调不了仓）。尾部变差几百 bp，所以 short γ 的“t+几”从风险上看仍是 0。",
    f"<b>卖出雪球</b>（中）：多赚 {min(sk.values()):+.0f} 到 {max(sk.values()):+.0f}bp/年，主要来自敞口，个股部分最大；每 {best_k} 天最多。它在押高 gamma 状态（接近敲入、涨跌停后）的延续。",
    f"<b>逐年</b>（右）：雪球每 5 天 2016–2025 和近 1 年 {s5_all}/11 个窗口为正；每 6、7 天在 2016 年是 {sg(EKW[('snowball', 6, '2016')]['dpnl'])}、{sg(EKW[('snowball', 7, '2016')]['dpnl'])}bp，不是每年都成立。call 在 2020、2024 年亏得最多。"]))

ekt = []
for st, lab in (("call", "卖出 call"), ("snowball", "卖出雪球")):
    for k in range(2, 8):
        r, sm = EK[(st, k)], SIM[(st, k)]
        ekt.append([lab if k == 2 else "", f"每 {k} 天", sg(r["dpnl"], 1), f"{int(f(r['win_pos']))}/9", sg(r["saved"], 1), sg(r["market"], 1), sg(r["idio"], 1),
                    sg(r["d_cvar5"]), f"{f(r['err_ratio']):+.0%}", sg(sm["dpnl"], 1), sg(sm["saved"], 1), sg(sm["exposure"], 1)])
add("everyk_tab", f"""
<h2>每 k 天对冲一次：数字，以及随机游走价格上的对照</h2>
{table(["", "规则", "多赚", "为正窗口", "省手续费", "大盘部分", "个股部分", "最差 5% 合约", "对冲误差", "模拟：多赚", "模拟：省手续费", "模拟：敞口"], ekt, text_cols=2, cls="small")}
<ul>
<li><b>随机游走对照</b>：同一个引擎跑 6399 条几何布朗运动路径（σ 30–60%，没有自相关）。两种合约每 k 天对冲的多赚都 ≈ 省下的手续费，敞口在 0 附近（雪球 ±6bp，都在 1 倍标准误以内）。所以真实数据上雪球多出来的几十到上百 bp 来自真实价格，不是合约结构（2 倍 delta 上限、敲入跳变）或引擎造出来的；call 的亏损同样来自真实价格。</li>
<li><b>雪球的代价</b>：最差 5% 合约每年多亏 {abs(f(EK[('snowball', 2)]['d_cvar5'])):.0f}–{abs(f(EK[('snowball', 7)]['d_cvar5'])):.0f}bp，逐日对冲误差大 {f(EK[('snowball', 2)]['err_ratio']):.0%}–{f(EK[('snowball', 7)]['err_ratio']):.0%}。模拟里尾部同样变差，这部分是“不对冲”本身带来的风险。</li>
<li>对比：雪球的最终规则（WW γ30 + 5% 上限，强收日调到目标）多赚约 +61bp，尾部几乎不变（推介材料）。每 k 天多赚更多，但没有上限，尾部差得多。</li>
</ul>
<p class="note">多赚、来源、最差 5% 为 2018 年以后 9 个窗口的平均（bp/年）；对冲误差为逐日损益波动相对每日对冲的变化；模拟见 src/tplus_sim.py。</p>
""")

# ── 10. 怎么用、局限 ──
add("limits", f"""
<h2>怎么用、和之前结论的关系、要如实说的</h2>
<h3>怎么用</h3>
<ul>
<li><b>short γ（卖出 call）</b>：默认每日对冲（t+0）。只有收盘位置 &gt; 0.8、而且这笔是顺着当天涨跌时，等 1 天，并守 5% 净 delta 上限。这就是之前的最终规则。gamma 很小（一天 &lt; 2bp）时可以多等几天，但平均不赚，只是不亏风险预算。</li>
<li><b>long γ（卖出雪球）</b>：涨跌停后等 1 天有利（平均 {ev(*SL, 1, grouping='按日子类型', cat='涨跌停'):+.0f}bp）；收盘位置 &gt; 0.8 后应调到位。整体上少调仓平均多赚，但尾部变差。等几天要由风险限额决定，建议用带宽加净 delta 上限，而不是固定天数：固定天数在 gamma 大的时候也照样不调，尾部最差。</li>
</ul>
<h3>和之前结论的关系</h3>
<ul>
<li>旧版（src/skip_days.py：样本内外、正态近似）的容忍天数表结论相同：call 小 / 中 Γ 时 1–5 天，雪球 0–2 天，“整天不调几乎不省钱”。这次换成 711 只、逐年、实际分位数，数字接近。</li>
<li>旧版说“每 k 天对冲被带宽规则支配”，指的是在“多赚 vs 尾部”的前沿上：同样的尾部，带宽多赚更多。这次的平均数字也支持“雪球少调仓多赚”，但每 k 天的尾部更差。</li>
</ul>
<h3>要如实说的</h3>
<ul>
<li>走势统计是平均规律，逐年在变（第 §vr§ 页）；容忍天数表按 2018 年以后合在一起，最差年份更少。</li>
<li>雪球每 k 天的增益依赖高 gamma 状态的延续，2016 年每 6、7 天是负的；雪球的 2 倍 delta 上限保留不变。</li>
<li>收盘位置的判断用的是当天收盘、最高、最低价，实盘有判断误差（卖出 call 对比报告第 27 页）。</li>
<li>只算手续费，没有冲击成本；每天收盘按收盘价成交，收盘涨停买不进、跌停卖不出（带教 2026-11-01）。价格用前复权（个股分红调整期初价格）；每份合约名义 300 万元，对冲股数按手（100 股）取整。</li>
</ul>
<p class="note">脚本：src/tplus_stats.py（走势统计）、src/tplus_skip.py（不对冲 h 天与容忍天数）、src/tplus_everyk.py（每 k 天回测）、src/tplus_sim.py（随机游走对照）、report/T+几_容忍天数.ipynb（图）、report/build_tplus_pdf.py（本文件）。</p>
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
    tw.append((36, PAGE.height - 16), "711 只深市个股 · 卖出 1 年期平值 call 与卖出雪球 · 只算手续费 · 每天收盘按收盘价对冲 · 卖方视角", font=font, fontsize=8)
    tw.append((PAGE.width - 60, PAGE.height - 16), f"{i + 1} / {len(doc)}", font=font, fontsize=8)
    tw.write_text(pg, color=(0.36, 0.42, 0.48))
n_pages = len(doc)
doc.subset_fonts()
tmp = OUTFILE.with_suffix(".tmp.pdf")
doc.save(str(tmp), garbage=4, deflate=True)
doc.close()
tmp.replace(OUTFILE)
print(OUTFILE, n_pages, "页", "（每节一页）" if n_pages == len(sections) else f"！有 {n_pages - len(sections)} 节溢出，页码引用会错")
