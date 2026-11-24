"""宏观层面的条件：行业、市场、新闻（带教补充要求）。数字全部从 outputs/stocks/grid711/macro/ 下的结果文件读取。

先拉数据（python -m src.fetch_macro industry / margin / lhb / notices），再跑 src.macro_features、src.macro_screen、src.macro_rules，
最后从头运行 report/宏观条件_行业市场新闻.ipynb（画图，最后一格调用本脚本；需要 PyMuPDF）。
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "stocks" / "grid711" / "macro"
FD = D / "figs"
OUTFILE = ROOT / "report" / "exports" / "宏观条件_行业市场新闻.pdf"
DATA = ROOT / "data"


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=1):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


SC = [r for r in rows(D / "screen.csv") if r["period"] == "2018 以后"]
SC16 = [r for r in rows(D / "screen.csv") if r["period"] == "2016–2017"]
RS = {(r["sample"], r["kind"], r["structure"], r["variant"]): r for r in rows(D / "rules_summary.csv")}
RW = rows(D / "rules_windows.csv")
CASES = [("711", "1 月起息", "711 只 · 1 月起息"), ("711", "7 月起息", "711 只 · 7 月起息"), ("另外249", "1 月起息", "另外 249 只")]
n_notice = len(list((DATA / "notices").glob("*.csv"))) if (DATA / "notices").exists() else 0
lhb_rows = sum(1 for _ in open(DATA / "lhb.csv", encoding="utf-8")) - 1


def sc(group, cond, per=SC):
    for r in per:
        if r["group"] == group and r["cond"] == cond:
            return r
    return None


def sig(r):
    return r is not None and abs(f(r["t_raw"])) >= 2 and max(f(r["years_raw_neg"] or 0), f(r["years_raw_pos"] or 0)) >= 7


def rs(smp, kd, st, v):
    return RS[(smp, kd, st, v)]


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


def ci(smp, kd, st, v):
    r = rs(smp, kd, st, v)
    return f"{sg(r['vs_final'])}（[{f(r['vs_final_lo']):+.1f}, {f(r['vs_final_hi']):+.1f}]，{int(f(r['vs_final_pos']))}/{int(f(r['n_win']))}）"


SB_BEST = "+ 所有非系统性涨跌停"
CALL_BEST = "+ 两者"
call_vs = [v for v in dict.fromkeys(r["variant"] for r in RS.values() if r["structure"] == "call") if v != "最终规则"]
sb_vs = [v for v in dict.fromkeys(r["variant"] for r in RS.values() if r["structure"] == "snowball") if v != "最终规则"]
NL = "非涨跌停的全部日子"
wave_o, sys_o, turn_o, lhb_o = sc(NL, "行业·同行业同向涨跌停潮（≥10%）"), sc(NL, "市场·同向系统性涨跌停（≥10%）"), \
    sc("其他日子", "市场·放量（成交额 > 1.3 × 20 日均值）"), sc("其他日子", "新闻·龙虎榜上榜")
wave_s = sc("收盘位置 >0.8（强收日）", "行业·同行业同向涨跌停潮（≥10%）")
notice_nl = sc(NL, "新闻·当天有公告（巨潮）")
notice_s = sc("收盘位置 >0.8（强收日）", "新闻·当天有公告（巨潮）")
notice_l = sc("涨跌停日", "新闻·当天有公告（巨潮）")
gap_l = sc("涨跌停日", "新闻·隔夜同向跳空（>1.5σ）")
notice_rows = [r for r in SC if "公告" in r["cond"]]
strong_sig = [r for r in SC if r["group"] == "收盘位置 >0.8（强收日）" and sig(r)]

# ── 1. 结论 ──
add("summary", f"""
<h1>宏观层面的条件：行业、市场、新闻</h1>
<p class="sub">带教补充要求 · 711 只深市个股（规则另在 7 月起息、另外 249 只上检验）· 卖出 1 年期平值 call 与卖出雪球 · 每天收盘按收盘价对冲 · 只算手续费 · 除注明外是 2018 年以后</p>
<ul>
<li class="big"><b>数据</b>：
  <ul>
  <li>新拉：行业（巨潮，补齐了缺的 105 只）、深市融资余额、龙虎榜（{lhb_rows / 1e4:.1f} 万条）、巨潮公告标题（{n_notice} 只，2016 年起）。</li>
  <li>已有：北向资金（2024-08 之后不再披露）、宽基指数、财报实际披露日、开盘价（隔夜跳空当作"消息"的价格代理）。</li>
  </ul>
  共 20 多个市场 / 行业 / 新闻条件（第 §data§ 页）。</li>
<li class="big"><b>第一轮筛选</b>：t 日满足条件时，t+1 是接着走还是往回走（第 §screen§ 页）。
  <ul>
  <li><b>收盘位置 &gt; 0.8 的日子</b>：{"没有一个宏观条件明显改变它的回调。" if not strong_sig else "只有" + "、".join("“" + r["cond"].split("·")[1] + "”让回调" + ("更弱" if f(r["coef_raw"]) > 0 else "更强") + f"（{f(r['coef_raw']):+.3f}σ，t {f(r['t_raw']):+.1f}）" for r in strong_sig) + "，其余市场、行业、新闻条件都不改变它。"}</li>
  <li><b>没有涨跌停的日子</b>（单位 t 日的日波动 σ）：
    <ul>
    <li>同行业涨跌停潮之后，没涨跌停的股票个股部分往回走 {f(wave_o['coef_idio']):+.3f}σ（t {f(wave_o['t_idio']):+.1f}），{int(f(wave_o['years_raw_neg']))}/9 年为负；</li>
    <li>全市场系统性涨跌停之后往回走 {f(sys_o['coef_raw']):+.2f}σ（个股部分 {f(sys_o['coef_idio']):+.2f}σ，t {f(sys_o['t_idio']):+.1f}），日子很少；</li>
    <li>其他日子里，龙虎榜上榜之后往回走 {f(lhb_o['coef_raw']):+.3f}σ（t {f(lhb_o['t_raw']):+.1f}）；</li>
    <li>全市场放量日之后接着走 {f(turn_o['coef_raw']):+.3f}σ（{int(f(turn_o['years_raw_pos']))}/9 年），来自大盘，个股部分为 0；</li>
    <li>当天有公告的，个股部分略微接着走 {f(notice_nl['coef_idio']):+.3f}σ（t {f(notice_nl['t_idio']):+.1f}）；有公告的强收日回调更弱（{f(notice_s['coef_raw']):+.3f}σ），有公告的涨跌停日接着走更多（{f(notice_l['coef_raw']):+.3f}σ，t {f(notice_l['t_raw']):+.1f}，{int(f(notice_l['years_raw_pos']))}/9 年）。</li>
    </ul></li>
  <li><b>涨跌停日</b>：开盘就同向跳空的，第二天接着走更多（{f(gap_l['y_raw_c']):+.2f}σ vs 其余 {f(gap_l['y_raw_else']):+.2f}σ，{int(f(gap_l['years_raw_pos']))}/9 年）。</li>
  </ul></li>
<li class="big"><b>第二轮：叠加到最终规则上</b>（括号里是 95% 区间、比最终规则好的窗口数，第 §rules§ 页）：
  <ul>
  <li><b>卖出 call：行业涨跌停潮的日子也不追</b>：{ci('711', '1 月起息', 'call', '+ 行业涨跌停潮')} / {ci('711', '7 月起息', 'call', '+ 行业涨跌停潮')} / {ci('另外249', '1 月起息', 'call', '+ 行业涨跌停潮')}（711 · 1 月 / 711 · 7 月 / 另外 249 只）；再加系统性涨跌停日 {sg(rs('711', '1 月起息', 'call', CALL_BEST)['vs_final'])} / {sg(rs('711', '7 月起息', 'call', CALL_BEST)['vs_final'])} / {sg(rs('另外249', '1 月起息', 'call', CALL_BEST)['vs_final'])}，但日子少、集中在 2018 年。</li>
  <li><b>卖出雪球：非系统性涨跌停日推迟</b>：三种设定下 {min(f(rs(a_, b_, 'snowball', SB_BEST)['vs_final']) for a_, b_, _ in CASES):+.1f} 到 {max(f(rs(a_, b_, 'snowball', SB_BEST)['vs_final']) for a_, b_, _ in CASES):+.1f}bp，区间都不含 0、每个窗口都更好、尾部不变；但这主要是本股涨跌停（微观），“非系统性”过滤几乎不起作用。</li>
  <li>公告、全市场放量、龙虎榜：叠加上去很小、不稳或更差（第 §read§ 页）。</li>
  </ul></li>
<li class="big"><b>结论</b>：宏观条件里有用的是“同行业 / 全市场涨跌停潮”：别的股票集中涨跌停时，没涨跌停的股票第二天往回走。卖出 call 可多一类“不追”的日子（每年约 +5bp，三种设定都为正），建议作为候选。其余市场状态对对冲决策没有稳定作用。</li>
</ul>
""")

# ── 2. 数据 ──
add("data", f"""
<h2>带教的要求，和用到的数据</h2>
<p class="quote">带教原话：制定规则的方式条件包括但不限于：微观层面的greeks大小、价格位置等，宏观层面的行业、市场或新闻等，都可以自由发挥</p>
{table(["层面", "数据", "来源 / 覆盖", "做成的条件（t 日收盘可得）"], [
    ["市场", "711 + 249 只的日线、涨跌停", "已有，2016-01 至 2026-10", "同向系统性涨跌停（全市场 ≥ 10% 同向涨跌停）；大盘当天同向 / 反向大涨大跌（&gt; 2σ）；过去 5 日大盘同向 / 反向（&gt; 1.5σ）"],
    ["市场", "711 只等权指数、全市场成交额", "已有", "高波动（20 日波动 &gt; 1.3 × 过去一年中位数）/ 低波动；放量（成交额 &gt; 1.3 × 20 日均值）/ 缩量"],
    ["市场", "深市融资余额", "新拉（东方财富），2010-03 至 2026-10", "融资余额单日变化 &gt; 2σ / &lt; −2σ"],
    ["市场", "北向资金净买入", "已有，到 2024-08-16（之后港交所不再披露每日数据）", "净流入 / 流出 &gt; 2σ（只能看 2024-08 之前）"],
    ["行业", "行业分类", "已有新浪分类 + 新拉巨潮补齐 105 只，现在 963 只都有", "同行业（不含本股）同向大涨大跌（&gt; 2σ）/ 反向；同行业同向涨跌停潮（≥ 10%）；个股独立行情（行业平、本股动）"],
    ["新闻", "财报实际披露日", "已有（巨潮）", "披露当天及之后 2 个交易日"],
    ["新闻", "开盘价", "已有", "隔夜同向 / 反向跳空 &gt; 1.5σ（消息的价格代理）"],
    ["新闻", "龙虎榜", f"新拉（东方财富，按月），2016-01 至 2026-10，{lhb_rows} 条", "当天上榜"],
    ["新闻", "公告标题", f"新拉（巨潮，逐只），{n_notice} 只（另外 249 只没有拉）", "当天有公告（上一个交易日收盘后到今天）"]], text_cols=4, cls="small")}
<h3>两轮</h3>
<ul>
<li><b>第一轮（筛选）</b>：t 日满足条件时，t+1 沿 t 日方向的涨跌（单位 t 日的日波动 σ）比其余日子多还是少。在每类日子里分开看（收盘位置 &gt; 0.8 / 其他 / 涨跌停），回归里控制当天涨跌幅档和年份，按日聚类标准误，另数逐年同号的年数。只用 711 只。</li>
<li><b>第二轮（规则）</b>：第一轮里显著、逐年稳定的条件，叠加到两条最终规则上：
  <ul>
  <li>call 是 short γ，"往回走"的日子当成"顺势那笔不做"的日子；</li>
  <li>雪球是 long γ，"接着走"的日子当成"留着不调"的日子；</li>
  <li>推迟都守 5% 净 delta 上限。</li>
  </ul>
  在 711 只 1 月起息、7 月起息、另外 249 只三种设定下比"比最终规则多赚多少"，按窗口给 95% 区间。</li>
</ul>
<p class="note">对冲的含义：short γ 不调时，留着的净 delta 与当天涨跌反号，第二天往回走赚、接着走亏；long γ 反过来。所以有用的条件是能预测"第二天接着走还是往回走"的条件。</p>
""")

# ── 3. 筛选图 ──
add("screen", page("第一轮筛选：每个条件下第二天接着走还是往回走", "m_screen.png", 700, [
    "每个点是“条件下 − 其余”在第二天沿 t 日方向的涨跌（σ），控制了当天涨跌幅档和年份；横线是 95% 区间。实心点是 |t| ≥ 2 且 9 年里至少 7 年同号。",
    "收盘位置 &gt; 0.8 的日子：宏观条件几乎都在 0 附近；有公告的强收日回调略弱。",
    "其他日子：系统性涨跌停、龙虎榜之后往回走；全市场放量之后接着走（来自大盘，个股部分为 0）。同行业涨跌停潮在“没有涨跌停的全部日子”里个股部分往回走（见下一页的表）。涨跌停日：开盘同向跳空、财报窗口的涨跌停接着走更多，个股独立（行业没动）的涨跌停接着走更少。"]))

# ── 4. 筛选表 ──
keep = [r for r in SC if r["group"] in ("非涨跌停的全部日子", "收盘位置 >0.8（强收日）", "其他日子", "涨跌停日") and (sig(r) or (abs(f(r["t_idio"])) >= 2 and max(f(r["years_raw_neg"] or 0), f(r["years_raw_pos"] or 0)) >= 7))]
srow = []
for r in keep:
    r16 = sc(r["group"], r["cond"], SC16)
    srow.append([r["group"].replace("（强收日）", ""), r["cond"], f"{int(f(r['n'])) / 1e4:.1f} 万" if f(r["n"]) >= 1e4 else f"{int(f(r['n']))}",
                 f"{f(r['y_raw_c']):+.3f}", f"{f(r['y_raw_else']):+.3f}", f"{f(r['coef_raw']):+.3f}（t {f(r['t_raw']):+.1f}）",
                 f"{f(r['coef_idio']):+.3f}（t {f(r['t_idio']):+.1f}）", f"{int(f(r['years_raw_pos']))}+ / {int(f(r['years_raw_neg']))}−",
                 (f"{f(r16['coef_raw']):+.3f}" if r16 else "—")])
add("screen_tab", f"""
<h2>第一轮筛选：显著且逐年稳定的条件</h2>
<p class="sub">条件：原始涨跌或个股部分 |t| ≥ 2，且 2018 以后 9 年里至少 7 年同号。数值是第二天沿 t 日方向的涨跌（单位 σ）。2016–2017 年没有参与筛选，单列作对照。</p>
{table(["日子类型", "条件", "样本", "条件下", "其余", "差（原始）", "差（个股部分）", "逐年（+ / −）", "2016–2017 差"], srow, text_cols=2, cls="small")}
<ul>
<li>公告（{n_notice} 只）：{"；".join(f"{r['group']} {f(r['coef_raw']):+.3f}（t {f(r['t_raw']):+.1f}）" for r in notice_rows)}。</li>
<li>没有过筛的：大盘当天 / 过去 5 日的方向、市场波动高低、缩量、融资余额变化、北向资金、同行业同向大涨大跌、财报窗口（非涨跌停日）、隔夜跳空（非涨跌停日）。这些状态下第二天的走势和其余日子没有稳定差别。</li>
</ul>
""")

# ── 5. 规则 ──
rrow = []
for st, lab, vs in (("call", "卖出 call", call_vs), ("snowball", "卖出雪球", sb_vs)):
    for v in ["最终规则"] + vs:
        cells = [lab if v == "最终规则" else "", v]
        for smp, kd, _ in CASES:
            r = rs(smp, kd, st, v)
            cells.append(f"{f(r['dpnl']):+.1f}" if v == "最终规则" else f"{sg(r['vs_final'])} [{f(r['vs_final_lo']):+.1f}, {f(r['vs_final_hi']):+.1f}]")
        r = rs("711", "1 月起息", st, v)
        cells += [f"{int(f(r['vs_final_pos']))}/9" if v != "最终规则" else "", f"{f(r['d_cvar5']):+.0f}", f"{f(r['d_cvar1']):+.1f}", f"{f(r['extra_days']):.1f}" if v != "最终规则" else ""]
        rrow.append(cells)
add("rules", page("第二轮：叠加到最终规则上，比最终规则多赚多少", "m_rules.png", 600, [
    "左：三种设定下比最终规则多赚多少（竖线为按窗口的 95% 区间）。右：711 只 · 1 月起息逐年比最终规则多赚多少。",
    "卖出 call 的“行业涨跌停潮 + 系统性涨跌停”三种设定下都为正，只有主样本的区间不含 0；卖出雪球的“涨跌停日推迟”三种设定下区间都不含 0。数字见下一页。"]))
add("rules_tab", f"""
<h2>第二轮：数字</h2>
{table(["", "规则", "711 · 1 月起息", "711 · 7 月起息", "另外 249 只", "更好的窗口", "最差 5%", "最差 1%", "多出的天数"], rrow, text_cols=2, cls="small")}
<p class='note'>“最终规则”一行是比每日对冲多赚（bp/年）；其余行是比最终规则多赚（bp/年）和 95% 区间（按窗口）。更好的窗口、最差 5% / 1% 合约变化（相对每日对冲）、每份合约每年多出的“不追 / 不调”天数都是 711 只 · 1 月起息。</p>
""")

# ── 6. 解读 ──
cb, sb = rs("711", "1 月起息", "call", CALL_BEST), rs("711", "1 月起息", "snowball", SB_BEST)
call_w = {r["window"]: f(r["dpnl"]) for r in RW if r["sample"] == "711" and r["kind"] == "1 月起息" and r["structure"] == "call" and r["variant"] == CALL_BEST}
call_b = {r["window"]: f(r["dpnl"]) for r in RW if r["sample"] == "711" and r["kind"] == "1 月起息" and r["structure"] == "call" and r["variant"] == "最终规则"}
d18 = call_w["2018"] - call_b["2018"]
add("read", f"""
<h2>怎么看这些结果</h2>
<h3>卖出 call：多一类"不追"的日子</h3>
<ul>
<li><b>做法</b>：除了收盘位置 &gt; 0.8 的日子，在“同行业 ≥ 10% 的股票同向涨跌停、本股没有涨跌停”（以及“全市场 ≥ 10%”）的日子，顺势那笔也先不做，守 5% 上限。每份合约每年多 {f(rs('711', '1 月起息', 'call', '+ 行业涨跌停潮')['extra_days']):.1f} 天（加系统性 {f(cb['extra_days']):.1f} 天）。</li>
<li><b>效果</b>：只加行业涨跌停潮，三种设定下多赚 {' / '.join(sg(rs(a_, b_, 'call', '+ 行业涨跌停潮')['vs_final']) for a_, b_, _ in CASES)}bp；再加系统性涨跌停 {' / '.join(sg(rs(a_, b_, 'call', CALL_BEST)['vs_final']) for a_, b_, _ in CASES)}bp，其中主样本 2018 年一年就多 {d18:+.1f}bp（几次系统性跌停后反弹）。2016–2017 年（没参与筛选）也多 {f(cb['dpnl_1617']) - f(rs('711', '1 月起息', 'call', '最终规则')['dpnl_1617']):+.1f}bp。</li>
<li><b>机制</b>：别的股票集中涨跌停时，没涨跌停的股票被板块情绪带着走了一段，第二天往回走。和最终规则的“收盘价被推过头、第二天回吐”是同一类现象，推力来自行业 / 全市场。</li>
<li><b>建议</b>：作为候选；日子少、增益集中在少数几年，先不直接加进最终规则。</li>
</ul>
<h3>卖出雪球：涨跌停日推迟</h3>
<ul>
<li>long γ，涨跌停之后接着走对它有利：涨跌停日留着、今天不调（守 5% 上限），三种设定下都多 8–10bp，区间都不含 0，尾部不变（最差 5% {f(sb['d_cvar5']):+.0f} vs 最终规则 {f(rs('711', '1 月起息', 'snowball', '最终规则')['d_cvar5']):+.0f}）。这是本股自己的涨跌停（微观条件），之前的版本里就有。</li>
<li>市场层面的过滤：去掉系统性涨跌停的日子与不去掉差 &lt; 0.5bp（每份合约每年只有零点几个这样的日子）。只在开盘同向跳空的涨跌停日推迟，每天增益更高，但合计只有一半。</li>
</ul>
<h3>新闻：公告</h3>
<ul>
<li>卖出 call：有公告的强收日回调弱一些，但照常调仓反而少赚 {sg(rs('711', '1 月起息', 'call', '有公告的强收日照常调')['vs_final'])}bp（[{f(rs('711', '1 月起息', 'call', '有公告的强收日照常调')['vs_final_lo']):+.1f}, {f(rs('711', '1 月起息', 'call', '有公告的强收日照常调')['vs_final_hi']):+.1f}]）：这些日子仍有回调，最终规则不用按公告区分。</li>
<li>卖出雪球：只在有公告的涨跌停日推迟，多 {sg(rs('711', '1 月起息', 'snowball', '+ 有公告的非系统性涨跌停')['vs_final'])}bp（{int(f(rs('711', '1 月起息', 'snowball', '+ 有公告的非系统性涨跌停')['vs_final_pos']))}/9 个窗口更好），是所有涨跌停日推迟（{sg(rs('711', '1 月起息', 'snowball', SB_BEST)['vs_final'])}bp）的一部分，不如全部推迟。第一轮里“有公告的涨跌停日接着走更多”在 2016–2017 年是反的（{f(sc('涨跌停日', '新闻·当天有公告（巨潮）', SC16)['coef_raw']):+.2f}σ），不够稳。</li>
</ul>
<h3>没有用的</h3>
<ul>
<li>全市场放量日（第二天大盘接着走）：叠加到雪球上只多 {sg(rs('711', '1 月起息', 'snowball', '+ 全市场放量日')['vs_final'])}bp，区间含 0。</li>
<li>龙虎榜：第二天往回走，但日子太少（每份合约每年 {f(rs('711', '1 月起息', 'call', '+ 龙虎榜')['extra_days']):.1f} 天）。叠加到 call 上三种设定下都为正，但很小：{' / '.join(sg(rs(a_, b_, 'call', '+ 龙虎榜')['vs_final']) for a_, b_, _ in CASES)}bp；最差 1% 合约在 {sum(1 for a_, b_, _ in CASES if f(rs(a_, b_, 'call', '+ 龙虎榜')['d_cvar1']) < f(rs(a_, b_, 'call', '最终规则')['d_cvar1']))} 种设定下变差。</li>
<li>市场波动、成交、融资、北向、大盘趋势：第一轮就没有稳定差别。</li>
</ul>
""")

# ── 7. 局限 ──
add("limits", f"""
<h2>和之前结论的关系、要如实说的</h2>
<ul>
<li><b>和之前版本一致的</b>：
  <ul>
  <li>系统性涨跌停之后反转；</li>
  <li>同行业跌停潮之后，没跌停的股票反弹（之前只做了"跌"这一侧，卖出 call 每年 +4 ~ +5bp）；</li>
  <li>北向资金因为不再披露，不能用作当前规则；</li>
  <li>财报、新闻强制对冲没有增益。</li>
  </ul>
  这次把"涨"和"跌"两侧都放进来，在最终规则上、三种设定下重做了一遍。</li>
<li><b>条件是在 2018 年以后的 711 只上筛出来的</b>，再叠加到同一批数据上回测，结果偏乐观。另外 249 只、7 月起息、2016–2017 年是对照：雪球的涨跌停推迟在对照里同样成立；call 的行业 / 系统性条件在对照里平均为正，但不显著。</li>
<li><b>行业用的是当前分类</b>，不是当时的分类（巨潮的变更历史已拉下 data/industry_history.csv，还没有用上）。</li>
<li><b>公告</b>按“当天有没有公告”粗分，没有区分公告类型（业绩、重组、减持等）；另外 249 只没有拉公告，公告相关的规则只在 711 只上检验。</li>
<li>收盘位置、涨跌停都用当天的收盘价判断，实盘有判断误差。只算手续费，没有冲击成本。价格用前复权；每份合约名义 300 万元，对冲股数按手（100 股）取整；收盘涨停买不进、跌停卖不出。</li>
</ul>
<p class="note">脚本：src/fetch_macro.py（拉数据）、src/macro_features.py（面板）、src/macro_screen.py（第一轮）、src/macro_rules.py（第二轮）、report/宏观条件_行业市场新闻.ipynb（图）、report/build_macro_pdf.py（本文件）。引擎新增 Rule.freeze_col（只用于推迟的方向列，默认不用，原有结果不变）。</p>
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
    tw.append((36, PAGE.height - 16), "711 只深市个股 · 卖出 1 年期平值 call 与卖出雪球 · 只算手续费 · 每天收盘按收盘价对冲 · 宏观层面的条件", font=font, fontsize=8)
    tw.append((PAGE.width - 60, PAGE.height - 16), f"{i + 1} / {len(doc)}", font=font, fontsize=8)
    tw.write_text(pg, color=(0.36, 0.42, 0.48))
n_pages = len(doc)
doc.subset_fonts()
tmp = OUTFILE.with_suffix(".tmp.pdf")
doc.save(str(tmp), garbage=4, deflate=True)
doc.close()
tmp.replace(OUTFILE)
print(OUTFILE, n_pages, "页", "（每节一页）" if n_pages == len(sections) else f"！有 {n_pages - len(sections)} 节溢出，页码引用会错")
