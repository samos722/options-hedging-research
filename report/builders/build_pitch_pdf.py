"""推介材料：两条对冲规则为什么比每日对冲好（图在 outputs/stocks/grid711/pitch/，数字全部从结果文件读取）。

先跑 python -m src.pitch_attrib、python -m src.pitch_attrib panel、python -m src.pitch_figs，再跑本脚本（需要 PyMuPDF）。
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "stocks" / "grid711"
PD = G / "pitch"
OUTFILE = ROOT / "report" / "exports" / "对冲规则推介_为什么比每日对冲好.pdf"
ST = {"snowball": "卖出雪球", "call": "卖出 call"}
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
WALL = ["2016", "2017"] + W18
WL = {w: ("近1年" if w == "last1y" else w) for w in WALL}


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=0):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


def pct(v):
    return f"{f(v):.0%}"


BASE = "基准：WW γ30 + 上限 5%"
YR = {(r["structure"], r["window"], r["rule"]): r for r in rows(PD / "years.csv")}
AS = {(r["scope"], r["structure"], r["rule"]): r for r in rows(PD / "attrib_summary.csv")}
RB = {(r["case"], r["structure"]): r for r in rows(PD / "robust_table.csv")}
BK = {r["structure"]: r for r in rows(PD / "book_stats.csv")}
CS = {r["structure"]: r for r in rows(PD / "cases.csv")}
DS = {r["structure"]: r for r in rows(PD / "dist_stats.csv")}
PY = {r["year"]: r for r in rows(G / "pitch_panel_years.csv")}
PB = {(r["period"], r["bucket"]): r for r in rows(G / "pitch_panel_buckets.csv")}
OF = rows(G / "final_ofat.csv")
CASES = [r["case"] for r in rows(PD / "robust_table.csv")][::2]
MAIN, JUL, HOLD, EARLY, PLAC = CASES

A = {st: AS[("2018 以后", st, "最终规则")] for st in ST}
AB, AC = AS[("2018 以后", "snowball", BASE)], AS[("2018 以后", "snowball", "条件")]
R = {st: RB[(MAIN, st)] for st in ST}


def yv(st, w, c="dpnl", rule="最终规则"):
    return f(YR[(st, w, rule)][c])


def npos(st, c, wins, rule="最终规则"):
    return sum(1 for w in wins if yv(st, w, c, rule) > 0)


def nneg(st, c, wins, rule="最终规则"):
    return sum(1 for w in wins if yv(st, w, c, rule) < 0)


rev_years = [y for y in sorted(PY) if 2016 <= int(y) <= 2025]
rev_rule = {y: f(PY[y]["mean_强收日"]) for y in rev_years}
rev_oth = {y: f(PY[y]["mean_其他日"]) for y in rev_years}
r18 = [rev_rule[y] for y in rev_years if int(y) >= 2018]
cond_neg = [WL[w] for w in WALL if yv("snowball", w, rule="条件") < 0]


def ofat(st, smp, prm):
    return [r for r in OF if r["structure"] == st and r["sample"] == smp and r["param"] == prm]


CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 10.5px; color: #1b2a3a; line-height: 1.5;}
h1 {font-size: 22px; font-weight: bold; margin: 0 0 4px 0;}
h2 {font-size: 16px; font-weight: bold; margin: 0 0 6px 0;}
h3 {font-size: 12px; font-weight: bold; margin: 8px 0 3px 0;}
p {margin: 0 0 4px 0;}
.sub {color: #52514e; font-size: 10px; margin-bottom: 8px;}
.note {color: #52514e; font-size: 9px;}
.big {font-size: 11px;}
.small td, .small th {font-size: 8px; padding: 1px 5px;}
ul {margin: 0 0 4px 0; padding-left: 14px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 6px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9.5px; padding: 3px 6px;}
td {font-size: 9.5px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3;}
td.n {text-align: right;}
"""


def table(head, body, text_cols=1):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for r in body:
        out.append("<tr>" + "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r)) + "</tr>")
    return f'<table><tr>{h}</tr>{"".join(out)}</table>'


def page(title, img=None, width=760, bullets=(), pre="", post=""):
    lis = "".join(f"<li>{b}</li>" for b in bullets)
    im = f'<img src="{img}" style="width: {width}px"/>' if img else ""
    return f"<h2>{title}</h2>{pre}{im}<ul>{lis}</ul>{post}"


sections = []
exm = {st: {w: yv(st, w) - yv(st, w, "市场") for w in WALL} for st in ST}          # 不含市场部分
ex18 = {st: sum(exm[st][w] for w in W18) / len(W18) for st in ST}
ex_pos = {st: sum(1 for w in WALL if exm[st][w] > 0) for st in ST}
mean_of = lambda st, c, ws, rule="最终规则": sum(yv(st, w, c, rule) for w in ws) / len(ws)
HOLD_CALL_IDIO = {w: f(r["idio"]) for w, r in ((r["window"], r) for r in rows(PD / "holdout_call_idio.csv"))}
hc_bad = [WL[w] for w, v in HOLD_CALL_IDIO.items() if v <= 0]
LIMIT = "尾部限额：每个窗口里最差 5% 合约的平均总 P&L，相对每日对冲不能差过 50bp（本研究的标准）"

# ── 1. 一页结论 ──
head = ["", "规则（每天收盘决定、按收盘价成交）", "比每日对冲多赚（bp/年）", "其中不含市场部分", "为正的窗口", "最差一年", "最差 5% 合约的变化"]
body = [[ST[st], txt, sg(R[st]["mean"]), f"{sg(ex18[st])}（{ex_pos[st]}/{len(WALL)} 个窗口为正，含 2016–2017）", f"{R[st]['years_pos']}/{R[st]['n_windows']}",
         sg(R[st]["worst"]), sg(R[st]["tail_worst"])] for st, txt in
        (("snowball", "WW 带宽（γ30）+ 净 delta 上限 5%；强收日若要逆着当天涨跌成交，直接调到目标"),
         ("call", "每天调到目标；强收日若要顺着当天涨跌成交，今天不调（净 delta 仍不超过 5%）"))]
sections.append(f"""
<h1>两条对冲规则：比每日对冲好在哪里</h1>
<p class="sub">711 只深市个股 · 卖出雪球（1 年，KI 75% 每日观察，KO 100% 每月观察）/ 卖出 1 年期平值 call · 每天收盘按收盘价对冲 · 只算手续费（买入万 2、卖出万 7）· 每年每只股票一份合约；表中除注明外是 2018–2025 年和近 1 年共 9 个窗口</p>
{table(head, body, text_cols=2)}
<img src="p_years.png" style="width: 620px"/>
<ul>
<li class="big"><b>为什么好</b>：收盘被推到当天最高 / 最低附近的“强收”日，第二天个股往往往回走（2018–2025 年每年都是，每次平均 {sg(max(r18), 1)} ~ {sg(min(r18), 1)}bp）。规则只在这些日子决定“没调的那截净 delta 留不留”：卖出 call 留下会在反转里赚的那截，卖出雪球清掉会在反转里亏的那截。</li>
<li class="big"><b>增益从哪来</b>：卖出 call 的 {sg(A['call']['dpnl'])}bp 里，强收次日的个股部分 {sg(A['call']['强收次日_个股'])}、手续费 {sg(A['call']['saved'])}。卖出雪球的 {sg(A['snowball']['dpnl'])}bp 分两步：带宽本身 {sg(AB['dpnl'])}（手续费 {sg(AB['saved'])}、大盘趋势带来的市场部分 {sg(AB['市场'])}），强收条件再 {sg(AC['dpnl'], 1)}（强收次日的个股部分 {sg(AC['强收次日_个股'])}，代价是多交手续费 {sg(AC['saved'], 1)}、少拿趋势 {sg(AC['市场'], 1)}）。<b>可以承诺的是不含市场部分的 {sg(ex18['snowball'])} / {sg(ex18['call'])}bp</b>（绿色菱形），{len(WALL)} 个窗口都为正。</li>
<li class="big"><b>稳不稳</b>：换起息月、换另外 249 只股票，两条规则每个窗口都比每日对冲好；没看过的 2016–2017 年，卖出 call 为正，卖出雪球 2016 年为负（原因是带宽的市场部分）。把强收日随机挪到别的日子：卖出 call 的增益变成 0 附近，卖出雪球降到比不加条件的带宽还低。</li>
</ul>
""")

# ── 2. 规则是什么 ──
sd = {st: f(A[st]["strong_days"]) for st in ST}
sdy = {w: yv("snowball", w, "strong_days") for w in WALL}
sections.append(f"""
<h2>规则是什么：每天收盘多问一个问题——今天是不是“强收”</h2>
<h3>强收日的定义（全部用当天收盘时已知的日频数据）</h3>
<ul>
<li>收盘位置 =（收盘 − 最低）/（最高 − 最低），按当天涨跌方向对齐：上涨日看离最高有多近，下跌日看离最低有多近。<b>对齐后的收盘位置 > 0.8</b>，即收在当天涨跌方向最极端的 20% 里。</li>
<li>过去 20 日平均成交额 ≥ 1 亿元；当天不是涨跌停。卖出 call 另要求当天 |涨跌| ≤ 2 倍日波动（大涨大跌日照常对冲）。</li>
<li>2018 年以后平均每份合约一年里有 {sd['snowball']:.0f} 个这样的日子（卖出 call 的口径多一条 |涨跌| 限制，{sd['call']:.0f} 个），而且逐年变多：2018 年 {sdy['2018']:.0f} 个，2025 年 {sdy['2025']:.0f} 个，近 1 年 {sdy['last1y']:.0f} 个（约三分之一的交易日），主要是过 1 亿成交额门槛的股票变多了。其中只有“要做的那笔方向对得上”的日子规则才动作，其余日子和原来一样。</li>
</ul>
{table(["", "平常的日子", "强收日"], [
    ["卖出雪球（以 long gamma 为主）", "净 delta 在 WW 带内、且不超过名义本金 5% → 不调；超出 → 调回带边",
     "如果要做的那笔是<b>逆着当天涨跌</b>（涨了要卖、跌了要买）→ <b>直接调到目标</b>，不留净 delta"],
    ["卖出 call（short gamma）", "每天调到目标（和现在一样）",
     "如果要做的那笔是<b>顺着当天涨跌</b>（涨了要买、跌了要卖）→ <b>今天不调</b>；净 delta 超过 5% 的部分照调"]], text_cols=3)}
<h3>直觉</h3>
<ul>
<li>强收日的收盘价被推过了头，第二天常往回走。</li>
<li>卖出 call 是 short gamma：涨了以后要追着买。第二天往回走的话，晚一天买更便宜，所以强收日先不追。</li>
<li>卖出雪球大多是 long gamma：涨了以后净 delta 偏多。用带宽少调仓时，偏多的那一截会留到第二天，往回走就亏，所以强收日把它清掉。</li>
<li>两条规则做的是同一件事：只在“第二天大概率往回走”的那天，决定没调的那截净 delta 留不留。</li>
</ul>
""")

# ── 3–4. 示例 ──
c = CS["call"]
sections.append(page(f"示例：卖出 call（{c['code'].zfill(6)}，{WL[c['window']]} 年合约中挑了效果明显的 60 个交易日）", "p_case_call.png", 600, [
    "上：股价和强收日（▼ 收在高位的上涨日，▲ 收在低位的下跌日）。中：没调的净 delta。下：比每日对冲累计多赚多少。",
    "每日对冲的净 delta 始终为 0。最终规则只在强收日、且要追涨杀跌的那天留下一截净 delta（方向与当天涨跌相反，最多 5%），第二天往回走时赚回来，所以累计曲线在这些日子之后一级一级往上走。",
    f"这份合约全年比每日对冲多 {sg(c['dpnl'])}bp，这 60 天贡献 {sg(c['gain_60d'])}bp，其余日子 {sg(c['outside'])}bp。这 60 天里有 {c['strong_in_window']} 个强收日，比平均密得多。这是挑出来的示例，全部合约的分布见第 8 页。"]))
c = CS["snowball"]
sections.append(page(f"示例：卖出雪球（{c['code'].zfill(6)}，{WL[c['window']]} 年合约中挑了强收条件作用明显的 60 个交易日）", "p_case_snowball.png", 600, [
    "中：浅蓝是不加条件的带宽，平时会留下一截净 delta；深蓝是最终规则，强收日把它清掉。",
    f"下：这段震荡行情里，带宽留下的净 delta 反复被第二天的回落 / 反弹打到，60 天比每日对冲累计亏了 {sg(-f(c['base_end']), 0).lstrip('+')}bp；"
    f"最终规则清掉这一截，60 天里在 {sg(c['new_min'])} ~ {sg(c['new_max'])}bp 之间，最后 {sg(c['new_end'])}bp。橙色虚线是两者之差，即强收条件的贡献。",
    f"这份合约全年：最终规则比带宽本身多 {sg(c['gain'])}bp、比每日对冲多 {sg(c['dpnl'])}bp；这 60 天条件贡献 {sg(c['gain_60d'])}bp，其余日子 {sg(c['outside'])}bp。这 60 天里有 {c['strong_in_window']} 个强收日，同样是挑出来的示例。"]))

# ── 5. 机制 ──
b18 = {k: f(PB[("2018 以后", k)]["mean"]) for k in ("≤0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–0.95", ">0.95")}
b16 = {k: f(PB[("2016–2017", k)]["mean"]) for k in ("≤0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–0.95", ">0.95")}
neg_rule = sum(1 for y in rev_years if rev_rule[y] < 0)
exc = {y: rev_rule[y] - rev_oth[y] for y in rev_years}
sections.append(page("为什么有效：强收之后，第二天个股往回走", "p_mechanism.png", 760, [
    f"左：规则生效的强收日，第二天去掉市场后的涨跌 × 当天方向。{rev_years[0]}–{rev_years[-1]} 年 {neg_rule}/{len(rev_years)} 年为负（往回走）。其他日子在 {sg(min(rev_oth.values()), 1)} ~ {sg(max(rev_oth.values()), 1)}bp 之间。",
    f"大小变化很大：2018 年 {sg(rev_rule['2018'], 1)}bp（比其他日子多 {sg(exc['2018'], 1)}），2024 年只有 {sg(rev_rule['2024'], 1)}（多 {sg(exc['2024'], 1)}），2025 年 {sg(rev_rule['2025'], 1)}（多 {sg(exc['2025'], 1)}）；"
    f"2016、2017 年同样弱（{sg(rev_rule['2016'], 1)} / {sg(rev_rule['2017'], 1)}，2016 年与其他日子 {sg(rev_oth['2016'], 1)} 几乎没有差别）。不是一路变弱，而是年份之间差别大，2018–2020 年特别强。",
    f"右：2018 年以后，收得越靠当天极端，第二天往回走越多（≤0.2：{sg(b18['≤0.2'], 1)}bp，是延续；>0.95：{sg(b18['>0.95'], 1)}bp）。"
    f"2016–2017 年 0.6–0.95 两档同样往回走（{sg(b16['0.6–0.8'], 1)} / {sg(b16['0.8–0.95'], 1)}bp），但最极端一档弱（{sg(b16['>0.95'], 1)}bp）。",
    "这是与对冲规则无关的统计：强收日的收盘价里有一部分是“被推出来的”，第二天会吐回。规则只是用它来决定那一天调多少。"]))

# ── 6. 归因 ──
sections.append(page("损益归因：多赚的钱从哪来", "p_waterfall.png", 780, [
    "最终规则 − 每日对冲 = 省下的手续费 + 没调的净 delta 带来的损益（Σ 昨日净 delta × 今日涨跌，扣资金成本）。后者再按“昨天是不是强收日”和“涨跌的市场部分 / 个股部分”拆开，各项加总严格等于合计。市场部分 = 当年 beta × 711 只等权收益。",
    f"卖出 call {sg(A['call']['dpnl'], 1)}：强收次日的个股部分 {sg(A['call']['强收次日_个股'], 1)}，手续费 {sg(A['call']['saved'], 1)}，市场部分 {sg(A['call']['市场'], 1)}，资金成本 {sg(A['call']['其他'], 1)}。几乎全部来自“强收日不追、第二天个股往回走”。",
    f"卖出雪球先看带宽本身（{sg(AB['dpnl'], 1)}）：省下的手续费 {sg(AB['saved'], 1)}，市场部分 {sg(AB['市场'], 1)}（long gamma 少调仓，等于押大盘趋势延续）。"
    f"个股部分有两半：强收次日 {sg(AB['强收次日_个股'], 1)}（留下的净 delta 被反转打到），其他日 {sg(AB['其他'], 1)}；平均来看相互抵消，逐年不一定（如 2018 年 {sg(yv('snowball', '2018', '强收次日_个股', BASE), 1)} / {sg(yv('snowball', '2018', '其他', BASE), 1)}）。",
    f"强收条件（{sg(AC['dpnl'], 1)}）不仅补回了强收次日那一半亏损：强收次日的个股部分 {sg(AC['强收次日_个股'], 1)}，比带宽在那里的亏损（{sg(AB['强收次日_个股'], 1)}）还多；代价是多交手续费（{sg(AC['saved'], 1)}）和少拿一点趋势（{sg(AC['市场'], 1)}）。",
    "对外能说清楚、来自规则本身的部分：卖出 call 的强收次日个股部分 + 手续费；卖出雪球的手续费 + 条件补回的个股部分。卖出雪球带宽的市场部分是趋势暴露，不应承诺。"]))

# ── 7. 逐年归因 ──
fee_sb = [yv("snowball", w, "saved", BASE) for w in WALL]
mkt_sb = [yv("snowball", w, "市场", BASE) for w in WALL]
sections.append(page("逐年拆开：个股部分每年都在，波动来自市场部分", "p_attr_years.png", 780, [
    f"左（卖出 call）：强收次日的个股部分 {npos('call', '强收次日_个股', WALL)}/{len(WALL)} 个窗口为正，合计 {npos('call', 'dpnl', WALL)}/{len(WALL)} 个为正（{min(yv('call', w) for w in WALL):+.0f} ~ {max(yv('call', w) for w in WALL):+.0f}bp）。"
    f"强收次日的个股部分在变小：2018–2022 年平均 {sg(mean_of('call', '强收次日_个股', ['2018', '2019', '2020', '2021', '2022']), 1)}，2023–2025 年 {sg(mean_of('call', '强收次日_个股', ['2023', '2024', '2025']), 1)}；"
    f"近几年合计没有变小，部分靠的是为正的市场部分（2023 年 {sg(yv('call', '2023', '市场'), 1)}、2025 年 {sg(yv('call', '2025', '市场'), 1)}、近 1 年 {sg(yv('call', 'last1y', '市场'), 1)}）。",
    f"中（卖出雪球的带宽本身）：手续费每个窗口都为正（{min(fee_sb):.0f}–{max(fee_sb):.0f}bp）；市场部分从 {sg(min(mkt_sb))} 到 {sg(max(mkt_sb))}，是逐年波动的来源；"
    f"强收次日的个股部分 {nneg('snowball', '强收次日_个股', WALL, BASE)}/{len(WALL)} 个窗口为负。",
    f"右（强收条件多出的部分）：强收次日的个股部分 {npos('snowball', '强收次日_个股', WALL, '条件')}/{len(WALL)} 个窗口为正（2018–2021 年平均 {sg(mean_of('snowball', '强收次日_个股', ['2018', '2019', '2020', '2021'], '条件'), 1)}，2022–2024 年 {sg(mean_of('snowball', '强收次日_个股', ['2022', '2023', '2024'], '条件'), 1)}），手续费每年都是负的；"
    f"条件的净贡献 {npos('snowball', 'dpnl', WALL, '条件')}/{len(WALL)} 个窗口为正。为负的 {'、'.join(cond_neg)} 年，是它补回的个股部分小于少拿的市场部分加多交的手续费（2024 年市场部分 {sg(yv('snowball', '2024', '市场', '条件'))}）；从全年涨跌幅也看不出是哪几年（2017、2024 年全年涨跌不大，而涨跌最大的 2018、2025 年条件为正）。",
    f"所以卖出雪球的最终规则 2018 年以后每个窗口为正（{min(yv('snowball', w) for w in W18):+.0f} ~ {max(yv('snowball', w) for w in W18):+.0f}bp），2016 年为 {sg(yv('snowball', '2016'))}——那一年是带宽的市场部分亏了（{sg(yv('snowball', '2016', '市场', BASE))}）。"]))

# ── 8. 分布 ──
sections.append(page("分布：总 P&L 几乎重合，看差值", "p_dist.png", 760, [
    f"上：每份合约一年的总 P&L，每日对冲和最终规则几乎重合。对冲后的盈亏主要由“实际波动 vs 定价波动”决定，量级几百到几千 bp；对冲规则平均只改变几十 bp（单份合约的变化更大：卖出雪球绝对变化的中位数 {sg(f(DS['snowball']['abs_med'])).lstrip('+')}bp，{pct(DS['snowball']['gt100'])} 的合约-年超过 100bp；卖出 call 中位数 {sg(f(DS['call']['abs_med'])).lstrip('+')}bp）。"
    f"最差 5% 合约的平均（各窗口平均）：卖出雪球 {sg(A['snowball']['cvar5_daily'])} → {sg(A['snowball']['cvar5_new'])}bp，卖出 call {sg(A['call']['cvar5_daily'])} → {sg(A['call']['cvar5_new'])}bp。",
    f"下：逐份合约的差。卖出雪球 {pct(R['snowball']['share_pos'])} 的合约-年改进、{pct(R['snowball']['share_neg'])} 变差，中位数 {sg(A['snowball']['p50'])}bp，10% / 90% 分位 {sg(A['snowball']['p10'])} / {sg(A['snowball']['p90'])}；"
    f"卖出 call {pct(R['call']['share_pos'])} 改进、{pct(R['call']['share_neg'])} 变差、{pct(R['call']['share_zero'])} 完全不变（那一年规则一次也没起作用），中位数 {sg(A['call']['p50'])}，10% / 90% 分位 {sg(A['call']['p10'])} / {sg(A['call']['p90'])}。",
    "单份合约一年里变差的情况不少，规则的好处要在一批合约上才看得出来。推介时应说“2018 年以后整本账每年更好”，而不是“每份合约都更好”。"]))

# ── 9. 稳健性 ──
rb_body = []
for case in CASES:
    for st in ST:
        r = RB[(case, st)]
        rb_body.append([case, {"snowball": "雪球", "call": "call"}[st], sg(r["mean"]), f"{r['years_pos']}/{r['n_windows']}", sg(r["worst"]), sg(r["tail_worst"]),
                        pct(r["share_pos"]), (sg(r["band"]) if st == "snowball" else "—")])
sections.append(page("稳健性：换样本、换起息月都成立；2016 年卖出雪球为负；随机挪日子后，规则多出的部分就没了", "p_robust.png", 540, [
    "每个点是一个窗口的平均，黑线是这些窗口的平均；雪球一栏的浅蓝虚线是同一样本里不加条件的带宽本身。",
    f"另外 249 只股票：条件是在 711 只上找到的，这 249 只之后用于复核（早先也参与过个别取舍，例如净 delta 上限 7.5% 因为在这里尾部超标而被否掉）。它是不平衡的样本（2019 年 87 只，逐年增加到 249 只，没有 2018 年窗口）。"
    f"两条规则每个窗口都比每日对冲好（卖出雪球 {sg(RB[(HOLD, 'snowball')]['mean'])}、卖出 call {sg(RB[(HOLD, 'call')]['mean'])}）；但卖出 call 强收次日的个股部分在 {('、'.join(hc_bad) + ' 年') if hc_bad else '各年'}约为 0（那一年合计只有 {sg(RB[(HOLD, 'call')]['worst'], 1)}）。7 月起息两条规则每个窗口为正。",
    f"没看过的 2016–2017 年：卖出 call 两年都为正（{sg(yv('call', '2016'))} / {sg(yv('call', '2017'))}）；卖出雪球 2016 年 {sg(yv('snowball', '2016'))}，尾部 {sg(RB[(EARLY, 'snowball')]['tail_worst'])}，超过尾部限额。（{LIMIT}。）",
    f"安慰剂：每份合约里同样多的强收标记随机挪到别的日子。卖出 call 增益变成 {sg(RB[(PLAC, 'call')]['mean'])}（{RB[(PLAC, 'call')]['years_pos']}/9 个窗口为正）；"
    f"卖出雪球变成 {sg(RB[(PLAC, 'snowball')]['mean'])}，比不加条件的带宽本身（{sg(RB[(PLAC, 'snowball')]['band'])}）还低：带宽本身的增益还在，条件多出的那部分没了。增益来自“强收日”这个信号，不是来自规则的形式。"],
    post='<div class="small">' + table(["样本", "", "平均", "为正窗口", "最差窗口", "尾部（最差）", "改进的合约", "雪球：带宽本身"], rb_body, text_cols=2) + "</div>"))

# ── 10. 参数 ──
th = {st: [f(r["dpnl"]) for r in ofat(st, "711", "强收阈值")] for st in ST}
adv = {st: {f(r["value"]): f(r["dpnl"]) for r in ofat(st, "711", "成交额门槛")} for st in ST}
adv_h = {f(r["value"]): f(r["dpnl"]) for r in ofat("call", "另外249", "成交额门槛")}
z_inf = [r for r in ofat("call", "711", "|涨跌| 保护") if f(r["value"]) > 50][0]
bad = [(r["sample"], r["structure"], r["param"], r["value"], r["years_pos"], r["n_years"], f(r["worst_year"])) for r in OF if int(r["years_pos"]) < int(r["n_years"])]
sections.append(page("参数：最终取值不在尖峰上", "p_params.png", 760, [
    "三个参数是看了结果才定的，所以一次只改一个，看附近的取值是不是也好。圈是最终取值；实线卖出雪球，虚线卖出 call；蓝 711 只，紫另外 249 只（都是先在窗口内平均、再对窗口平均）。",
    f"收盘位置阈值 0.7 / 0.8 / 0.9：卖出雪球 {' / '.join(sg(v) for v in th['snowball'])}，卖出 call {' / '.join(sg(v) for v in th['call'])}（711 只）。",
    f"成交额门槛 0 / 0.5 / 1 / 2 / 3 亿：卖出雪球 {' / '.join(sg(adv['snowball'][v]) for v in sorted(adv['snowball']))}，卖出 call {' / '.join(sg(adv['call'][v]) for v in sorted(adv['call']))}（711 只）。"
    f"call 在 1 亿以上开始下降；另外 249 只上 call 是 {' / '.join(sg(adv_h[v]) for v in sorted(adv_h))}。1 亿是看了结果后定的，这一点要如实说。",
    "不是每个取值都每个窗口为正：" + "；".join(f"{'711 只' if b[0] == '711' else '另外 249 只'} {ST[b[1]]} {b[2]} = {(f'{f(b[3]) / 1e8:g} 亿' if b[2] == '成交额门槛' else ('不限' if f(b[3]) > 50 else f'{f(b[3]):g}'))}：{b[4]}/{b[5]}，最差窗口 {sg(b[6], 1)}" for b in bad) + "。"]))

# ── 11. 整本账 ──
sections.append(page("整本账：逐日累计", "p_book.png", 760, [
    "每只股票每年一份合约同时持有，每天“最终规则 − 每日对冲”的平均，连续累计 2016–2025 年（灰色是设计时没看过的两年）。",
    f"卖出雪球：{BK['snowball']['years_pos']}/{BK['snowball']['n_years']} 年为正（2016 年为负），最差一天 {sg(BK['snowball']['worst_day'], 1)}bp（{BK['snowball']['worst_day_date']}），"
    f"最差 20 天 {sg(BK['snowball']['worst_20d'], 1)}（到 {BK['snowball']['worst_20d_end']}），最大回撤 {sg(BK['snowball']['max_drawdown'], 1)}（到 {BK['snowball']['max_dd_end']}，即 2016 年那一段，约 {f(BK['snowball']['dd_over_year']):.1f} 年的平均增益）。"
    f"曲线在几段大行情里跳涨（2018、2019、2020、2024 年初），2018–2025 年的增益有 {pct(BK['snowball']['jan_feb_share_18'])} 落在 1–2 月；从年度归因看这与带宽的市场部分一致（逐日没有单独拆）。",
    f"卖出 call：{BK['call']['years_pos']}/{BK['call']['n_years']} 年为正，最差一天 {sg(BK['call']['worst_day'], 1)}bp（{BK['call']['worst_day_date']}），"
    f"最差 20 天 {sg(BK['call']['worst_20d'], 1)}（到 {BK['call']['worst_20d_end']}），最大回撤 {sg(BK['call']['max_drawdown'], 1)}（到 {BK['call']['max_dd_end']}，即 2024 年初小盘股急跌那一段），相当于 {f(BK['call']['dd_over_year']):.1f} 年的平均增益。"
    "图上它看起来平稳，是因为和雪球共用一个纵轴；按自己的增益算，回撤并不小。"]))

# ── 12. 局限 ──
sections.append(f"""
<h2>使用条件与局限（推介时要一起说）</h2>
<ul>
<li><b>只算了手续费</b>（买入万 2、卖出万 7），没有冲击成本；单合约对冲；每天收盘按收盘价成交。</li>
<li><b>信号用的是收盘价本身</b>。实盘要在收盘前几分钟按当时的价格判断，会有判断误差，增益会打折扣。</li>
<li><b>卖出雪球带宽的市场部分（{sg(AB['市场'])}bp）是趋势暴露</b>：2016 年这一项为 {sg(yv('snowball', '2016', '市场', BASE))}，卖出雪球当年合计 {sg(yv('snowball', '2016'))}。可以承诺的是不含市场部分的 {sg(ex18['snowball'])}bp。</li>
<li><b>强收条件对卖出雪球的净贡献不是每年为正</b>（{npos('snowball', 'dpnl', WALL, '条件')}/{len(WALL)}）：它每年都补回个股部分，但有的年份少拿的趋势更多。</li>
<li><b>效应大小逐年差别大</b>：每次强收后的反转 2018 年约 {sg(rev_rule['2018'], 0)}bp，2024 年约 {sg(rev_rule['2024'], 0)}bp；规则带来的个股部分近几年比 2018–2022 年小。近年合计没有变小，靠的是规则生效的天数变多，以及 call 在几年里为正的市场部分。需要每年复核。</li>
<li><b>成交额门槛 1 亿是看了结果后定的</b>；附近的取值也都有效，但不是事先定的。</li>
<li><b>单份合约一年里不一定更好</b>：卖出 call 约 {pct(R['call']['share_pos'])}、卖出雪球约 {pct(R['snowball']['share_pos'])} 的合约-年改进，其余变差或不变；好处体现在整本账上。</li>
<li>只研究了这两种合约（1 年雪球 KI 75% / KO 100%，1 年平值 call）和 711 + 249 只深市个股。宽基指数没有用这两条最终规则验证过。</li>
</ul>
<h2>口径</h2>
<ul class="note">
<li>定价：op 库的 BS（雪球有限差分、call 解析），只有 vol 每日更新（HV20 / 60 / 120 / 250 按 0.15 / 0.25 / 0.30 / 0.30 加权），r = 2%；障碍附近对冲目标的 |delta| 上限为 2（对冲股数不超过 2 倍名义本金）。雪球敲出或到期后在同一收盘续作，窗口内一直有仓位。</li>
<li>“比每日对冲多赚”= 该规则全年 P&L − 每日对冲全年 P&L（每份合约，bp 名义本金），先在每个窗口内对合约平均，再对窗口平均。2018 以后 = 2018–2025 和近 1 年（2025-10-30 至 2026-10-30，与 2025 年窗口重叠两个月）共 9 个窗口；2016、2017 年分别有 568、650 只股票（另一些当时还没有足够的行情），2016 年从 2 月开始。</li>
<li>市场部分 = 净 delta × 涨跌中的“当年 beta × 711 只等权收益”那一部分（“大盘”指这 711 只的等权组合，不是某个指数），其余是个股部分。{LIMIT}。</li>
<li>本材料的强收信号修正了 9 只股票的价格尺度问题（复权收盘与当天最高 / 最低不在同一尺度），数字与之前的报告略有差别（卖出雪球 +60.5 → +60.9，卖出 call +18.4 → +18.5）。</li>
<li>脚本：src/pitch_attrib.py（归因、安慰剂、整本账、面板统计）、src/pitch_figs.py（图）、src/final_ofat.py（参数）、report/build_pitch_pdf.py（本文件）。</li>
</ul>
""")

arch = pymupdf.Archive(str(PD))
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
    tw.append((36, PAGE.height - 16), "711 只深市个股 · 只算手续费 · 每天收盘按收盘价对冲 · 卖方视角", font=font, fontsize=8)
    tw.append((PAGE.width - 60, PAGE.height - 16), f"{i + 1} / {len(doc)}", font=font, fontsize=8)
    tw.write_text(pg, color=(0.36, 0.42, 0.48))
doc.saveIncr()
print(OUTFILE, len(doc), "页")
