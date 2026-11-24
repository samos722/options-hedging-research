"""第三阶段一页总结（给带教，2026-11-02）：加入冲击成本后的对冲规则。数字从 outputs/stocks/grid711/p3/ 读取。

python -m report.build_onepage_p3_pdf   （需要 PyMuPDF）
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "stocks" / "grid711" / "p3"
IMP = ROOT / "outputs" / "stocks" / "grid711" / "impact"
OUTFILE = ROOT / "report" / "exports" / "一页总结_第三阶段_加冲击成本.pdf"
CASES = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]
C_REC = ("step12", "Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）")
S_REC = ("step11", "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板")
S_ALT = ("step10", "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟")


def rows(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f(v):
    return float(v)


def sg(v, nd=1):
    s = f"{f(v):+.{nd}f}"
    return "0" if f(s) == 0 else s


def get(tag, st, rule, sc):
    out = {}
    for r in rows(D / f"{tag}_summary.csv"):
        if r["structure"] == st and r["rule"] == rule and r["scenario"] == sc and r["period"] == "主样本":
            out[(r["sample"], r["kind"])] = r
    return out


def line(tag, st, rule, sc):
    x = get(tag, st, rule, sc)
    if not x:
        return None
    cells = [f"{sg(x[c]['vs_inc'])}（{sg(x[c]['d_cvar5_inc'], 0)}）" if c in x else "—" for c in CASES]
    ok = x.get(("711", "1 月起息"), {}).get("better") == "True"
    return cells + ["是" if ok else "否"]


if not get(S_REC[0], "snowball", S_REC[1], "主口径"):
    S_REC = S_ALT
cal = {(r["structure"], r["scenario"], r["rule"]): r for r in rows(IMP / "summary_cal.csv") if r["sample"] == "711" and r["kind"] == "1 月起息"}
dc = {st: (f(cal[(st, "只算手续费", "每日对冲")]["cost"]), f(cal[(st, "文献校准·300 万", "每日对冲")]["cost"])) for st in ("call", "snowball")} if cal else {}
RS = {(r["structure"], r["scenario"], r["sample"], r["kind"]): r for r in rows(D / "rec_stats.csv")}


def tab(rec, st):
    body = []
    for sc, lab in (("主口径", "手续费 + 冲击（主口径）"), ("只算手续费", "只算手续费"), ("整本账 3000 万", "整本账 3000 万")):
        ln = line(rec[0], st, rec[1], sc)
        if ln:
            body.append([lab] + ln)
    h = "".join(f"<th>{c}</th>" for c in ["成本口径", "711 只 · 1 月起息", "711 只 · 7 月起息", "另外 249 只", "比现任好"])
    return "<table><tr>" + h + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body) + "</table>"


CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 9.2px; color: #1b2a3a; line-height: 1.42;}
h1 {font-size: 16px; font-weight: bold; margin: 0 0 2px 0;}
h3 {font-size: 10.5px; font-weight: bold; margin: 5px 0 2px 0;}
p {margin: 0 0 3px 0;}
.sub {color: #52514e; font-size: 8.4px; margin-bottom: 4px;}
ul {margin: 0 0 2px 0; padding-left: 12px;}
li {margin-bottom: 1.5px;}
table {border-collapse: collapse; margin: 2px 0 3px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 8.2px; padding: 1.5px 5px;}
td {font-size: 8.2px; padding: 1px 5px; border-bottom: 0.5px solid #d5dce3;}
.ask {background-color: #eef4fb; padding: 3px 6px; margin-top: 3px;}
"""

html = f"""
<h1>第三阶段一页总结：加入冲击成本后的对冲规则</h1>
<p class="sub">样本：711 只深市个股，另 249 只、7 月起息作检验。合约：卖出 1 年期平值 call、卖出雪球（KI 75% 每日、KO 100% 每月）。每天收盘按收盘价对冲；手续费买入万 2、卖出万 7；每份 300 万元按手取整；前复权；收盘涨停买不进 / 跌停卖不出（已改正 ST 股 5% 涨跌停）。<br/>
<b>新增：冲击成本</b> = Y·σ·√(单量 / 日均成交额)，单量 &lt; 0.1% 日成交额时改为线性（Bucci 等 2019），Y = 0.5（文献范围约 0.2–0.65）。数字是 2018–2025 年和近 1 年 9 个窗口的平均，bp 名义本金 / 年；格子里是"比现任规则多赚（最差 5% 合约相对现任）"。</p>
<h3>1. 冲击成本不小：每日对冲一年的交易成本，卖出 call {dc.get('call', (0, 0))[0]:.0f} → {dc.get('call', (0, 0))[1]:.0f}bp，卖出雪球 {dc.get('snowball', (0, 0))[0]:.0f} → {dc.get('snowball', (0, 0))[1]:.0f}bp</h3>
<ul><li>单份合约的典型单子只占成交额 0.02%–0.04%，冲击很小；但交易金额集中在少数大单上（99% 分位占 0.6%–1.6%），大单落在平方根段。参数没有用 A 股成交校准，需要交易台的实际滑点来定。</li></ul>
<h3>2. 卖出 call：{C_REC[1]}（Zakamouline 近似最优带 γ1000 + 上限 5% + 强收日顺势不追；强收日加上"收盘相对 VWAP 偏离 &gt; 0.25σ"和当月两融标的上的炸板日）</h3>
{tab(C_REC, 'call')}
<ul><li>几乎每天都调、只跳过最小的单子，一年少付约 {f(RS[('call', '主口径', '711', '1 月起息')]['cost_inc']) - f(RS[('call', '主口径', '711', '1 月起息')]['cost_rule']) if RS else float('nan'):.0f}bp 交易成本；γ1000–2000、VWAP 阈值 0.25–0.35σ 都是平台（0.15σ 太松，另外 249 只尾部变差）。只算手续费时多 6–7bp、尾部不达标；和试过的 33 条规则一起做多重检验，相对现任 t 2.4–3.0，在显著的边缘。炸板只用在两融标的上：伤尾部的是非两融标的的妖股，本来就不能做个股场外期权。</li></ul>
<h3>3. 卖出雪球：{S_REC[1]}（每天只调缺口的一部分，比例按流动性和波动自动定；净 delta 上限 5% → 10%）</h3>
{tab(S_REC, 'snowball')}
<ul><li>流动性好的股票调得多、差的拆得细（Almgren–Li 的最优速度）。钱主要来自晚一点、少一点调带来的敞口（long γ 跟着个股短期延续），交易成本与现任差不多；对冲误差只多约 1%。算上挑选后仍显著（t 6.6）。上限 15%、拆得更细平均更高，但误差多 3% 以上，作为限额菜单。不设上限的拆单平均高 150bp 以上，但靠少数妖股合约，不能用。</li></ul>
<h3>4. 新因子与分层</h3>
<ul><li><b>通过初筛</b>：炸板（盘中触及涨跌停、收盘没封住）次日往回走约 0.2σ；一字板 / 3 连板以上接着走更多；收盘相对 VWAP 偏离；解禁前 5 天偏跌。<b>没用</b>：两融（公布晚一天）、解禁当天、T 字板、停板后第一天。</li>
<li>炸板放进卖出 call，在非两融标的的妖股上伤尾部（成交额、涨跌幅护栏都没修好）；只用在当月两融标的上就没有这个问题，已放进推荐。放进雪球也通过。按流动性、波动率、板块、行业分层挑规则，在检验样本上都不如全体同一条。</li></ul>
<div class="ask"><b>需要您拍板</b><ul>
<li>交易台实际一笔单子付多少滑点、同一只股票上的总持仓一般多大？这决定冲击参数，也决定推荐规则的好处有多大。</li>
<li>卖出雪球的净 delta 上限能否从名义本金 5% 放宽到 10%？雪球推荐规则的好处很大一部分来自这一点（上限 7.5% 时只多 6–16bp）。</li>
<li>样本要不要改成"起息时是两融标的、不是 ST"（监管口径）？在这个口径下两条推荐规则仍然成立，幅度小一些。</li>
</ul></div>
<p class="sub">详细：report/exports/第三阶段_新成本口径下的对冲规则.pdf；过程：docs/第三阶段_研究日志.md；冲击成本依据：docs/冲击成本文献综述.md。</p>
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
