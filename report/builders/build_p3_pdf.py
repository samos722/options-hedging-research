"""第三阶段报告：新成本口径（手续费 + 文献校准冲击）下的对冲规则（2026-11-02）。数字全部从 outputs/stocks/grid711/p3/ 下的结果文件读取。

python -m report.build_p3_pdf   （需要 PyMuPDF）
"""
import csv
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "stocks" / "grid711" / "p3"
IMP = ROOT / "outputs" / "stocks" / "grid711" / "impact"
OUTFILE = ROOT / "report" / "exports" / "第三阶段_新成本口径下的对冲规则.pdf"
CASES = [("711", "1 月起息", "711 只 · 1 月起息"), ("711", "7 月起息", "711 只 · 7 月起息"), ("另外249", "1 月起息", "另外 249 只")]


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


SUM = {}
for tag in ("base", "step3", "step5b", "step6", "step7", "step9", "step10", "step11", "step12"):
    for r in rows(D / f"{tag}_summary.csv"):
        SUM.setdefault((r["structure"], r["rule"], r["scenario"], r["sample"], r["kind"], r["period"]), r)


def g(st, rule, sc="主口径", period="主样本"):
    return {c[:2]: SUM.get((st, rule, sc, c[0], c[1], period)) for c in CASES}


def better(st, rule, sc="主口径"):
    r = SUM.get((st, rule, sc, "711", "1 月起息", "主样本"))
    return r is not None and r.get("better") == "True"


def cell(r, what="vs"):
    if r is None:
        return "—"
    if what == "vs":
        return f"{sg(r['vs_inc'])}（{sg(r['d_cvar5_inc'], 0)}；{int(f(r['vs_pos']))}/{int(f(r['n_win']))}）"
    return f"{sg(r['dpnl'])}"


def rule_rows(st, rules, sc="主口径"):
    out = []
    for nm, label in rules:
        x = g(st, nm, sc)
        if all(v is None for v in x.values()):
            continue
        out.append([label] + [cell(x[c[:2]]) for c in CASES] + ["是" if better(st, nm, sc) else "否"])
    return out


CSS = """
@font-face {font-family: zh; src: url("Hiragino Sans GB.ttc");}
@font-face {font-family: zh; font-weight: bold; src: url("STHeiti Medium.ttc");}
* {font-family: zh;}
body {font-size: 10.2px; color: #1b2a3a; line-height: 1.5;}
h1 {font-size: 20px; font-weight: bold; margin: 0 0 4px 0;}
h2 {font-size: 15px; font-weight: bold; margin: 0 0 6px 0;}
p {margin: 0 0 4px 0;}
.sub {color: #52514e; font-size: 9.6px; margin-bottom: 6px;}
.note {color: #52514e; font-size: 8.8px;}
ul {margin: 0 0 4px 0; padding-left: 14px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 6px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 8.8px; padding: 2.5px 6px;}
td {font-size: 8.8px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3;}
td.n {text-align: right;}
"""


def table(head, body, text_cols=1):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for r in body:
        out.append("<tr>" + "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r)) + "</tr>")
    return f'<table><tr>{h}</tr>{"".join(out)}</table>'


HEAD = ["规则", "711 只 · 1 月起息", "711 只 · 7 月起息", "另外 249 只", "比现任好"]
sections = []


def add(html):
    sections.append(html)


# ── 数据准备 ──
C_REC = "Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）"
C_BASE = "Zakamouline γ1000 + 强收 + VWAP 并集"
S_REC = "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板"
RS = {(r["structure"], r["scenario"], r["sample"], r["kind"]): r for r in rows(D / "rec_stats.csv")}
def rs(st, k, sc="主口径", smp="711", kd="1 月起息"):
    r = RS.get((st, sc, smp, kd))
    return f(r[k]) if r else float("nan")
inc_c, inc_s = g("call", "最终规则"), g("snowball", "最终规则 + 涨跌停推迟")
cal = {(r["sample"], r["kind"], r["structure"], r["scenario"], r["rule"]): r for r in rows(IMP / "summary_cal.csv")}
dly_cost = {st: {sc: f(cal[("711", "1 月起息", st, sc, "每日对冲")]["cost"]) for sc in ("只算手续费", "文献校准·300 万", "文献校准·3000 万")}
            for st in ("call", "snowball")} if cal else {}
LS = {(r["test"], r["y"], r["period"]): r for r in rows(D / "limits_screen.csv")}
FS = {(r["factor"], r["period"]): r for r in rows(D / "flow_screen.csv")}
SEGC = rows(D / "segments_composite.csv")
SPA = rows(D / "spa_p3.csv")
ELIG = {}
for t in ("step12", "step9_step10_step11", "step6"):
    for r in rows(D / f"eligible_{t}.csv"):
        ELIG.setdefault((r["structure"], r["rule"], r["sample"], r["kind"]), r)


def rec_line(st, rule, inc):
    x = g(st, rule)
    return " / ".join(sg(x[c[:2]]["vs_inc"]) if x[c[:2]] else "—" for c in CASES)


# ── 1. 一页结论 ──
add(f"""
<h1>第三阶段：新成本口径下的对冲规则</h1>
<p class="sub">711 只深市个股（另 249 只、7 月起息作检验）· 每天收盘按收盘价对冲 · 手续费买入万 2、卖出万 7 · 每份合约 300 万元、按手取整、前复权 · 收盘涨停买不进 / 跌停卖不出（已改正 ST 股的 5% 涨跌停）·
<b>主口径另计冲击成本</b>：小单线性、大单平方根（Bucci 等 2019），Y = 0.5、拐点 φ* = 0.1% 日成交额。数字是 2018–2025 年和近 1 年共 9 个窗口的平均（bp 名义本金 / 年）。</p>
<ul>
<li><b>冲击成本不可忽略</b>：按文献校准的模型，每日对冲一年的交易成本卖出 call {dly_cost.get('call', {}).get('只算手续费', float('nan')):.0f} → {dly_cost.get('call', {}).get('文献校准·300 万', float('nan')):.0f}bp、卖出雪球 {dly_cost.get('snowball', {}).get('只算手续费', float('nan')):.0f} → {dly_cost.get('snowball', {}).get('文献校准·300 万', float('nan')):.0f}bp。小单冲击很小，但交易金额集中在少数大单上，大单落在平方根段。</li>
<li><b>卖出 call 推荐</b>：{C_REC}（Zakamouline γ1000 不交易带 + 上限 5% + 强收日顺势那笔不追；强收日再加上"收盘相对 VWAP 偏离 > 0.25σ"的日子，以及当月两融标的上的炸板日）。比现任规则（每日对冲 + 强收）多赚 {rec_line('call', C_REC, inc_c)}bp，三种设定都按事先的标准通过。钱主要是省下的交易成本（一年 {rs('call', 'cost_rule'):.0f} 对现任 {rs('call', 'cost_inc'):.0f}bp），单份合约中位数 {rs('call', 'median'):+.1f}、和平均差不多；只算手续费时多 6–7bp，但另外 249 只尾部不达标。<b>和第三阶段试过的 33 条规则一起做多重检验，相对现任 t = 2.4 / 2.6 / 3.0（块长 5 / 20 / 60 天，临界 2.57），在显著的边缘</b>；不加炸板的基础版 t 1.9–2.4，不显著。</li>
<li><b>卖出雪球推荐</b>：{S_REC}（每天只调缺口的一部分，比例按每只股票的流动性和波动自动定、中位数股票约一半；净 delta 上限从 5% 放宽到 10%；炸板日逆势那笔调到目标）。比现任规则（WW γ30 + 上限 5% + 强收 + 涨跌停推迟）多赚 {rec_line('snowball', S_REC, inc_s)}bp，按标准通过、尾部更好，算上挑选后仍显著（t 6.6）。它一年的交易成本和现任几乎一样（{rs('snowball', 'cost_rule'):.0f} 对 {rs('snowball', 'cost_inc'):.0f}bp），钱主要来自晚一点、少一点调带来的敞口（long γ 跟着个股短期延续），不是省成本；对冲误差只多约 1%。</li>
<li><b>新因子</b>：炸板（盘中触及涨跌停、收盘没封住）次日往回走约 0.2σ，一字板 / 3 连板以上次日接着走得更多；收盘相对 VWAP 偏离、解禁前 5 天也有信息。两融数据对次日择时没有用。炸板放进卖出 call，在非两融标的的妖股上伤尾部（加护栏也没修好），只用在当月两融标的上就没问题，已放进推荐；放进雪球也通过。</li>
<li><b>分层</b>：按流动性、波动率、板块、行业给不同规则，在检验样本上都不如全体用同一条（卖出 call 过拟合明显）；雪球按波动率分层也不如全体都用拆单 + 10% 上限。流动性差异用"按流动性自适应的拆单比例"这种有理论依据的方式处理。</li>
<li><b>没用的</b>：不设上限的拆单（平均高 150–240bp，但靠少数妖股合约，单份合约中位数只多 17bp，误差多 15%–25%）；雪球敲入线附近放宽 / 强制；两融；解禁当天；T 字板；停板后第一天。</li>
</ul>
""")

# ── 2. 口径 ──
add(f"""
<h2>口径：冲击成本模型和 ST 改正</h2>
<ul>
<li><b>冲击成本</b>：每笔成本率 = 手续费 + Y·σ_日·√φ·min(1, √(φ/φ*))，φ = 成交金额 / 前 20 日平均成交额。φ &lt; 0.1% 时线性、以上平方根（Bucci、Benzaquen、Lillo、Bouchaud 2019；Zarinelli 等 2015；Sato–Kanazawa 2024），Y = 0.5（文献换算到收盘价口径约 0.2–0.65）。
以前用的 η = 0.7、全程平方根是我自己定的、没校准，对单份合约的小单高估 2–5 倍。WW / Zakamouline 的带宽按"手续费 + 典型一笔（2% 名义本金）的冲击"定宽。</li>
<li><b>量级</b>：711 只单日成交额中位数 1.61 亿、平均 4.42 亿；每份 300 万的合约每日对冲一笔中位数 call 4 万元、雪球 7.8 万元（占成交额 0.02%–0.04%），99% 分位占 0.6%–1.6%。</li>
<li><b>敏感性</b>：只算手续费；整本账 3000 万（同一只股票约 10 份合约一起对冲）。</li>
<li><b>ST 改正</b>：limits.py 原来按 10% 判断涨跌停，漏掉了主板 ST 的 5% 涨跌停（711 只里 39 只主板股有 ST 期间，2016 以后 1493 天）。用深交所简称变更定起止日；数据核对 2025-07-07 以后主板 ST 仍是 5%。</li>
<li><b>评价规程（每一步跑之前写定）</b>：和现任规则同一份合约配对比；"比现任好" = 三种设定都多赚、711 只 1 月起息按窗口的 95% 区间不含 0 且至少 7/9 个窗口更好、三种设定最差 5% 合约都不比现任差 5bp 以上且对冲误差不多 2% 以上。因子初筛 = |t| ≥ 3、至少 7/9 年同号、2016–2017 同号、效应 ≥ 0.02σ、BHY。</li>
</ul>
<p class="note">依据：docs/冲击成本文献综述.md（约 48 篇）；docs/第三阶段_研究日志.md。</p>
""")

# ── 3. 卖出 call ──
CALL_RULES = [("最终规则", "现任：每日对冲 + 强收"), ("Zakamouline γ1000 + 上限 5% + 强收", "Zakamouline γ1000 + 强收"),
              ("Zakamouline γ2000 + 强收（相邻 γ）", "Zakamouline γ2000 + 强收（相邻）"), ("Zakamouline γ500 + 强收（相邻 γ）", "Zakamouline γ500 + 强收（相邻）"),
              (C_BASE, "基础版：Zakamouline γ1000 + 强收 + VWAP 并集"), (C_REC, "<b>推荐：基础版 + 炸板（仅当月两融标的）</b>"),
              ("Zakamouline γ1000 + 强收 + VWAP 并集（阈值 0.15σ）", "同上，VWAP 阈值 0.15σ（相邻）"), ("Zakamouline γ1000 + 强收 + VWAP 并集（阈值 0.35σ）", "同上，VWAP 阈值 0.35σ（相邻）"),
              ("Zakamouline γ2000 + 强收 + VWAP 并集", "Zakamouline γ2000 + 强收 + VWAP 并集"),
              ("部分调整 50% + 上限 5% + 强收", "部分调整 50% + 强收")]
crows = rule_rows("call", CALL_RULES)
crows_fee = rule_rows("call", [r for r in CALL_RULES if r[0] in ("Zakamouline γ1000 + 上限 5% + 强收", C_BASE, C_REC)], "只算手续费")
crows_book = rule_rows("call", [r for r in CALL_RULES if r[0] in ("Zakamouline γ1000 + 上限 5% + 强收", C_BASE, C_REC)], "整本账 3000 万")
add(f"""
<h2>卖出 call：Zakamouline 带 + 强收（+ VWAP）在有冲击时比现任好</h2>
<p class="sub">格子里：比现任多赚（最差 5% 合约相对现任；比现任好的窗口）。主口径。</p>
{table(HEAD, crows, text_cols=5)}
<p class="sub">同两条规则在其他成本口径下：</p>
{table(["规则（只算手续费）"] + HEAD[1:], crows_fee, text_cols=5)}
{table(["规则（整本账 3000 万）"] + HEAD[1:], crows_book, text_cols=5)}
<ul>
<li>Zakamouline 近似最优带（论文式 20–22）在 γ1000–2000 是平台：几乎每天都调，只跳过最小的单子，有冲击时省得多。</li>
<li>VWAP 并集：把"收盘相对当日 VWAP 偏离 > 0.25σ"的日子也当强收日，阈值 0.25–0.35σ 是平台、0.15σ 太松。炸板只在当月两融标的上用：炸板伤尾部的合约是非两融标的的妖股，按规定本来就不能做个股场外期权（第 4 页）。</li>
</ul>
""")

# ── 4. call 没过的 ──
CALL_NO = [("现任 + 炸板", "现任 + 炸板"), ("现任 + 炸板（成交额 ≥1 亿）", "现任 + 炸板（护栏：成交额 ≥1 亿）"),
           ("现任 + 炸板（成交额 ≥1 亿、|涨跌| ≤2σ）", "现任 + 炸板（护栏：再加 |涨跌| ≤2σ）"), ("现任 + 近期涨跌停（成交额 ≥1 亿、|涨跌| ≤2σ）", "现任 + 近期涨跌停（护栏）"),
           ("Zakamouline γ1000 + 强收 + 炸板", "Zakamouline γ1000 + 强收 + 炸板"), ("Zakamouline γ1000 + 强收 + 三者", "Zakamouline γ1000 + 强收 + 炸板 + VWAP + 解禁"),
           ("现任 + VWAP 并集", "现任 + VWAP 并集"), ("VWAP 替换收盘位置", "VWAP 替换收盘位置"), ("现任 + 解禁前不买", "现任 + 解禁前不买")]
add(f"""
<h2>卖出 call：没通过的，以及为什么</h2>
{table(HEAD, rule_rows("call", CALL_NO), text_cols=5)}
<ul>
<li><b>炸板、近期涨跌停的均值是真的，但伤尾部</b>：平均往回走，可连续拉升的妖股会一路接着涨，卖出 call 不追那一笔正好在本来就亏得最多的合约上加亏（另外 249 只最差 5% 差 20–30bp）。用现任强收的成交额、|涨跌| 护栏也没修好。</li>
<li>只看"起息时是两融标的、不是 ST"的合约（监管口径）时，这个尾部问题小很多（妖股大多不是两融标的），但 7 月起息仍略超，只作备选。</li>
<li>VWAP 单独叠在现任上、解禁前不买：增益太小，区间含 0。</li>
</ul>
""")

# ── 5. 雪球 ──
SB_RULES = [("最终规则 + 涨跌停推迟", "现任：WW γ30 + 上限 5% + 强收 + 涨跌停推迟"), ("现任 + 炸板", "现任 + 炸板调到目标"),
            ("部分调整 50% + 上限 10% + 强收 + 涨跌停推迟", "部分调整 50% + 上限 10% + 强收 + 涨跌停推迟"), ("部分调整 50% + 上限 10% + 强收 + 涨跌停推迟 + 炸板", "同上 + 炸板"),
            ("部分调整 30% + 上限 10% + 强收 + 涨跌停推迟（相邻）", "固定拆单 30%（相邻）"),
            ("自适应拆单 γ3 + 上限 10% + 强收 + 涨跌停推迟", "按流动性自适应拆单 γ3"), ("自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟", "按流动性自适应拆单 γ6"),
            ("自适应拆单 γ12 + 上限 10% + 强收 + 涨跌停推迟", "按流动性自适应拆单 γ12"), (S_REC, "<b>推荐：自适应拆单 γ6 + 炸板</b>"),
            ("自适应拆单 γ6 + 上限 7.5% + 强收 + 涨跌停推迟（限额菜单）", "自适应 γ6，上限 7.5%（限额菜单）"), ("自适应拆单 γ6 + 上限 15.0% + 强收 + 涨跌停推迟（限额菜单）", "自适应 γ6，上限 15%（限额菜单）"),
            ("部分调整 50% + 强收 + 涨跌停推迟（不设上限）", "拆单 50%、不设上限（不采用）")]
add(f"""
<h2>卖出雪球：按流动性自适应的拆单 + 上限 10% + 炸板</h2>
<p class="sub">格子里：比现任多赚（最差 5% 合约相对现任；比现任好的窗口）。主口径。</p>
{table(HEAD, rule_rows("snowball", SB_RULES), text_cols=5)}
<ul>
<li><b>按流动性自适应</b>：每天调掉缺口的比例 a = 1 − exp(−κ)，κ = √(γ·σ_日·ADV·√φ*/(Y·N))（Almgren–Li 的最优速度，用主口径冲击公式的线性段推出），只有一个参数 γ；γ6 时中位数股票约调一半，流动性好的调得多、差的拆得细。比固定 50% 尾部更好（另外 249 只最差 5%：+10 对 −4），γ3–12 是平台。</li>
<li><b>拆单</b>：有冲击时，每天只调缺口的一部分（部分调整）比不交易带省得多，这是文献在二次 / 平方根成本下的最优形式（Almgren–Li 2016、Bank–Soner–Voß 2017）。5% 上限会逼着单子一次做完，把好处吃掉，所以放宽到 10%。</li>
<li><b>钱从哪来</b>：推荐规则主口径比现任多 {rs('snowball', 'mean'):.1f}（711 只 1 月起息），只算手续费时也有 {rs('snowball', 'mean', '只算手续费'):.1f}；一年交易成本 {rs('snowball', 'cost_rule'):.0f} 对现任 {rs('snowball', 'cost_inc'):.0f}bp，几乎一样。所以钱主要来自敞口：雪球卖方大部分时间 long γ，晚一点、少一点调就跟着个股短期延续赚钱，上限放宽到 10% 让它能拿到。单份合约中位数 {rs('snowball', 'median'):+.1f}，去掉最高 1% 后平均 {rs('snowball', 'trim_mean'):+.1f}，不靠极端值；对冲误差多约 1%，在容忍线内。拆单 30%、上限 15% 平均更高，但对冲误差多 3% 以上，作为限额菜单给交易台选。</li>
<li><b>不设上限不能用</b>：平均多 150–240bp，但单份合约中位数只多 17bp，靠少数妖股合约（一份多 1.8 万 bp），对冲误差多 15%–25%。</li>
</ul>
""")

# ── 5b. 逐年 ──
YR = {(r["structure"], r["scenario"], r["window"]): r for r in rows(D / "rec_years.csv")}
if YR:
    wins = ["2016", "2017"] + [str(y) for y in range(2018, 2026)] + ["last1y"]
    yb = []
    for w in wins:
        cells = []
        for st in ("call", "snowball"):
            for sc in ("主口径", "只算手续费"):
                r = YR.get((st, sc, w))
                cells.append(f"{sg(r['vs_inc'])}（{sg(r['d_cvar5_inc'], 0)}）" if r else "—")
        yb.append([("近 1 年" if w == "last1y" else w) + ("（没参与研究）" if w in ("2016", "2017") else "")] + cells)
    add(f"""
<h2>逐年：两条推荐规则每个窗口比现任多赚多少</h2>
<p class="sub">711 只 1 月起息。格子里：比现任多赚（最差 5% 合约相对现任），bp 名义本金。</p>
{table(["窗口", "call 推荐 · 主口径", "call 推荐 · 只算手续费", "雪球推荐 · 主口径", "雪球推荐 · 只算手续费"], yb, text_cols=1)}
<ul>
<li>雪球推荐规则每个窗口都比现任好（含没参与研究的 2016、2017 年）。</li>
<li>call 推荐规则幅度小、年份之间有波动，与多重检验处在显著边缘一致。</li>
</ul>
""")

# ── 6. 涨跌停结构与资金面因子 ──
def lrow(test, label):
    a, b = LS.get((test, "a1", "2018 以后")), LS.get((test, "a2", "2018 以后"))
    if a is None:
        return None
    e = LS.get((test, "a1", "2016–2017"))
    ok = "通过" if (a.get("pass") == "True" or (b and b.get("pass") == "True")) else "没通过"
    return [label, a["n_on"], f"{f(a['coef']):+.2f}（{f(a['t']):.1f}）", f"{f(b['coef']):+.2f}（{f(b['t']):.1f}）" if b else "—",
            f"{int(f(a['years_same']))}/9", f"{f(e['coef']):+.2f}" if e else "—", ok]


lt = [x for x in (lrow("1 一字板", "一字板（比其他涨跌停）"), lrow("1 T 字板", "T 字板"), lrow("1 连板数 2", "连板数 2（比首板）"),
                  lrow("1 连板数 3+", "连板数 3+"), lrow("2 炸板", "炸板（触及涨跌停、收盘没封住）"), lrow("3 停板后第一天", "停板后第一天")) if x]
ft = []
for k, label in (("f1", "收盘相对 VWAP 偏离"), ("f2", "融资买入占比（t−1）"), ("f3", "融资余额 5 日变化（t−1）"), ("f4", "杠杆 × 下跌日（t−1）"),
                 ("f5", "解禁前 5 天（≥1% 流通市值）"), ("f6", "解禁当天")):
    r, e = FS.get((k, "2018 以后")), FS.get((k, "2016–2017"))
    if r:
        ft.append([label, f"{f(r['coef']):+.3f}", f"{f(r['t']):.1f}", f"{int(f(r['years_same']))}/{int(f(r['n_years']))}", f"{f(e['coef']):+.3f}" if e else "—",
                   "通过" if r.get("pass") == "True" else "没通过"])
add(f"""
<h2>新因子：涨跌停结构、资金面与事件</h2>
<p class="sub">面板回归，711 只，2018 以后，因变量是沿方向对齐的次日（及 t+1..t+2）收益 / σ，按日期聚类；BHY 多重检验。</p>
{table(["涨跌停结构", "事件数", "t+1 系数（t）", "t+2 累计（t）", "同号年份", "2016–2017", "初筛"], lt, text_cols=7)}
{table(["资金面与事件（连续因子为 1 个标准差的效应）", "系数（σ）", "t", "同号年份", "2016–2017", "初筛"], ft, text_cols=6)}
<ul>
<li>一字板、连板之后接着走得多，主要是第二天继续封板：现有的"涨跌停日推迟"已覆盖，卖出 call 在这些日子本来就成交不了。</li>
<li>两融数据下一交易日开盘前才公布，收盘对冲时只能用 t−1 的，对次日择时没有信息。</li>
</ul>
""")

# ── 7. 分层与监管口径 ──
segt = [[r["rule"], f"{CASES[[c[0] + c[1] for c in CASES].index(r['sample'] + r['kind'])][2]}", sg(r["vs_inc"]), sg(r["d_cvar5_inc"], 0), f"{r['vs_pos']}/{r['n_win']}",
         "是" if r["better"] == "True" else "否"] for r in SEGC]
el = []
for st, rule, label in (("call", C_REC, "call 推荐"), ("call", C_BASE, "call 基础版"),
                        ("snowball", S_REC, "雪球推荐"), ("snowball", "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟", "雪球：自适应拆单 γ6")):
    x = [ELIG.get((st, rule, c[0], c[1])) for c in CASES]
    if any(x):
        el.append([label] + [f"{sg(v['vs_inc'])}（{sg(v['d_cvar5_inc'], 0)}；{v['vs_pos']}）" if v else "—" for v in x])
add(f"""
<h2>分层定规则、监管口径</h2>
<ul>
<li><b>分层</b>：在 711 只 1 月起息上给每一层（流动性 / 波动率 / 板块 / 行业，起息日分档）挑规则，再到 7 月起息和另外 249 只上检验。卖出 call 的分层组合都不如"全体同一条"，尾部更差（过拟合）。雪球事先写定的两个分层组合（高波动用不设上限的拆单）没过；看结果后加的"高波动用拆单 + 10% 上限"通过，但不如全体都用这条：</li>
</ul>
{table(["分层组合（雪球）", "设定", "比现任多", "最差 5%", "更好窗口", "通过"], segt, text_cols=2)}
<ul>
<li><b>监管口径</b>（只看起息时是两融标的、不是 ST 的合约，中证协 104 号文第 17、18 条）：比现任多（最差 5%；更好窗口）：</li>
</ul>
{table(["规则"] + [c[2] for c in CASES], el, text_cols=4)}
""")

# ── 8. 多重检验 ──
SPA_NOTE = {"call": "call 推荐规则在块长 20、60 天时算上挑选后显著，块长 5 天时差一点（2.4 对 2.57），处在显著的边缘；不加炸板的基础版不显著。"
                    "带炸板、但不限两融标的的几条均值更显著，可另外 249 只的尾部超标。",
            "snowball": "雪球推荐规则算上挑选后仍显著。排在它前面的是不设上限、上限 15% 或拆得更细的版本，平均更高，但对冲误差或尾部超标。"}
if SPA:
    sp = [r for r in SPA if r["mean_block"] == "5" and r["base"] == "对现任"]
    tb = {(r["structure"], r["rule"], r["mean_block"]): r for r in SPA if r["base"] == "对现任"}
    REC = {"call": C_REC, "snowball": S_REC}
    blocks = []
    for st in ("call", "snowball"):
        x = sorted([r for r in sp if r["structure"] == st], key=lambda r: -f(r["t"]))[:6]
        rr = [r for r in sp if r["structure"] == st and r["rule"] == REC[st]]
        if rr and rr[0] not in x:
            x = x + rr
        if not x:
            continue
        add_rows = [[("<b>推荐：</b>" if r["rule"] == REC[st] else "") + r["rule"], f"{f(r['ann']):+.1f}",
                     " / ".join(f"{f(tb[(st, r['rule'], b)]['t']):.1f}" for b in ("5", "20", "60") if (st, r["rule"], b) in tb),
                     "显著" if r["stepm"] == "True" else "—"] for r in x]
        blocks.append(f"<p><b>{'卖出 call' if st == 'call' else '卖出雪球'}</b>：{x[0]['n_rules']} 条一起，StepM 第一步临界 t = {f(x[0]['crit1']):.2f}，SPA p = {f(x[0]['spa_p_c']):.3f}。</p>"
                      + table(["规则（按 t 排前 6，另加推荐规则）", "每年多赚（bp）", "t（块长 5 / 20 / 60）", "StepM"], add_rows, text_cols=1)
                      + f"<p class='note'>{SPA_NOTE[st]}</p>")
    sections.append("<h2>多重检验：算上挑选后，哪些规则仍显著好于现任</h2>"
                    "<p class='sub'>第三阶段试过的全部规则一起，711 只 1 月起息 2018 以后逐日“规则 − 现任”，Hansen SPA 与 Romano–Wolf StepM，平稳 bootstrap。</p>"
                    + "".join(blocks))

# ── 9. 局限 ──
add("""
<h2>要如实说的地方</h2>
<ul>
<li><b>冲击参数没有用 A 股成交校准</b>：Y、φ* 取自欧美和东京的元订单研究；单份合约的单子大多处在线性段，结论对 φ* 的取值不太敏感，但对大单的平方根系数敏感。最好的校准是交易台的实际滑点。</li>
<li><b>收盘竞价</b>：我们按收盘价成交，竞价本身不跨价差；文献表明收盘竞价比连续竞价便宜，单子超过竞价量约 10%–20% 时应拆到连续竞价（没有建模）。</li>
<li><b>雪球推荐规则的收益有一部分是敞口</b>（上限从 5% 放宽到 10%）：这是风险限额的选择，限额菜单（7.5% / 15%）给了取舍，按交易台的限额定。</li>
<li>所有阈值和规则都在 2018 以后的同一批数据上研究；2016–2017 年单独报告，效应在 2016–2017、2024 年较弱。</li>
<li>只研究了 1 年期平值 call 和 KI 75% / KO 100% 的雪球；单份合约对冲，没有整本账净额。</li>
</ul>
<p class="note">脚本：src/p3.py（框架）、src/p3_base.py、p3_limits_screen.py、p3_flow_screen.py、p3_step3.py、p3_step5b.py、p3_step6.py、p3_step7.py、p3_step9.py、p3_step10.py、p3_step11.py、p3_segments.py、p3_eligible.py、p3_spa.py；结果在 outputs/stocks/grid711/p3/；过程记录 docs/第三阶段_研究日志.md。</p>
""")

arch = pymupdf.Archive(str(ROOT / "report"))
arch.add("/System/Library/Fonts")
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -34)
writer = pymupdf.DocumentWriter(str(OUTFILE))
n_over = 0
for html in sections:
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, k = 1, 0
    while more:
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        k += 1
    n_over += k > 1
writer.close()
doc = pymupdf.open(str(OUTFILE))
n = len(doc)
doc.subset_fonts()
tmp = OUTFILE.with_suffix(".tmp.pdf")
doc.save(str(tmp), garbage=4, deflate=True)
doc.close()
tmp.replace(OUTFILE)
print(OUTFILE, n, "页", f"（{n_over} 节溢出）" if n_over else "（每节一页）")
