"""第 225 步：call 三页 PPT——单份合约 / 一个行业 / 整本账，每层一个做法和表现（研究日志"第 225 步登记"）。
数来自 src/final_levels225.py（levels.csv、industry.csv、meta.csv）和第 217 步的 seeds.csv、第 178b 步的 judge_call.csv（调仓天数）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_levels225
    <有 python-pptx 的 python> report/build_levels225.py [chart|table]   → outputs/report_levels225/call_三层.pptx（图）/ call_三层_表.pptx（表）
"""
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
SRC = P3 / "final_levels225"
OUT = ROOT / "outputs" / "report_levels225"
LATIN, EA = "Arial", "PingFang SC"
INK, INK2, MUTED = RGBColor(0x1B, 0x2A, 0x3A), RGBColor(0x52, 0x51, 0x4E), RGBColor(0x7A, 0x79, 0x74)
C30, CCL, CN = RGBColor(0x2A, 0x78, 0xD6), RGBColor(0xEB, 0x68, 0x34), RGBColor(0x1B, 0xAF, 0x7A)
CARD, GRID, LINE = RGBColor(0xF1, 0xF4, 0xF7), RGBColor(0xE3, 0xE6, 0xEA), RGBColor(0x9A, 0xA5, 0xB1)
MINUS = "−"

# 图里画的规则（同一组，三页都一样）；颜色 = 版本
R30 = [("LMKW η1000｜盘中", "有限速度"), ("WW γ1000｜盘中", "WW 带")]
RCL = [("LMKW η1000｜收盘", "有限速度"), ("WW γ1000｜收盘", "WW 带"), ("delta 容忍带 H0.075｜收盘", "容忍带")]
RN = [3, 5, 7, 10, 15]
YR = (-10, 70)
NAME = {"LMKW η1000｜盘中": ["带 + 有限速度（η1000）", "每 30 分钟检查一次"],
        "LMKW η1000｜收盘": ["带 + 有限速度（η1000）", "只在收盘调"]}


def num(x, nd=1, sign=True):
    s = f"{abs(x):.{nd}f}"
    return (MINUS if x < 0 else ("+" if sign and x > 0 else "")) + s


def _ea(rpr):
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", LATIN if tag != "a:ea" else EA)


def text(slide, x, y, w, h, runs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None, space_after=0):
    """runs：段落列表；每段是字符串或 [(文字, {size, color, bold})]。"""
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for t_, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t_
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
            _ea(r._r.get_or_add_rPr())
    return tb


def _chart_fonts(chart):
    chart.font.size = Pt(11)
    chart.font.color.rgb = INK2
    _ea(chart._chartSpace.find(qn("c:txPr")).find(qn("a:p")).find(qn("a:pPr")).find(qn("a:defRPr")))


def _label(pt, txt, pos, bold=False, color=INK):
    dl = pt.data_label
    tf = dl.text_frame
    tf.text = txt
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(11)
    r.font.bold = bold
    r.font.color.rgb = color
    _ea(r._r.get_or_add_rPr())
    dl.position = pos



def chart(slide, R, xcol, xr, lab_pos, pick, cost, box):
    """xr = (横轴最小, 最大, 刻度间隔)。lab_pos：规则名 / N / "base" → 标签位置。"""
    x, y, w, h = box
    cd = XyChartData()
    groups = [("每 30 分钟检查的带", R30), ("只在收盘调的带", RCL)]
    for nm, lst in groups:
        s_ = cd.add_series(nm)
        for r_, _ in lst:
            s_.add_data_point(R.loc[r_, xcol], R.loc[r_, "mean"])
    sn = cd.add_series("每 N 天收盘调一次（带教说的固定天数）")
    for n in RN:
        sn.add_data_point(R.loc[f"每 {n} 天（随机相位）｜收盘", xcol], R.loc[f"每 {n} 天（随机相位）｜收盘", "mean"])
    cd.add_series("每日对冲（基准）").add_data_point(0.0, 0.0)
    cd.add_series("这一层选的做法").add_data_point(R.loc[pick, xcol], R.loc[pick, "mean"])
    sl = cd.add_series(f"额度：多亏不超过 {cost:.1f}bp")
    sl.add_data_point(-cost, YR[0])
    sl.add_data_point(-cost, YR[1])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Emu(x), Emu(y), Emu(w), Emu(h), cd)
    gf.name = "chart"
    ch = gf.chart
    _chart_fonts(ch)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(11)
    style = [(C30, XL_MARKER_STYLE.CIRCLE, 10), (CCL, XL_MARKER_STYLE.CIRCLE, 10), (CN, XL_MARKER_STYLE.DIAMOND, 10),
             (INK, XL_MARKER_STYLE.SQUARE, 9), (INK, XL_MARKER_STYLE.CIRCLE, 18), (LINE, XL_MARKER_STYLE.NONE, 2)]
    for s_, (col, mk, sz) in zip(ch.plots[0].series, style):
        s_.marker.style = mk
        s_.marker.size = sz
        s_.smooth = False
        if mk != XL_MARKER_STYLE.NONE:
            s_.marker.format.fill.solid()
            s_.marker.format.fill.fore_color.rgb = col
            s_.marker.format.line.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            s_.marker.format.line.width = Pt(1)
        if s_.name.startswith("这一层"):
            s_.marker.format.fill.background()
            s_.marker.format.line.color.rgb = INK
            s_.marker.format.line.width = Pt(2)
        if s_.name.startswith("额度"):
            s_.format.line.color.rgb = LINE
            s_.format.line.width = Pt(1.5)
            s_.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            s_.format.line.fill.background()
    ser = ch.plots[0].series

    def lab(pt, key, txt, default, color=INK2):
        pos = lab_pos.get(key, default)
        if key == pick:                                                          # 选中的点外面有一圈，标签往外让一点
            txt = ("    " + txt) if pos == XL_LABEL_POSITION.RIGHT else (txt + "    " if pos == XL_LABEL_POSITION.LEFT else txt)
        _label(pt, txt, pos, color=color, bold=key == pick)
    for k, (nm, lst) in enumerate(groups):
        for i, (r_, lb) in enumerate(lst):
            lab(ser[k].points[i], r_, lb, XL_LABEL_POSITION.ABOVE)
    for i, n in enumerate(RN):
        lab(ser[2].points[i], n, f"{n} 天", XL_LABEL_POSITION.ABOVE)
    lab(ser[3].points[0], "base", "每日对冲", XL_LABEL_POSITION.BELOW, color=INK)
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = YR[0], YR[1], 10
    ca.minimum_scale, ca.maximum_scale, ca.major_unit = xr
    for ax, ttl in ((va, "平均多赚（bp / 份）"), (ca, "这一层最差的情况：规则 − 每日对冲（bp / 份，负数 = 多亏）")):
        ax.has_major_gridlines = True
        ax.major_gridlines.format.line.color.rgb = GRID
        ax.major_gridlines.format.line.width = Pt(0.75)
        ax.format.line.color.rgb = LINE
        ax.tick_labels.font.size = Pt(11)
        ax.tick_labels.font.color.rgb = INK2
        ax.tick_labels.number_format = "0;−0"
        ax.tick_labels.number_format_is_linked = False
        ax.has_title = True
        ax.axis_title.text_frame.text = ttl
        r = ax.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(12)
        r.font.bold = False
        r.font.color.rgb = INK2
        _ea(r._r.get_or_add_rPr())
    ca.crosses = XL_AXIS_CROSSES.MINIMUM                                   # 纵轴画在最左边
    va.crosses = XL_AXIS_CROSSES.MINIMUM                                   # 横轴画在最下面，不画在 0 处
    return ch


PICKFILL, HEADFILL, WHITE = RGBColor(0xE6, 0xEF, 0xFA), RGBColor(0xF1, 0xF4, 0xF7), RGBColor(0xFF, 0xFF, 0xFF)
TROWS = ([(r_, "每 30 分钟检查") for r_, _ in R30] + [(r_, "只在收盘调") for r_, _ in RCL]
         + [(f"每 {n} 天（随机相位）｜收盘", "只在收盘调") for n in RN] + [("base", "每天收盘")])
TNAME = {"LMKW η1000": "带 + 有限速度（η1000）", "WW γ1000": "WW 带（γ1000）", "delta 容忍带 H0.075": "delta 容忍带（H0.075）"}


def _border(cell, top=None, bottom=None):
    """只画上、下横线（无竖线）；None = 不画。lnX 要排在 tcPr 里填充之前。"""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, spec in (("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
    pos = 0
    for tag, spec in (("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom)):
        ln = etree.Element(qn(tag), w=str(int(Pt(spec[1])) if spec else 0))
        if spec:
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr"), val=str(spec[0]))
        else:
            etree.SubElement(ln, qn("a:noFill"))
        tcPr.insert(pos, ln)
        pos += 1


def table(slide, R, lv, rcol, rhead, pick, cost, box, note=None, risk="最差的一批", extra=""):
    """rcol：这一层的风险列；lv：single / ind / book（过没过用 pass_<lv>）；note：规则 → 过没过那格的补充。"""
    x, y, w, h = box
    cols = [("做法", 2.3, PP_ALIGN.LEFT), ("什么时候调", 1.3, PP_ALIGN.LEFT), ("平均多赚\n（bp / 份）", 1.0, PP_ALIGN.RIGHT),
            (rhead, 2.0, PP_ALIGN.RIGHT), ("过没过", 1.15, PP_ALIGN.CENTER)]
    nr = len(TROWS) + 1
    hh, rh = Inches(0.6), Inches(0.34)
    gf = slide.shapes.add_table(nr, len(cols), Emu(x), Emu(y), Emu(sum(Inches(c[1]) for c in cols)), Emu(hh + rh * (nr - 1)))
    gf.name = "table"
    tb = gf.table
    tbl = tb._tbl
    tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"    # 无样式、无网格；颜色下面逐格设
    tb.first_row = tb.horz_banding = False
    for j, c in enumerate(cols):
        tb.columns[j].width = Inches(c[1])
    tb.rows[0].height = hh
    for i in range(1, nr):
        tb.rows[i].height = rh

    def put(i, j, s, bold=False, color=INK, size=12, fill=WHITE):
        cell = tb.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        for k, line in enumerate(s.split("\n")):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = cols[j][2]
            r = p.add_run()
            r.text = line
            r.font.size = Pt(size if k == 0 else size - 1)
            r.font.bold = bold
            r.font.color.rgb = color if k == 0 else INK2
            _ea(r._r.get_or_add_rPr())
        last = i == nr - 1
        _border(cell, top=(INK, 1.0) if i == 0 else None, bottom=(INK, 1.0) if i == 0 or last else (GRID, 0.75))

    for j, c in enumerate(cols):
        put(0, j, c[0], bold=True, fill=HEADFILL)
    for i, (r_, when) in enumerate(TROWS, start=1):
        if r_ == "base":
            vals, ok, bold, fill = ["每日对冲（基准）", when, "0", "0", "—"], None, False, WHITE
        else:
            fam = r_.split("｜")[0]
            nm = TNAME.get(fam, fam.replace("（随机相位）", "调一次"))
            rv = R.loc[r_, rcol]
            rs = num(rv) + (f"（{R.loc[r_, 'ind_worst_name']}）" if rcol == "ind_worst" else "")
            ok = bool(R.loc[r_, f"pass_{lv}"])
            assert ok == (rv >= -cost), (r_, lv)                       # 这几行过不过只由这一层的风险决定
            ps = ("过" if ok else "不过") + ((note or {}).get(r_, "") if ok else "")
            vals, bold, fill = [nm, when, num(R.loc[r_, "mean"]), rs, ps], r_ == pick, PICKFILL if r_ == pick else WHITE
        for j, v in enumerate(vals):
            col = MUTED if (j == 4 and ok is False) else INK
            put(i, j, v, bold=bold, color=col, fill=fill, size=12 if j != 4 or len(v) <= 3 else 11)
    lab = f"额度：{risk}比每日对冲多亏不超过 {cost:.1f}bp 才算过；底色 = 这一层选的做法（过的里面平均多赚最大）{extra}"
    text(slide, x, y + hh + rh * (nr - 1) + Inches(0.12), w, Inches(0.3), [lab], size=11, color=INK2, name="table_note")
    return tb


def card(slide, box, name, desc, big, stats, alt_head, alt, sid):
    x, y, w, h = box
    bg = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    bg.name = f"card{sid}"
    bg.adjustments[0] = 0.04
    bg.fill.solid()
    bg.fill.fore_color.rgb = CARD
    bg.line.fill.background()
    bg.shadow.inherit = False
    pad = Inches(0.3)
    ix, iw = x + pad, w - 2 * pad
    at = lambda d: y + Inches(d)
    text(slide, ix, at(0.25), iw, Inches(0.25), ["这一层选的做法"], size=12, color=MUTED, name="card_head")
    text(slide, ix, at(0.52), iw, Inches(0.68), name, size=19, bold=True, name="card_name")
    text(slide, ix, at(1.25), iw, Inches(0.42), [desc], size=12, color=INK2, name="card_desc")
    text(slide, ix, at(1.7), iw, Inches(0.72), [[(big, dict(size=44, bold=True)), ("  bp / 份，平均多赚", dict(size=14, color=INK2))]],
         name="card_big", anchor=MSO_ANCHOR.BOTTOM)
    text(slide, ix, at(2.55), iw, Inches(0.6), stats, size=14, name="card_stats", space_after=3)
    text(slide, ix, at(3.3), iw, Inches(0.25), [alt_head], size=12, color=MUTED, name="card_alt_head")
    text(slide, ix, at(3.58), iw, h - Inches(3.58 + 0.2), alt, size=13, color=INK2, name="card_alt", space_after=3)


def main(mode="chart"):
    """mode = chart（散点图，call_三层.pptx）或 table（同样的规则和数做成表，call_三层_表.pptx）。"""
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(SRC / "levels.csv").set_index("rule")
    M = pd.read_csv(SRC / "meta.csv", index_col=0)["value"]
    I = pd.read_csv(SRC / "industry.csv")
    Sd = pd.read_csv(P3 / "final_obj217" / "seeds.csv", dtype={"seed": str})
    T = pd.read_csv(P3 / "final_intraday178b" / "judge_call.csv").set_index("rule")
    days = lambda r_: float(str(T.loc[r_, "trade_days"]).split()[0])           # 711 只 1 月起息那组，一年里调仓的天数
    cost = float(M["cost"])
    pick = {lv: R.index[R[f"pick_{lv}"]][0] for lv in ("single", "ind", "book")}
    pclose = {lv: (R.index[R[f"pick_close_{lv}"]][0] if R[f"pick_close_{lv}"].any() else None) for lv in ("single", "ind", "book")}
    assert pick["single"] == "LMKW η1000｜收盘" and pick["ind"] == pick["book"] == "LMKW η1000｜盘中", pick
    assert pclose["ind"] == "WW γ1000｜收盘" and pclose["book"] == "每 10 天（随机相位）｜收盘", pclose
    ns = {k.split("|")[1]: int(v) for k, v in M.items() if str(k).startswith("n_stock|")}
    nN = [f"每 {n} 天（随机相位）｜收盘" for n in RN]
    rngs = lambda col: f"{num(R.loc[nN, col].max(), 0)}～{num(R.loc[nN, col].min(), 0)}"

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    TX, TW = Inches(0.6), Inches(12.13)
    CH = (Inches(0.35), Inches(1.7), Inches(8.05), Inches(5.0))
    CB = (Inches(8.7), Inches(1.7), Inches(4.03), Inches(5.0))
    TB = (Inches(0.6), Inches(1.75), Inches(7.75), Inches(5.0))
    foot = [f"2021 年以后起息的 1 年期平值 call：{int(M['n_stock'])} 只股票、{int(M['n_contract']):,} 份合约；都跟“每天收盘调到 delta”比；"
            f"平均多赚 = 省下的交易成本（手续费 + 冲击）+ delta 盈亏；额度 {cost:.1f}bp = 每日对冲一份合约一年的平均交易成本，单份、行业两层用这个额度是从组合层面延伸的（我们定的）。",
            "有限速度 = 带 + 有限速度（Liu–Muhle-Karbe–Weber 2017，η1000）；WW 带 = Whalley–Wilmott 带（γ1000）；"
            "容忍带 = delta 容忍带（H0.075）。研究日志第 217、225 步。"]

    def frame(title, sub):
        s_ = prs.slides.add_slide(blank)
        text(s_, TX, Inches(0.42), TW, Inches(0.65), [title], size=30, bold=True, name="title")
        text(s_, TX, Inches(1.1), TW, Inches(0.35), [sub], size=14, color=INK2, name="subtitle")
        text(s_, TX, Inches(6.8), TW, Inches(0.6), foot, size=10, color=MUTED, name="footer")
        return s_

    P = XL_LABEL_POSITION
    # ── 第 1 页：单份合约 ──
    r1 = R.loc[pick["single"]]
    q30 = R.loc[[r_ for r_, _ in R30], "q05"]
    sd30 = R.loc[[r_ for r_, _ in R30], "sd_own"]
    s = frame("单个合约：只能贴着每天调，多赚很少",
              f"风险 = 5% 分位：有 5% 的合约比每日对冲多亏超过这个数；不超过 {cost:.1f}bp 才算过" + ("（虚线右边）" if mode == "chart" else ""))
    if mode == "table":
        table(s, R, "single", "q05", "最差 5% 的合约\n（5% 分位）", pick["single"], cost, TB, risk="5% 分位")
    else:
        chart(s, R, "q05", (-800, 80, 100), {"LMKW η1000｜收盘": P.RIGHT, "WW γ1000｜收盘": P.LEFT, "WW γ1000｜盘中": P.LEFT},
              pick["single"], cost, CH)
    card(s, CB, NAME[pick["single"]], f"一年里调约 {days(pick['single']):.0f} 天，每日对冲 245 天（1 月起息那组）", num(r1["mean"]),
         [[("5% 分位：", {}), (num(r1["q05"]) + "bp", dict(bold=True))],
          [(f"{r1.better * 100:.0f}% 的合约比每日对冲好", {})]],
         "其余的为什么不行",
         [f"每 30 分钟的带：多赚 {num(R.loc['WW γ1000｜盘中', 'mean'])}～{num(R.loc['LMKW η1000｜盘中', 'mean'])}，"
          f"自身波动还小 {abs(sd30.max()):.0f}～{abs(sd30.min()):.0f}bp；但 5% 分位 {num(q30.max())}～{num(q30.min())}",
          f"每 3～15 天：5% 分位 {rngs('q05')}"], 1)

    # ── 第 2 页：一个行业 ──
    r2 = R.loc[pick["ind"]]
    i2 = I[I.rule == pick["ind"]]
    c2 = R.loc[pclose["ind"]]
    s = frame(f"一个行业：可以每 30 分钟用带，多赚 {num(r2['mean'], 0)}",
              f"风险 = 6 个行业（每个 {min(ns.values())}～{max(ns.values())} 只）各自按起息月分批，最差的一批比每日对冲多亏多少；额度同样是 {cost:.1f}bp")
    if mode == "table":
        table(s, R, "ind", "ind_worst", "最差的一批\n（哪个行业）", pick["ind"], cost, TB)
    else:
        chart(s, R, "ind_worst", (-350, 50, 50), {"LMKW η1000｜收盘": P.RIGHT, "WW γ1000｜收盘": P.BELOW, "delta 容忍带 H0.075｜收盘": P.LEFT,
                                                  "WW γ1000｜盘中": P.LEFT}, pick["ind"], cost, CH)
    card(s, CB, NAME[pick["ind"]], f"离开 δ 周围的带才调，按一定速度调回；一年里调约 {days(pick['ind']):.0f} 天（1 月起息那组）", num(r2["mean"]),
         [[("6 个行业都多赚：", {}), (f"{num(i2['mean'].min())}～{num(i2['mean'].max())}", dict(bold=True))],
          [("最差一批：", {}), (f"{num(r2.ind_worst)}bp（{r2.ind_worst_name}）", dict(bold=True)), ("，刚好过", {})]],
         "只能在收盘调的话",
         [f"WW 带（γ1000）：{num(c2['mean'])}，最差一批 {num(c2.ind_worst)}",
          f"每 3～15 天：最差一批 {rngs('ind_worst')}，过不了"], 2)

    # ── 第 3 页：整本账 ──
    r3 = R.loc[pick["book"]]
    c3 = R.loc[pclose["book"]]
    s10 = Sd[Sd.n == 10]
    s15 = Sd[Sd.n == 15]
    n_bad = int((s10.c2.astype(str) != "True").sum())
    s = frame("整本账：每 30 分钟的带最好；只在收盘调，每 10 天大多能过",
              f"风险 = 同一个起息月的 {int(M['n_stock'])} 只当一个组合（共 {int(M['n_batch'])} 批），最差的一批比每日对冲多亏多少；额度同样是 {cost:.1f}bp")
    if mode == "table":
        npass = {n: int((Sd[Sd.n == n].c2.astype(str) == "True").sum()) for n in (10, 15)}
        nseed = {n: int((Sd.n == n).sum()) for n in (10, 15)}
        table(s, R, "book", "book_worst", "最差的一批", pick["book"], cost, TB,
              note={f"每 {n} 天（随机相位）｜收盘": f"（{npass[n]}/{nseed[n]}）" for n in (10, 15)},
              extra=f"；括号 = 换 {nseed[10]} 种开始数的日子，几种能过")
    else:
        chart(s, R, "book_worst", (-120, 20, 20), {"LMKW η1000｜收盘": P.RIGHT, "WW γ1000｜收盘": P.LEFT, "WW γ1000｜盘中": P.LEFT, 15: P.LEFT},
              pick["book"], cost, CH)
    card(s, CB, NAME[pick["book"]], f"同第 2 页；2021～2025 年和近 1 年这 6 段里 {R.loc[pick['book'], 'years_pos']} 段都多赚", num(r3["mean"]),
         [[("最差一批：", {}), (num(r3.book_worst) + "bp", dict(bold=True))],
          [(f"WW 带每 30 分钟：{num(R.loc['WW γ1000｜盘中', 'mean'])}，最差 {num(R.loc['WW γ1000｜盘中', 'book_worst'])}", {})]],
         "只能在收盘调的话",
         [f"每 10 天收盘调：{num(c3['mean'])}，最差一批 {num(c3.book_worst)}",
          f"换个开始数的日子，{len(s10)} 种里 {n_bad} 种超额度（最差一批 {num(s10.book_worst.max())}～{num(s10.book_worst.min())}）",
          f"每 15 天刚好压线（{num(R.loc['每 15 天（随机相位）｜收盘', 'book_worst'])}），换起点 {len(s15)} 种里 {int((s15.c2.astype(str) != 'True').sum())} 种超额度"], 3)

    fn = OUT / ("call_三层.pptx" if mode == "chart" else "call_三层_表.pptx")
    prs.save(fn)
    print("saved", fn)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "chart")
