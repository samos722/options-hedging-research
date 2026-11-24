"""第三次重排的报告（第 227、228 步）：一本账要多大才稳、按组定做法撑不撑得住、两段都成立的高低。表为主，加打平概率曲线和前沿两张图。
数据：p3/final_book227/book_same.csv、book_roll.csv、meta.csv；p3/final_group228/select.csv、cand.csv、test.csv、years.csv、placebo.csv。
    <有 python-pptx 的 python> report/build_book229.py   → outputs/report_book229/call_账的大小与分组.pptx
"""
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_levels225 import INK, INK2, MUTED, GRID, _border, _ea, num, text  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
B7, G8 = P3 / "final_book227", P3 / "final_group228"
FIG = ROOT / "outputs" / "report_book227"
OUT = ROOT / "outputs" / "report_book229"
HEAD, WHITE, PICK = RGBColor(0xF1, 0xF4, 0xF7), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xE6, 0xEF, 0xFA)
ROWS = [("每 3 天（随机相位）｜收盘", "每 3 天调一次", "只在收盘"), ("每 5 天（随机相位）｜收盘", "每 5 天调一次", "只在收盘"),
        ("每 7 天（随机相位）｜收盘", "每 7 天调一次", "只在收盘"), ("每 10 天（随机相位）｜收盘", "每 10 天调一次", "只在收盘"),
        ("每 20 天（随机相位）｜收盘", "每 20 天调一次", "只在收盘"), ("WW γ1000｜收盘", "WW 带（γ1000）", "只在收盘"),
        ("LMKW η1000｜收盘", "带 + 有限速度（η1000）", "只在收盘"), ("WW γ1000｜盘中", "WW 带（γ1000）", "每 30 分钟检查"),
        ("LMKW η1000｜盘中", "带 + 有限速度（η1000）", "每 30 分钟检查"), ("期初对冲后不动｜收盘", "期初对冲后不动（参照）", "—"),
        ("完全不对冲", "完全不对冲（参照）", "—")]


def gtable(slide, box, header, rows, widths, aligns, shade=(), size=12, hh=0.62, rh=0.34, muted=()):
    """header：列名（可含 \\n，第二行小一号）；rows：字符串的列表；shade：要加底色的行号；muted：用浅色字的行号。"""
    x, y = box
    nr, nc = len(rows) + 1, len(header)
    gf = slide.shapes.add_table(nr, nc, Emu(x), Emu(y), Emu(sum(Inches(w) for w in widths)), Emu(Inches(hh) + Inches(rh) * len(rows)))
    tb = gf.table
    tb._tbl.tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId").text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tb.first_row = tb.horz_banding = False
    for j, w in enumerate(widths):
        tb.columns[j].width = Inches(w)
    tb.rows[0].height = Inches(hh)
    for i in range(1, nr):
        tb.rows[i].height = Inches(rh)

    def put(i, j, s, bold=False, color=INK, fill=WHITE):
        cell = tb.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        cell.margin_left = cell.margin_right = Inches(0.07)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        for k, line in enumerate(str(s).split("\n")):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = aligns[j]
            r = p.add_run()
            r.text = line
            r.font.size = Pt(size if k == 0 else size - 2)
            r.font.bold = bold
            r.font.color.rgb = color if k == 0 else INK2
            _ea(r._r.get_or_add_rPr())
        _border(cell, top=(INK, 1.0) if i == 0 else None, bottom=(INK, 1.0) if i in (0, nr - 1) else (GRID, 0.75))

    for j, h in enumerate(header):
        put(0, j, h, bold=True, fill=HEAD)
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            put(i, j, v, bold=(i - 1) in shade, color=MUTED if (i - 1) in muted else INK, fill=PICK if (i - 1) in shade else WHITE)
    return Inches(hh) + Inches(rh) * len(rows)


def pct(x):
    return f"{x * 100:.0f}%"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(B7 / "book_same.csv")
    M = pd.read_csv(B7 / "meta.csv").set_index("part")
    S = pd.read_csv(G8 / "select.csv")
    C = pd.read_csv(G8 / "cand.csv")
    T = pd.read_csv(G8 / "test.csv")
    Y = pd.concat([pd.read_csv(G8 / "h1617_years.csv"), pd.read_csv(G8 / "years.csv")], ignore_index=True)        # 第 229 步：加 2016–2017 两年
    RH = pd.read_csv(B7 / "book_same_h1617.csv")
    R = pd.concat([R, RH], ignore_index=True)
    g = lambda part, h, n, col: float(R[(R.part == part) & (R.rule == h) & (R.n == n)][col].iloc[0])
    first90 = lambda part, h: next((str(int(n)) for n in (10, 20, 30, 50, 100, 200, 300, 711) if g(part, h, n, "p_even") >= 0.9), "到不了")

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    TX, TW = Inches(0.6), Inches(12.13)
    foot = [f"1 年期平值 call 的卖方；早期 = 2018-02～2020-12 起息（{int(M.loc['early', 'n_contract']):,} 份、{int(M.loc['early', 'n_batch'])} 批），"
            f"2021 年以后 = 711 只三组（{int(M.loc['late', 'n_contract']):,} 份、{int(M.loc['late', 'n_batch'])} 批）。d = 规则 − 每日对冲（每天收盘调到 δ）= 省下的交易成本（手续费 + 冲击）+ delta 盈亏差，bp / 份。",
            "2016–2017 = 2016-05～2017-12 起息的留出期（12,437 份、20 批，没参与任何选择）。一年期合约按月起息，相邻的批在日历上大部分重叠，打平概率不是独立样本的频率。研究日志第 227～230 步。"]

    def frame(title, sub):
        s_ = prs.slides.add_slide(blank)
        text(s_, TX, Inches(0.4), TW, Inches(0.65), [title], size=28, bold=True, name="title")
        text(s_, TX, Inches(1.05), TW, Inches(0.4), [sub], size=14, color=INK2, name="subtitle")
        text(s_, TX, Inches(6.85), TW, Inches(0.55), foot, size=9, color=MUTED, name="footer")
        return s_

    L, Rt, Cn = PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER
    # ── 第 1 页：打平概率 ──
    s = frame("一本账要多大，少调才稳得住", "打平概率 = 账的 d ≥ 0 的比例；同一个起息月里随机抽 n 只组成一本账，每月抽 500 次")
    rows, shade, muted = [], [], []
    for i, (h, nm, when) in enumerate(ROWS):
        rows.append([nm, when] + [pct(g("early", h, n, "p_even")) for n in (30, 100, 300)] + [pct(g("late", h, n, "p_even")) for n in (30, 100, 300)]
                    + [f"{first90('early', h)} / {first90('late', h)}"])
        if h in ("LMKW η1000｜盘中", "每 10 天（随机相位）｜收盘"):
            shade.append(i)
        if "参照" in nm:
            muted.append(i)
    hgt = gtable(s, (TX, Inches(1.6)), ["做法", "什么时候调", "早期\n30 只", "早期\n100 只", "早期\n300 只", "2021 年以后\n30 只", "2021 年以后\n100 只", "2021 年以后\n300 只", "到 90% 要几只\n早期 / 2021 年以后"],
                 rows, [2.45, 1.45, 0.95, 0.95, 0.95, 1.2, 1.2, 1.2, 1.78], [L, L, Rt, Rt, Rt, Rt, Rt, Rt, Cn], shade=shade, muted=muted)
    text(s, TX, Inches(1.6) + hgt + Inches(0.12), TW, Inches(0.7),
         ["底色 = 两段都能到 90% 的两条。30 只的账两段都没有一条到 90%；只在收盘调的 WW、有限速度带到 711 只也停在 75%～90%（亏得很少，见下一页）；每 3、5 天到 711 只都不到 90%。贴着 90% 的几格换一组随机数可能差一档（711 只那一列是整批，没有抽样）。"],
         size=12, color=INK2, name="note")

    # ── 第 2 页：亏多少 ──
    s = frame("没打平的时候亏多少：只在收盘调的带亏得很少，每 3～5 天亏得多",
              f"5% 分位 = 最差的 5% 的账的 d（bp / 份，负数 = 比每日对冲多亏）；每日对冲每份一年的交易成本：早期 {M.loc['early', 'cost']:.1f}、2021 年以后 {M.loc['late', 'cost']:.1f}")
    rows = []
    for i, (h, nm, when) in enumerate(ROWS):
        rows.append([nm, when, num(g("early", h, 711, "mean")), num(g("early", h, 30, "q05"), 0), num(g("early", h, 100, "q05"), 0),
                     num(g("late", h, 711, "mean")), num(g("late", h, 30, "q05"), 0), num(g("late", h, 100, "q05"), 0)])
    hgt = gtable(s, (TX, Inches(1.6)), ["做法", "什么时候调", "早期\n平均多赚", "早期 5% 分位\n30 只", "早期 5% 分位\n100 只", "2021 年以后\n平均多赚", "2021 年以后\n5% 分位 30 只", "2021 年以后\n5% 分位 100 只"],
                 rows, [2.45, 1.45, 1.15, 1.4, 1.4, 1.35, 1.45, 1.48], [L, L, Rt, Rt, Rt, Rt, Rt, Rt], shade=[3, 8], muted=[9, 10])
    text(s, TX, Inches(1.6) + hgt + Inches(0.12), TW, Inches(0.7),
         ["期初对冲后不动、完全不对冲：持仓 − δ 平均 −2.8% ～ −72.5% 名义本金（每日对冲 −0.12%），是方向敞口，靠多拿标的抵不掉，不推荐。"],
         size=12, color=INK2, name="note")

    # ── 第 3 页：三段比（第 229 步）──
    s = frame("要多少只才稳，三段差很多", "同一条规则，打平概率第一次到 90% 的账的大小，和 30 只的账的打平概率；2016–2017 是没参与任何选择的留出期")
    rows = []
    PARTS = (("h1617", "2016–2017"), ("early", "2018–2020"), ("late", "2021 年以后"))
    for i, (h, nm, when) in enumerate(ROWS[:9]):
        rows.append([nm, when] + [first90(pt, h) for pt, _ in PARTS] + [pct(g(pt, h, 30, "p_even")) for pt, _ in PARTS] + [num(g(pt, h, 711, "mean")) for pt, _ in PARTS])
    hd = ["做法", "什么时候调"] + [f"到 90% 要几只\n{lb}" for _, lb in PARTS] + [f"30 只打平\n{lb}" for _, lb in PARTS] + [f"平均多赚\n{lb}" for _, lb in PARTS]
    hgt = gtable(s, (TX, Inches(1.6)), hd, rows, [2.3, 1.3] + [0.95] * 9, [L, L] + [Cn] * 3 + [Rt] * 6, shade=[3, 8], size=11, hh=0.66)
    text(s, TX, Inches(1.6) + hgt + Inches(0.12), TW, Inches(1.0),
         [f"2016–2017 对少调最有利：每 N 天 50～100 只就到 90%，只在收盘调的有限速度带 30 只就到；2021 年以后每 10 天要 300 只。\"要多少只\"只能给一个区间。为什么这一段有利是我们的解释，没单独检验：个股来回震荡多，卖方少调占便宜（Sinclair 2010 第 11 章）。这一段 30% 的合约日落在 2018 年，跟 2018–2020 那段的行情有重叠。"],
         size=12, color=INK2, name="note")

    # ── 第 4 页：不同期限（第 230 步）──
    s = frame("期限越短越难稳；每 30 分钟的有限速度带靠每月都卖来分散", "1M / 3M / 6M 用第 219 步的合约（只有 2018–2020、2021 年以后两段）；同月的账、12 个月滚动的账（每月新卖 m 只，全年合起来）")
    RM = {tg: pd.read_csv(B7 / f"book_same{tg}.csv") for tg in ("_M1", "_M3", "_M6", "")}
    RRm = {tg: pd.read_csv(B7 / f"book_roll{tg}.csv") for tg in ("_M1", "_M3", "_M6", "")}
    def both90(tg, h):
        t = RM[tg][RM[tg].rule == h].pivot(index="n", columns="part", values="p_even")
        ok = t[(t >= 0.9).all(axis=1)]
        return str(int(ok.index.min())) if len(ok) else "到不了"
    roll = lambda tg, h, m: "·".join(pct(float(RRm[tg][(RRm[tg].part == pt) & (RRm[tg].rule == h) & (RRm[tg].m == m)].p_even.iloc[0])) for pt in ("early", "late"))
    rows = []
    for h, nm, when in [ROWS[8], ROWS[3], ROWS[6], ROWS[7]]:
        rows.append([nm, when] + [both90(tg, h) for tg in ("_M1", "_M3", "_M6", "")] + [roll(tg, h, 10) for tg in ("_M1", "_M3", "_M6", "")])
    hd = ["做法", "什么时候调"] + [f"两段都到 90% 的\n同月账：{x}" for x in ("1M", "3M", "6M", "1Y")] + [f"滚动 10 只/月\n{x}（两段）" for x in ("1M", "3M", "6M", "1Y")]
    hgt = gtable(s, (TX, Inches(1.6)), hd, rows, [2.3, 1.3] + [1.0] * 4 + [1.13] * 4, [L, L] + [Cn] * 8, shade=[0], size=11, hh=0.66)
    text(s, TX, Inches(1.6) + hgt + Inches(0.12), TW, Inches(1.4),
         ["同月起息的短期限合约碰上的是同一段一两个月的行情，大盘一起动的那部分多拿股票抵不掉。按 12 个月滚动的账（每月新卖一批、全年合起来），只有每 30 分钟的有限速度带明显更稳：3M、6M 每月 10 只（全年 120 份）两段都到 90%（3M 90.1% / 90.5%，压线）；1M 每月 25 只是 86% / 90%。每 N 天、WW 带在滚动账上不更稳，1M 上更低。改看滚动账是看了结果以后选的。",
          "滚动账里 \"·\" 前后是 2018–2020、2021 年以后。研究日志第 230 步。"], size=12, color=INK2, name="note", space_after=4)

    # ── 第 5、6 页：图 ──
    s = frame("打平概率随账的大小变化", "实线 = 每 N 天和每 30 分钟检查的带；虚线 = 只在收盘调的带；点线 = 参照。往上走的是风险能靠多拿标的分散的")
    s.shapes.add_picture(str(FIG / "p_even.png"), TX, Inches(1.55), width=TW)
    s = frame("均值–标准差前沿（n = 50 的账）", "横轴 = 账与账之间 d 的标准差，纵轴 = 平均多赚；都跟每日对冲比。两条参照（期初对冲后不动、完全不对冲）标准差几百到几千 bp，不画")
    s.shapes.add_picture(str(FIG / "frontier_n50.png"), TX, Inches(1.55), width=TW)

    # ── 第 5 页：按组定做法 ──
    s = frame("按组定做法：早期样本上选的，到 2021 年以后大多撑不住",
              "选法（事先定）：每组同月抽 30 只，打平概率 ≥ 90% 的候选里平均多赚最大的；没有就每日对冲")
    rows = []
    t_in = T[T.book.str.startswith("组内") & (T.scheme == "按组")]
    for _, r in S[S.chosen != "每日对冲"].iterrows():
        e = C[(C.dim == r.dim) & (C.group == r.group) & (C.rule == r.chosen) & (C.part == "early")].iloc[0]
        lt = C[(C.dim == r.dim) & (C.group == r.group) & (C.rule == r.chosen) & (C.part == "late")].iloc[0]
        x = t_in[(t_in.dim == r.dim) & (t_in.book == f"组内：{r.group}")].iloc[0]
        nm = dict(ROWS_NAME(r.chosen))
        rows.append([r.dim, r.group, nm["n"], pct(e.p_even), num(e.mean_exact), pct(x.p_even), num(lt.mean_exact), num(x.q05)])
    n_all = len(S)
    n_daily = int((S.chosen == "每日对冲").sum())
    hgt = gtable(s, (TX, Inches(1.6)), ["分法", "组", "早期选到", "早期\n打平概率", "早期\n平均多赚", "2021 年以后\n打平概率", "2021 年以后\n平均多赚", "2021 年以后\n5% 分位"],
                 rows, [1.15, 1.0, 3.75, 1.05, 1.05, 1.35, 1.35, 1.35], [L, L, L, Rt, Rt, Rt, Rt, Rt])
    text(s, TX, Inches(1.6) + hgt + Inches(0.15), TW, Inches(1.6),
         [f"不分组的时候选到每日对冲：没有一条做法在 30 只的账上到 90%。{n_all} 个组里 {n_daily} 个也选到每日对冲，选到别的只有上表这 {n_all - n_daily} 个。",
          f"到 2021 年以后，组内打平概率都没到 90%（62%～88%），平均仍为正；电子信息的每 10 天从 {rows[1][4]} 掉到 {rows[1][6]}、打平 {rows[1][5]}。没有证据说按组定比每日对冲更稳、或比随机分组好（同第 8 步）。",
          placebo_line()], size=12, color=INK2, name="note", space_after=4)

    # ── 第 6 页：两段都成立的高低 ──
    s = frame("每 10 天调一次：小盘、成交少的股票多赚得更多（10 年里 9 年）",
              "每 10 天调一次比每日对冲多赚的\"高档 − 低档\"，按起息年（bp / 份；三档按起息月分；按年拆是看了结果以后加的）")
    yy = list(range(2016, 2026))
    lab = [("涨跌停天数", "起息前一年涨跌停多 − 少"), ("市值", "大盘 − 小盘"), ("流动性", "成交多 − 成交少"), ("方差比", "方差比高 − 低（趋势 − 往回走）"), ("波动率", "高波动 − 低波动")]
    rows = []
    h10 = "每 10 天（随机相位）｜收盘"
    for dim, nm in lab:
        v = Y[(Y.dim == dim) & (Y.rule == h10)].set_index("year").high_minus_low.reindex(yy)
        sgn = "+" if dim == "涨跌停天数" else "−"
        same = int((v > 0).sum()) if sgn == "+" else int((v < 0).sum())
        rows.append([nm] + [num(x, 0) for x in v] + [f"{max(same, len(yy) - same)} / {len(yy)}"])
    hgt = gtable(s, (TX, Inches(1.6)), ["分法"] + [str(y) for y in yy] + ["同号的年数"], rows,
                 [2.9] + [0.81] * 10 + [1.13], [L] + [Rt] * 10 + [Cn], shade=[1, 2], muted=[0, 3], size=11)
    ind = C[(C.dim == "行业 6 类") & (C.rule == h10)].pivot_table(index="group", columns="part", values="mean_exact")
    GH = pd.read_csv(G8 / "h1617_groups.csv")
    indh = GH[(GH.dim == "行业 6 类") & (GH.rule == h10)].set_index("group").mean_exact
    text(s, TX, Inches(1.6) + hgt + Inches(0.15), TW, Inches(2.0),
         ["小盘、成交少 10 年里 9 年更好（2023 年反），但有好几年分不出 0，只能当倾向。涨跌停多在 2018～2025 年 8 年都为正，留出期 2016、2017 两年点估计都为负、没有得到支持（浅色）；方差比按年只有一半同向（浅色；2016 年这两档只有两批、每档 275 份）。只对每 10 天：每 30 分钟的带上只有小盘这一条成立。",
          f"行业：6 个行业每 10 天在三段里都比每日对冲多赚，差的是多赚多少、谁排前面，而且会变——电子信息 2016–2017 {num(indh['电子信息'])}（最高）、2018–2020 {num(ind.loc['电子信息', 'early'])}（最高）、2021 年以后 {num(ind.loc['电子信息', 'late'])}（最低）；"
          f"消费 {num(indh['消费'])}、{num(ind.loc['消费', 'early'])}（都最低）、{num(ind.loc['消费', 'late'])}（最高）。所以按行业定频率不能当规律用。",
          "小盘和成交少高度相关（每月排序后的相关 +0.66 / +0.61），涨跌停多主要是高波动的股票（+0.60 / +0.44）、跟小盘只弱相关。为什么小盘、成交少的股票少调更好，是我们的解释，没单独检验：冲击 ∝ 波动 × √(下单 ÷ 日成交额)，成交少的股票每日对冲付的冲击多，少调省得多。"],
         size=12, color=INK2, name="note", space_after=4)

    # ── 第 7 页：从结果读出来的做法 ──
    s = frame("从结果读出来的做法（只跟每日对冲比，不押方向）", "先看账有多大，再看把少调放在哪些股票上；第 1、2 条的数是两段（2018–2020 / 2021 年以后）")
    h30, h10, hc = "LMKW η1000｜盘中", "每 10 天（随机相位）｜收盘", "LMKW η1000｜收盘"
    lines = [
        [("1. 30 只左右的账：", dict(bold=True)), (f"2018 年以后两段都没有一种少调能到 90%（2016–2017 那段只在收盘调的有限速度带 30 只就到 {pct(g('h1617', hc, 30, 'p_even'))}）。打平最高的是每 30 分钟检查的有限速度带（{pct(g('early', h30, 30, 'p_even'))} / {pct(g('late', h30, 30, 'p_even'))}）；只能收盘调的话，亏得最少的是有限速度带"
          f"（打平 {pct(g('early', hc, 30, 'p_even'))} / {pct(g('late', hc, 30, 'p_even'))}，5% 分位 {num(g('early', hc, 30, 'q05'))} / {num(g('late', hc, 30, 'q05'))}bp），但平均只多赚 {num(g('early', hc, 711, 'mean'))} / {num(g('late', hc, 711, 'mean'))}bp。", {})],
        [("2. 100 只以上：", dict(bold=True)), (f"能盘中调的，每 30 分钟检查的有限速度带两段都到 90% 以上（100 只 {pct(g('early', h30, 100, 'p_even'))} / {pct(g('late', h30, 100, 'p_even'))}）；"
          f"只能收盘调的，每 10 天一次 100 只 {pct(g('early', h10, 100, 'p_even'))} / {pct(g('late', h10, 100, 'p_even'))}、300 只 {pct(g('early', h10, 300, 'p_even'))} / {pct(g('late', h10, 300, 'p_even'))}。"
          f"要多少只跟行情关系很大：每 10 天 2016–2017 年 50 只就够、2021 年以后要 300 只。", {})],
        [("3. 每 3、5 天调一次不划算：", dict(bold=True)), ("2018 年以后两段到 711 只都不到 90%（只在 2016–2017 那段 50～100 只能到）；少调得不多，省下的成本有限，delta 盈亏的波动却已经有了。", {})],
        [("4. 只能收盘调、隔几天调一次的话：", dict(bold=True)), ("可以倾向在小盘 / 成交少的股票上少调（每 10 天调一次，2016～2025 年 10 年里 9 年这些股票多赚得更多，但有几年分不出 0）。涨跌停多那一条在留出期没有得到支持，不用；不按行业定（哪个行业好三段之间会变）；按组另定规则在样本外没撑住", {})],
        [("5. 不对冲、期初对冲后不动：", dict(bold=True)), ("方向敞口，大盘一起动，多拿标的抵不掉，不推荐。", {})],
        [("暂定推荐（标准：各段打平都 ≥ 90%）：", dict(bold=True)), ("1 年期能盘中调、账 ≥ 100 只 → 每 30 分钟检查的有限速度带；只能收盘调、账 ≥ 300 只 → 每 10 天；3M、6M 能盘中调、全年每月至少 10 只 → 每 30 分钟检查的有限速度带（看滚动账，结果出来以后选的）；其余（含 1M）→ 每日对冲。", {})],
        [("前提：", dict(bold=True, color=INK2)), ("每 30 分钟的 WW 带在早期样本上平均 −2.4、打平 50% 左右，\"多少只才稳\"本身也随行情变；门槛（90%）、额度都是我们定的，带教没给数。", dict(color=INK2))],
    ]
    text(s, TX, Inches(1.6), TW, Inches(5.1), lines, size=13.5, name="body", space_after=7)

    fn = OUT / "call_账的大小与分组.pptx"
    prs.save(fn)
    print("saved", fn)


def placebo_line():
    """100 只的账的安慰剂（看了 30 只的结果以后加的）：真实分组的"按组 − 全体同一条"，排在随机分组的什么位置。"""
    Q = pd.read_csv(G8 / "placebo_n100.csv")
    out = []
    for dim, nm in (("行业 6 类", "按行业"), ("方差比", "按方差比")):
        q = Q[Q.dim == dim]
        r = q[q.rep < 0].iloc[0]
        z = q[q.rep >= 0]
        better = float((z.d_p_even < r.d_p_even).mean())
        rel = f"好过 {better * 100:.0f}% 的随机分组" if better >= 0.5 else f"比 {(1 - better) * 100:.1f}% 的随机分组差"
        out.append(f"{nm}：打平概率 {num(r.d_p_even * 100)} 个百分点、平均 {num(r.d_mean)}bp，{rel}")
    return ("随机分组的安慰剂（按股票随机分成同样多的组，同样选、同样检验，200 次）：30 只的账时全体就是每日对冲，比较退化；看了以后另做 100 只的账（全体 = 每 10 天）。"
            + "；".join(out) + f"。方差比在 100 只时的选法是 {vr_picks()}，低档和高档选的一样，跟\"往回走的少调\"的机制对不上。")


def vr_picks():
    t = pd.read_csv(G8 / "sens.csv")
    r = t[(t.n == 100) & (t.dim == "方差比") & (t.scheme == "按组")].iloc[0]
    short = lambda h: h.replace("（随机相位）｜收盘", "").replace("LMKW η1000｜盘中", "每 30 分钟的有限速度带").replace("LMKW η1000｜收盘", "收盘的有限速度带")
    return "，".join(f"{x.split(':')[0]}档：{short(x.split(':')[1])}" for x in r.picks.split("；"))


def ROWS_NAME(rule):
    for h, nm, when in ROWS:
        if h == rule:
            return [("n", f"{nm}｜{when}")]
    return [("n", rule)]


if __name__ == "__main__":
    main()
