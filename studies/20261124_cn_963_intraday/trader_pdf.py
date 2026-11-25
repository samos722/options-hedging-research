"""Trader-facing report, ten full foldouts, and linked executable instructions for every setting."""

from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from market_sources import ROOT, HERE
from cohorts import GROUPS, NAMES, N
from rulebook import setting, rid, BOOKS, ORD

INK = "#172e3d"
GREY = "#496472"
GREEN = "#006656"
RED = "#a1482f"
LIGHT = "#eaf3f1"
LINE = "#cedcdd"
NORMAL = (960, 690)
FOLD = (2490, 3330)
CODE_NAMES = {
    "159915": "创业板 ETF",
    "510300": "沪深 300 ETF",
    "510500": "中证 500 ETF",
    "159845": "中证 1000 ETF",
    "159939": "信息技术 ETF",
    "159928": "主要消费 ETF（历史备选）",
}
FIRST = {
    "159915": "2013-01-04",
    "510300": "2013-01-04",
    "510500": "2013-03-15",
    "159845": "2021-03-31",
    "159939": "2015-02-05",
    "159928": "2013-09-16",
}
SHORT = {
    "daily": "每日逐股 Delta",
    "wed_week_50_spread": "代码等距一半加查周三",
    "wed_week_50_low": "低相关一半加查周三",
    "week05_idio": "每日调市场成分、周末校准",
    "ETF159915_every10_weekend": "每十日错峰＋周末创业板 ETF",
    "net_edge": "组合净敞口触发",
    "replace_75_high": "高相关 75% 换非对称周末带",
    "replace_25_high": "高相关 25% 换非对称周末带",
    "friday_retry_edge": "周五涨停受阻后补至带边",
}


class Page:
    def __init__(self, target):
        for alias, file in [("Han", "Deng.ttf"), ("Bold", "Dengb.ttf")]:
            pdfmetrics.registerFont(TTFont(alias, str(Path("C:/Windows/Fonts") / file)))
        self.c = Canvas(str(target), pagesize=NORMAL, invariant=True, pageCompression=1)
        self.c.setTitle("A 股卖方期权组合｜14:30 Delta 对冲研究")
        self.c.setAuthor("Options Hedge Study")

    def start(self, key, title, sub, size=NORMAL):
        self.W, self.H = size
        c = self.c
        c.setPageSize(size)
        c.bookmarkPage(key)
        c.addOutlineEntry(title, key, level=0, closed=True)
        self.t(30, 29, "期权对冲研究    /    A 股    /    20", 10, col=GREEN, b=True)
        self.t(30, 66, title, 26, b=True)
        self.t(30, 90, sub, 12, col=GREY)
        self.line(30, 103, self.W - 30, 103)

    def t(self, x, y, s, fs=12, col=INK, b=False, right=False):
        c = self.c
        c.setFont("Bold" if b else "Han", fs)
        c.setFillColor(HexColor(col))
        (c.drawRightString if right else c.drawString)(x, self.H - y, str(s))

    def line(self, x, y, xx, yy, col=LINE, width=0.65):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x, self.H - y, xx, self.H - yy)

    def box(self, x, y, w, h, col=LIGHT):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, self.H - y - h, w, h, fill=1, stroke=0)

    def link(self, key, x, y, w, h):
        self.c.linkRect("", key, (x, self.H - y - h, x + w, self.H - y), relative=0, thickness=0)

    def para(self, x, y, s, w, fs=13, leading=21):
        line = ""
        count = 0
        for ch in s:
            if ch == "\n" or pdfmetrics.stringWidth(line + ch, "Han", fs) > w:
                self.t(x, y + count * leading, line, fs)
                count += 1
                line = "" if ch == "\n" else ch
            else:
                line += ch
        if line:
            self.t(x, y + count * leading, line, fs)
            count += 1
        return y + count * leading

    def end(self):
        self.line(30, self.H - 32, self.W - 30, self.H - 32)
        self.t(30, self.H - 14, "返回十组总表", 10, col=GREEN)
        self.link("summary", 27, self.H - 27, 90, 19)
        self.t(149, self.H - 14, "查规则与参数", 10, col=GREEN)
        self.link("terms", 146, self.H - 27, 88, 19)
        self.t(self.W - 30, self.H - 14, str(self.c.getPageNumber()), 10, right=True, col=GREY)
        self.c.showPage()


def cash(v):
    return f"{v / 1e4:+,.2f}"


def bp(v):
    return f"{v:+.2f}"


def weighted(x, v):
    return np.average(x[v], weights=x.books)


def best(k):
    return SHORT.get(k, setting(k)[0])


def render(w, a, s, st):
    src = ROOT / "deliverables/20_cn_963_intraday.pdf"
    tmp = src.with_suffix(".new.pdf")
    p = Page(tmp)
    tail = pd.read_csv(HERE / "selected_tail_attribution.csv")
    annual = a.set_index(["group", "rule"]).sort_index()
    p.start(
        "summary",
        "十组卖方组合，哪些值得少调仓？",
        "每组按通过全部起息年约束后的平均净 P&L 排序。金额为相对同一本每日对冲的差额，每本单位为万元。",
    )
    p.t(32, 139, f"{(w.passing > 0).sum()} 组找到样本内替代，随机 100 与工业保留每日", 21, b=True)
    p.para(
        32,
        166,
        "每份卖出一年期平值看涨期权，名义 300 万元。同日 14:30 定 Delta，收盘成交。表中持仓项含融资，节费含原费税与冲击。",
        895,
    )
    cols = [33, 121, 453, 544, 635, 724, 814, 921]
    headers = [
        "组合",
        "入选规则 · 点击查看全组",
        "合格数",
        "平均净增",
        "节费",
        "持仓",
        "节费占比",
        "整月重抽",
    ]
    p.box(28, 193, 903, 26)
    for j, h in enumerate(headers):
        p.t(cols[j], 211, h, 11, b=True, right=j >= 2)
    for i, (g, x) in enumerate(w.iterrows()):
        y = 240 + i * 29
        p.t(cols[0], y, NAMES[g], 13, b=True)
        p.t(cols[1], y, best(x.rule), 12, col=GREEN)
        p.link("g_" + g, 30, y - 17, 392, 24)
        vals = [
            int(x.passing),
            cash(x.gain_cny),
            cash(x.saved_cny),
            cash(x.gain_cny - x.saved_cny),
            f"{x.saved_share_pct:.0f}%" if x.passing else "—",
            f"{st.loc[g, 'all13_rate']:.1%}" if x.passing else "—",
        ]
        for j, v in enumerate(vals, 2):
            p.t(cols[j], y, v, 12, right=True)
        p.line(30, y + 8, 929, y + 8)
    p.para(
        32,
        547,
        "随机 50 每本平均改善约 109 万元。主要差额来自两次调仓之间多持或少持的股票。交易员要承担其间价格继续沿原方向波动的风险。",
        890,
        14,
        22,
    )
    p.para(
        32,
        601,
        "整月重抽为固定赢家在原样本内按月重抽 1,000 次、13 年同时过关的比例。通过全部年度仍可能输掉某些月份。每组附录列全 545 项，点击编号可查该条指令。",
        890,
        12,
        18,
    )
    p.end()

    x = w.loc["r50"]
    u = N * GROUPS["r50"] / 10000
    inv = pd.read_csv(HERE / "inventory_attribution.csv")
    by = inv.groupby(inv.month // 100).mean()
    p.start(
        "case",
        "随机 50 的交易指令与持仓",
        "本组最优候选与每日对冲逐股配对。半数股票每周多检查一次，股票名册及分组到期前固定。",
    )
    p.para(
        30,
        137,
        "起息时把 50 只股票按代码排序。第 2、4、…、50 只在周三和每周最后一个交易日检查；其余 25 只只在每周最后一个交易日检查。检查日逐股比较当日 Delta 与实持比例，绝对差严格超过 0.05 才向 Delta 调整。若目标 0.58、持仓 0.55，则维持；持仓 0.50 则补约 0.08。",
        897,
        14,
        22,
    )
    tr = pd.read_csv(HERE / "position_example.csv", dtype={"code": str}).dropna()
    p.t(30, 224, f"同一只股票的真实回放   {tr.code.iloc[0]}  /  2017 年 1 月起息随机 50 的第一本", 16, b=True)
    p.t(
        30,
        247,
        "按代码取这本的第一只股票，分在仅周末检查组。上图为收盘价，下图为当日收盘后的实际持股数。",
        12,
        col=GREY,
    )

    def chart(top, h, series, fmt, step=False):
        left, right = 91, 909
        xx = np.linspace(left, right, len(tr))
        ys = np.concatenate([vals for vals, color in series])
        lo, hi = min(ys), max(ys)
        spread = max((hi - lo) * 0.10, 0.001)
        lo -= spread
        hi += spread
        yof = lambda v: top + h - (v - lo) * h / (hi - lo)
        for val in np.linspace(lo, hi, 3):
            yy = yof(val)
            p.line(left, yy, right, yy)
            p.t(left - 8, yy + 4, fmt(val), 10, right=True, col=GREY)
        for vals, color in series:
            for j in range(1, len(xx)):
                if step:
                    p.line(xx[j - 1], yof(vals[j - 1]), xx[j], yof(vals[j - 1]), color, 2)
                    p.line(xx[j], yof(vals[j - 1]), xx[j], yof(vals[j]), color, 2)
                else:
                    p.line(xx[j - 1], yof(vals[j - 1]), xx[j], yof(vals[j]), color, 2)
        return xx

    chart(272, 83, [(tr.raw_close.to_numpy(), INK)], lambda v: f"{v:.2f} 元")
    xx = chart(
        391,
        98,
        [(tr.daily_shares.to_numpy() / 1e4, "#b76140"), (tr.candidate_shares.to_numpy() / 1e4, GREEN)],
        lambda v: f"{v:.1f} 万股",
        True,
    )
    p.t(100, 381, "每日对冲", 11, col=RED, b=True)
    p.t(194, 381, "周末检查持仓", 11, col=GREEN, b=True)
    for j in [0, 4, 8, 12, len(tr) - 1]:
        p.t(xx[j] - 12, 508, tr.date.iloc[j][5:], 10, col=GREY)
    spread = (tr.candidate_shares - tr.daily_shares).shift() * tr.raw_close.diff()
    for j, i in enumerate([spread.idxmax(), spread.idxmin()]):
        v = tr.iloc[i - 1]
        p.para(
            30,
            552 + 41 * j,
            f"{v.date} 收盘后候选比每日{'多' if v.candidate_shares > v.daily_shares else '少'}持 {abs(v.candidate_shares - v.daily_shares):,.0f} 股；次日价格从 {v.raw_close:.2f} 到 {tr.raw_close.iloc[i]:.2f} 元，这一股的相对持仓损益为 {spread.iloc[i]:+,.0f} 元（未扣费用及融资）。",
            895,
            13,
            19,
        )
    p.end()

    p.start(
        "mechanism",
        "为什么 2014 起息赚得多，2017 起息赚得少？",
        "随机 50 的全部 500 本／月。每一段持仓差乘下一有效报价的收盘价变动，逐股加总，与原现金账逐本核对。",
    )
    p.t(30, 137, "候选少持时遇下跌、或多持时遇上涨，都会相对每日多赚", 18, b=True)
    p.t(
        30,
        165,
        "各栏为平均每本相对损益（bp）。正值有利于候选。年份按起息分组，每本随后持有约一年。",
        12,
        col=GREY,
    )
    cols = [31, 213, 331, 442, 554, 659, 761, 909]
    heads = ["起息年", "少持遇跌", "少持遇涨", "多持遇跌", "多持遇涨", "融资差", "节费", "合计"]
    p.box(29, 186, 900, 28)
    for j, t in enumerate(heads):
        p.t(cols[j], 205, t, 12, b=True, right=j > 0)
    for j, y in enumerate([2014, 2017]):
        vals = by.loc[y, ["under_down", "under_up", "over_down", "over_up", "funding", "saved"]] / u
        p.t(31, 243 + j * 34, y, 16, b=True)
        for i, vv in enumerate([*vals, vals.sum()], 1):
            p.t(cols[i], 243 + j * 34, bp(vv), 14, right=True, col=GREEN if vv >= 0 else RED)
    p.t(30, 332, "同一规则，按起息年比较净改善及其中交易成本节省", 16, b=True)
    z = annual.loc[("r50", x.rule)].sort_values("year")
    for i, row in enumerate(z.itertuples()):
        yy = 359 + i * 17.7
        p.t(31, yy, row.year, 10)
        p.box(86, yy - 9, 3.1 * row.gain_bp, 9, "#b8d5d1")
        p.box(86, yy - 9, 3.1 * row.saved_bp, 9, GREEN)
        p.t(92 + 3.1 * row.gain_bp, yy, bp(row.gain_bp), 9)
    p.t(695, 363, "浅色为合计，深绿为节费", 11, col=GREY)
    p.para(
        695,
        395,
        "2014 起息账多持股票的涨跌相抵后赚约 185 bp，足以覆盖少持净亏约 102 bp。2017 起息账多持一侧反亏约 24 bp，少持净赚约 32 bp，几乎抵消。",
        222,
        12,
        19,
    )
    p.para(
        695,
        506,
        "收益归因说明持仓如何赚钱。要把下一次反转预测出来，还需要独立的新批次。本表使用起息年，不能据此把整年行情直接当作信号。",
        222,
        12,
        19,
    )
    p.t(
        31,
        627,
        "2016 年首个起息日提前收市，2025 年覆盖至 11 月。两年各 5,500 本，其余年份各 6,000 本。",
        11,
        col=GREY,
    )
    p.end()

    p.start(
        "data",
        "标的、数据与成交口径",
        "963 只深市标的中，953 只至少被抽中一次。四个行业使用固定的国证一级分类，存在按今日名册回看的选择偏差。",
    )
    p.para(
        30,
        138,
        "每月首个交易日建 500 本；随机组抽 50 或 100 只，四个成交额与波动组各抽 100 只，四个行业组各抽 50 只。高低成交额取前日可知的成交金额排序两端各三分之一，高低波动按起息前 60 个交易日收益波动分组。每本卖一年期 ATM 模型看涨，按周年日或以后首个有效收盘结算。",
        895,
        13,
        20,
    )
    p.para(
        30,
        222,
        "个股与每日基准均用 14:30 前复权价格和当时已知波动率算 Delta。收盘按百股整手成交，封涨停不买、封跌停不卖；普通信号缺失时保留原仓。费用沿用买万二、卖万七，另计原平方根冲击；股票占款年化 2%，ETF 空头年化 8%，模型假定可借券。",
        895,
        13,
        20,
    )
    p.t(30, 300, "五只候选 ETF 和一只历史备选的 14:30 价与收盘价", 17, b=True)
    coverage = (
        pd.read_csv(HERE / "etf_quote_years.csv", dtype={"code": str}).groupby("code").sum(numeric_only=True)
    )
    cx = [33, 237, 414, 557, 710, 912]
    p.box(29, 316, 900, 23)
    for j, t in enumerate(["基金", "核查起日", "有盘中价的日数", "提前收市", "全日停牌", "普通交易日缺价"]):
        p.t(cx[j], 332, t, 11, b=True, right=j >= 2)
    for j, (c, name) in enumerate(CODE_NAMES.items()):
        f = coverage.loc[c]
        n = sum(int(f.get(k, 0)) for k in ["HF_14:30", "Sina_14:30", "TDX_14:30"])
        y = 361 + j * 24
        for i, t in enumerate(
            [
                c + "  " + name,
                FIRST[c],
                f"{n:,}",
                int(f.get("market_closed_1430", 0)),
                int(f.get("halt", 0)),
                int(f.get("missing", 0)),
            ]
        ):
            p.t(cx[i], y, t, 12, right=i >= 2)
    p.para(
        30,
        511,
        "核查截止 2026-11-24。分钟库、新浪历史分时与通达信补档按当地时间对齐，通达信补档另验当日收盘及总量；日线沿用腾讯与拆分、现金分配复核序列。分钟价格按同日因子前复权，ETF 下单份数用当日 14:30 原价。",
        895,
        13,
        20,
    )
    p.para(
        30,
        572,
        "创业板与沪深 300 ETF 各补回测期内 530 个真实报价日，两只均覆盖全部起息账与建仓前 beta 窗口，另三只候选上市较晚；历史备选消费 ETF 也只列数据覆盖。每只完整期 ETF 与 96 个设置组合进入排名。整本尾部按每个起息年、每侧各自最差 5% 的账计算。",
        895,
        13,
        20,
    )
    p.end()

    p.start(
        "fundleg",
        "高波动组合的创业板 ETF 带来了什么？",
        "把股票腿固定为同一种每十日错峰，再加入 ETF。这一比较可以分离叠加 ETF 的增量效果。",
    )
    p.para(
        30,
        139,
        "每只股票在自身每十个报价日轮到一次，按最新 Delta 调回目标。每周最后一个交易日，把每日对冲和慢策略计划持仓的逐股金额差乘该股对创业板 ETF 的 beta，然后加总。正数买 ETF，负数卖空；其余交易日 ETF 目标为零。股票与 ETF 均以收盘成交。",
        894,
        14,
        22,
    )
    leg = pd.read_csv(HERE / "etf_attribution.csv")
    pos = [32, 415, 586, 764, 915]
    p.box(28, 224, 904, 29)
    for j, t in enumerate(["同一批高波动账本", "均值差 bp", "节费 bp", "最弱年尾差 bp", "双过年数"]):
        p.t(pos[j], 244, t, 12, b=True, right=j > 0)
    for i, (key, title) in enumerate(
        [
            ("daily", "每日逐股 Delta"),
            ("every10", "只做每十日错峰股票腿"),
            ("ETF159915_every10_weekend", "同一股票腿＋周末创业板 ETF"),
        ]
    ):
        v = leg[leg.rule.eq(key)]
        yy = 284 + 37 * i
        p.t(32, yy, title, 14, b=i == 2)
        vv = [
            bp(weighted(v, "gain_bp")),
            bp(weighted(v, "saved_bp")),
            bp(v.tail_gain_bp.min()),
            "基准" if i == 0 else f"{int(((v.gain_bp >= 0) & (v.tail_gain_bp > 0)).sum())}/13",
        ]
        for j, value in enumerate(vv, 1):
            p.t(pos[j], yy, value, 14, right=True)
    v = leg[leg.rule.eq("ETF159915_every10_weekend")]
    p.para(
        30,
        411,
        f"加入 ETF 后，每本相对同一股票腿再多赚 {weighted(v, 'net_vs_stock_bp'):.2f} bp，同时多付 {weighted(v, 'cost_vs_stock_bp'):.2f} bp 交易成本。相对每日的成本节省为 {weighted(v, 'saved_bp'):+.2f} bp。该增量来自 ETF 持仓随市场涨跌的损益，扣除了模拟融资与交易成本。",
        888,
        15,
        23,
    )
    ss = st.loc["highvol"]
    p.para(
        30,
        512,
        f"发生压力的情形包括个股与创业板走势分化、建账时估计的 beta 失效，或周末跳空方向与 ETF 净仓位相反。模型假定可以年化 8% 借券卖空。实际 154 个起息月中有 {int(ss.sampled_months - ss.tail_months)} 个月尾部未严格胜出，整月重抽后全部 13 年仍过关的比例为 {ss.all13_rate:.1%}。",
        888,
        14,
        22,
    )
    p.end()

    p.start(
        "terms",
        "如何从规则说明还原一笔订单",
        "附录的 R 编号链接到逐条说明。金额及风险阈值都以人民币名义计，除特别注明，带宽以绝对 Delta 单位表示。",
    )
    entries = [
        (
            "Delta 缺口与带边",
            "缺口为目标 Delta 减实持比例；正值买、负值卖。“调回目标”补整个缺口，“到边”把原持仓夹在目标上下界之间。周末指本周最后一个交易日，双周 A／B 以项目 2002 年起交易周历交替。",
        ),
        (
            "WW 半宽与 Gamma",
            "设 S 为 14:30 价格除以执行价，Γ 为对归一化 S 的看涨期权 Gamma。基础 h＝(1.5 × 0.00045 × S × Γ² ÷ 300) 的立方根。高 Gamma 条件为标准正态密度 φ(d1) ÷ √(252 × 剩余年数) > 0.025。",
        ),
        (
            "相关、市场状态与轮换",
            "高相关指起息前 60 个市场日该股与账内其余股合计收益的绝对相关前半。等距选股用代码排名固定选够指定比例，股数向下取整。错峰报价日从首个收盘报价起计，按研究固定种子分配相位。",
        ),
        (
            "宏观与风险",
            "承压取此前沪深 300 收盘低于 60 日均线或 20 日波动高于 60 日。宽松为最近一年期 LPR 下调后不足 90 日。EPU 自 2019 年取滞后两月的中国指数，高于滚动 60 个月第 80 百分位时触发。",
        ),
        (
            "组合风险与 ETF",
            "分支基础阈值为随机 50 的 0.0002508591232，其余 0.0002206691814；用近 60 日收益估剩余敞口的样本标准差。每轮优先调正边际贡献最大的约十分之一。ETF 目标为逐股每日计划减慢策略计划的金额差乘相应 ETF beta 后求和，beta 以建账前 60 日估计并限在 0.25 至 2。",
        ),
        (
            "替换部分股票时，其余股票的参照",
            "随机 50、随机 100、高成交额用 LPR 双带；低成交额用周末 WW；高波动用周末 0.05 到边；低波动用周末回目标。工业用 Gamma 双带，信息技术用双袖各半，原材料用周三及周末 0.05，可选消费用周末 0.05。",
        ),
    ]
    y = 136
    for title, sentence in entries:
        p.t(30, y, title, 14, b=True, col=GREEN)
        y = p.para(30, y + 20, sentence, 890, 12, 18) + 23
    p.end()

    for g in GROUPS:
        x = w.loc[g]
        k = x.rule
        v = annual.loc[(g, k)].sort_values("year")
        t = tail[tail.group.eq(g)].set_index("year")
        p.start(
            "g_" + g,
            NAMES[g] + "  /  全部规则与年度尾部",
            f"每本 {GROUPS[g]} 份、每份 300 万元。入选  {best(k)}（{rid(k)}）   |   13 年双过的替代设置 {int(x.passing)} 项。放大阅读；每行编号可点击。",
            FOLD,
        )
        p.para(32, 134, setting(k)[1], 2200, 16, 21)
        p.t(32, 171, "入选规则与每日基准的年度整账金额（万元／本）", 18, b=True)
        p.t(
            910,
            171,
            "尾部归因取双方各自最差的账；合约与股票构成可随入尾账本变化。各项显示值按万元四舍五入。",
            14,
            col=GREY,
        )
        hd = [
            "起息年",
            "账数",
            "尾部本数",
            "每日均值",
            "策略均值",
            "均值差",
            "节费",
            "每日尾均",
            "策略尾均",
            "尾差",
            "尾部节费",
            "尾部期权构成差",
            "尾部持仓含融资差",
        ]
        left = np.linspace(37, 2180, len(hd))
        for j, h in enumerate(hd):
            p.t(left[j], 197, h, 13, b=True)
        for i, row in enumerate(v.itertuples()):
            q = t.loc[row.year]
            yy = 220 + i * 18
            nums = [
                row.year,
                int(row.books),
                int(row.tail_books),
                cash(row.mean_cny_daily),
                cash(row.mean_cny),
                cash(row.mean_cny - row.mean_cny_daily),
                cash(row.cost_cny_daily - row.cost_cny),
                cash(row.tail_cny_daily),
                cash(row.tail_cny),
                cash(row.tail_cny - row.tail_cny_daily),
                cash(q.cost_saving),
                cash(q.option_mix),
                cash(q.hedge_including_funding),
            ]
            for j, num in enumerate(nums):
                p.t(left[j], yy, num, 13)
        p.t(
            32,
            466,
            "2016 年 1 月提前收市无 14:30 起息价；2025 年已结清至 11 月，两年各 5,500 本。其余每年 6,000 本。",
            14,
            col=GREY,
        )
        p.t(32, 496, "545 个设置逐一对照", 20, b=True)
        p.t(
            259,
            496,
            "均值为全样本整账净 P&L；尾均为各年最差 5% 的均值按当年账数加权。净增和节费均相对每日。年数依次为均值通过／尾部通过／同年双过；每日基准尾部严格胜出为零。",
            15,
            col=GREY,
        )
        block = s[s.group.eq(g)].copy()
        assert len(block) == 545
        av = a[a.group.eq(g)].copy()
        av["tail_value"] = av.tail_cny * av.books
        avg = av.groupby("rule").tail_value.sum() / av.groupby("rule").books.sum()
        block["order"] = np.where(block.rule.eq("daily"), 0, np.where(block.eligible, 1, 2))
        block = block.sort_values(
            ["order", "joint_years", "gain_bp", "rule"], ascending=[True, False, False, True]
        )
        for j in range(3):
            start = 32 + j * 815
            offs = [0, 56, 387, 482, 577, 655, 767]
            p.box(start - 4, 513, 796, 25)
            for ii, h in enumerate(
                ["编号", "规则名称", "平均万元", "尾均万元", "净增万元", "节费万元", "通过年数"]
            ):
                p.t(start + offs[ii], 530, h, 12, b=True, right=ii >= 2)
            for i, row in enumerate(block.iloc[j * 182 : (j + 1) * 182].itertuples()):
                yy = 553 + i * 14.83
                name = setting(row.rule)[0]
                if row.rule == k:
                    p.box(start - 4, yy - 11, 796, 14, "#d6ebe5")
                p.t(start, yy, rid(row.rule), 11, col=GREEN, b=True)
                p.link("rule_" + row.rule, start - 2, yy - 11, 315, 14)
                p.t(
                    start + 56,
                    yy,
                    name,
                    min(11.5, 272 * 11.5 / max(1, pdfmetrics.stringWidth(name, "Han", 11.5))),
                )
                for ii, num in enumerate(
                    [
                        cash(row.mean_cny),
                        cash(avg[row.rule]),
                        cash(row.gain_cny),
                        cash(row.saved_cny),
                        f"{row.mean_pass_years}/{row.tail_pass_years}/{row.joint_years}",
                    ],
                    2,
                ):
                    p.t(start + offs[ii], yy, num, 11.5, right=True)
        p.end()

    keys = sorted(BOOKS, key=ORD.get)
    for start in range(0, len(keys), 10):
        chunk = keys[start : start + 10]
        p.start(
            "catalog" + str(start),
            f"逐条交易指令  /  {rid(chunk[0])} – {rid(chunk[-1])}",
            "各项均继承共同报价、整手、涨跌停与到期清仓口径。规则名称下方给出具体触发与成交目标。",
        )
        for i, k in enumerate(chunk):
            yy = 128 + i * 53
            p.c.bookmarkHorizontalAbsolute("rule_" + k, p.H - yy + 18)
            p.t(30, yy, rid(k), 12, col=GREEN, b=True)
            p.t(91, yy, setting(k)[0], 13, b=True)
            p.t(925, yy, k, 10, col=GREY, right=True)
            yend = p.para(91, yy + 17, setting(k)[1], 832, 11.3, 15)
            assert yend <= yy + 49, (k, yend - yy)
            if i < len(chunk) - 1:
                p.line(30, yy + 38, 930, yy + 38)
        p.end()
    p.c.save()
    tmp.replace(src)
