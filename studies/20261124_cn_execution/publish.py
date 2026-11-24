"""Execution comparison with one appendix page per portfolio."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location(
    "previous_pdf", HERE.parent / "20261124_cn_annual_objective/publish.py"
)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
layout = prior.layout
RULES = ["daily", "week05", "wedfri05", "band03_slow_sells"]
LABELS = ["每日", "周末 0.05", "周三加周末 0.05", "只慢卖 0.03"]
PDF = ROOT / "deliverables/07_cn_lots_and_liquidity.pdf"


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def fraction(a, b):
    return 100 * a / b if b else np.nan


class Report(layout.Report):
    def __init__(self, font, bold):
        pdfmetrics.registerFont(TTFont("Han", str(font)))
        pdfmetrics.registerFont(TTFont("HanBold", str(bold)))
        self.c = Canvas(str(PDF), pagesize=layout.SIZE, invariant=1)
        self.c.setTitle("A 股对冲的整手误差与收盘容量")
        self.page = 0

    def subtable(self, y, title, head, rows, widths, step=18):
        self.text(36, y, title, 13, bold=True)
        self.c.saveState()
        self.c.translate(0, y - 23 - 482)
        self.table(head, rows, widths, step=step, spacing=9.7)
        self.c.restoreState()


def main():
    a = pd.read_csv(HERE / "annual.csv")
    s = pd.read_csv(HERE / "summary.csv")
    c = pd.read_csv(HERE / "capacity.csv")
    coverage = pd.read_csv(HERE / "coverage.csv")
    gsort = list(prior.LABEL)
    p = Report(Path("C:/Windows/Fonts/Deng.ttf"), Path("C:/Windows/Fonts/Dengb.ttf"))
    p.begin(
        "整手误差与收盘成交容量",
        "深市存续股票 · 2013–2025 起息 · 真实日行情、模型看涨期权及原模拟费率",
    )
    st = s[s.rule == "week05"].set_index("group")
    rows = []
    for g in gsort:
        v = st.loc[g]
        if v.lots_passed != 13:
            continue
        rows.append(
            [
                prior.LABEL[g],
                fmt(v.continuous_gain_bp),
                fmt(v.lots_gain_bp),
                fmt(v.lots_delta_bp, 3),
                fmt(v.lots_saved_bp),
                fmt(v.lots_cost_pct, 1),
                f"{int(v.lots_passed)}/{int(v.lots_nperiods)}",
                fmt(v.lots_worst_tail_bp),
            ]
        )
    p.table(
        [
            "周末带全过组",
            "连续股净增",
            "整手净增",
            "取整影响",
            "其中节费",
            "节费占比 %",
            "尾部过关",
            "最弱年尾差",
        ],
        rows,
        [128, 92, 90, 90, 90, 90, 90, 95],
        step=25,
        spacing=10,
    )
    p.text(
        39,
        185,
        "平均净增和尾差均以组合名义的 bp 计。比较时，候选和每日基准采用相同的下单单位。",
        10,
    )
    p.text(
        39,
        163,
        f"可比账本 {coverage.complete.sum():,} / {coverage.requested.sum():,} 本。每份个股期权名义 300 万元。",
        10,
    )
    p.finish(
        [
            "每个完整起息年每类 6,000 本取 300 本。2025 年只有 1–11 月，每类最多 5,500 本取 275 本。",
            "各起息年的正式尾部判定都要求全部原成员有未复权成交价。周末指每周最后一个交易日。",
            "普通订单按 100 股取整。到期平余额，除权除息权益沿用原复权总回报模型，价格与冲击沿用原账。",
        ]
    )
    p.begin(
        "周末带对收盘流动性的要求",
        "随机 50 股 · 只计普通调仓，首次建仓及到期清仓另行执行。每笔对应一本组合中的一份合约。",
    )
    cs = c[c.group == "r50"].groupby("rule").sum(numeric_only=True)
    rows = []
    for name, label in zip(RULES, LABELS, strict=True):
        v = cs.loc[name]
        rows.append(
            [
                label,
                fmt(v.regular_cny / v.regular_orders / 10000),
                fmt(fraction(v.weekend_regular_cny, v.regular_cny)),
                fmt(fraction(v.over_1pct_adv, v.regular_orders)),
                fmt(fraction(v.over_5pct_adv, v.regular_orders)),
                fmt(fraction(v.over_1pct_close5, v.close5_orders)),
                fmt(fraction(v.over_5pct_close5, v.close5_orders)),
            ]
        )
    p.table(
        [
            "规则",
            "单笔万元",
            "周末金额 %",
            "超 ADV 1%¹",
            "超 ADV 5%¹",
            "超末段 1%²",
            "超末段 5%²",
        ],
        rows,
        [156, 88, 105, 107, 107, 107, 95],
        step=31,
        spacing=11,
    )
    p.text(39, 319, "读表", 14, bold=True)
    p.text(
        39,
        292,
        "¹ 按全部日常订单计，分母为原模型滞后 20 日平均成交额（ADV）；表内数值为超出门槛的订单百分比。",
        10,
    )
    p.text(
        39,
        267,
        "² 按同时有已核对五分钟数据的订单计，分母为 15:00 结束的最后五分钟成交额。",
        10,
    )
    p.text(
        39,
        242,
        "末段包含连续交易及收盘撮合，无法由它识别单独的集合竞价深度或某笔订单的可成交价格。",
        10,
    )
    wk = cs.loc["week05"]
    p.text(
        39,
        217,
        f"周末带的末段样本占其全期日常订单 {fraction(wk.close5_orders, wk.regular_orders):.3f}%。样本来自本地 2026 年五分钟行情。",
        10,
    )
    p.text(
        39,
        192,
        "一个月的 500 本为重复抽样；结果描述单本委托。多本同时下单时需要按股票和时刻合并真实订单。",
        10,
    )
    p.finish(
        [
            "交易费沿用买入万二、卖出万七和原市场冲击模型。客户真实费表、柜台净额及收盘撮合回执仍缺。",
            "日线和末段覆盖、十类组合逐年订单分布、配对尾部与每日成本均可由研究目录中的 CSV 复查。",
        ]
    )
    for g in gsort:
        sg = s[s.group == g].set_index("rule")
        ag = a[(a.group == g) & (a["mode"] == "lots")]
        p.begin(
            "附录　" + prior.LABEL[g] + "　四种调仓规则",
            "额度为每本组合名义的 bp。平均净 P&L 和尾部净 P&L 按整本万元列示。",
        )
        rows = []
        for name, label in zip(RULES, LABELS, strict=True):
            v = sg.loc[name]
            b = ag[ag.rule == name]
            rows.append(
                [
                    label,
                    fmt(np.average(b.mean_cny, weights=b.books) / 10000),
                    fmt(np.average(b.tail_cny, weights=b.tail_books) / 10000),
                    fmt(v.lots_gain_bp),
                    fmt(v.lots_saved_bp),
                    fmt(v.lots_other_bp),
                    fmt(v.lots_cost_pct, 1),
                    "基准"
                    if name == "daily"
                    else f"{int(v.lots_passed)}/{int(v.lots_nperiods)}",
                ]
            )
        p.table(
            [
                "整手执行",
                "均值 万元",
                "尾均值 万元",
                "净增 bp",
                "节费 bp",
                "其余 bp",
                "节费占比 %",
                "过关期数",
            ],
            rows,
            [152, 100, 100, 80, 80, 80, 95, 75],
            step=21,
            spacing=10,
        )
        years = sorted(ag.year.unique())
        rows = []
        for year in years:
            b = ag[ag.year == year].set_index("rule")
            rows.append(
                [str(year), str(int(b.books.iloc[0])), str(int(b.tail_books.iloc[0]))]
                + [fmt(b.loc[name].tail_gain_bp) for name in RULES[1:]]
            )
        p.subtable(
            353,
            "各起息年相对整手每日的尾部净差（bp）",
            [
                "年份",
                "可比本数",
                "尾部本数",
                "周末 0.05",
                "周三加周末 0.05",
                "只慢卖 0.03",
            ],
            rows,
            [102, 110, 110, 160, 160, 128],
            step=17,
        )
        p.finish(
            [
                "各年两边分别取最差 5% 的平均净 P&L。上表全期尾均值按各期尾部本数加权。其余损益含持仓差及融资。",
                "2025 年为部分年，已结清 11 个起息月。逐年配对差的最差 5% 另见 annual.csv 的 paired_tail_bp。",
            ]
        )
    p.c.save()


if __name__ == "__main__":
    main()
