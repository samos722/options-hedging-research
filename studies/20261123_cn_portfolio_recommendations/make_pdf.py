"""Render the Chinese decision sheet. Supply equivalent CJK TrueType fonts on another OS."""

import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "deliverables/04_cn_annual_portfolios.pdf"
GROUPS = {
    "r50": "随机 50 只",
    "r100": "随机 100 只",
    "div": "六行业各 10 只",
    "large": "高成交额 100 只",
    "small": "低成交额 100 只",
    "highvol": "高波动 100 只",
    "ind_equip": "装备制造 50 只",
    "ind_mat": "材料化工 50 只",
    "ind_elec": "电子信息 50 只",
    "ind_cons": "消费 50 只",
    "ind_other": "其他行业 50 只",
    "lowvol": "低波动 100 只",
}
RULE = {
    "daily": "每日",
    "week05": "周末 0.05 带",
    "ww300": "周末 WW 带",
    "half5": "半数每五日",
}
INK = "#192E37"
TEAL = "#14635B"
MUTED = "#4A6067"


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def report(font, bold):
    pdfmetrics.registerFont(TTFont("Body", str(font)))
    pdfmetrics.registerFont(TTFont("Bold", str(bold)))
    c = Canvas(str(OUTPUT), pagesize=A4, invariant=1)
    c.setTitle("A 股个股期权组合对冲推荐")
    c.setAuthor("Options Hedge Study")
    width, height = A4

    def txt(x, y, s, size=10, color=INK, weight="Body", align="left"):
        c.setFillColor(HexColor(color))
        c.setFont(weight, size)
        draw = {
            "left": c.drawString,
            "right": c.drawRightString,
            "center": c.drawCentredString,
        }[align]
        draw(x, height - y, s)

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, height - y - h, w, h, stroke=0, fill=1)

    def header(title, section):
        rect(0, 0, width, 9, TEAL)
        txt(40, 42, "A 股期权对冲研究", 10, TEAL, "Bold")
        txt(width - 40, 42, section, 10, MUTED, align="right")
        txt(39, 88, title, 26, INK, "Bold")

    def foot(n):
        rect(40, 793, width - 80, 0.6, "#CCD6D5")
        txt(
            40,
            809,
            "2013–2024 年起息  /  一年期平值看涨期权  /  2026 年 11 月 23 日",
            8,
            MUTED,
        )
        txt(width - 40, 809, f"{n} / 2", 8, MUTED, align="right")

    rows = {
        r["group"]: r
        for r in read_csv("recommendations.csv")
        if r["term"] == "anniversary" and r["clock"] == "next"
    }
    header("哪些组合值得减少调仓", "逐类推荐")
    txt(
        40,
        121,
        "12 类组合中，9 类找到逐年通过尾部检验的替代规则，3 类保留每日对冲。",
        13,
    )
    txt(
        40,
        145,
        "主口径：按合同周年日到期，以上一报价日 Delta 决定下一收盘的股票委托。",
        10,
        MUTED,
    )
    txt(
        40,
        162,
        "每个起息月 500 本，每年 6,000 本。策略和每日各取最差 300 本，比较费后净损益均值。",
        10,
        MUTED,
    )
    rect(40, 185, 515, 32, "#203E45")
    for x, s, a in [
        (50, "组合", "left"),
        (194, "推荐规则", "left"),
        (375, "平均净增¹", "right"),
        (467, "最弱年尾部改善¹", "right"),
        (545, "成交次数²", "right"),
    ]:
        txt(x, 205, s, 9, "#FFFFFF", "Bold", a)
    for j, (g, label) in enumerate(GROUPS.items()):
        r = rows[g]
        y = 217 + 27 * j
        if j % 2 == 0:
            rect(40, y, 515, 27, "#F0F5F4")
        txt(50, y + 18, label, 11)
        txt(
            194,
            y + 18,
            RULE[r["recommended"]],
            10.5,
            TEAL if r["recommended"] != "daily" else MUTED,
            "Bold",
        )
        for x, key in [(375, "mean_gain_bp"), (467, "min_tail_gain_bp")]:
            v = float(r[key])
            txt(x, y + 18, f"{v:+.2f}" if v else "0.00", 10, INK, align="right")
        txt(545, y + 18, f"{float(r['fills_per_name']):.1f}", 10, INK, align="right")
    txt(
        40,
        564,
        "¹ 单位为组合期初名义本金的 bp。50 份合约每 1 bp 为 1.5 万元，100 份为 3 万元。",
        9,
        MUTED,
    )
    txt(
        40,
        581,
        "² 每份合约从开仓至平仓的平均股票成交次数。消费可评 11 个完整年，其余各 12 年。",
        9,
        MUTED,
    )
    txt(40, 626, "调仓指令", 15, TEAL, "Bold")
    lines = [
        (
            "周末 0.05 带",
            "每周最后一个交易日检查，持仓偏离目标 Delta 超过 0.05 时调回目标。",
        ),
        (
            "周末 WW 带",
            "在同一时点按 Gamma 和成本定带宽，风险厌恶参数 300，越界时调至近端带边。",
        ),
        (
            "半数每五日",
            "起息时随机选一半每五个报价日错开调仓，周末加查 0.05 带，另一半每日调。",
        ),
        (
            "每日",
            "按上一报价日的目标 Delta 调整。所有规则均模拟停牌、涨跌停及持股融资。",
        ),
    ]
    for j, (label, s) in enumerate(lines):
        yy = 655 + j * 28
        txt(40, yy, label, 10, INK, "Bold")
        txt(124, yy, s, 9.5)
    foot(1)
    c.showPage()

    header("哪些年份改变了判断", "尾部证据")
    txt(40, 123, "年度尾部改善", 15, TEAL, "Bold")
    txt(
        40,
        145,
        "每格为候选与每日各自尾均值之差，单位 bp。正数表示候选在最差 300 本里平均少亏。",
        10,
        MUTED,
    )
    annual = {
        (r["group"], r["rule"], int(r["year"])): float(r["tail_gain_bp"])
        for r in read_csv("annual.csv")
        if r["term"] == "anniversary" and r["clock"] == "next"
    }
    picks = [
        ("ind_equip", "ww300", "装备制造 · WW"),
        ("ind_elec", "half5", "电子信息 · 半五"),
        ("ind_mat", "ww300", "材料化工 · WW"),
        ("lowvol", "ww300", "低波动 · WW"),
        ("ind_other", "week05", "其他 · 0.05 带"),
        ("ind_cons", "ww300", "消费 · WW"),
    ]
    x0, step = 128, 35.5
    for k, y in enumerate(range(2013, 2025)):
        txt(x0 + (k + 0.5) * step, 175, str(y), 8.1, MUTED, align="center")
    for j, (g, rule, label) in enumerate(picks):
        y = 186 + j * 27
        txt(40, y + 16, label, 9, INK)
        for k, year in enumerate(range(2013, 2025)):
            v = annual.get((g, rule, year))
            bg = "#F0F1EF" if v is None else "#F9E1CD" if v <= 0 else "#DCEDE7"
            rect(x0 + k * step, y, step - 1, 24, bg)
            s = "缺月" if v is None else f"{v:+.0f}" if abs(v) >= 1 else f"{v:+.1f}"
            txt(
                x0 + (k + 0.5) * step,
                y + 16,
                s,
                8,
                "#8A451F" if v is not None and v <= 0 else INK,
                align="center",
            )
    txt(
        40,
        371,
        "表中同时列入未通过的候选。消费在 2015 年 7 月和 8 月的月初可用股数为 48、47。",
        9,
        MUTED,
    )
    blocks = [
        (
            "哪些差距值得留意",
            [
                "电子信息随机半数慢调在最弱年只领先 0.72 bp。若把较高 beta 的一半留给每日，",
                "最弱年改善 7.76 bp，全部账平均净增从 32.25 降至 30.92 bp。随机 100 只的",
                "周末固定带与 WW 平均净增仅差约 0.06 bp，固定带的调仓次数更少。",
            ],
        ),
        (
            "成交时点也会改变首选",
            [
                "同一周年日条款下，若假设看见收盘又能按同价成交，电子信息首选变为周末固定带，",
                "低波动首选变为 WW。装备制造、材料化工、低成交额在两种期限及两种时点下均选 WW。",
            ],
        ),
        (
            "结果适用范围",
            [
                "每份期权名义本金 300 万元。使用存续股票池、历史行业标签、模型期权价值与模拟成交。",
                "同期 500 本共享行情。规则排名覆盖本次七种个股替代方案；ETF 的年度排名仍待验证。",
            ],
        ),
    ]
    y = 421
    for heading, lines in blocks:
        txt(40, y, heading, 14, TEAL, "Bold")
        y += 24
        for s in lines:
            txt(40, y, s, 10)
            y += 17
        y += 25
    label = "查看逐年人民币损益、来源和复算代码"
    txt(40, 757, label, 10, TEAL, "Bold")
    c.linkURL(
        "https://github.com/victorji2002/options-hedging-research/tree/main/studies/20261123_cn_portfolio_recommendations",
        (40, height - 763, 235, height - 742),
        relative=0,
    )
    foot(2)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/Deng.ttf"))
    parser.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/Dengb.ttf"))
    args = parser.parse_args()
    report(args.font, args.bold)
