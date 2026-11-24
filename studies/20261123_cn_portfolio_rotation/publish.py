"""Publish the current ten-portfolio decision sheet from verified result tables."""

import argparse
from pathlib import Path
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
LOW = HERE.parent / "20261123_cn_lowvol_rotation"
OUTPUT = HERE.parents[1] / "outputs" / HERE.name / "historical_portfolio_rotation.pdf"
LABELS = {
    "r50": "随机 50 股",
    "r100": "随机 100 股",
    "div": "六行业各 10 股",
    "large": "高成交额 100 股",
    "small": "低成交额 100 股",
    "highvol": "高波动 100 股",
    "ind_equip": "装备制造 50 股",
    "ind_mat": "材料化工 50 股",
    "ind_elec": "电子信息 50 股",
    "lowvol": "低波动 100 股",
}
RULE = {
    "daily": "每日",
    "band02": "每日 0.02 带",
    "week05": "周末固定带",
    "ww300": "周末 WW",
    "five": "每五日",
    "seven": "每七日",
    "half5": "半数每五日",
    "beta5": "按 Beta 半分",
    "partial": "小缺口半调",
    "rotate3": "三组轮换",
    "corr_rotate": "相关性轮换",
    "gamma_rotate": "Gamma 轮换",
    "market_switch": "压力切换",
    "policy_switch": "LPR 切换",
    "stacked": "多信号轮换",
    "risk_rank": "风险排序",
    "market_band": "压力双条带",
    "policy_band": "LPR 双条带",
    "corr_band": "相关性双条带",
    "gamma_band": "Gamma 双条带",
    "stack_band": "组合双条带",
}


def decisions():
    recommendations = pd.read_csv(HERE / "recommendations.csv")
    recent = (
        pd.read_csv(HERE / "interim2025.csv")
        .query("period=='2025_settled'")
        .set_index(["group", "rule"])
    )
    rows = []
    for r in recommendations.to_dict("records"):
        now = recent.loc[(r["group"], r["recommended"])]
        old = recent.loc[(r["group"], r["original"])]
        r.update(
            stage_mean=now.mean_gain_bp,
            stage_tail=now.tail_gain_bp,
            stage_vs_old=now.mean_gain_bp - old.mean_gain_bp,
            stage_tail_vs_old=now.tail_gain_bp - old.tail_gain_bp,
        )
        rows.append(r)
    old_low = (
        pd.read_csv(LOW / "ranking.csv")
        .query("rule=='policy_switch'")
        .set_index("year_range")
    )
    history = old_low.loc["2013-2024"]
    late = old_low.loc["2019-2024"]
    stage = (
        pd.read_csv(LOW / "interim2025.csv")
        .query("period=='2025_settled' and rule=='policy_switch'")
        .iloc[0]
    )
    rows.append(
        dict(
            group="lowvol",
            names=100,
            years=history.years,
            original="policy_switch",
            recommended="policy_switch",
            mean_gain_bp=history.mean_gain_bp,
            prior_gain_bp=history.mean_gain_bp,
            extra_cny=0.0,
            min_tail_bp=history.worst_tail_bp,
            min_year=history.worst_year,
            fills=history.fills_per_name,
            frozen="policy_switch",
            frozen_years=late.years,
            frozen_passed=late.passed,
            frozen_worst_bp=late.worst_tail_bp,
            stage_mean=stage.mean_gain_bp,
            stage_tail=stage.tail_gain_bp,
            stage_vs_old=0.0,
            stage_tail_vs_old=0.0,
        )
    )
    out = pd.DataFrame(rows).set_index("group").loc[list(LABELS)].reset_index()
    assert len(out) == 10 and out.years.eq(12).all()
    return out


def render(out, font, bold):
    pdfmetrics.registerFont(TTFont("Body", str(font)))
    pdfmetrics.registerFont(TTFont("Bold", str(bold)))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    c = Canvas(str(OUTPUT), pagesize=A4, invariant=1)
    c.setTitle("A 股十类组合对冲推荐")
    w, h = A4
    ink, teal, mute = "#1B3038", "#11645D", "#50656B"

    def txt(x, y, s, size=10, color=ink, bold=False, right=False):
        c.setFillColor(HexColor(color))
        c.setFont("Bold" if bold else "Body", size)
        (c.drawRightString if right else c.drawString)(x, h - y, str(s))

    def rect(x, y, dx, dy, color):
        c.setFillColor(HexColor(color))
        c.rect(x, h - y - dy, dx, dy, stroke=0, fill=1)

    def header(title, section):
        rect(0, 0, w, 8, teal)
        txt(35, 40, "A 股个股期权对冲研究", 10, teal, True)
        txt(w - 35, 40, section, 10, mute, right=True)
        txt(35, 87, title, 25, ink, True)

    def foot(n):
        rect(35, 790, w - 70, 0.7, "#CBD8D7")
        txt(
            35,
            809,
            "原执行费率  /  一年期平值看涨期权  /  2026 年 11 月 23 日",
            8,
            mute,
        )
        txt(w - 35, 809, f"{n} / 2", 8, mute, right=True)
        c.showPage()

    def table_head(cols):
        rect(35, 162, w - 70, 29, "#263F46")
        for x, s, right in cols:
            txt(x, 181, s, 8.7, "#FFFFFF", True, right)

    count = int((out.original != out.recommended).sum())
    header("十类组合的当前推荐", "2013–2024 完整起息年")
    txt(
        35,
        115,
        f"本轮重测 9 类，{count} 类更换规则。低波动沿用上轮结果。",
        12,
        teal,
        True,
    )
    txt(
        35, 138, "各完整年均守住最差 300 本门槛后，按每本平均费后净收益排名。", 10, mute
    )
    table_head(
        [
            (43, "组合", False),
            (143, "原推荐", False),
            (227, "本次推荐", False),
            (357, "平均增益¹", True),
            (430, "最弱年尾差¹", True),
            (547, "较原推荐²（万元）", True),
        ]
    )
    for i, r in enumerate(out.itertuples()):
        y = 191 + i * 26
        if i % 2 == 0:
            rect(35, y, w - 70, 26, "#EEF4F3")
        changed = r.original != r.recommended
        for x, s in [
            (43, LABELS[r.group]),
            (143, RULE[r.original]),
            (227, RULE[r.recommended]),
        ]:
            txt(
                x,
                y + 17,
                s,
                9.4,
                teal if x == 227 and changed else ink,
                x == 227 and changed,
            )
        for x, num in [
            (357, r.mean_gain_bp),
            (430, r.min_tail_bp),
            (547, r.extra_cny / 10000),
        ]:
            txt(x, y + 17, f"{num:+.2f}" if num else "0.00", 9.4, right=True)
    txt(
        35,
        478,
        "¹ 单位为 bp，相对每日。50、60、100 股账每 1 bp 分别为 1.5、1.8、3 万元。",
        9,
        mute,
    )
    txt(
        35,
        495,
        "² 同一批账上，新推荐减原推荐的平均净收益。每份期权名义本金为 300 万元。",
        9,
        mute,
    )
    txt(35, 539, "双条带如何下单", 15, teal, True)
    lines = [
        "两条带都在每周最后一个交易日检查。固定带在 Delta 缺口超过 0.05 时全调，",
        "WW 条带按 Gamma 和交易成本定宽，越界时调至最近带边，风险厌恶参数为 300。",
        "Gamma 双条带在估算的一日 Delta 波动超过 0.025 时用 WW，其余用固定带。",
        "电子信息在降息窗口用 WW。窗口外如遇市场压力，高相关或高 Gamma 的股票用 WW，",
        "其余用固定带。高相关指与同账其余股票起息前 60 日的绝对相关系数排在前半。",
        "LPR 双条带在一年期 LPR 下调后 90 天用 WW，其余用固定带。低波动的 LPR 切换",
        "在其余日期每天检查，小缺口补一半，超过 0.02 全调。",
    ]
    for i, s in enumerate(lines):
        txt(35, 565 + i * 18, s, 10)
    txt(
        35,
        711,
        "股票买入万二、卖出万七，另计随成交额与波动率变化的冲击和年化 2% 持股融资。",
        9,
        mute,
    )
    txt(
        35,
        731,
        "使用上一报价日信号、次收盘模拟成交，计入停牌与方向性涨跌停限制。",
        9,
        mute,
    )
    foot(1)
    header("2025 年已结清的组合", "1–11 月起息")
    txt(35, 115, "每类共 5,500 本，双方分别取最差 275 本。", 12, teal, True)
    txt(
        35,
        138,
        "同账比较以 bp 计，前两列对照每日，后两列直接对照该组原推荐。",
        10,
        mute,
    )
    table_head(
        [
            (43, "组合", False),
            (229, "平均对每日", True),
            (330, "尾部对每日", True),
            (438, "平均对原推荐", True),
            (547, "尾部对原推荐", True),
        ]
    )
    for i, r in enumerate(out.itertuples()):
        y = 191 + i * 26
        if i % 2 == 0:
            rect(35, y, w - 70, 26, "#EEF4F3")
        txt(43, y + 17, LABELS[r.group], 10)
        for x, num in zip(
            [229, 330, 438, 547],
            [r.stage_mean, r.stage_tail, r.stage_vs_old, r.stage_tail_vs_old],
        ):
            txt(
                x,
                y + 17,
                f"{num:+.2f}" if abs(num) > 1e-8 else "0.00",
                9.8,
                "#944E32" if num < -1e-8 else ink,
                right=True,
            )
    txt(
        35,
        482,
        "12 月的 500 本于 2025 年 12 月 1 日起息，2026 年 12 月 1 日满一年。",
        10,
        ink,
    )
    txt(
        35,
        501,
        "待该批全部结清，全年 6,000 本重新排序，方可评定年度最差 300 本。",
        10,
        ink,
    )
    txt(35, 547, "推荐使用了哪些历史", 15, teal, True)
    for i, s in enumerate(
        [
            "九个重测组合按 2013–2024 年，从原七个替代与十三个新增方案中选出。",
            "另按 2013–2017 年已结清资料冻结选择，留出 2018 年，逐年复核 2019–2024 年。",
            "冻结选择中八类通过后续六年，电子信息只过五年。2025 年阶段检验中，电子信息",
            "新规则尾部低于原推荐 71.99 bp。材料化工沿用 WW，尾部低于每日 94.20 bp。",
            "2025 年独立列示。同月账本共享行情，期权权利金采用模型值。消费和其他行业",
            "两个单列组合退出本次推荐，六行业分散账沿用原名册。",
        ]
    ):
        txt(35, 574 + i * 19, s, 10)
    url = "https://github.com/victorji2002/options-hedging-research/tree/main/studies/20261123_cn_portfolio_rotation"
    txt(35, 721, "逐类年度尾部、验证期结果与复算代码", 10, teal, True)
    c.linkURL(url, (35, h - 728, 265, h - 703), relative=0)
    foot(2)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/Deng.ttf"))
    parser.add_argument("--bold", type=Path, default=Path("C:/Windows/Fonts/Dengb.ttf"))
    args = parser.parse_args()
    out = decisions()
    out.to_csv(
        HERE / "decision_table.csv",
        index=False,
        lineterminator="\n",
        float_format="%.8f",
    )
    render(out, args.font, args.bold)
