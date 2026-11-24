"""Publish the fixed-rule comparison for the 50-name electronics portfolio."""
import importlib.util
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
path = HERE.parent / "20261124_cn_strict_annual/publish.py"
spec = importlib.util.spec_from_file_location("strict_pdf", path)
strict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strict)
PDF = HERE.parents[1] / "deliverables/09_cn_electronics_rotation.pdf"
MIX = {"mid_band": "逐股取两带中值", "even_A": "按股分组 · 首只用 A",
       "even_B": "按股分组 · 首只用 B", "split_A33": "同股分仓 · A 占三分之一",
       "split_A50": "同股分仓 · A 与 B 各半", "split_A67": "同股分仓 · A 占三分之二"}
GUARDS = {"none": "无", "corr": "相关", "gamma": "Gamma", "either": "相关或 Gamma"}


def label(rule):
    if rule in MIX:
        return MIX[rule]
    if rule in strict.RULE:
        return strict.RULE[rule]
    band, rotation, guard = rule.split("_")
    width = "WW" if band == "bww" else f"{int(band[1:])/1000:.3f}"
    return f"{width} / {rotation[1:]}批 / {GUARDS[guard]}"


class Report(strict.prior.layout.Report):
    def __init__(self):
        for alias, file in (("Han", "Deng.ttf"), ("HanBold", "Dengb.ttf")):
            pdfmetrics.registerFont(TTFont(alias, str(Path("C:/Windows/Fonts") / file)))
        self.c = Canvas(str(PDF), pagesize=strict.prior.layout.SIZE, invariant=1)
        self.c.setTitle("电子信息 50 股 · 13 年逐年尾部验收")
        self.page = 0


def appendix(p, summary):
    width, height = landscape(A3)
    p.c.setPageSize((width, height))
    p.page += 1
    p.text(32, height-45, "附录　电子信息 50 股 · 全部 72 条规则", 22, bold=True)
    p.text(33, height-69, "每条展示全期每本平均净 P&L、按年度尾部本数加权的尾均 P&L、相对每日的净增与节费，以及最弱年度尾差。绿色标出 13 年都严格通过的规则。", 11)
    headings = ["规则", "均值 万元", "尾均 万元", "净增 bp", "节费 bp", "最弱 bp", "通过"]
    widths = [153, 80, 82, 67, 56, 76, 42]
    for block, start in enumerate((32, width/2+8)):
        edges = [start]
        for w in widths:
            edges.append(edges[-1]+w)
        assert edges[-1] < width-20
        y = height-99
        for j, h in enumerate(headings):
            p.text(edges[j]+3 if j == 0 else edges[j+1]-4, y, h, 10, "#425E66", True, j>0)
        p.c.setStrokeColor(HexColor("#9AB4B2"))
        p.c.line(start, y-6, edges[-1], y-6)
        for i, row in enumerate(summary.iloc[36*block:36*(block+1)].itertuples()):
            y -= 18.4
            values = [label(row.rule), f"{row.mean_cny/10000:,.2f}", f"{row.tail_cny/10000:,.2f}",
                      f"{row.gain_bp:.2f}", f"{row.saved_bp:.2f}", f"{row.worst_tail_bp:+.4f}",
                      f"{row.passed}/13" if row.rule != "daily" else "基准"]
            winner = row.passed == 13
            if winner or i%2:
                p.c.setFillColor(HexColor("#D6EFEB" if winner else "#F2F6F5"))
                p.c.rect(start, y-4, sum(widths), 18, stroke=0, fill=1)
            for j, value in enumerate(values):
                assert pdfmetrics.stringWidth(value, "HanBold" if winner else "Han", 10.5) < widths[j]-6
                p.text(edges[j]+3 if j==0 else edges[j+1]-4, y, value, 10.5, bold=winner, right=j>0)
    p.text(33, 55, "三段式规则名依次为基础半带宽、轮换批数和收紧条件。轮值日用基础带，非轮值日用两倍带；触发风险条件则每天用半带。WW 带限在 0.010–0.040。", 10)
    p.text(33, 35, "均值和尾均为绝对净损益，净增、节费及最弱年度尾差均相对原费率整手每日基准。1 bp = 每本 15,000 元。", 10)
    p.text(width-33, 23, str(p.page), 9, right=True)
    p.c.showPage()


def build():
    s = pd.read_csv(HERE/"summary.csv")
    a = pd.read_csv(HERE/"annual.csv")
    d = pd.read_csv(HERE/"decision.csv").iloc[0]
    omission = pd.read_csv(HERE/"month_omission.csv")
    qualified = s[s.passed == 13].sort_values("gain_bp", ascending=False)
    p = Report()
    p.begin("电子信息 50 股 · 三条规则通过 13 个起息年",
            "2013–2025 年 · 深市存续股票 · 卖出一年期平值模型看涨期权 · 每份名义 300 万元 · 每本总名义 1.5 亿元")
    rows = [[label(r.rule), f"{r.passed}/13", f"{r.gain_bp:+.3f}", f"{r.saved_bp:.3f}",
             f"{r.saved_share_pct:.1f}%", f"{r.other_bp:+.3f}", str(r.worst_year), f"{r.worst_tail_bp:+.4f}"]
            for r in qualified.itertuples()]
    p.table(["合格规则", "通过年数", "平均净增 bp", "交易节费 bp", "节费占比", "其余损益 bp", "最弱年", "最弱尾差 bp"],
            rows, [178,73,87,90,75,91,65,109], step=32, spacing=11, flags=["winner","",""])
    p.line(343, "A 每天检查个股 Delta 缺口，绝对值超过 0.020 则调回目标。B 同样每天检查，高相关 25 股用 0.0125，其余 25 股用 0.025。")
    p.line(318, "相关性取起息前 60 日各股与其余 49 股等权收益的绝对相关系数，起息时排序。按股分组时股票代码升序排列，A、B 交替。")
    p.line(278, "按事先约定的均值排名，同股各半入选。每份合约各用 150 万元计算 A、B 的整手订单，同股同日合并净单，按原费率计费。")
    p.line(253, f"每本平均比每日多 {d.gain_bp*1.5:.2f} 万元，其中交易节费 {d.saved_cny/10000:.2f} 万元；其余 {d.other_bp*1.5:.2f} 万元来自持仓和融资差。")
    p.line(211, "最弱的 2023 年，同股各半只多 125 元。按股交替、首只用 A 的方案，平均净增少 0.076 bp，最弱年度仍领先约 1.14 万元。")
    p.line(185, "同股各半需同账户按净单成交。按股交替的两组对每份合约各用一种规则；两组均过关，但剔除个别起息月也会翻转。")
    p.line(142, "测试了原有 19 条及 53 条新的固定规则。含 Gamma 或分日轮换的第一轮候选均未通过 13 年；三条合格规则均来自第二轮。")
    p.line(116, "第二轮组合的两条成分取自第一轮已观察到的弱年差异。13/13 是样本内结果，未来起息年的表现仍待验证。")
    p.finish(["验收逐年将策略、每日分别排序，各取最差 5% 净 P&L 的均值，相减严格大于零才通过。合格后按全期逐本平均净 P&L 排名。",
              "普通订单按 100 股整手，沿用买入万二、卖出万七、原模型冲击和年化 2% 融资。模拟收盘成交。"])
    p.begin("13 年逐年核对 · 同股各半", "金额以每本 50 份合约计。尾差为规则尾均减每日尾均；最后两列为当年全部账本的平均净增和其中交易节费。")
    rows = []
    for r in a[a.rule == d.rule].sort_values("year").itertuples():
        rows.append([str(r.year), f"{r.books:,}", str(r.tail_books), f"{r.daily_tail_cny/10000:,.2f}",
                     f"{r.tail_cny/10000:,.2f}", f"{r.tail_gain_cny:+,.2f}", f"{r.tail_gain_bp:+.4f}",
                     f"{r.gain_bp:+.2f}", f"{r.saved_bp:+.2f}"])
    p.table(["起息年","本数","尾部本数","每日尾均 万元","规则尾均 万元","尾差 元","尾差 bp","净增 bp","节费 bp"],
            rows, [63,66,68,113,115,116,85,70,71], step=28, spacing=10)
    p.finish([strict.NOTE, "相同起息月的账本共享市场行情，每月 500 本不能视为 500 段独立历史。"])
    p.begin("哪些组合改善了最弱年", "A 与 B 各自通过 12 年。把两条成分固定在同一本账内，逐日重放模拟订单，再对各自的年度尾部重新排序。")
    indexed = s.set_index("rule")
    keys = ["band02","b025_r1_corr","b025_r1_gamma","b025_r2_corr","b025_r2_either",*MIX]
    rows = []
    for rule in keys:
        r = indexed.loc[rule]
        rows.append([label(rule), f"{r.passed}/13", f"{r.gain_bp:+.3f}", f"{r.saved_bp:+.3f}",
                     str(int(r.worst_year)), f"{r.worst_tail_bp:+.4f}"])
    p.table(["规则 / 参数对照", "年度通过", "平均净增 bp", "其中节费 bp", "最弱年", "最弱年尾差 bp"],
            rows,[214,99,121,118,92,122],step=23,spacing=10,
            flags=["winner" if indexed.loc[r,"passed"]==13 else "" for r in keys])
    p.line(197, "同股拆仓时，A 占三分之一、二分之一、三分之二分别通过 12、13、12 年。逐股平均两个带宽只通过 11 年。")
    for i, r in enumerate(qualified.itertuples()):
        sample = omission[omission.rule == r.rule]
        worst = sample.loc[sample.tail_gain_bp.idxmin()]
        p.line(156-i*22, f"{label(r.rule)}：逐年每次剔除一个起息月，{(sample.tail_gain_bp>0).sum()}/{len(sample)} 次仍过；"
               f"最弱为去掉 {int(worst.year)} 年 {int(worst.omit_month)} 月起息批次，剩余尾差 {worst.tail_gain_bp:+.2f} bp。")
    p.finish(["第一轮合并 66 条含每日。第二轮的 6 条组合在查看其组合账之前固定。删月只衡量敏感性，不参加筛选。",
              "第一轮规则名中的批数表示隔几个市场交易日轮值；相关或 Gamma 触发时收窄至半带。附录列有全部规则。"])
    appendix(p, s)
    assert p.page == 4 and len(s) == 72
    p.c.save()


if __name__ == "__main__":
    build()
