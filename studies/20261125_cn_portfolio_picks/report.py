"""Publish the fixed choices with a same-basis annual comparison on each portfolio page."""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S23 = HERE.parent / "20261124_cn_full_library"
sys.path.insert(0, str(HERE.parent / "20261124_cn_963_intraday"))
from trader_pdf import Page, GREEN, GREY

TARGET = ROOT / "deliverables/26_cn_portfolio_picks.pdf"
NAMES = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100",
             highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50",
             C02="原材料 50", C04="可选消费 50")
ETF15 = ("15 日错峰 + 周末 WW + 只做多 ETF",
         "全部股票按起息时固定的相位错开，每 15 个本股报价日调回 Delta。周末未轮到的股票，越过 WW 带才调到带边。"
         "周末按个股 beta 加总相对每日计划少持的人民币敞口。净缺口为正才买创业板 ETF（159915），下个可交易的非周末日目标归零。")
TWICE = ("周三和周末查 0.05 带",
         "每只股票在周三及一周最后一个交易日查仓。目标 Delta 与现有对冲仓位之差的绝对值大于 0.05 时，在收盘调回目标。带内不交易。")


def rotate(days):
    return (f"{days} 日错峰 + 周末查 0.05 带",
            f"起息时为每只股票固定不同相位。每 {days} 个本股有效收盘报价日轮到就调回目标 Delta，轮到时被涨跌停挡住则重试。"
            "每周最后一个交易日额外检查全本，绝对缺口超过 0.05 的股票调回目标。")


OPS = {
    "R20-496": ("一半周三加查，周末全查 0.05 带", "按股票代码排序，隔一只选一只，共 25 只，分组全期固定。所有股票在周末查仓，选中的 25 只周三加查。每次仅当绝对 Delta 缺口超过 0.05，才于收盘调回目标。"),
    "R22-045": ETF15, "R20-500": TWICE,
    "R20-440": ("组合净敞口超限才补仓", "每周末先逐股把越出 WW 带的仓位调到最近带边，平日从原持仓开始。每天加总剩余 beta 加权人民币敞口。绝对净额超过组合名义的 1.5% 时，对同向缺口按相同比例调仓，将目标净额压回 0.75%。"),
    "R22-590": ("37 只三日错峰 + 周末双向 ETF", "起息前用 60 个交易日收益剔除合格名册等权收益的影响。选残差一阶自相关最低的 37 只，每 3 个本股报价日错开回 Delta；周末未轮到且越出 WW 带，只调到带边。其余 13 只每日回 Delta。周末用 159915 补 beta 加权净缺口，可做多或做空，非周末目标归零。"),
    "R20-454": rotate(5), "R20-445": rotate(10),
    "R20-464": ("12 只用买紧卖宽带，其余周中加查", "按代码排序等距选定 12 只，仅周末检查，需买的缺口超过 0.03 或需卖的缺口绝对值超过 0.08 就调回 Delta。其余 38 只周三和周末都查，买卖同用 0.05 带，越带调回 Delta。"),
}
RISKS = {
    "r50": "一半股票少查一次，交易笔数下降。若未加查的股票连续单边运行，价格会继续远离上次对冲点。这组与随机 100 持股嵌套。",
    "r100": "股票腿本身有历史优势。ETF 补的是市场方向缺口；行业或个股与创业板走势分化时，仍会留下对冲误差。",
    "large": "同一套检查日可以在全本执行。历史优势明显依赖检查日，周三效果不宜外推到任意星期。",
    "small": "错开逐股成交并在小偏差时少交易，周末用一只 ETF 补市场缺口。ETF 跟踪偏离和个股持续单边都是压力情形。",
    "highvol": "较大的历史尾差为选用纯股票规则留出了余量。未到检查日遇到连续跳涨时，卖出看涨的对冲仓可能跟不上。",
    "lowvol": "相反方向的股票缺口可在全本抵消。市场 beta 接近中性时仍可能承担较大行业或个股敞口，最弱年的尾差尤其值得注意。",
    "C03": "模型尝试让较易反转的股票慢调；估计仅用过去 60 日。残差相关性转向，或周末空头 ETF 无券可借，都会削弱策略。",
    "C08": "短轮换限制长时间不调仓的风险，周末再处理大偏差。行业齐涨齐跌时，尚未轮到的股票会同时留下同向敞口。",
    "C02": "慢调组买得更及时、卖得更晚。若下跌延续，延后减持会放大损失；等距分组本身没有预测收益的经济含义。",
    "C04": "固定轮换令小额仓差可以相互抵消，周末处理较大缺口。连续单边、尤其周内跳空时，慢调的持仓差会累积。",
}


def start(p, key, title, sub):
    p.W, p.H = 700, 870
    p.c.setPageSize((p.W, p.H))
    p.c.bookmarkPage(key)
    p.c.addOutlineEntry(title, key)
    p.t(32, 32, "A 股个股期权卖方  /  对冲研究 26", 11, GREEN, True)
    p.t(32, 76, title, 27, b=True)
    p.t(32, 103, sub, 11, GREY)
    p.line(32, 117, 668, 117)


def end(p):
    p.line(32, 833, 668, 833)
    p.t(32, 851, "回到十组总表", 10, GREEN)
    p.link("summary", 30, 837, 95, 19)
    p.t(668, 851, str(p.c.getPageNumber()), 10, GREY, right=True)
    p.c.showPage()


def cells(p, cols, y, values, left=1, head=False, size=11):
    if head:
        p.box(32, y - 15, 636, 22)
    for i, (x, value) in enumerate(zip(cols, values)):
        p.t(x, y, value, size, b=head, right=i >= left)


def bp(x):
    return f"{x:+.2f}"


def main():
    s = pd.read_csv(HERE / "picks.csv")
    a = pd.read_csv(HERE / "annual.csv")
    raw = pd.read_csv(S23 / "all_rules.csv").set_index(["group", "sid"])
    catalog = pd.read_csv(S23 / "catalog.csv").query("stage == 20").set_index("rule")
    temp = TARGET.with_suffix(".new.pdf")
    p = Page(temp)
    p.c.setTitle("十个组合，各选一条对冲规则")
    start(p, "summary", "十个组合，各选一条对冲规则", "963 只深市标的 · 2013–2025 起息 · 固定选择后按修正行情复核 · 每组 77,000 本")
    p.t(32, 153, "先守逐年均值和尾部，再看如何执行", 19, b=True)
    p.para(32, 180, "每组保留一条可解释的历史候选。净增是每本一年期组合相对每日对冲的平均净 PnL 差；节费包含费税和成交冲击。单位为组合名义的 bp。点击任一行可查交易指令与年度现金账。", 630, 12, 19)
    cols = [36, 132, 419, 474, 536, 593, 664]
    cells(p, cols, 248, ["组合", "选定规则", "净增", "节费", "最低尾差", "双过年", "月重抽"], 2, True)
    for i, r in enumerate(s.itertuples()):
        y = 280 + i * 30
        cells(p, cols, y, [NAMES[r.group], OPS[r.sid][0], bp(r.gain_bp), bp(r.saved_bp),
                            bp(r.min_tail_bp), f"{r.joint_years}/13", f"{r.boot_pass:.1%}"], 2, size=10.6)
        p.link(r.group, 32, y - 18, 636, 27)
        p.line(32, y + 8, 668, y + 8)
    p.t(32, 577, "低成交额、随机 100、信息技术的重抽全过率居前三。工业和低波动的最弱年仅领先约 0.21 bp。", 11, GREEN, True)
    p.t(32, 612, "如何读这些差额", 16, b=True)
    p.para(32, 633, "当年双方各取自己最差的 5% 账本，比较平均净 PnL。规则当年均值至少持平、尾均严格更高才算双过。2016 和 2025 各有 5,500 本，取 275 本；其他年份各有 6,000 本，取 300 本。", 630, 12, 19)
    p.para(32, 704, "整月重抽固定规则，在每年内整批抽取起息月 1,000 次。表中为 13 年同时双过的频率。每月不同组合持有同期股票，合约存续期也重叠，重抽无法给出未来胜率。", 630, 12, 19)
    p.para(32, 772, "每只标的卖一份名义 300 万元的模型看涨期权。当天 14:30 算 Delta，收盘成交，股票按手，沿用原费率与融资。四个行业沿用现有国证分类。", 630, 11, 18)
    end(p)
    for r in s.itertuples():
        key = r.group
        title, instruction = OPS[r.sid]
        start(p, key, NAMES[key] + "  /  " + title, f"{r.sid}  ·  每份个股期权名义 300 万元  ·  周末指当周最后一个交易日")
        p.t(32, 147, "收盘如何交易", 16, b=True)
        y = p.para(32, 173, instruction, 636, 11.7, 18)
        if "WW" in instruction:
            y = p.para(32, y + 1, "WW 为随 Gamma 和交易成本变化的免交易区间。越界到边后，仍可保留一小部分 Delta 缺口。", 636, 10.5, 16)
        p.para(32, max(236, y + 8), RISKS[key], 636, 11.3, 17)
        p.t(32, 307, "每个起息年，对照同一本每日对冲", 15, b=True)
        p.t(32, 328, "绝对平均和尾均以万元计；三列差额以整本名义 bp 计。", 10.5, GREY)
        cols = [36, 149, 232, 310, 386, 482, 565, 660]
        cells(p, cols, 356, ["起息年", "每日平均", "规则平均", "净增 bp", "节费 bp", "每日尾均", "规则尾均", "尾差 bp"], 1, True, 10.6)
        for i, v in enumerate(a[a.group == key].itertuples()):
            y = 382 + i * 16
            cells(p, cols, y, [str(v.year), f"{v.daily_mean_cny/10000:.1f}", f"{v.rule_mean_cny/10000:.1f}", bp(v.gain_bp),
                                bp(v.saved_bp), f"{v.daily_tail_cny/10000:.1f}", f"{v.rule_tail_cny/10000:.1f}", bp(v.tail_gain_bp)], size=10.5)
        p.line(32, 587, 668, 587)
        p.t(32, 609, f"全期净增 {bp(r.gain_bp)} bp   =   节费 {bp(r.saved_bp)} bp   +   持仓及融资差 {bp(r.holding_bp)} bp", 13, GREEN, True)
        p.t(32, 632, f"逐月双过 {r.joint_months}/154     整月重抽 13 年全过 {r.boot_pass:.1%}     最弱尾部为 {r.weak_tail_year} 起息年", 11)
        p.t(32, 670, "同组常见规则对照", 15, b=True)
        p.t(32, 690, "以下四行统一取 23 号原面板，相对同面板每日对冲；用于看规则取舍。上方年度表使用修正面板。", 10.5, GREY)
        cc = [36, 394, 465, 554, 659]
        cells(p, cc, 717, ["规则", "平均净增 bp", "节费 bp", "最低尾差 bp", "双过年"], 1, True, 10.5)
        etf_peer = (("15 日错峰 + 周末 WW，双向 ETF", "R22-044") if r.sid == "R22-045"
                    else ("15 日错峰 + 周末 WW，只做多 ETF", "R22-045"))
        for i, (label, sid) in enumerate([("周末 0.05 带", catalog.loc["week05", "sid"]),
                                          ("15 日错峰 + 周末 WW，无 ETF", "R21-287"),
                                          etf_peer, ("本页选定规则", r.sid)]):
            v = raw.loc[key, sid]
            cells(p, cc, 740 + i * 20, [label, bp(v.gain_bp), bp(v.saved_bp), bp(v.min_tail_bp), f"{int(v.joint_years)}/13"], size=10.5)
        end(p)
    p.c.save()
    temp.replace(TARGET)


if __name__ == "__main__":
    main()
