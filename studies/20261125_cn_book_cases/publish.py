"""Write the reader report from the reconciled book, interval and cross-sectional evidence."""

import json
import numpy as np
import pandas as pd

from bridge import HERE, OUT, SIZES

NAMES = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100",
             lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50", C04="可选消费 50")
SHORT = {
    "R20-496":"周末全查 0.05 带，25 只周三加查",
    "R22-045":"15 日错峰，周末查 WW 带并只做多 159915",
    "R20-500":"周三和周末全查 0.05 带",
    "R20-440":"周末查 WW 带，每日净敞口超 1.5% 调至 0.75%",
    "R22-590":"37 只三日错峰、周末查 WW，其余每日，周末双向 159915",
    "R20-454":"5 日错峰回 Delta，周末加查 0.05 带",
    "R20-464":"12 只周末买 0.03 卖 0.08，其余周三、周末查 0.05 带",
    "R20-445":"10 日错峰回 Delta，周末加查 0.05 带",
}
OPERATIONS = {
    "R20-496":"起息时按代码排序，等距选 25 只周三加查。周末查全账，目标 Delta 与实际仓位相差超过 0.05 就调回目标。",
    "R22-045":"所有股票每 15 个本股报价日错峰回到 Delta。周末未轮到的股票越过 WW 带就调至最近带边。若按 beta 加权的股票计划相对每日仍有净买入缺口，用创业板 ETF（159915）做多，下一可交易的非周末日目标归零。",
    "R20-500":"周三和当周最后一个交易日检查全部股票，目标 Delta 与实际持仓相差超过 0.05 时，于收盘调回目标。",
    "R20-440":"周末先将越出 WW 带的股票调至最近带边，每天加总剩余 beta 加权人民币缺口。净额绝对值超过整本名义的 1.5% 时，仅给同向缺口按比例下单，把净额压回 0.75%。",
    "R22-590":"起息前 60 个交易日剔除合格名册等权收益后，取残差一阶自相关最低的 37 只，每三个本股报价日错峰回到 Delta，周末额外按 WW 带调到带边。另 13 只每日回 Delta。周末用创业板 ETF（159915）双向补 beta 加权净缺口，非周末目标归零。",
    "R20-454":"按每股固定相位，每五个本股报价日错峰回到 Delta；周末另查全部股票，绝对 Delta 缺口超过 0.05 即调回目标。",
    "R20-445":"按每股固定相位，每十个本股报价日错峰回到 Delta；周末另查全部股票，绝对 Delta 缺口超过 0.05 即调回目标。",
    "R20-464":"起息时按代码排序等距选 12 只，仅周末检查，买入缺口超过 0.03 或卖出缺口超过 0.08 时调回 Delta。其余 38 只周三和周末查 0.05 对称带。",
}
RISK = dict(r50="未轮到检查的股票急涨，少持仓位少赚",
            r100="多持股票继续下跌，周末 ETF 补偿有限",
            large="检查日之间个股急涨，少持仓位少赚",
            small="多持股续跌，个别少持股急涨也可重损",
            highvol="高波动股在两次检查之间急涨",
            lowvol="净额掩盖个股缺口，少持股涨或多持股跌",
            C03="慢调股上涨时少持，多股同跌时多持",
            C08="未轮到的科技股上涨，少持仓位少赚",
            C02="部分材料股持续上涨，尚未补足的仓位少赚",
            C04="轮换间个股跳涨，报价中断可延长少持期")
RISK_SENTENCE = {
    "r50":"未加查的股票在周中急涨时，少买的一段会拖累整本",
    "r100":"最差配对账主要亏在多持股随后下跌，周末 ETF 的价差只抵消一部分",
    "large":"两次查带之间遇到急涨，少持的股票会让卖出看涨的组合比每日少赚",
    "small":"下尾整体最怕多持股续跌，少持的个别股票急涨也能单独吃掉一大块节费",
    "highvol":"高波动股在检查日之间跳涨时，少持段的亏差可以超过多持段的盈利与节费",
    "lowvol":"当组合净额未反映某一只急涨股的买入缺口时，少持会拖累整本，多持股下跌还会加重亏差",
    "C03":"慢调股急涨时的少持是下尾的主要拖累，多只慢调股一起下跌时，多持也会直接亏钱",
    "C08":"未轮到的科技股在补仓前急涨时，少持仓位会拖累整本",
    "C02":"急涨股若在下一次检查前仍少持，即使其他多持股赚钱，组合也可能明显落后每日",
    "C04":"慢轮换留下的少持仓位遇到跳涨会少赚，若本股暂时没有新报价，差额会延续到下一次报价",
}
MONEY = dict(r50="周中少减仓后，多持股上涨", r100="错峰少减仓后，多持股上涨",
             large="两次查带间，多持股上涨", small="错峰留下的额外股票在随后上涨",
             highvol="两次查带间，多持高波动股上涨", lowvol="净额触发留仓，多持遇涨、少持遇跌",
             C03="37 只慢调股的多持仓位上涨", C08="错峰留下的多持科技股上涨",
             C02="查带后留下的多持材料股上涨", C04="轮换留下的多持消费股上涨")
CASE_LOSS = {
    "r50":"通鼎互联属于只在周末查带的 25 只股票，周中与多只少持股一起上涨。",
    "r100":"整组下尾主要亏在多持遇跌，这本账的损失却来自多只股票在补仓前一同上涨。",
    "large":"富临精工单段涨近两成，同期还有多只股票也在少持时上涨。",
    "small":"这段涨幅集中在少数股票，正丹股份一只就占同方向三只少持股区间亏差的约 95%。",
    "highvol":"同花顺在该交易日前已积累少持仓位，次日报价与多只同账股票一起上行。",
    "lowvol":"组合净缺口接近触发线时，安诺其仍有很大的单股买入缺口，隔日上涨后才实际补仓。",
    "C03":"这本账的主要风险是多只慢调股一起下跌，创业板 ETF 的全期价差部分抵消了损失。",
    "C08":"天融信单股贡献了所示区间同向少持股票亏差的一半以上。",
    "C02":"平潭发展属于周三及周末查对称带的 38 只，该股一只就占所示区间同向少持股亏差的九成左右。",
    "C04":"禾盛新材的买入缺口当时仍在带内，下一次有效收盘已是近两个月后。",
}


def signed(v, precision=2):
    return f"{v:+,.{precision}f}".replace("-", "−")


def month_name(m):
    return f"{int(m)//100} 年 {int(m)%100} 月"


def wan(cny):
    return f"{signed(cny/10000)} 万元"


def order(q):
    if abs(q) < 0.5:
        return "未成交"
    return f"{'买入' if q > 0 else '卖出'} {abs(q):,.0f} 股"


def load(name, **kwargs):
    return pd.read_csv(HERE / name, **kwargs)


def describe_case(g, kind, b, e, stockbook, signal, unit):
    stock = stockbook.loc[int(e.code)]
    code = f"{int(e.code):06d}"
    ticker = f"{e['name']}（{code}）"
    side = "多持" if e.gap_value_cny > 0 else "少持"
    ret = e.next_close_qfq / e.close_qfq - 1
    change = "上涨" if ret > 0 else "下跌"
    if kind == "gain":
        heading = f"领先每日 · {month_name(b.month)}起息，第 {int(b.book_number):03d} 本"
        context = (f"整本相对每日 {wan(b.gain)}（{signed(b.gain/unit)} bp），其中股票价差 {wan(b.stock)}。"
                   f"多持时段贡献 {wan(b.over)}，{ticker}在多持时段贡献 {wan(stock.over)}，计入少持时段后该股全期为 {wan(stock.price_cny)}。")
    else:
        heading = f"跑输每日 · {month_name(b.month)}起息，第 {int(b.book_number):03d} 本"
        worst = stockbook.nsmallest(3, "price_cny")
        top3 = "、".join(f"{x:06d}" for x in worst.index)
        context = (f"整本相对每日 {wan(b.gain)}（{signed(b.gain/unit)} bp），股票 {wan(b.stock)}"
                   + (f"，159915 价差 {wan(b.etf)}" if g in ("r100","small","C03") else "") + "。"
                   f"{int(b.negative_stocks)} 只股票全期贡献为负。{ticker}拖累最大，为 {wan(stock.price_cny)}。"
                   f"前三只（{top3}）合计 {wan(b.worst_three)}，占负贡献股票亏差的 {b.worst_three/b.negative_stock_sum:.0%}。")
    known = (f"{e.date}，{ticker}前一有效收盘 {e.prev_close_qfq:.3f} 元，14:30 报 {e.mid_qfq:.3f} 元，"
             f"目标 Delta 为 {e.delta:.3f}。{signal.rstrip('。')}。")
    after = (f"收盘 {e.close_qfq:.3f} 元，每日{order(e.daily_trade_shares)}，规则{order(e.rule_trade_shares)}；"
             f"成交后规则{side}约 {abs(e.gap_shares):,.0f} 股（市值差 {signed(e.gap_value_cny/10000)} 万元）。"
             f"随后至 {e.next_date} 下一有效收盘 {e.next_close_qfq:.3f} 元，{change} {abs(ret):.2%}，这段仓差{('多赚' if e.next_stock_cny > 0 else '少赚') if ret > 0 else ('少亏' if e.next_stock_cny > 0 else '多亏')} {abs(e.next_stock_cny)/10000:,.2f} 万元（{signed(e.next_stock_cny/unit)} bp）。")
    if kind == "loss":
        if int(e.quoted_interval) == 1:
            after += "这只股票两次有效收盘相隔近两个月，同本其余股票的相邻报价未跨过相同区间。"
        else:
            after += (f"本账有 {int(e.quoted_interval)} 只股票在这两个日期连续报价，其中 {int(e.same_move)} 只{('上涨' if ret > 0 else '下跌')}，"
                      f"其中 {int(e.same_move_side)} 只也{side}，合计 {wan(e.aligned_pnl)}。")
        if pd.notna(e.next_reducing_trade_date):
            after += f"该股规则此后首次{'买入' if e.gap_shares < 0 else '卖出'}在 {e.next_reducing_trade_date}。"
        after += CASE_LOSS[g]
    return dict(heading=heading, context=context, trade=(known + after).replace("；","。"))


def build():
    metrics = load("metrics.csv").set_index("group")
    sources = load("sources.csv").set_index("group")
    book = load("case_books_cny.csv").set_index(["group","case"])
    events = load("case_trades.csv").set_index(["group","case"])
    signals = load("case_signals.csv").set_index(["group","case"])
    stocks = load("case_stock_cny.csv").set_index(["group","case","code"]).sort_index()
    maxerr = load("max_book_error_cny.csv").net.max()
    data = dict(
        title="十个组合的固定对冲规则与实际持仓损益",
        summary=("十组都通过 13 年均值和尾部门槛。相对每日，股票仓位差平均贡献 14.70 至 58.26 bp，交易成本平均节省 4.97 至 14.32 bp。"
                 "在同账亏差最深的 5% 中，八组最大的股票拖累是少持后股价上涨，随机 100 和低成交额 100 则主要亏在多持后下跌。"),
        headers=["组合","固定规则与操作","平均净增","其中节费","主要赚钱来源","2014 年绝对尾均\n候选 / 每日","同账差额\n最差 5%","历史下尾的主要亏损行情"],
        rows=[], groups=[],
        notes=[
            "全期 2013 年 1 月至 2025 年 11 月起息，共 154 个月，每月每组 500 本。2016 年 1 月缺起息日的 14:30 股票行情。每份为名义 300 万元的一年期平值模型看涨期权，基准为每日逐股 Delta。股票按当日 14:30 行情及原引擎信号拟单，收盘模拟成交。周末指当周最后一个交易日。WW 指随 Gamma 及交易成本变化的 Whalley–Wilmott 免交易带。",
            "所有 bp 按整本组合名义计算。50 股组合名义 1.5 亿元，1 bp 为 1.5 万元。100 股组合名义 3 亿元，1 bp 为 3 万元。节费为每日减候选，其余分项为候选减每日。正数表示相对改善，包括双方都亏钱时的少亏。",
            "逐年门槛分别比较两种策略各自净 P&L 最差 5% 的均值，每个完整年各取 300 本，2016 和 2025 年各取 275 本。表中绝对尾均按候选自身尾均最低年选取，十组均为 2014 年。配对列用全期同月、同编号、同成分的 77,000 个净差重新排序，取最差 3,850 本的均值。",
        ],
        method=[
            "规则来自项目已测 1,841 项。以 25 号修正后的全库过关标记核对 26 号事先冻结的可解释候选，本次保持原名单。每组均有合格候选。逐组数字属于选规样本内表现，固定现存名册及行业归属、同月抽样和一年持有期重叠限制了外推。",
            "用各账抽到的代码、当期慢调分组、涨跌停和整手规则重放成交。每段股票价差等于成交后相对每日多持或少持的收盘市值乘以后续两次有效收盘的复权收益。股数按交易日因子折为当日股，展示为近似整数；用市值乘收益核算可避免将实际股数误乘前复权价格。股票名称按项目名册，查历史记录以代码为准。ETF 按复权收益和收盘余额计价，股票融资与 ETF 融资或借券分别复算。相同合约的权利金、结算款在配对中抵消。",
            "每个起息月先取 500 本的平均，再按 154 个月等权汇总。出现月数指该类仓位在整个队列存续期的月均净贡献为正。集中度按股票或起息月先汇总股票价差，再用前五个正贡献者除以全部正贡献者之和，避免正负相抵放大占比。",
            "正例从净增为正、股票价差超过 ETF 价差及节费且多持为主要方向的月份中，取股票价差最接近中位数者，在该月用同样条件取最接近中位数的一本。负例取各组同账底部 5% 中净差最接近中位数的一本。正例主股按多持段贡献最大且该股全期贡献为正确定，负例按全期股票价差最差确定。所示区间从可核查的每日成交中优先挑加大该方向仓差、随后损益最明显的一段，其大小不代表普通交易日。",
            f"十组 770,000 本的净差逐本对回 26 号现金账，最大绝对误差 {maxerr:.6f} 元。案例展示的是实际入账的模拟仓位、行情与现金流。模型能确认某段多持或少持带来的金额，无法据此确定股价变动的新闻原因或未来发生概率。"
        ])
    for g,n in SIZES.items():
        s, m = sources.loc[g], metrics.loc[g]
        unit = m.cny_per_bp
        np.testing.assert_allclose([s.gain_bp,s.linear_saved_bp+s.impact_saved_bp,s.tail_gain_bp],
                                   [m.gain_bp,m.saved_bp,m.paired_es_bp], atol=2e-8,rtol=0)
        example = events.loc[(g,"gain"), "name"]
        earning = (f"像{example}这类每日已减仓、规则仍多持的股票，随后上涨时贡献了主要收益，全部多持时段平均 {signed(s.over_bp)} bp"
                   if g != "lowvol" else f"组合净额未触线，留下了双塔食品等个股的仓差，多持和少持两侧分别净赚 {signed(s.over_bp)} 和 {signed(s.under_bp)} bp")
        overview = MONEY[g]+f"（股票 {signed(s.stock_bp)}）"
        data["rows"].append([NAMES[g],f"{m.sid}，{SHORT[m.sid]}",signed(s.gain_bp),signed(m.saved_bp),
                             overview,f"{signed(m.abs_rule_es_bp)} / {signed(m.abs_daily_es_bp)}",signed(m.paired_es_bp),RISK[g]])
        group = dict(name=NAMES[g],sid=m.sid, operation=OPERATIONS[m.sid].replace("；","。"),
                     conclusions=[earning+"。", RISK_SENTENCE[g]+"。"])
        funding = s.stock_funding_bp + s.etf_funding_bp
        group["accounting"] = (f"平均净增 {signed(s.gain_bp)} bp（{wan(s.gain_bp*unit)}）。费税节省 {signed(s.linear_saved_bp)} bp，冲击节省 {signed(s.impact_saved_bp)} bp，"
                               f"股票价差 {signed(s.stock_bp)} bp，ETF 价差 {signed(s.etf_bp)} bp，融资等现金流 {signed(funding)} bp"
                               + (f"（股票 {signed(s.stock_funding_bp)}、ETF {signed(s.etf_funding_bp)} bp）" if g in ("C03","small","r100") else "") + "。")
        group["coverage"] = (f"少持股票的全期平均贡献为 {signed(s.under_bp)} bp。154 个起息月中，多持段有 {int(s.positive_over_months)} 个月净赚，少持段有 {int(s.positive_under_months)} 个月净赚，"
                             f"合计股票价差为正的有 {int(s.positive_stock_months)} 个月。正贡献股票中前五只占 {s.top5_stock_share:.1%}，正贡献月份中前五个月占 {s.top5_month_share:.1%}。")
        for kind in ("gain", "loss"):
            e = events.loc[g,kind]
            sig = signals.loc[g,kind]
            assert (int(e.code), e.date, int(e.book_number), int(e.month)) == (int(sig.code), sig.date, int(sig.book_number), int(sig.month))
            group[kind] = describe_case(g, kind, book.loc[g,kind], e, stocks.loc[g,kind], sig.signal, unit)
        group["tail"] = (f"候选绝对尾均最低的 {int(m.abs_worst_year)} 起息年，候选 {signed(m.abs_rule_es_bp)} bp，每日 {signed(m.abs_daily_es_bp)} bp。"
                         f"全期同账最差 5% 平均 {signed(m.paired_es_bp)} bp（{wan(m.paired_es_bp*unit)}），其中多持股票 {signed(s.tail_over_bp)} bp、少持股票 {signed(s.tail_under_bp)} bp"
                         + (f"、ETF 价差 {signed(s.tail_etf_bp)} bp" if g in ("C03","small","r100") else "") + "。"
                         f"1,841 项中本组合有 {int(m.eligible_settings)} 项逐年双过，本条最窄年度尾均领先 {m.min_year_es_margin_bp:.2f} bp（{int(m.weak_margin_year)} 年）。")
        data["groups"].append(group)
    return data


def markdown(data):
    text = [f"# 27 · {data['title']}",data["summary"],"金额为人民币。下表所有损益均为整本名义 bp。50 股组合每 1 bp 为 1.5 万元，100 股组合每 1 bp 为 3 万元。",
            "| " + " | ".join(h.replace("\n"," ") for h in data["headers"])+" |\n|---|---|---:|---:|---|---:|---:|---|\n" +
            "\n".join("| "+" | ".join(r)+" |" for r in data["rows"])]
    for g in data["groups"]:
        text.extend([f"## {g['name']} · {g['sid']}",g["operation"],"**"+" ".join(g["conclusions"])+"**",
                     g["accounting"]+" "+g["coverage"],g["tail"]])
        for k in ("gain","loss"):
            c = g[k]
            text.extend([f"**{c['heading']}。** "+c["context"],c["trade"]])
    text += ["## 口径与复算", *data["notes"],*data["method"],
             "[排版版报告](../../deliverables/27_cn_book_cases.pdf) · [登记方案](protocol.md) · [合格数与尾部](metrics.csv) · [各类现金流、尾部与集中度](sources.csv) · [逐月股票及 ETF 归因](monthly_attribution_cny.csv) · [按股票汇总](stock_contributions_cny.csv)",
             "[20 本账的现金分解](case_books_cny.csv) · [案例全部实际入账成分及贡献](case_stock_cny.csv) · [关键交易与区间损益](case_trades.csv) · [当时的规则信号](case_signals.csv) · [逐本最大对账误差](max_book_error_cny.csv) · [逐合约核对](stock_reconciliation.csv)",
             "在含本地行情与缓存的项目环境中，依次运行本目录的 ledger_metrics.py、stock_paths.py、etf_paths.py、bridge.py、case_trades.py、case_signals.py、publish.py、render_pdf.py 可重建结果。check_stock_paths.py 独立重核逐合约路径。"]
    return "\n\n".join(text)+"\n"


if __name__ == "__main__":
    data = build()
    (OUT / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "results.md").write_text(markdown(data), encoding="utf-8", newline="\n")
