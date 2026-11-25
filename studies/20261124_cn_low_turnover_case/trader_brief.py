"""Publish the stand-alone low-turnover hedge brief for the trading desk."""
from pathlib import Path
import sys

import pandas as pd
from inventory_figure import draw as draw_inventory

HERE = Path(__file__).resolve().parent
INK,MUTED,TEAL,RED,PALE = "#182F40","#486072","#08786A","#AC4A36","#EFF5F5"


def execution(v,s,tickets):
    v.start("低成交额股票的卖方对冲：哪些交易值得等",
            "给交易台的提案　｜　100 只不同股票，各卖出一份 300 万元一年期平值 call　｜　同一本 3 亿元的账与每日对冲比较")
    v.txt(40,127,"我向已卖出个股 call 的交易台推荐一项试验：给股价回摆留一点仓位，检验能否少付交易费、少在低位卖股。",14,bold=True)
    v.txt(40,162,"每日对冲",12,TEAL,True)
    v.txt(143,162,"股价下跌时，看涨期权的 delta 通常下降，交易员要卖出一些对冲股票；上涨时通常又要买回。",12)
    v.txt(40,192,"周末条带",12,TEAL,True)
    v.txt(143,192,"一周最后一个交易日才检查。超过目标加半宽就卖到上沿，低于目标减半宽就买到下沿，带内持有。",12)
    v.txt(40,222,"客户价值",12,TEAL,True)
    v.txt(143,222,"少做短时间内会买回的卖单，免去来回费用，也留下等反弹的股票。若股票继续跌，留下的仓位承担损失。",12)
    v.line(40,245,856,245)
    v.txt(40,277,"同一天，两笔同类卖单，结果相反",17,bold=True)
    v.txt(40,302,"2024-01-04 收盘前，两套对冲在下列合约上持仓相同。该日每日规则卖出，条带维持原仓。看下一收盘即可核账。",11,MUTED)
    headers = [(40,"股票"),(276,"每日卖出"),(423,"当日收盘"),(557,"次日收盘"),(843,"条带多留股票的价差")]
    for x,name in headers:
        v.txt(x,337,name,11,MUTED,right=x!=40)
    for i,r in enumerate(tickets.itertuples()):
        y = 372+38*i
        v.txt(40,y,r.code,14,bold=True)
        for x,n in [(276,f"{r.shares:,} 股"),(423,f"{r.price:.2f} 元"),(557,f"{r.next_price:.2f} 元"),(843,f"{r.stock_difference_cny:+,.0f} 元")]:
            v.txt(x,y,n,14,(TEAL if r.stock_difference_cny>0 else RED) if x==843 else INK,right=True)
        v.line(40,y+11,854,y+11)
    v.txt(40,460,f"77,500 本结清账平均少亏 {s.net*3:.0f} 万元。约 {(s.linear+s.impact)*3:.0f} 万元来自省费用，其余来自仓位和融资。",15,bold=True)
    v.note(491,"买方依合同取得相同赔付。对冲改善先体现在卖方账上，客户能分到多少取决于交易台是否把已验证的节省反映在报价里。")
    v.note(522,"两笔是每份 300 万元合约在真实收盘价上的模拟成交，从 2024-01 批次各选最早一个涨、跌的可核对例子。这里只列持仓价差。")
    v.note(548,"开仓和到期另按合同处理。使用上一可见收盘的信号、两倍分支 WW 半宽、100 股整手，受停牌和方向性涨跌停限制。")
    v.end()


def inventory_pages(v):
    path = draw_inventory()
    v.c.drawImage(str(path),0,0,width=v.size[0],height=v.size[1])
    v.end()
    stats = pd.read_csv(HERE/"inventory_stats.csv").set_index("year")
    r = stats.loc[0]
    market = pd.read_csv(HERE/"market_correlations.csv").set_index("feature")
    v.start("仓差跟过去的跌幅有关，跟下一天的涨跌只有弱相关",
            "仓差 = 条带收盘后持股减每日收盘后持股。正值表示条带多持，负值表示条带少持。")
    v.txt(40,123,"时差的起点是每日调仓、条带未动的那个收盘。价格动了就产生仓差损益；下次成交可能缩小或扩大仓差，两边持股相同才归零。",13,bold=True)
    v.txt(40,154,f"全样本从这类收盘到条带的下一笔实际成交，中位数 {r.median_sessions:.0f} 个市场交易日，90% 在 {r.p90_sessions:.0f} 日内。新成交可能只追一部分，也可能反向。",12)
    v.txt(40,184,"1 月 5 日用 1 月 4 日收盘信号，目标约 103,252 股，上沿约 107,425 股。条带卖 700 股到 107,400 股，每日卖 3,200 股到 103,300 股。",11,MUTED)
    v.txt(40,207,"1 月 12 日仍是周五，条带仓位在带内，整天没动；每日却买回 7,500 股，当天收盘反而比条带多 100 股。",11,MUTED)
    v.line(40,226,854,226)
    v.txt(40,256,"仓差与什么一起变",15,bold=True)
    v.txt(40,279,"合约内去均值的 Pearson 相关",10,MUTED)
    headers = [(422,"全样本"),(558,"2017 起息"),(692,"2024 起息"),(846,"2025 起息")]
    for x,h in headers:
        v.txt(x,279,h,10,MUTED,right=True)
    features = [("截至信号日的个股五日涨跌","stock_prior5"),("截至信号日的沪深 300 五日涨跌","index_prior5"),
                ("持仓后下一交易日个股涨跌","stock_next"),("控制同期指数后的下一日个股涨跌","market_adjusted_next")]
    for i,(label,key) in enumerate(features):
        y = 306+i*26
        v.txt(40,y,label,12)
        for (x,_),year in zip(headers,[0,2017,2024,2025]):
            v.txt(x,y,f"{stats.loc[year,key]:+.3f}",12,TEAL if key=="stock_prior5" else INK,right=True)
        v.line(40,y+6,854,y+6)
    v.txt(40,421,"股票先跌，目标仓位通常先下降，每日已经卖了，条带更容易多持；这个负相关主要来自调仓方式本身。",12,bold=True)
    v.note(450,f"个股过去五日与下一日涨跌的相关仅 {r.stock_reversal:+.3f}。历史上留仓时碰到过反弹，但单看一次下跌很难判断下一天。")
    v.note(479,f"换到组合发生月：{int(market.iloc[0].months)} 个完整月中，持仓价差与沪深 300 月涨跌相关 {market.loc['index_return','pearson']:+.2f}，与月涨跌幅绝对值相关 {market.loc['index_absolute_return','pearson']:+.2f}。")
    v.note(505,"月涨跌幅绝对值只反映月初至月末的净位移。月内先跌后弹和一路下跌，可能有相似的月末指数，但仓差损益不同。")
    v.note(536,"日频相关用连续报价的存续区间，按股票在原组合的出现次数加权；大盘控制使用事后同期回报。")
    v.note(560,"等待时间含到期清仓。同一股票及相邻起息月会重复使用市场行情，表中相关衡量线性关系。")
    v.end()


def years(v,a,t,carry):
    v.start("同一条规则，为什么 2024 起息赚得多，2017 起息只略胜",
            "两年用相同费率及规则。每本均含 100 份合约，净差和贡献均以整本名义的 bp 表示。横轴是起息年，合约会持有到次年。")
    v.txt(40,126,"每本相对每日的净改善",13,bold=True)
    ylim,y0 = a.net.max(),232
    for i,(year,r) in enumerate(a.iterrows()):
        x = 50+62*i
        h = r.net/ylim*77
        color = TEAL if year==2024 else "#B77235" if year==2017 else "#8FB3AE"
        v.rect(x,y0-h,39,h,color)
        v.txt(x+20,y0-h-5,f"{r.net:.0f}",9,INK)
        v.txt(x+2,250,str(year),10,MUTED)
    v.line(40,y0,854,y0)
    for j,y in enumerate((2024,2017)):
        r,b = a.loc[y],t.loc[y]
        x = 40+414*j
        v.txt(x,293,f"{y} 起息  |  {r.net:+.2f} bp",17,bold=True)
        v.txt(x,323,f"延后卖出 {r.skipped_sell:+.2f}　　延后买入 {r.skipped_buy:+.2f}",13,TEAL if j==0 else INK)
        v.txt(x,349,f"原仓差 {r.last_fill_gap:+.2f}　　节费 {r.linear+r.impact:+.2f}　　融资 {r.financing:+.2f}",11,MUTED)
        v.txt(x,379,f"每日卖出后，仍多持部分每报价区间回报 {b.post_sell_return_bp:+.2f} bp。",11)
        v.txt(x,402,f"每日买入后，仍少持部分的股票回报 {b.post_buy_return_bp:+.2f} bp。",11)
    v.line(40,422,854,422)
    v.txt(40,451,"2024 卖后反弹、买后回落，两边都帮忙。2017 卖后继续跌，靠少买也在下跌的股票抵消，持仓只多赚 15.48 bp。",12,bold=True)
    v.note(481,f"最近已可评的 2025 起息批次领先 {a.loc[2025,'net']:.2f} bp，其中节费 {a.loc[2025,'linear']+a.loc[2025,'impact']:.2f} bp；共 11 个月、5,500 本，与其余年份同口径。")
    v.note(508,f"若问今年实际发生的损益：上一年 1–11 月起息的旧账，在 2026 年 1–10 月贡献 {carry.loc[2026,'net']:+.2f} bp，2025 同口径为 {carry.loc[2025,'net']:+.2f} bp。")
    v.note(534,"上述在途贡献除以原 11 批总名义，只含旧账。2026 起息的整年成绩尚待结清。两侧报价回报按未跟随每日成交的股票金额加权。")
    v.note(561,"2014 起息账也领先 184.07 bp。延后卖出贡献 +384.11 bp，延后买入拖累 209.94 bp，和 2024 年两侧同时获益有所不同。")
    v.end()


def conviction(v,s,t,walk):
    auto = walk[walk.year>=2019]
    assert len(auto)==7 and (auto.rule=="branch_WW_week_x2").all() and auto.joint_ok.all()
    v.start("交易台能核实什么，什么会让这个交易失效",
            "两套账持有相同的卖出 call，权利金和履约额相同。真正变化的是对冲股票留了多少、留到哪一天，以及成交成本。")
    v.txt(40,128,"成交时点是否重要",15,bold=True)
    v.txt(40,158,f"全期每日已经卖出、条带还持有的股票，在这些敞口存续的报价区间平均涨 {t.post_sell_return_bp:.2f} bp。",13)
    v.txt(40,182,f"把同一只股票、同一合约和月份、相同间隔长度的价格变动取平均，再放回相同仓位，得到 {t.control_sell_return_bp:.2f} bp。",12)
    v.txt(40,206,"两者差额说明留仓时段遇到的价格回升更强。薄成交股票可能受到短暂买卖压力；收盘价能验证回升，无法识别下单动机。",11,MUTED)
    v.line(40,225,855,225)
    v.txt(40,257,"多冒的风险值多少钱",15,bold=True)
    v.txt(40,286,f"每本净增 {s.net:.2f} bp = 股票价差 {s.holding:+.2f} + 融资 {s.financing:+.2f} + 少付费税 {s.linear:+.2f} + 少付冲击 {s.impact:+.2f}。",12)
    v.txt(40,312,"若股票价差优势消失，沿用历史成交及融资的算术余量只剩 20.44 bp。若持仓和融资合计落后超过 19.95 bp，节费也补不回。",11)
    v.txt(40,338,f"急跌时多留股票、急涨时少买股票都会落后。样本有 {s.underperform:.2%} 的账落后每日；{s.rule_loss:.2%} 的条带账结清时绝对亏损。",12)
    v.note(362,f"条带平均 {s.rule_mean:.2f} bp，每日平均 {s.daily_mean:.2f} bp。客户买方的权利金支付和到期赔付依合同不变。")
    v.line(40,382,855,382)
    v.txt(40,416,"我会先让交易员做哪项验证",15,bold=True)
    v.txt(40,445,"历史 13 年均值和尾部都过；最薄的尾差仅 2.65 bp。按各年初已结清的账重选，2019–2025 连续七年选中这条、当年也都过。",11)
    v.txt(40,473,"这些年份参与过规则设计。下一批新账冻结参数，用实际委托核对滑点，并给另一套对冲同步记账。",12,bold=True)
    v.txt(40,500,"交易台重点核对两件事：延后卖出的股票是否还会回升，省下的实际费税和冲击能否覆盖续跌与跳涨的损失。",12)
    v.note(531,"按原门槛结清验收，每年平均净 P&L 至少持平，最差 5% 的平均净 P&L 严格高于每日。实付成本和冻结后的新样本尚待验证。")
    v.note(556,"同股同月对照是事后归因；既有 155 个起息月的持仓期重叠。99% 的整月重抽通过率描述月份权重敏感性。")
    v.end()


def appendix(v,a):
    v.start("附录　只比较低成交额 WW 与每日对冲",
            "同一批一年期账。绝对均值、各自最差 5% 的平均净 P&L 和两项差值均用组合名义 bp。费用按原买入 2 bp、卖出 7 bp 加模型冲击。")
    headers = [(40,"起息"),(187,"每日均值"),(295,"条带均值"),(401,"平均净差"),(493,"其中节费"),(610,"每日尾均"),(726,"条带尾均"),(850,"尾均差")]
    for x,lab in headers:
        v.txt(x,124,lab,11,MUTED,right=x!=40)
    for i,(year,r) in enumerate(a.iterrows()):
        y = 154+26*i
        if year in (2017,2024):
            v.rect(37,y-16,820,23,PALE)
        v.txt(40,y,str(year),11,bold=True)
        vals = [r.daily_mean,r.rule_mean,r.net,r.linear+r.impact,r.daily_es,r.rule_es,r.tail_gain]
        for (x,_),n in zip(headers[1:],vals):
            v.txt(x,y,f"{n:+.2f}",11,TEAL if x in (401,850) else INK,right=True)
        v.line(40,y+7,854,y+7)
    v.note(507,"每个起息月 500 本。完整年 6,000 本取最差 300 本；2025 年已结清 11 个月，5,500 本取最差 275 本。")
    v.note(534,"同一套模型期权和收盘成交假设，使用现存深市股票。1 bp 对应每本 3 万元。尾部按规则和每日各自排序。")
    v.note(559,"复算入口：studies/20261124_cn_low_turnover_case；年度主账、成交时点对照和两笔模拟订单均在同一目录。")
    v.end()


def add_case(v, include_inventory):
    s = pd.read_csv(HERE/"summary.csv").iloc[0]
    a = pd.read_csv(HERE/"annual.csv").set_index("year")
    t = pd.read_csv(HERE/"timing_control.csv").set_index("year")
    carry = pd.read_csv(HERE/"carry_comparison.csv").set_index("year")
    walk = pd.read_csv(HERE.parent/"20261124_cn_fee_annual_pnl"/"rolling.csv").query("group=='small'")
    execution(v,s,pd.read_csv(HERE/"trade_examples.csv"))
    if include_inventory:
        inventory_pages(v)
    years(v,a,t,carry)
    conviction(v,s,t.loc[0],walk)
    appendix(v,a)


if __name__=="__main__":
    sys.path.insert(0,str(HERE.parent/"20261124_cn_fee_objective"))
    import publish as layout
    from reportlab import rl_config
    classic = layout.Report(layout.DEST/"15_low_turnover_trader_brief.pdf","给交易台的低成交额股票对冲提案")
    add_case(classic,False)
    classic.c.save()
    rl_config.useA85 = False
    illustrated = layout.Report(layout.DEST/"15_low_turnover_inventory_brief.pdf","给交易台的低成交额股票对冲提案和持仓图解")
    add_case(illustrated,True)
    illustrated.c.save()
