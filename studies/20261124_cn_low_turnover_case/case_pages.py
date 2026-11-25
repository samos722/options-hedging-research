"""Four pages inside report 15 explaining the low-turnover rule from its own cash ledger."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
INK,MUTED,TEAL,RED,PALE = "#182F40","#486072","#08786A","#AC4A36","#EFF5F5"


def execution(v):
    v.start("低成交额 100 股　｜　对冲股票什么时候卖、卖多少",
            "案例 1 / 4　　同一批卖出的一年期平值 call，每份名义 300 万元，组合名义共 3 亿元。")
    v.txt(40,123,"这条规则卖的是对冲股票。组合已经卖出 call，账上买着股票，用来抵消股价上涨时卖方增加的负债。",13,bold=True)
    v.txt(40,161,"01　看目标",13,TEAL,True)
    v.txt(154,161,"其他条件相同时，股价下跌，call 的 delta 通常下降，需要的对冲股票也变少。WW 带宽随股价和 Gamma 调整。",12)
    v.txt(40,194,"02　卖到上沿",13,TEAL,True)
    v.txt(154,194,"本周最后一个交易日，用上一可见收盘的信号。普通调仓仅在这天检查。高于「目标 + 半宽」就卖到上沿。",12)
    v.txt(40,227,"03　买到下沿",13,TEAL,True)
    v.txt(154,227,"仓位低于「目标减半宽」才买到下沿；带内继续持有。普通委托按 100 股取整，涨跌停按方向限制成交。",12)
    v.line(40,252,854,252)
    v.txt(40,282,"一个假设成交，算清下跌时为什么还留着股票",16,bold=True)
    v.txt(40,310,"以初始标的价归一到 1、每份名义对应股数为 1。假设周末股票仓位 0.60，目标 0.45，半宽 0.05。",12)
    for x,w,lab,qty in [(40,245,"每日对冲","卖 0.15，回到 0.45"),(314,245,"WW 条带","卖 0.10，留在 0.50"),(588,265,"相对持仓","多留 0.05")]:
        v.rect(x,335,w,65,PALE)
        v.txt(x+12,357,lab,11,MUTED)
        v.txt(x+12,384,qty,15,TEAL,True)
    v.txt(40,438,"下一段股价从 1 反弹到 1.02，多留的 0.05 带来 +10 bp；若跌到 0.98，同一仓位差亏损 10 bp。",13,bold=True)
    v.note(469,"每份 300 万元合约约相差 ±3,000 元。这里只演示持仓项，先忽略整手取整、费用和融资。")
    v.note(507,"卖点是减少低成交额股票的小额反复交易，并在回摆行情里少做追买、少做低位卖出。代价是两次检查间保留方向敞口。")
    v.note(533,"开仓按初始对冲目标下单，到期按原合同定盘并清仓；停牌或限价可能推迟成交。开仓和到期另按原回放条件处理。")
    v.note(559,"本规则为分支 WW 基础半宽的两倍，仓位和半宽均按每份合约对应的初始标的股数表示。")
    v.end()


def bridge(v,s):
    v.start("120.59 bp 的相对改善，逐笔来自哪里",
            "案例 2 / 4　　2013–2025 全部 77,500 本，按本等权。左图解释净差，右图进一步拆开其中的股票持仓价差。")
    panels = [(40,"规则净 P&L 减每日",[
        ("股票持仓价差",s.holding),("融资差",s.financing),("少付买卖费税",s.linear),("少付市场冲击",s.impact)]),
              (460,"股票持仓价差的来源",[
        ("延后每日卖出",s.skipped_sell),("延后每日买入",s.skipped_buy),("上次成交后的原有仓差",s.last_fill_gap)])]
    for x,title,items in panels:
        v.txt(x,134,title,16,bold=True)
        zero = x+193
        v.line(zero,151,zero,327)
        for i,(name,amt) in enumerate(items):
            y = 180+43*i
            v.txt(x,y,name,11)
            start = zero+min(amt,0)*1.05
            v.rect(start,y-12,max(.8,abs(amt)*1.05),13,TEAL if amt>=0 else RED)
            v.txt(x+388,y,f"{amt:+.2f}",12,TEAL if amt>=0 else RED,True,True)
        v.line(x,344,x+389,344)
        v.txt(x,374,"合计",14,bold=True)
        v.txt(x+388,374,f"{sum(amt for _,amt in items):+.2f} bp",16,TEAL,True,True)
    v.txt(40,418,"多赚的主要是延后卖出的股票在后续报价上的价差。两种对冲收取相同权利金、支付相同履约额。",14,bold=True)
    v.note(451,"“延后卖出”从条带上次实际成交起，累计每日基准随后已卖的股数，乘每一段后续价差；延后买入按负股数同样计算。")
    v.note(477,"条带再次成交后重新起算。成交后两边已经存在的仓位差单列，三项完整加回持仓价差。")
    v.note(509,f"每本相对改善约 {s.net*3:.1f} 万元，其中节费 {(s.linear+s.impact)*3:.1f} 万元，占 {(s.linear+s.impact)/s.net:.1%}。")
    v.note(536,f"绝对净 P&L：每日平均 {s.daily_mean:.2f} bp，条带平均 {s.rule_mean:.2f} bp；换算为每本约 {s.daily_mean*3:.0f} 万和 {s.rule_mean*3:.0f} 万元。")
    v.note(563,"表中股票持仓价差与融资分开，均为模拟现金损益。净差为正可对应整本账少亏。")
    v.end()


def regimes(v,cal):
    pool = cal[cal.full_window]
    samples = [(pool.nlargest(1,"holding").iloc[0],"持仓差最好"),
               (pool.nsmallest(1,"holding").iloc[0],"持仓差最差"),
               (pool[pool.csi300_pct>0].nsmallest(1,"holding").iloc[0],"指数上涨月中持仓差最差")]
    v.start("同是指数下跌，慢卖可以获益，也可以加重亏损",
            "案例 3 / 4　　按实际盈亏发生月汇总各起息批次的低成交额股票账。数值为 bp，指数为同月沪深 300 涨跌幅。")
    headers = [(41,"发生月"),(180,"沪深 300"),(314,"延后卖出"),(431,"延后买入"),(554,"原有仓差"),(694,"股票持仓差"),(847,"含节费净差")]
    for x,name in headers:
        v.txt(x,133,name,11,MUTED,right=x!=41)
    for i,(r,reason) in enumerate(samples):
        y = 172+i*68
        date = str(int(r.realized_month))
        v.txt(41,y,date[:4]+"-"+date[4:],14,bold=True)
        v.txt(41,y+21,reason,9,MUTED)
        nums = [f"{r.csi300_pct:+.1f}%",f"{r.skipped_sell:+.2f}",f"{r.skipped_buy:+.2f}",f"{r.last_fill_gap:+.2f}",f"{r.holding:+.2f}",f"{r.net:+.2f}"]
        for (x,_),n in zip(headers[1:],nums):
            v.txt(x,y,n,13,TEAL if n.startswith("+") else RED,True,True)
        v.line(40,y+31,854,y+31)
    v.txt(40,375,"有利路径",13,TEAL,True)
    v.txt(153,375,"每日降 delta 后卖掉的股票，在条带仍持有期间回升；或每日加仓后股价回落，条带少持反而占优。",12)
    v.txt(40,411,"下跌压力",13,RED,True)
    v.txt(153,411,"每日已卖，条带仍多持，个股又继续跌。2016 年 1 月，少卖一项的损失超过少买带来的收益。",12)
    v.txt(40,447,"上涨压力",13,RED,True)
    v.txt(153,447,"每日已买，条带仍少持，个股又继续涨。2024 年 9 月，少买的损失超过延后卖出带来的收益。",12)
    v.note(496,"例月在 2014-01 至 2025-11 内按表中条件事后选取。每月对在途起息批次的贡献求和，再除以 12 个等名义月批次。")
    v.note(523,"指数只提供市场背景。决定盈亏的是具体股票在仓差存续期间的价格路径，因此指数同方向也能得到相反结果。")
    v.note(550,"每个报价区间股票持仓差额 = 进入该区间的股数差 × 股价变化。反弹、续跌或继续上涨在下单时均未知。")
    v.end()


def losses(v,s,scenarios,a):
    v.start("什么时候整本账会亏，什么时候会落后每日",
            "案例 4 / 4　　按事后股票价格路径分组。实现方差为各股起息到定盘的对数收益平方和，与开仓模型的方差预算对照。")
    v.txt(40,123,"实际波动相对开仓定价",13,bold=True)
    for x,name in [(331,"账数"),(476,"条带绝对亏损率"),(597,"条带平均 P&L"),(716,"每日平均 P&L"),(852,"条带减每日")]:
        v.txt(x,123,name,10,MUTED,right=True)
    labels = ["实现方差 < 预算的 75%","75% ≤ 比值 < 100%","100% ≤ 比值 < 125%","实现方差 ≥ 预算的 125%"]
    for i,(row,label) in enumerate(zip(scenarios.itertuples(),labels,strict=True)):
        y = 159+39*i
        v.txt(40,y,label,12)
        v.rect(350,y-10,68,8,PALE)
        v.rect(350,y-10,68*row.rule_loss,8,RED)
        for x,n in [(331,f"{row.books:,}"),(476,f"{row.rule_loss:.2%}"),(597,f"{row.rule_mean:+.1f}"),(716,f"{row.daily_mean:+.1f}"),(852,f"{row.net:+.1f}")]:
            v.txt(x,y,n,12,RED if x==597 and row.rule_mean<0 else INK,right=True)
        v.line(40,y+9,852,y+9)
    v.txt(40,324,f"整本亏损 {s.rule_loss:.1%}，落后每日 {s.underperform:.2%}　｜　以同一本账相减，最差 5% 平均落后 {abs(s.paired_es):.2f} bp。",14,bold=True)
    v.note(358,f"条带的全期绝对账（bp）：权利金 {s.premium:+.1f}、到期履约 {s.payoff:+.1f}、股票价差 {s.stock:+.1f}、融资 {s.funding:+.1f}、交易费 {s.cost:+.1f}。")
    v.note(386,"卖出 call 对上涨负有履约义务。股票跳涨时，如果持仓来不及增加，赔付增加可能超过对冲所得；多持股票遇续跌也会亏。")
    v.note(413,"方差分组在到期后才能计算；定价偏低、隔夜跳空、涨跌停和成交时点都能影响个别账，分组差异不能单独识别其因果贡献。")
    row = a.loc[2017]
    v.note(450,f"2017 起息的 {int(row.books):,} 本里，条带绝对亏损率 {row.rule_loss:.1%}，平均仍比每日少亏 {row.net:.2f} bp。")
    v.note(477,"按年分别取两边最差 5% 的验收允许两组账号不同；上面的配对差固定同一本，回答个别客户换用该规则可能落后多少。")
    v.note(516,"模型期权、现存深市名册、模拟收盘成交及原费率。账本共享 155 个起息月；表中份额仅描述这些历史模型账。")
    v.note(543,"每本方差比值用 100 只股票的实现方差之和除以其起息模型方差预算之和。停牌期间的价格跳动归入恢复报价的区间。")
    v.end()


def add_case(v):
    s = pd.read_csv(HERE/"summary.csv").iloc[0]
    execution(v)
    bridge(v,s)
    regimes(v,pd.read_csv(HERE/"calendar.csv"))
    losses(v,s,pd.read_csv(HERE/"variance_risk.csv"),pd.read_csv(HERE/"annual.csv").set_index("year"))
