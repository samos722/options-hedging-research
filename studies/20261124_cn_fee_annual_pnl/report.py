"""Publish the joint annual mean and tail tests with one searchable appendix per book type."""
from pathlib import Path
from math import ceil
import sys

import pandas as pd
from reportlab.pdfbase import pdfmetrics

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "20261124_cn_fee_objective"
sys.path.insert(0, str(PRIOR))
import publish as layout
sys.path.insert(0, str(HERE.parent/"20261124_cn_low_turnover_case"))
from case_pages import add_case

NAMES = layout.NAMES
LABELS = dict(layout.LABELS)
LABELS.update({"grid_End_n0_h0.075":"周末偏离超 0.075，调回目标",
               "grid_Fri_n0_h0.15":"周五偏离超 0.15，调回目标",
               "replace_25_spread":"12 股周末买卖双带，38 股每日分仓净额成交"})
INK, MUTED, TEAL = layout.INK, layout.MUTED, layout.TEAL


def numeric(v, x, y, value, size=11, color=INK):
    v.txt(x, y, value, size, color, right=True)


def overview(v, picks):
    v.start("逐年守住平均净 P&L 和尾部后，哪条规则最省费用",
            "A 股卖出个股 call 对冲研究 15　｜　2013–2025 起息　｜　10 类组合、每类 543 个全期可比设置")
    v.txt(40,119,"十类都有解，七类沿用原规则。高成交额、高波动和电子信息原规则均因 2025 年平均净 P&L 落后而更换。",13,bold=True)
    v.txt(40,151,"组合",10,MUTED)
    headers = [(232,"平均净增"),(328,"其中节费"),(426,"持仓及融资"),(515,"节费占净增"),(614,"最弱年均值差"),(717,"最弱年尾差"),(854,"重抽双过率")]
    for x,h in headers:
        numeric(v,x,151,h,10,MUTED)
    for i,(g,r) in enumerate(picks.iterrows()):
        y = 179+31*i
        if r.changed:
            v.rect(37,y-17,820,25,"#E9F4F0")
        v.txt(42,y,NAMES[g]+(" *" if r.changed else ""),12,bold=True)
        vals = [f"{r.gain_bp:+.2f}",f"{r.saved_bp:.2f}",f"{r.holding_finance_bp:+.2f}",f"{r.fee_share_of_net_pct:.1f}%",
                f"{r.worst_mean_bp:+.2f}",f"{r.worst_tail_bp:+.2f}",f"{r.joint_all13_rate:.1%}"]
        for (x,_),val in zip(headers,vals):
            numeric(v,x,y,val,12,TEAL if x==328 else INK)
        v.line(40,y+9,856,y+9)
    v.note(497,"* 更换了 14 号入选规则。金额差均以每日为基准，单位为组合名义本金的 bp；两列最弱值可来自不同年份。")
    v.note(520,"每份名义 300 万元。全期每本按实际账数等权，年度须同时满足平均净 P&L 差 ≥ 0、各自最差 5% 净 P&L 差 > 0。")
    v.note(543,"每月 500 本，一般每年 6,000 本取最差 300 本。2025 年已结清 11 个月，5,500 本取最差 275 本，按同一标准验收。")
    v.note(566,"重抽双过率为重新抽取起息月后 13 年同时满足两项的比例。均为历史模拟结果。第 5–8 页拆解低成交额规则。")
    v.end()


def replacements(v,p):
    v.start("三类组合付出了多少节费，换来了多少年度余量",
            "每条新旧规则在完全相同的账上比较。新规则依然以全期节费最多为目标，并逐年验收两项约束。")
    for i,g in enumerate(["large","highvol","ind_elec"]):
        r = p.loc[g]
        y = 132+i*101
        v.txt(40,y,NAMES[g],15,bold=True)
        v.txt(156,y,LABELS[r.prior_rule]+"  →  "+LABELS[r.rule],12)
        v.txt(156,y+25,f"最弱年均值差（2025）：{r.prior_worst_mean_bp:+.2f} → {r.worst_mean_bp:+.2f} bp"
              +f"       全期节费：{r.prior_saved_bp:.2f} → {r.saved_bp:.2f} bp",12)
        v.txt(156,y+47,f"相对旧规少省 {r.saving_given_up_bp:.2f} bp；全期平均净 P&L 改变 {r.pnl_vs_prior_bp:+.2f} bp。"
              +f" 双约束整月重抽全过率 {r.prior_joint_rate:.1%} → {r.joint_all13_rate:.1%}。",11,MUTED)
        v.line(40,y+66,856,y+66)
    v.note(446,"电子信息按股票代码排序后均匀取 12 只，周末买入带 0.03、卖出带 0.08。其余 38 只每份合约两半分别检查。")
    v.note(469,"这 38 只的一半每日用 0.02 带，另一半对高、低相关股票分别用 0.0125、0.025 带。同股同收盘的指令先合并再计费。")
    v.note(492,"周末为一周最后一个交易日，周五按星期五判断。两条新日历规则都仅在指定日检查缺口，越带调回目标 delta。")
    v.note(515,"电子信息回到 10 号入选者。另按纯买卖费税排序，只有随机 100 股换成 week_bi_75_low，费税节省 13.43 bp。")
    v.note(538,"买入费税按成交额 2 bp、卖出按 7 bp；另计成交额和波动率驱动的市场冲击，融资计入净 P&L。")
    v.note(561,"实际 ETF 的完整样本中，没有一条同时满足双约束又比每日省费用。缺月 ETF 及事后阈值、指数代理见相应附录。")
    v.end()


def heatmap(v,p,annual,tails):
    key = "tail_gain_bp" if tails else "gain_bp"
    title = "年度尾差" if tails else "年度平均净 P&L 差"
    detail = "各自在同一年取最差 5% 的平均净 P&L，再相减。达标门槛为严格大于零。" if tails else "同一批起息账的平均净 P&L 相减。达标门槛为大于或等于零。"
    v.start(title+"相对每日对冲（bp）",detail+" 颜色越深，历史余量越大。")
    for j,year in enumerate(range(2013,2026)):
        numeric(v,153+47*j,124,str(year),10,MUTED)
    numeric(v,854,124,"滚动双过 / 年",10,MUTED)
    for i,(g,r) in enumerate(p.iterrows()):
        y = 156+32*i
        v.txt(40,y,NAMES[g],10,bold=True)
        values = annual[annual.group==g].sort_values("year")[key]
        for j,x in enumerate(values):
            color = "#EAF2F1" if x<5 else "#BDDDD6" if x<30 else "#73B2A8" if x<100 else "#33786D"
            v.rect(112+47*j,y-15,45,22,color)
            numeric(v,153+47*j,y,f"{x:.2f}" if x<1 else f"{x:.1f}",9,"#FFFFFF" if x>=100 else INK)
        numeric(v,853,y,f"{r.rolling_joint}/10")
    v.note(493,"每行是全期固定的一条规则。右列单独模拟每年初只用此前已全部结清的起息年重选，当年均值、尾差双过的次数。")
    v.note(517,"2016–2025 十次滚动检验都使用当时的可用年度选择；规则菜单的设计已接触这些历史，仍需冻结后在新批次检验。")
    v.note(541,"整月重抽在每一年内有放回抽月份，同月保留 500 本及相应每日基准；均值与尾部在同一次抽样中重新计算。")
    v.note(565,"相邻起息月的一年期账持有期重叠。重抽频率体现对月权重的敏感性，不能当作未来达标概率。")
    v.end()


def incomplete_funds():
    keys = ["code","group","rule"]
    summary = pd.read_csv(PRIOR/"fund_summary.csv").query("full_years < 13").copy()
    a = pd.read_csv(PRIOR/"fund_annual.csv")
    ok = a.full_cohort & a.gain_bp.ge(0) & a.tail_gain_bp.gt(0)
    info = a.assign(ok=ok).groupby(keys).agg(worst_mean_bp=("gain_bp","min"),passed=("ok","sum"))
    funds = summary.join(info,on=keys,validate="one_to_one").rename(columns={"worst_observed_bp":"worst_tail_bp"})
    funds["rule"] = funds.code.astype(str)+"_"+funds.rule
    return funds.assign(scope="fund",order=3,years=funds.full_years)


def appendix(v,g,r,rows,funds):
    rows = rows.assign(order=rows.scope.map({"physical":0,"retrospective_threshold":1,"index_proxy":2}))
    table = pd.concat([rows,funds],ignore_index=True).sort_values(["order","passed","saved_bp","rule"],ascending=[True,False,False,True])
    count = ceil(len(table)/6)
    sw,sh = 2740,260+12.6*count
    v.start(NAMES[g]+"　｜　全规则的净 P&L、节费和两条年度门槛",
            f"入选 {r.rule}　 ·　{LABELS[r.rule]}　 ·　13 年双过且节费的设置 {r.eligible}/{r.tested}　 ·　仅要求尾部时有 {r.tail_eligible} 个正节费设置。",(sw,sh))
    v.txt(40,118,f"全期平均净增 {r.gain_bp:+.2f} bp，其中费税 {r.linear_saved_bp:+.2f}、市场冲击 {r.impact_saved_bp:+.2f}、持仓及融资 {r.holding_finance_bp:+.2f}。每本平均省 {r.saved_cny/10000:.2f} 万元。",14,bold=True)
    v.txt(40,143,f"最弱年均值 {r.worst_mean_bp:+.2f} bp（{r.worst_mean_year}），尾差 {r.worst_tail_bp:+.2f} bp（{r.worst_tail_year}）。整月重抽双过 {r.joint_all13_rate:.1%}，节费重抽中央 95% 范围 [{r.saved_p025:.2f}, {r.saved_p975:.2f}] bp。",13)
    v.txt(40,165,"均值和尾均列是绝对净 P&L（bp），各年按账数加权；节费、最低均差、最低尾差均以每日为基准。实＝可比实券设置（含个股），回＝事后阈值，指＝指数代理，基＝缺月 ETF。",13,MUTED)
    v.txt(40,186,"双过为同一年两项同时达标的年数 / 完整起息年数。缺月 ETF 的金额与最低差用可用账，双过计数只用完整起息年。分母为零时没有可验收的完整年。",13,MUTED)
    headers = [(3,"规则"),(193,"均值"),(240,"尾均"),(284,"节费"),(337,"最低均差"),(392,"最低尾差"),(436,"双过")]
    for j in range(6):
        left = 39+446*j
        v.rect(left,200,441,21,INK)
        for x,h in headers:
            v.txt(left+x,215,h,10,"#FFFFFF",True,x!=3)
    bpunit = 300*(50 if g.startswith("ind_") or g=="r50" else 60 if g=="div" else 100)
    for idx,x in enumerate(table.itertuples()):
        j,i = divmod(idx,count)
        left,y = 39+446*j,237+12.6*i
        if x.rule==r.rule or i%2:
            v.rect(left,y-10,441,12.6,"#B9DCD3" if x.rule==r.rule else layout.PALE)
        tag = {"physical":"实","retrospective_threshold":"回","index_proxy":"指","fund":"基"}[x.scope]
        name = tag+" "+x.rule
        face = "Bold" if x.rule==r.rule else "Han"
        size = min(8.4,8.4*150/max(1,pdfmetrics.stringWidth(name,face,8.4)))
        v.txt(left+3,y,name,size,INK,x.rule==r.rule)
        vals = [x.mean_cny/bpunit,x.tail_cny/bpunit,x.saved_bp,x.worst_mean_bp,x.worst_tail_bp]
        for (xx,_),value in zip(headers[1:],vals):
            numeric(v,left+xx,y,f"{value:.2f}",8.6)
        numeric(v,left+436,y,f"{int(x.passed)}/{int(x.years)}",8.6)
    v.end()


def main():
    picks = pd.read_csv(HERE/"decisions.csv").set_index("group").loc[list(NAMES)]
    annual = pd.read_csv(HERE/"selected_annual.csv")
    summary = pd.read_csv(HERE/"summary.csv")
    funds = incomplete_funds()
    doc = layout.Report(layout.DEST/"15_cn_fee_annual_pnl.pdf", "A 股卖出个股期权对冲 15 · 逐年平均与尾部双约束的节费排名")
    overview(doc,picks)
    replacements(doc,picks)
    for tails in (False,True):
        heatmap(doc,picks,annual,tails)
    add_case(doc)
    for g,r in picks.iterrows():
        appendix(doc,g,r,summary[summary.group==g],funds[funds.group==g])
    doc.c.save()


if __name__=="__main__":
    main()
