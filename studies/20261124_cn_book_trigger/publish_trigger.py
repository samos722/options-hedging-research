"""Build report 11 and its ten matched-book comparison appendices from validated tables."""
import importlib.util
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("layout10",HERE.parent/"20261124_cn_portfolio_uplift/publish.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)
PDF = ROOT/"deliverables/11_cn_book_triggers.pdf"
NAME = {"daily":"每日对冲","current":"10 号现行","branch_final":"错峰＋组合 G","branch_g025":"单独组合 G","cum_gamma":"累计 Gamma"}
CHALLENGERS = list(NAME)[2:]
F = lambda x:f"{x:+.2f}"
P = lambda x:f"{x:.1%}"


class Report(layout.strict.prior.layout.Report):
    def __init__(self):
        for alias,name in (("Han","Deng.ttf"),("HanBold","Dengb.ttf")):
            pdfmetrics.registerFont(TTFont(alias,str(Path("C:/Windows/Fonts")/name)))
        self.c = Canvas(str(PDF),pagesize=landscape(A4),invariant=1)
        self.c.setTitle("A 股卖方期权组合 · 组合风险触发与累计 Gamma")
        self.page = 0

    def grid(self,y,widths,head,rows,step=20,size=10):
        for i,row in enumerate([head]+list(rows)):
            assert len(row)==len(widths)
            bold = i==0
            self.c.setFillColor(HexColor("#DDECEB" if bold else "#F2F5F5" if i%2==0 else "#FFFFFF"))
            self.c.rect(34,y-5,sum(widths),step,stroke=0,fill=1)
            x = 34
            for j,(value,width) in enumerate(zip(row,widths,strict=True)):
                s = str(value)
                assert pdfmetrics.stringWidth(s,"HanBold" if bold else "Han",size)<width-6,(s,width)
                self.text(x+4 if j==0 else x+width-4,y,s,size,bold=bold,right=j>0)
                x += width
            y -= step


def build():
    s = pd.read_csv(HERE/"summary.csv").set_index(["group","rule"])
    annual = pd.read_csv(HERE/"annual.csv")
    groups = list(dict.fromkeys(annual.group))
    incumbents = pd.read_csv(HERE.parent/"20261124_cn_portfolio_uplift/decisions.csv").set_index("group")
    p = Report()
    p.begin("组合风险触发与累计 Gamma，能否提高现行规则的净损益？",
            "2013–2025 年 A 股卖方组合 · 每份模型看涨期权 300 万元 · 每类 77,500 本 · 普通调仓按 100 股整手")
    q = s[s.replacement_candidate]
    p.line(480, f"十类组合、三条新规则，符合“13 年尾部全过且全期均值超过现行”的组合与规则配对共 {len(q)} 个。")
    p.text(35,451,"每格从左至右为通过年份数 / 13、相对现行平均净增（bp）、整月重抽 13 年尾部同过率。",11,bold=True)
    rows = []
    for g in groups:
        def cell(r):
            d = s.loc[g,r]
            return f"{int(d.passed)}/13     {F(d.uplift_bp)}     {P(d.tail_all_rate)}"
        rows.append([layout.SHORT[g]]+[cell(r) for r in CHALLENGERS])
    p.grid(422,[120,215,215,220],["组合","错峰＋组合 G","单独组合 G","累计 Gamma"],rows,24,11)
    low = s.loc["small"]
    p.line(132,f"低成交额现行规则相对每日平均净增 {F(low.loc['current','gain_bp'])} bp，最弱年度尾差 {F(low.loc['current','worst_tail_bp'])} bp。")
    g = low.loc["branch_g025"]
    p.line(111,f"单独 G 将低成交额的最弱年尾差提高到 {F(g.worst_tail_bp)} bp；平均每本相对现行 {F(g.uplift_bp)} bp，其中交易费用差 {F(g.incremental_saved_bp)} bp。")
    e = s.loc["ind_elec","branch_g025"]
    p.line(90,f"电子信息单独 G 的均值增量最高，为 {F(e.uplift_bp)} bp，额外节费 {F(e.incremental_saved_bp)} bp；最弱年尾差 {F(e.worst_tail_bp)} bp。")
    p.finish(["每个完整起息年 6,000 本取最差 300 本。2025 年样本略少，5,500 本取 275 本，与其余年份一同验收。"])
    p.begin("交易费用与整月重抽怎样读","同一期权、同一批股票、同一成交口径，比较手续费、模型冲击与资金占用后的整账净损益")
    lines = [
        ("分支里 G 的定义","先用过去 60 个市场日的个股收益估计偏离目标 Delta 所带来的整账风险。周末超过阈值时，"),
        ("","按正风险贡献从大到小，每轮调回至多一成股票，最多十轮。单独 G 使用四分之一基准阈值。"),
        ("错峰叠加","按起息日波动率分档，各股每 10、20 或 40 个个股交易日错峰调仓，周末先查 0.075 带，"),
        ("","再用二分之一基准阈值检查组合风险。原分支的波动率分档来自 2016–2020 年，属于历史校准。"),
        ("累计 Gamma","逐股累加上次成交后每段价格变动的绝对值乘段初 Gamma，达到 0.075 后在下一收盘调回。"),
        ("","这是单独登记的字面实现。三条规则均使用上一可知收盘的信号。涨跌停可阻止成交。"),
        ("归因","净增 = 交易费用节省 + 持仓与融资差。交易费用含买万二、卖万七及原模型冲击。"),
        ("","相对每日和相对现行的节费分别计算；额外节费为负表示新规则的交易费用更高。"),
        ("整月重抽","每年内有放回抽取 12 个起息月（2025 年为 11 个）。同月的 500 本一起抽，所有策略用相同月份，"),
        ("","各策略重新排序取当年最差 5%。1,000 次中同时满足 13 个年度门槛的频率记为“全过率”。"),
        ("联合频率","同一次重抽还须全期均值高于现行。“均值增量区间”为 2.5%–97.5% 经验分位数。"),
        ("","相邻起息月的一年期路径有重叠，重抽保留月内关联；频率只描述对历史起息月权重的敏感性。"),
    ]
    for i,(left,right) in enumerate(lines):
        y = 476-i*28
        if left:
            p.text(34,y,left,11,bold=True)
        p.text(133,y,right,10.8)
    p.finish(["深市存续股票名册、模型期权、收盘模拟成交。仓库逐年表同时保存每条规则平均净损益与年度尾部的人民币金额。"])
    for g in groups:
        d = s.loc[g]
        a = annual[annual.group==g]
        current = layout.label(d.iloc[0].current_rule)
        p.begin(f"{layout.LABEL[g]} · 三条规则与现行对照",f"现行采用「{current}」。每本 {a.names.iloc[0]} 份合约。均值和年度尾部按本数加权，单位万元或组合名义 bp。")
        rows = []
        for r,n in NAME.items():
            z = d.loc[r]
            rows.append([n,f"{z.mean_cny/1e4:,.1f}",f"{z.tail_cny/1e4:,.1f}",F(z.gain_bp),F(z.saved_bp),F(z.uplift_bp),
                         F(z.incremental_saved_bp),F(z.incremental_other_bp),f"{int(z.passed)}/13" if r!="daily" else "基准"])
        p.grid(477,[112,92,100,82,78,80,82,82,60],["规则","平均净 P&L","年度尾部均值","对每日净增","对每日节费","对现行净增","对现行节费","持仓融资差","尾部通过"],rows,19,9.6)
        p.text(35,352,"逐年尾部优势（bp）",12,bold=True)
        mat = a.pivot(index="year",columns="rule",values="tail_gain_bp")
        rows = [[str(y)]+[F(mat.loc[y,r]) for r in list(NAME)[1:]] for y in mat.index]
        p.grid(326,[60,78,93,83,90],["起息年","现行","错峰＋G","单独 G","累计 Gamma"],rows,16,9)
        p.text(467,352,"整月重抽（1,000 次）",12,bold=True)
        rows = [[NAME[r],P(d.loc[r,"tail_all_rate"]),P(d.loc[r,"mean_win_rate"]) if r!="current" else "—",
                 P(d.loc[r,"joint_rate"]) if r!="current" else "—"] for r in list(NAME)[1:]]
        p.c.saveState()
        p.c.translate(431,0)
        p.grid(326,[112,78,76,68],["规则","尾部全过","均值胜现行","两者同时"],rows,21,9.5)
        p.c.restoreState()
        p.text(467,205,"相对现行的均值增量重抽区间（bp）",11,bold=True)
        for i,r in enumerate(CHALLENGERS):
            z = d.loc[r]
            p.text(467,181-i*22,NAME[r],10)
            p.text(794,181-i*22,f"{F(z.uplift_p025_bp)}  至  {F(z.uplift_p975_bp)}",10,right=True)
        inc = incumbents.loc[g]
        if inc.rule.startswith("replace_"):
            _,share,order = inc.rule.split("_")
            count = int(a.names.iloc[0])*int(share)//100
            select = {"high":"相关系数绝对值较高","low":"相关系数绝对值较低","spread":"按股票代码均匀选取"}[order]
            p.line(75,f"现行组合中，{count} 只（{select}）用周末买 0.03 / 卖 0.08，余下股票沿用「{layout.label(inc.prior_rule)}」。")
        p.finish(["尾差为各自最差 5% 整账净损益之差。2025 年样本略少。负节费表示费用增加。完整逐年数据见本研究 annual.csv。"])
    p.c.save()


if __name__=="__main__":
    build()
