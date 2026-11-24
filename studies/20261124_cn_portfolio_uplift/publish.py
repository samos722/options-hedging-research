"""Publish portfolio decisions, annual margins and one complete comparison page per portfolio."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A2, A3, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("electronics_layout", HERE.parent/"20261124_cn_electronics_rotation/publish.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
strict = previous.strict
LABEL = strict.LABEL
PDF = ROOT/"deliverables/10_cn_portfolio_uplift.pdf"
LABELS = {"wk03":"周末固定 0.03","wk08":"周末固定 0.08","wk12":"周末固定 0.12",
          "edge03":"周末带边 0.03","edge08":"周末带边 0.08","bi0":"隔周相位一","bi1":"隔周相位二",
          "bi_rotate":"隔周轮换两批","wed_gamma":"周末加高 Gamma 周三","wed_stress":"周末加压力周三",
          "bi_gamma":"隔周加高 Gamma 周末"}
PAIR = {"wed_week":"周三/周末","band_week":"日带/周末","week_bi":"周末/隔周"}
PRIORITY = {"high":"高相关","low":"低相关","spread":"按代码"}
SHORT = dict(r50="随机50",r100="随机100",div="六行业",large="高成交额",small="低成交额",highvol="高波动",
             ind_equip="装备制造",ind_mat="材料化工",ind_elec="电子信息",lowvol="低波动")


def label(r):
    if r in LABELS:
        return LABELS[r]
    if r.startswith("buy"):
        buy,sell = r[3:].split("sell")
        return f"周末买 0.{buy} / 卖 0.{sell}"
    if r.startswith("replace_"):
        _,share,priority = r.split("_")
        return f"替换 {share}% · {PRIORITY[priority]}"
    if any(r.startswith(pair+"_") for pair in PAIR):
        pair,share,priority = r.rsplit("_",2)
        return f"{PAIR[pair]} {share}% · {PRIORITY[priority]}"
    return previous.label(r)


class Report(strict.prior.layout.Report):
    def __init__(self):
        for alias,file in (("Han","Deng.ttf"),("HanBold","Dengb.ttf")):
            pdfmetrics.registerFont(TTFont(alias,str(Path("C:/Windows/Fonts")/file)))
        self.c = Canvas(str(PDF),pagesize=strict.prior.layout.SIZE,invariant=1)
        self.c.setTitle("十类 A 股组合 · 逐年尾部约束下的平均净损益")
        self.page = 0


def appendix(p,g,summary,choice):
    parts = 3 if len(summary)>100 else 2
    width,height = landscape(A2 if parts==3 else A3)
    p.c.setPageSize((width,height))
    p.page += 1
    p.text(32,height-42,f"附录　{LABEL[g]} · {len(summary)} 条固定规则",22,bold=True)
    p.text(33,height-66,f"绿色为本轮入选，蓝灰色为此前入选。平均和尾均为绝对净 P&L（万元/本）。净增、节费和最弱尾差均相对每日基准。",11)
    count = math.ceil(len(summary)/parts)
    step = min(21,(height-175)/count)
    block = (width-60)/parts
    columns = [block*f for f in (0,.29,.425,.575,.685,.778,.915,1)]
    head = ["规则","平均 万元","尾均 万元","净增 bp","节费 bp","最弱 bp","通过"]
    for j in range(parts):
        left = 28+block*j
        def row(y,values,size,bold=False,color="#182E36"):
            for k,value in enumerate(values):
                assert pdfmetrics.stringWidth(value,"HanBold" if bold else "Han",size)<columns[k+1]-columns[k]-7,(value,g)
                p.text(left+columns[k]+4 if k==0 else left+columns[k+1]-6,y,value,size,color,bold,k>0)
        y = height-95
        row(y,head,9.5,True,"#425E66")
        for i,r in enumerate(summary.iloc[j*count:(j+1)*count].itertuples()):
            y -= step
            bold = r.rule==choice.rule
            shade = "#D6EFEB" if bold else "#DFE6EF" if r.rule==choice.prior_rule else "#F2F6F5" if i%2 else None
            if shade:
                p.c.setFillColor(HexColor(shade))
                p.c.rect(left,y-3,block-2,step,fill=1,stroke=0)
            row(y,[label(r.rule),f"{r.mean_cny/10000:,.2f}",f"{r.tail_cny/10000:,.2f}",f"{r.gain_bp:+.2f}",
                   f"{r.saved_bp:+.2f}",f"{r.worst_tail_bp:+.4f}",f"{r.passed}/13" if r.rule!="daily" else "基准"],9.8,bold)
    p.text(32,49,"快/慢分组中的百分比为快组股票占比。替换指部分股票采用周末买 0.03、卖 0.08，剩余股票沿用此前该类入选规则。每个名字保留整份 300 万元合约名义。",10)
    p.text(32,28,"入选要求各起息年最差 5% 整账均值严格超过每日。平均净损益逐本等权，尾均按每年尾部本数加权。1 bp 为组合名义的万分之一。",10)
    p.text(width-30,20,str(p.page),9,right=True)
    p.c.showPage()


def roll_summary(s):
    result = {}
    for menu,t in s.groupby("menu"):
        result[menu] = (np.average(t.gain_bp,weights=t.books),(t.tail_gain_bp>0).sum())
    return result


def build():
    a,s,d,o,r = [pd.read_csv(HERE/(n+".csv")) for n in ("annual","summary","decisions","month_omission","rolling")]
    first = pd.read_csv(HERE/"round1_decisions.csv").set_index("group")
    p = Report()
    p.begin("十类组合 · 守住逐年尾部后，平均净 P&L 能提高多少",
            "2013–2025 年起息 · 一年期模型看涨期权 · 真实深市存续股票行情 · 每份名义 300 万元 · 原费率、100 股整手")
    rows = [[SHORT[v.group],label(v.rule),f"{v.gain_bp:.2f}",f"{v.saved_bp:.2f}",f"{v.saved_share_pct:.1f}%",
             f"{v.uplift_bp:+.2f}",f"{v.incremental_saved_bp:+.2f}",f"{v.worst_tail_bp:+.3f}"] for v in d.itertuples()]
    p.table(["组合","本轮入选","对每日净增","其中节费","节费占比","对旧规再增","再增中节费","最弱尾差"],
            rows,[76,184,87,71,71,97,96,85],step=28,spacing=10,left=2,
            flags=["winner" if v>0 else "" for v in d.uplift_bp])
    p.line(165,f"十类均达到 13/13。其中 {sum(d.uplift_bp>0)} 类的全期逐本平均净 P&L 高于此前入选规则。单位为组合名义 bp。")
    p.line(141,"对旧规再增是同本账、同成本模型下相对 08/09 原入选的额外改善。再增中节费为负表示交易费用反而增加。")
    p.line(117,"筛选时逐年分别取策略和每日各自最差 5% 的均值，尾差必须严格大于零。通过后才比较 77,500 本的平均净 P&L。")
    p.finish([strict.NOTE,"买入万二、卖出万七，另计原模型冲击、年化 2% 融资。十类各测 62 个新增设置，消费和其他行业组合已退出。"])
    p.begin("每个起息年 · 入选规则相对每日的尾差", "每列为同一条固定规则。差额为双方各自最差 5% 账本的平均净 P&L 之差，以该类组合名义 bp 计。")
    lookup = a.set_index(["group","rule","year"])
    rows = [[str(y)]+[f"{lookup.loc[(v.group,v.rule,y),'tail_gain_bp']:+.3f}" for v in d.itertuples()] for y in range(2013,2026)]
    p.table(["起息年"]+[SHORT[g] for g in d.group],rows,[58]+[71]*10,step=27,spacing=9)
    p.finish([strict.NOTE,"50 股每本 1 bp 为 1.5 万元，六行业各 10 股为 1.8 万元，100 股为 3 万元。"])
    p.begin("从上一版到本轮 · 增量来自哪里", "额外平均净增 = 相对旧规额外节费 + 持仓和融资损益差。删月检验在每个起息年逐次剔除一个起息月，重新排序剩余账本。")
    rows=[]
    for v in d.itertuples():
        t = o[o.group==v.group]
        rows.append([SHORT[v.group],f"{first.loc[v.group,'uplift_bp']:+.2f}",f"{v.uplift_bp:+.2f}",
                     f"{v.incremental_saved_bp:+.2f}",f"{v.incremental_other_bp:+.2f}",f"{v.incremental_gain_cny/10000:+.2f}",
                     f"{(t.tail_gain_bp>0).sum()}/{len(t)}",f"{t.tail_gain_bp.min():+.2f}"])
    p.table(["组合","首轮增量 bp","最终增量 bp","额外节费 bp","持仓融资 bp","增量 万元/本","删月通过","删月最弱 bp"],
            rows,[86,95,98,91,91,107,92,106],step=26,spacing=10)
    p.line(186,"首轮测试周末带宽、隔周轮换、Gamma 或市场压力触发，以及按起息前相关性分派快慢规则，共 49 条。")
    p.line(161,"第二轮在观察首轮结果后增加 13 条，试相邻的周末买卖阈值，并按固定比例用周末买 0.03、卖 0.08 替换旧规。")
    p.line(136,"非对称带在每周最后一个交易日检查。需要增持时按买入带宽，减持时按卖出带宽，越界按可用 Delta 调回目标。")
    p.line(111,"快慢分组按起息前 60 日与其余成分的绝对相关性，或按代码均匀分散。分组和参数在每本账的整个存续期固定。")
    p.finish(["周三/周末：快组周三及周末，慢组仅周末。日带/周末：快组每日 0.02 带，慢组周末 0.05 带。周末/隔周：慢组隔周第一相位。",
              "沪深 300 的压力条件为收盘低于 60 日均线，或 20 日波动率高于 60 日波动率，使用前一交易日已知值。"])
    p.begin("逐年滚动检验 · 当时能选出怎样的规则", "2016–2025 起息。每年年初只用已全部结清的历史组年筛选，在训练年份全过者里选平均净 P&L 最高的一条，再记下当年的表现。")
    rows=[]
    for g in d.group:
        t = roll_summary(r[r.group==g])
        base,full,clean = (t[k] for k in ("prior","expanded","without_prior_mix"))
        rows.append([SHORT[g],f"{base[0]:+.2f}",f"{full[0]:+.2f}",f"{full[0]-base[0]:+.2f}",
                     f"{base[1]}/10",f"{full[1]}/10",f"{clean[0]:+.2f}",f"{clean[1]}/10"])
    p.table(["组合","旧菜单净增","全菜单净增","菜单增量","旧菜单尾过","全菜单尾过","去替换净增","去替换尾过"],
            rows,[90,100,100,86,92,92,103,103],step=27,spacing=10)
    p.line(165,"净增单位 bp，按评估年账本数加权。无合格历史规则则使用每日；当年与每日持平计为未通过。")
    p.line(140,"去替换菜单移除以 08/09 全样本入选者为成分的九条替换规则。菜单构思仍用过同一段历史，滚动表现只是回顾性诊断。")
    p.line(115,"固定规则的 13/13 描述这段样本。实际收盘成交、滑点、存续股票筛选以及多次比较，都会影响可实现的改善。")
    p.finish([strict.NOTE,"合格筛选只要求相对每日尾部逐年改善，表内入选者的尾部可以在部分年份低于上一版规则。"])
    p.begin("十类组合 · 具体下单规则", "周末均指该市场周的最后一个交易日。下表把上一版的基础规则与本轮变更对应起来，分组的百分比按股票只数计算。")
    rows = [[SHORT[v.group],label(v.prior_rule),label(v.rule),f"{v.tail_better_than_prior_years}/13" if v.uplift_bp>0 else "逐年相同",
             f"{v.prior_worst_bp:+.3f}",f"{v.worst_tail_bp:+.3f}"] for v in d.itertuples()]
    p.table(["组合","此前规则","本轮规则","尾差优于旧规年数","旧规最弱 bp","新规最弱 bp"],
            rows,[83,168,179,127,105,103],step=25,spacing=10,left=3)
    p.line(203,"替换组的股票用周末买 0.03、卖 0.08。随机 100 股取相关性最高的 75 只，六行业 60 股取最高的 30 只，低成交额取最低的 75 只。")
    p.line(179,"电子信息 50 股按代码均匀取 12 只改用非对称带，另 38 只保留 09 同股各半。原规则将每份合约的两套条带合并按净单成交。")
    p.line(155,"装备制造沿用周末 Gamma 双条带，按前一观察日风险标志在 WW 带与固定 0.05 带间切换。低波动沿用每周末调回目标。")
    p.line(123,"另行核对更严门槛：如果还要求每年的尾均均不低于此前规则，十类都没有同时提高平均净 P&L 的候选。")
    p.finish(["表中最弱尾差均对每日计算。最弱年差额变大也允许其他年份的尾差下降。旧规参见 08 和 09 报告。"])
    for v in d.itertuples():
        appendix(p,v.group,s[s.group==v.group],v)
    assert p.page==15
    p.c.save()


if __name__=="__main__":
    build()
