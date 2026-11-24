"""Build a searchable fee report with a full rule comparison on each portfolio appendix page."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]/"deliverables"
STEM = "14_cn_fee_objective"
NAMES = {"small":"低成交额","r50":"随机 50 股","r100":"随机 100 股","div":"六行业各 10 股","large":"高成交额",
         "highvol":"高波动","ind_equip":"装备制造","ind_mat":"材料化工","ind_elec":"电子信息","lowvol":"低波动"}
LABELS = {"grid_Fri_n15_h0.05":"每 15 个报价日错峰，另在周五查 0.05 带",
          "band_week_75_low":"低相关 75% 每日查 0.02，其余周末查 0.05",
          "period15_week0.05":"每 15 个报价日错峰，加周末 0.05 带",
          "gamma_band":"高 Gamma 用周末 WW 带，其余周末 0.05",
          "buy04sell10":"周末买入带 0.04，卖出带 0.10","WW277_lambda100":"周末 WW 带，风险厌恶参数 100",
          "week_b5_fill50":"周末偏离超过 0.05，只调回缺口的一半","WWw2":"周末查 2 倍 04 号 WW 带，调到带边",
          "edge03":"周末 0.03 带，调到带边","branch_WW_week_x2":"周末查 2 倍分支 WW 带，调到带边",
          "week05_edge":"周末 0.05 带，调到带边","E20":"20 日错峰、周末 0.075 带及组合风险触发",
          "week00":"每周最后一个交易日调回目标","cum_gamma":"累计 Gamma 达阈值后调仓"}
TEAL,GOLD,INK,MUTED,LINE,PALE = "#04796F","#C67C26","#182F40","#486072","#D5DFE3","#EFF5F5"
W,H = 900,620

def ccolor(x):
    return colors.HexColor(x)

class Report:
    def __init__(self, path=None, title="A 股卖出个股期权对冲与年度尾部约束 · 节费研究 14"):
        for alias,file in (("Han","Deng.ttf"),("Bold","Dengb.ttf")):
            pdfmetrics.registerFont(TTFont(alias,str(Path("C:/Windows/Fonts")/file)))
        self.c = Canvas(str(path or DEST/(STEM+".pdf")),pagesize=(W,H),invariant=1)
        self.c.setTitle(title)
        self.size = (W,H)

    def txt(self,x,y,t,size=11,color=INK,bold=False,right=False):
        self.c.setFillColor(ccolor(color))
        self.c.setFont("Bold" if bold else "Han",size)
        writer = self.c.drawRightString if right else self.c.drawString
        writer(x,self.size[1]-y,str(t))

    def rect(self,x,y,w,h,color):
        self.c.setFillColor(ccolor(color))
        self.c.rect(x,self.size[1]-y-h,w,h,stroke=0,fill=1)

    def line(self,x,y,x2,y2,color=LINE):
        self.c.setStrokeColor(ccolor(color))
        self.c.line(x,self.size[1]-y,x2,self.size[1]-y2)

    def start(self,title,sub,size=(W,H)):
        self.size = size
        self.c.setPageSize(size)
        self.txt(39,48,title,26,bold=True)
        self.txt(40,75,sub,12,MUTED)
        self.line(40,90,size[0]-40,90)

    def note(self,y,t):
        self.txt(40,y,t,11,MUTED)

    def end(self):
        self.txt(self.size[0]-35,self.size[1]-15,self.c.getPageNumber(),9,MUTED,right=True)
        self.c.showPage()

def load_data(key):
    return pd.read_csv(HERE/(key+".csv"))

def overview(v,p):
    v.start("保护逐年尾部时，每本账能省多少交易费用","按所有起息账等权计算。柱长表示相对每日对冲少付的交易费用，单位为组合名义本金的 bp。")
    v.rect(43,110,10,10,TEAL);v.txt(60,120,"买卖费税",11)
    v.rect(153,110,10,10,GOLD);v.txt(170,120,"市场冲击",11)
    v.txt(364,120,"较每日节费",11,MUTED,right=True)
    for x,h in [(459,"每日费用降幅"),(552,"每本省（万元）"),(648,"较旧规多省"),(743,"平均净增"),(850,"较旧规净增")]:
        v.txt(x,120,h,10,MUTED,right=True)
    for i,(g,r) in enumerate(p.iterrows()):
        y = 153+33*i
        v.txt(42,y,NAMES[g],12,bold=True)
        scale = 173/p.saved_bp.max()
        v.rect(129,y-10,r.linear_saved_bp*scale,10,TEAL)
        v.rect(129+r.linear_saved_bp*scale,y-10,r.impact_saved_bp*scale,10,GOLD)
        vals = [(364,f"{r.saved_bp:.2f}"),(459,f"{r.pct_cost_saved:.1f}%"),(552,f"{r.saved_cny/10000:.2f}"),
                (648,f"{r.extra_saved_bp:+.2f}"),(743,f"{r.gain_bp:+.2f}"),(850,f"{r.gain_vs_prior_bp:+.2f}")]
        for x,val in vals:
            v.txt(x,y,val,11,TEAL if x==364 else INK,right=True)
        v.line(40,y+11,853,y+11)
    v.note(499,"每份一年期卖出平值 call 名义本金 300 万元。50 股账 1 bp = 1.5 万元，60 股为 1.8 万元，100 股为 3 万元。")
    v.note(522,"费用沿用买入 2 bp、卖出 7 bp，另按每笔交易规模、波动率及成交额计冲击。平均净增包括费用和持仓融资之差。")
    v.note(545,"旧规为 10 号各组合的 P&L 入选者。节费列与平均净增列均以每日为基准，标有“较旧规”的两列以 10 号为基准。")
    v.note(568,"13 年都严格通过后按节费排序。增量节费很小时，应同时看付出的净 P&L 和最弱年的尾差。")
    v.end()

def stability(v,p,a):
    v.start("13 个起息年的最弱点和整月重抽","格内为策略与每日各自最差 5% 整账净 P&L 的均值之差（bp）。浅色表示正余量较小。")
    for j,y in enumerate(range(2013,2026)):
        v.txt(151+46*j,126,str(y)[2:],11,MUTED,right=True)
    v.txt(776,126,"重抽全过",10,MUTED,right=True);v.txt(852,126,"滚动通过",10,MUTED,right=True)
    for i,(g,r) in enumerate(p.iterrows()):
        y = 155+32*i
        v.txt(40,y,NAMES[g],9.5 if g=="div" else 11,bold=True)
        obs = a[(a.group==g)&(a.rule==r.rule)].sort_values("year")
        for j,n in enumerate(obs.tail_gain_bp):
            col = "#EBF2F2" if n<5 else "#B9D8D2" if n<30 else "#71B1A8" if n<100 else "#39867D"
            v.rect(111+46*j,y-15,44,23,col)
            v.txt(151+46*j,y+1,f"{n:.1f}" if n>=1 else f"{n:.2f}",9,"#FFFFFF" if n>=100 else INK,right=True)
        v.txt(776,y,f"{r.all13_rate:.1%}",11,right=True);v.txt(852,y,f"{r.rolling_pass}/10",11,right=True)
    v.note(493,"2013–2025 每月 500 本。完整年 6,000 本取最差 300 本，2025 年有 11 个月，5,500 本取最差 275 本。")
    v.note(516,"重抽全过指固定这一条规则，年内有放回抽取整月，保留月内 500 本配对，1,000 次中 13 年同时通过的比例。")
    v.note(539,"滚动通过指 2016–2025 各年初只用已全部结清的起息年重选节费最高者，当年尾部实际过关的次数。两列检验对象不同。")
    v.note(562,"所有规则都用过这些历史做研究。重抽衡量对起息月权重的敏感度，滚动成绩也包含规则设计曾接触的历史。")
    v.end()

def candidates(v,p,s,fa,fc):
    v.start("节费规则、费用口径与可比范围","每组固定一个全期规则。带宽以标准化持股与目标 delta 的差表示，周末指该周最后一个交易日。")
    v.txt(40,115,"组合",11,MUTED);v.txt(153,115,"总交易费用排序的入选规则",11,MUTED)
    v.txt(474,115,"最弱年",11,MUTED);v.txt(546,115,"合格数",11,MUTED)
    v.txt(632,115,"只按买卖费税重新排",11,MUTED);v.txt(852,115,"可省 bp",11,MUTED,right=True)
    for i,(g,r) in enumerate(p.iterrows()):
        y = 141+i*25
        v.txt(40,y,NAMES[g],11);v.txt(153,y,LABELS.get(r.rule,r.rule),11,bold=True)
        v.txt(474,y,f"{int(r.worst_year)}",11);v.txt(546,y,f"{r.eligible}/{r.tested}",11)
        v.txt(632,y,"同一规则" if r.linear_winner==r.rule else r.linear_winner,10)
        v.txt(852,y,f"{r.linear_max_bp:.2f}",11,right=True)
    costs = s[s.group=="r50"].scope.value_counts()
    v.line(40,395,852,395)
    v.note(422,f"每类 {costs['physical']} 个可比规则名含每日，经济上等价的不同写法可能并列。另有 {costs['retrospective_threshold']} 条阈值使用后来期资料，{costs['index_proxy']} 条使用指数代理。")
    v.note(447,"实际 ETF 另按旧研究的费率及融券假设重算，覆盖完整的规则纳入同一节费排名。第 4 页给出各基金的覆盖和结果。")
    v.note(471,"融资以多头年化 2%、ETF 空头年化 8% 计入净 P&L。借券可得性及真实滑点尚未逐笔核实。")
    v.note(496,"历史档案另含股指、行业 ETF 及不同期限的实验。部分早期工具缺完整行情或逐本费用，原表及覆盖边界列在研究目录。")
    v.note(521,"附录每类一页，列出完整年份试验的平均净 P&L、尾部与节费。实际 ETF 的可用样本一并列示，逐年数据见 fund_annual.csv。")
    v.note(546,"10 号与本次的所有可比逐年结果已对账。每个规则的每年费用、冲击、净 P&L 与尾部用人民币及组合单位列在 annual.csv。")
    v.end()

def appendix(v,g,r,s,a,fa):
    # All labels fit a single scalable vector page per group. Read at 100% or zoom.
    fa = fa[fa.full_years<13]
    sw,sh = 2440,max(1320,245+12.4*math.ceil((len(s)+len(fa))/6))
    v.start(NAMES[g]+"  |  全部规则的费用与尾部",f"入选 {r.rule}    ·    {LABELS.get(r.rule,r.rule)}    ·    每本节费 {r.saved_bp:.2f} bp，其中费税 {r.linear_saved_bp:.2f}、冲击 {r.impact_saved_bp:.2f} bp。",(sw,sh))
    v.txt(40,117,f"最弱年 {int(r.worst_year)} 年，尾差 {r.worst_tail_bp:+.2f} bp。固定规则整月重抽 13 年全过 {r.all13_rate:.1%}。节费重抽 95% 区间 [{r.saved_p025:.2f}, {r.saved_p975:.2f}] bp。",14)
    v.txt(40,142,"下面按范围、通过年数、节费排序；平均与尾均均为绝对净 P&L（bp），尾均按每年的账数加权。最弱差为所有年度中相对每日最小的尾部差。",13,MUTED)
    v.txt(40,164,"实＝同口径整手，回＝使用后来年份校准，指＝指数代理，基＝实际 ETF 缺月。ETF 的平均、尾均和最弱差按可用月份计算，“过年”仅计完整年份。",13,MUTED)
    s = s.copy()
    s["order"] = s.scope.map({"physical":0,"retrospective_threshold":1,"index_proxy":2})
    s = s.sort_values(["order","passed","saved_bp","rule"],ascending=[True,False,False,True])
    funds = fa.copy()
    funds["scope"] = "fund"
    funds["rule"] = funds.code.astype(str)+"_"+funds.rule
    funds["worst_tail_bp"] = funds.worst_observed_bp
    funds["passed"] = funds.full_years_passed
    funds = funds.sort_values(["code","passed","saved_bp"],ascending=[True,False,False])
    s = pd.concat([s,funds],ignore_index=True)
    sections,rows = 6,math.ceil(len(s)/6)
    for j in range(sections):
        left = 39+j*398
        v.rect(left,184,390,22,INK)
        for xx,caption in [(3,"规则"),(197,"平均"),(244,"尾均"),(290,"节费"),(344,"最弱差"),(386,"过年")]:
            v.txt(left+xx,199,caption,10,"#FFFFFF",True,xx!=3)
    height = min(12.3,(sh-238)/rows)
    bpunit = 300*(50 if g.startswith("ind_") or g=="r50" else 60 if g=="div" else 100)
    for ix,x in enumerate(s.itertuples()):
        j,i = divmod(ix,rows)
        left = 39+j*398
        y = 218+i*height
        if x.rule==r.rule:
            v.rect(left,y-height+2,390,height,"#B9DCD3")
        elif i%2==1:
            v.rect(left,y-height+2,390,height,PALE)
        tag = {"physical":"实","retrospective_threshold":"回","index_proxy":"指","fund":"基"}[x.scope]
        caption = tag+" "+x.rule
        face = "Bold" if x.rule==r.rule else "Han"
        fontsize = min(8.4,8.4*154/max(1,pdfmetrics.stringWidth(caption,face,8.4)))
        v.txt(left+3,y,caption,fontsize,INK,x.rule==r.rule)
        for xx,val in [(197,x.mean_cny/bpunit),(244,x.tail_cny/bpunit),(290,x.saved_bp),(344,x.worst_tail_bp)]:
            v.txt(left+xx,y,f"{val:.2f}",8.7,right=True)
        v.txt(left+386,y,f"{x.passed}/{int(x.full_years) if x.scope=='fund' else 13}",8.7,right=True)
    v.end()

def fund_page(v,fa,fc,p):
    v.start("把缺口交给 ETF 后，还能省多少","实际基金逐日行情。每条规则与每日对冲比较时使用相同组合和起息批次。每个基金的 96 个设置均按原费率回放。")
    labels = {"159915":"创业板 ETF","510300":"沪深 300 ETF","510500":"中证 500 ETF","159845":"中证 1000 ETF","159939":"信息技术 ETF"}
    headers = [(38,"代码"),(122,"基金"),(304,"可用起息月"),(411,"完整起息年"),(561,"适用组合×规则"),(704,"13 年都过"),(846,"全过者最大节费")]
    for x,h in headers:
        v.txt(x,126,h,11,MUTED,right=x>122)
    for j,(code,sub) in enumerate(fa.groupby("code",sort=False)):
        vname = str(code)
        dates = fc[fc.code==code]
        full = sub[(sub.full_years==13)&(sub.full_years_passed==13)]
        y = 165+j*48
        v.txt(38,y,vname,13,bold=True);v.txt(122,y,labels[vname],13)
        values = [(304,f"{dates.available_months.sum()} / 155"),(411,f"{sub.full_years.max()} / 13"),
                  (561,f"{sub.group.nunique()} × {sub.rule.nunique()}"),
                  (704,str(len(full)) if sub.full_years.max()==13 else "样本不足"),
                  (846,f"{full.saved_bp.max():.2f} bp" if len(full) else "—")]
        for x,t in values:
            v.txt(x,y,t,12,right=True)
        v.line(38,y+13,850,y+13)
    v.note(422,"96 个设置覆盖 12 种个股调仓方式，分别叠加 ETF 每日、偏离带、固定间隔或周末持仓；行业信息技术 ETF 在电子信息账上检验。")
    v.note(448,"ETF 以起息前 60 个交易日估算股票 beta，用前一收盘已知的缺口下单，普通订单按 100 份，扣买卖费税、冲击和资金费用。")
    v.note(474,"收盘成交额以原始收盘价乘成交份数近似。原始价格和成交量来自腾讯，收益结合分红复权、原始收盘及份额折算，已公告停牌日禁止成交。")
    v.note(500,"可用月要求起息前 60 日与整本持有期行情齐全。较晚上市的基金保留各自可用的月份；其结果不能满足 13 个完整起息年的证据标准。")
    v.note(526,"消费组合按研究范围剔除。历史消费 ETF 的报价列入来源清单；少量早期对照采用理论指数，不具备实券成交条件。")
    v.end()

def main():
    p = load_data("decisions").set_index("group").loc[list(NAMES)]
    s,a = load_data("summary"),load_data("annual")
    fc,fa = load_data("fund_coverage"),load_data("fund_summary")
    v = Report()
    overview(v,p);stability(v,p,a);candidates(v,p,s,fa,fc);fund_page(v,fa,fc,p)
    for g,r in p.iterrows():
        appendix(v,g,r,s[s.group==g],a[a.group==g],fa[fa.group==g])
    v.c.save()

if __name__=="__main__":
    main()
