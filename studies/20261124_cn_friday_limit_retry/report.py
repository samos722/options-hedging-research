"""Build the PDF and monthly appendix from the verified summary ledgers."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"deliverables"
INK, TEAL, RED, MUTED = "#21384b", "#007a70", "#ae4932", "#536775"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
else:
    mpl.rcParams["font.family"] = ["Noto Sans CJK SC","DejaVu Sans"]
mpl.rcParams.update({"pdf.fonttype":42,"font.size":10,"text.color":INK,"axes.unicode_minus":False})


def page(title, subtitle, n, study=17):
    f = plt.figure(figsize=(10.6,8))
    f.text(.075,.95,title,va="top",fontsize=21,weight="bold")
    f.text(.076,.885,subtitle,va="top",fontsize=10.4,color=MUTED)
    f.text(.076,.03,f"低成交额 100 股   /   A 股一年期卖出看涨期权模拟账   /   研究 {study}",fontsize=8.5,color=MUTED)
    f.text(.94,.03,f"{n} / 3",ha="right",fontsize=8.5,color=MUTED)
    return f


def overview(t,a,p):
    old_bad = t.old_tail_gain<=0
    recovered = (old_bad & (t.retry_tail_gain>0)).sum()
    lost = (~old_bad & (t.retry_tail_gain<=0)).sum()
    passed_years = ((a.retry_gain>=0)&(a.retry_tail_gain>0)).sum()
    f = page(f"补仓救回 {recovered} 个旧失守月，新增 {lost} 个失守月",
             "155 个起息月，每月同一批 500 本。尾差为两边各自最差 25 本的平均净 P&L 之差。",1)
    markers=[(f"{recovered} / {old_bad.sum()}","旧失守月尾部转正"),(f"{lost} / {(~old_bad).sum()}","旧通过月尾部转负"),
             (f"{passed_years} / 13","补仓后年度双通过")]
    for x,(v,label) in zip((.08,.38,.68),markers,strict=True):
        f.text(x,.765,v,fontsize=29,color=RED if x==.38 else TEAL,weight="bold")
        f.text(x,.718,label,fontsize=11)
    ax = f.add_axes([.14,.365,.77,.25])
    failures = t.loc[old_bad]
    x = np.arange(len(failures))
    ax.bar(x-.18,failures.old_tail_gain,.35,label="原规则",color="#9caeba")
    ax.bar(x+.18,failures.retry_tail_gain,.35,label="补仓规则",color=TEAL)
    ax.set_xticks(x,[f"{m//100}-{m%100:02}" for m in failures.issued])
    ax.axhline(0,color=INK,lw=.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_ylabel("尾差（bp）")
    ax.legend(ncol=2,frameon=False,loc="lower right")
    f.text(.08,.647,"原来尾部落后的六批",fontsize=14,weight="bold")
    f.text(.08,.27,f"其余 149 个月，相对原规则有 {(t.loc[~old_bad,'mean_change']<0).sum()} 个月平均 P&L 下降、{(t.loc[~old_bad,'tail_change']<0).sum()} 个月尾部下降。",fontsize=13,weight="bold")
    f.text(.08,.209,f"全样本每本相对每日少付 {p.retry_saved:.2f} bp，原规则为 {p.old_saved:.2f} bp。补仓后节费占净改善的 {p.retry_saved/p.retry_gain:.1%}。",fontsize=11)
    f.text(.08,.157,f"相比原规则，净 P&L {p.mean_change:+.2f} bp，其中股票持仓 {p.stock_change:+.2f}、融资 {p.funding_change:+.2f}、节费变化 {p.savings_change:+.2f} bp。",fontsize=11)
    f.text(.08,.09,"2025 年含 11 个已结清起息月。13 个起息年的尾部均重新排序，2014、2017 年未过。",fontsize=9.5,color=MUTED)
    return f


def case_page(ticket, t, p):
    f = page("300641 周一补到了 Delta，最弱起息月仍有缺口",
             "实际星期五买单涨停被挡，下一有报价且可买的交易日收盘补仓。目标取此前最后一次可见的 Delta。",2)
    labels = pd.to_datetime(ticket.date.astype(str)).dt.strftime("%m-%d")
    x = np.arange(len(ticket))
    ax = f.add_axes([.105,.53,.805,.275])
    for k,label,color,style in [("daily_shares","每日对冲",INK,"-"),("old_shares","原条带","#8699a8","--"),
                                ("retry_shares","补仓条带",TEAL,"-")]:
        ax.step(x,ticket[k]/10000,where="post",label=label,color=color,ls=style,lw=2)
    ax.set_xticks(x,labels)
    ax.set_ylabel("收盘持股（万股）")
    ax.legend(ncol=3,frameon=False,loc="lower right")
    ax.spines[["top","right"]].set_visible(False)
    f.text(.09,.447,"4 月 12 日周五涨停被挡；15 日周一按最新 Delta 0.8645 买入 28.78 万股。",fontsize=13,weight="bold")
    f.text(.09,.396,"补仓后持有 47.35 万股，原规则仍持 18.57 万股。当周后续继续上涨，补仓增加的股票参与了涨幅。",fontsize=10.5)
    r = t.loc[t.issued==202308].iloc[0]
    f.text(.09,.344,f"该批整本尾差由 {r.old_tail_gain:+.2f} 改善至 {r.retry_tail_gain:+.2f} bp。2018-05 则从约 −0.02 扩大至 −57.57 bp。",fontsize=10.5)
    f.text(.09,.269,"三条规则的全样本账",fontsize=14,weight="bold")
    rows = [[name,f"{p[key+'_mean']:+.2f}",f"{p[key+'_tail']:+.2f}",f"{p[key+'_cost']:.2f}"] for key,name in
            (("daily","每日对冲"),("old","原条带"),("retry","补仓条带"))]
    ax2=f.add_axes([.09,.093,.819,.145])
    ax2.axis("off")
    tab = ax2.table(cellText=rows,colLabels=["规则","平均净 P&L（bp）","全样本最差 5%（bp）","交易总费（bp）"],
                    cellLoc="center",bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.7)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dfebeb" if r==0 else "#f0f5f5")
    return f


def appendix(t, study=17, label="补仓后"):
    f=page(f"附录   /   {label}每个起息月与每日对冲的差额","每格上行为平均净 P&L 差，下行为月内最差 25 本均值差，单位 bp。橙色表示至少一项未通过。",3,study)
    ax=f.add_axes([.105,.14,.827,.68])
    ax.set_xlim(-.5,11.5)
    ax.set_ylim(12.5,-.5)
    ax.xaxis.tick_top()
    ax.set_xticks(range(12),[f"{i} 月" for i in range(1,13)])
    ax.set_yticks(range(13),range(2013,2026))
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.spines[:].set_visible(False)
    for r in t.itertuples():
        y,m=divmod(r.issued,100)
        x,j=m-1,y-2013
        ok=r.retry_gain>=0 and r.retry_tail_gain>0
        ax.add_patch(Rectangle((x-.485,j-.475),.97,.95,color="#e9f1ef" if ok else "#f8dfd2",lw=0))
        for dy,v in ((-.18,r.retry_gain),(.18,r.retry_tail_gain)):
            ax.text(x,j+dy,f"{v:+.1f}",ha="center",va="center",fontsize=7.8,color=INK if v>=0 else RED)
    ax.text(11,12,"—",ha="center",va="center")
    f.text(.105,.079,"每本含 100 份、每份 300 万元名义的合约，1 bp 折合每本 3 万元。逐月电子表另列原规则与费用拆分。",fontsize=9.3,color=MUTED)
    return f


if __name__=="__main__":
    table = pd.read_csv(HERE/"monthly.csv")
    pooled = pd.read_csv(HERE/"pooled.csv").iloc[0]
    with PdfPages(OUT/"17_friday_limit_retry.pdf",metadata={"Title":"周五涨停买单的延后补仓"}) as pdf:
        for f in (overview(table,pd.read_csv(HERE/"annual.csv"),pooled),
                  case_page(pd.read_csv(HERE/"ticket_300641.csv"),table,pooled),appendix(table)):
            pdf.savefig(f)
            plt.close(f)
