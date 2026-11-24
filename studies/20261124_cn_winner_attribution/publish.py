"""Vector PDF and a shareable cash attribution figure from the reconciled study tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]/"deliverables"
HOME = "12_cn_winner_attribution"
NAMES = {"small":"低成交额","r50":"随机 50 股","r100":"随机 100 股","div":"六行业各 10 股","large":"高成交额",
         "highvol":"高波动","ind_equip":"装备制造","ind_mat":"材料化工","ind_elec":"电子信息","lowvol":"低波动"}
RULE = {"small":"75 只低相关用周末买 0.03 / 卖 0.08，25 只用周末 WW 带",
        "r50":"周末买 0.03 / 卖 0.08","r100":"75 只高相关用周末买 0.03 / 卖 0.08，其余用 LPR 周末带",
        "div":"30 只高相关用周末买 0.03 / 卖 0.08，其余用 LPR 周末带","large":"周末买 0.03 / 卖 0.08",
        "highvol":"周末买 0.03 / 卖 0.08","ind_equip":"Gamma 切换周末带","ind_mat":"周末买 0.02 / 卖 0.10",
        "ind_elec":"均匀取 12 股用周末买 0.03 / 卖 0.08，余下沿用双子账户规则","lowvol":"每周最后一个交易日调回 Delta"}
INK="#182F40"; TEAL="#087E79"; BLUE="#305B87"; GOLD="#D28B39"; RED="#A44639"; MUTED="#506779"; LINE="#D4DEE3"
for font in ("Deng.ttf","Dengb.ttf"):
    f = Path("C:/Windows/Fonts")/font
    if f.exists():
        font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family":["DengXian","Microsoft YaHei","DejaVu Sans"],"font.size":10,
                     "pdf.fonttype":42,"axes.unicode_minus":False,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":LINE,
                     "xtick.color":MUTED,"ytick.color":INK,"text.color":INK,"axes.labelcolor":MUTED})


def page(title,sub,no):
    f=plt.figure(figsize=(12,8),facecolor="white")
    f.text(.065,.933,title,fontsize=23,weight="bold")
    f.text(.065,.884,sub,fontsize=11,color=MUTED)
    f.add_artist(plt.Line2D([.065,.96],[.858,.858],transform=f.transFigure,color=LINE,lw=1))
    f.text(.96,.026,str(no),ha="right",color=MUTED,fontsize=8)
    return f


def note(f,y,txt,color=MUTED):
    f.text(.065,y,txt,color=color,fontsize=10)


def tidy(ax,axis="x"):
    ax.grid(axis=axis,color=LINE,lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)


def table(ax,head,rows,widths):
    ax.axis("off")
    t=ax.table(cellText=rows,colLabels=head,cellLoc="right",colLoc="right",colWidths=widths,bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor("white")
        c.set_facecolor("#E2EEED" if i==0 else "#F2F5F6" if i%2==0 else "white")
        c.get_text().set_weight("bold" if i==0 else "normal")
        if j==0:
            c.get_text().set_ha("left")


def barlabels(ax,s):
    ax.set_yticks(range(len(s)),[NAMES[g] for g in s.index])
    ax.invert_yaxis()
    tidy(ax)


def cash_page(s):
    f=page("十类组合的净增中，节费占 11%–17%","现行规则相对同一本账的每日对冲，2013–2025 年。单位为每本期权组合总名义的基点（bp）。",1)
    ax=f.add_axes([.175,.22,.48,.55]); y=np.arange(len(s))
    ax.barh(y,s.holding,height=.59,color=TEAL,label="股票持仓")
    ax.barh(y,s.linear,left=s.holding,height=.59,color=BLUE,label="线性费节省")
    ax.barh(y,s.impact,left=s.holding+s.linear,height=.59,color=GOLD,label="冲击节省")
    ax.scatter(s.gain,y,marker="D",s=23,color=INK,label="含融资的净增",zorder=4)
    barlabels(ax,s); ax.set_xlim(0,160); ax.set_xlabel("相对每日对冲的改善（bp）")
    ax.legend(loc="lower left",bbox_to_anchor=(-.02,1.02),ncols=4,frameon=False,fontsize=9,columnspacing=1)
    box=f.add_axes([.70,.205,.255,.585])
    table(box,["组合","净增","节费","占净增"],[[NAMES[g],f"{z.gain:.1f}",f"{z.saved:.1f}",f"{100*z.saved/z.gain:.1f}%"] for g,z in s.iterrows()],[.38,.21,.2,.21])
    note(f,.133,"每根柱由股票持仓、线性费节省和冲击节省构成。菱形计入融资，融资贡献介于 −3.00 至 +0.94 bp。")
    z=s.loc["small"]
    note(f,.080,f"以低成交额为例，平均每本多 {3*z.gain:.2f} 万元。其中 {3*z.saved:.2f} 万元来自节费，{3*z.holding:.2f} 万元来自股票持仓，融资多支出约 {-3*z.financing:.2f} 万元。",INK)
    return f


def trades_page(s):
    f=page("十类组合都从推迟卖出中获益，九类因推迟买入而少赚","沿实际成交时间拆账。相对每日推迟买卖的贡献，加上上次成交后已有的仓位差，逐本等于股票持仓损益。",2)
    ax=f.add_axes([.17,.32,.42,.45]); y=np.arange(len(s))
    ax.axvline(0,color=INK,lw=.7)
    for col,delta,color,label in [("skipped_buy",-.21,BLUE,"推迟每日买入"),("skipped_sell",0,TEAL,"推迟每日卖出"),("last_fill_gap",.21,GOLD,"上次成交的剩余仓差")]:
        ax.barh(y+delta,s[col],height=.19,color=color,label=label)
    barlabels(ax,s);ax.set_xlabel("股票损益贡献（bp）")
    ax.legend(frameon=False,ncols=3,fontsize=8.5,loc="lower left",bbox_to_anchor=(-.06,1.03),columnspacing=.7)
    table(f.add_axes([.655,.306,.298,.491]),["组合","前一日","第 2–5 日","更早"],[[NAMES[g],f"{z.skipped_1:+.1f}",f"{z.skipped_2_5:+.1f}",f"{z.skipped_6_plus:+.1f}"] for g,z in s.iterrows()],[.37,.22,.23,.18])
    f.text(.66,.808,"推迟交易的贡献，按基准成交距今拆分（bp）",fontsize=9,color=MUTED)
    note(f,.215,"左图按每日原买单和卖单拆分，右表对同一批交易按等待时间拆分。两种分法分别加总，不可相加。")
    z=s.loc["small"]
    note(f,.147,f"低成交额持仓 +{z.holding:.2f} bp。若按行情事后分类，过去五日与当日方向相反贡献 {z.reversal:+.1f}，同向 {z.continuation:+.1f}，持平 {z.flat:+.1f} bp。",INK)
    note(f,.095,f"同一组的五日涨跌线性投影贡献 {z.lag5:+.2f} bp。交易流向能定位钱从哪段持仓来；简单五日反转对大部分收益的解释仍有限。")
    return f


def year_page(s,a):
    f=page("持仓贡献在不同起息年差异很大","每格是该起息年现行规则相对每日的纯股票持仓收益（bp），已剥离融资和交易费用。颜色深浅表示贡献大小。",3)
    mat=a.pivot(index="group",columns="year",values="holding").loc[s.index]
    ax=f.add_axes([.18,.263,.762,.50])
    norm=TwoSlopeNorm(vmin=-35,vcenter=0,vmax=320)
    cmap=LinearSegmentedColormap.from_list("cash",["#C4755E","#F4F4EF","#0A6768"])
    ax.imshow(mat,aspect="auto",norm=norm,cmap=cmap)
    ax.set_xticks(range(13),mat.columns,fontsize=10)
    ax.set_yticks(range(10),[NAMES[g] for g in mat.index])
    ax.tick_params(length=0);ax.xaxis.tick_top()
    for i,row in enumerate(mat.to_numpy()):
        for j,v in enumerate(row):
            ax.text(j,i,f"{v:.0f}",ha="center",va="center",color="white" if v>190 else INK,fontsize=10)
    note(f,.182,"同一列的组合经历相同市场，各组合也有股票重叠。2017 年多数接近零，2024 年集中抬升；2025 起息样本略少。")
    frac=100*s.top3_bp/s.gain
    note(f,.121,f"再按实际损益发生月份归集，各组贡献最大的三个月占全期净增的 {frac.min():.1f}%–{frac.max():.1f}%。去掉这些月的现金贡献，十类全期均值仍为正。",INK)
    note(f,.071,"删月保持 77,500 本分母及原交易路径，仅作集中度诊断。完整起息年 6,000 本取最差 300 本，2025 年 5,500 本取 275 本。")
    return f


def risk_page(sel):
    f=page("全样本入选的八项额外改善，仅一项通过两种选样检验","同类 81 个原候选（电子信息 134 个）共享相同起息月重抽。额外改善以 08/09 前任作基准；滚动检验使用每日基准。",4)
    rows=[]
    for g,z in sel.iterrows():
        p=lambda x:"—" if pd.isna(x) else f"{x:.3f}"
        rows.append([NAMES[g],f"{z.lift:+.2f}",f"{z.lift_saved:+.2f}",p(z.p12),p(z.p24),f"{z.rolling_gain:+.1f}",f"{int(z.rolling_pass)}/10",f"{z.tail_boot:.1%}"])
    table(f.add_axes([.065,.32,.89,.47]),["组合","额外净增 bp","额外节费 bp","12 月块 p","24 月块 p","滚动净增 bp","滚动尾部通过","固定规则重抽全过"],rows,[.14,.13,.12,.11,.11,.13,.12,.14])
    note(f,.235,"p 值按同类所有候选的最大均值校正。材料化工约为 0.004 / 0.001；其余七项均超过 0.30。两类沿用前任，用横线表示。",INK)
    note(f,.18,"滚动结果按每个起息年开年时已结清的旧账选规则。2016–2025 年只有材料化工 10/10；各类均值仍为正。")
    note(f,.124,"最后一列沿用 11 号同一年内整月重抽的 13 年尾部全过率。这与连续 12/24 月块检验回答不同问题。")
    note(f,.071,"整套菜单、前任和股票池都来自既有研究。检验控制同类已列候选的选择机会；十类之间及更早的全部研究尝试另有选择风险。")
    return f


def appendix(g,z,b,years,no):
    f=page(f"{NAMES[g]}  ·  持仓与费用归因",RULE[g]+"。所有差值相对同本每日对冲；以下绝对 P&L 已计全部原费用。",no)
    ax=f.add_axes([.088,.41,.52,.35])
    ax.plot(years.year,years.holding,color=TEAL,marker="o",ms=4,lw=2,label="股票持仓 bp")
    ax.plot(years.year,years.saved,color=GOLD,marker=".",ms=4,lw=1.6,label="交易节费 bp")
    ax.plot(years.year,years.tail_gain_bp,color=BLUE,ls="--",lw=1.3,label="年度尾差 bp")
    ax.axhline(0,color=INK,lw=.7);ax.set_xticks(years.year)
    ax.set_xticklabels([str(v)[2:] for v in years.year]);ax.set_xlabel("起息年，2013–2025");tidy(ax,"y")
    ax.legend(ncols=3,frameon=False,loc="lower left",bbox_to_anchor=(0,1.02),fontsize=9)
    wt=years.books
    val=lambda c:np.average(years[c],weights=wt)/1e4
    rows=[["每日对冲",f"{val('daily_mean_cny'):,.1f}",f"{val('daily_tail_cny'):,.1f}"],
          ["现行规则",f"{val('chosen_mean_cny'):,.1f}",f"{val('chosen_tail_cny'):,.1f}"]]
    table(f.add_axes([.646,.617,.306,.148]),["规则","均值（万元）","年度尾部（万元）"],rows,[.29,.33,.38])
    table(f.add_axes([.646,.36,.306,.203]),["股票持仓构成","贡献 bp"],[["推迟每日买单",f"{z.skipped_buy:+.2f}"],["推迟每日卖单",f"{z.skipped_sell:+.2f}"],["上次成交的剩余仓差",f"{z.last_fill_gap:+.2f}"]],[.68,.32])
    note(f,.282,f"平均净增 {z.gain:+.2f} bp ＝ 股票持仓 {z.holding:+.2f} ＋ 融资 {z.financing:+.2f} ＋ 线性费节省 {z.linear:+.2f} ＋ 冲击节省 {z.impact:+.2f}。节费占 {100*z.saved/z.gain:.1f}%。",INK)
    note(f,.222,f"在每日最差的账上，持仓 {z.tail_holding:+.2f}、融资 {z.tail_financing:+.2f}、总节费 {z.tail_linear+z.tail_impact:+.2f} bp；将现行账重新排序再计入 {z.tail_resort:+.2f}，得到尾差 {z.tail_gain_bp:+.2f} bp。")
    note(f,.164,f"相同的 2016–2025 年，全样本入选规则平均净增 {b.fixed_gain:+.1f} bp；只按当时旧账选择平均 {b.rolling_gain:+.1f} bp，尾部通过 {int(b.rolling_pass)}/10。")
    note(f,.109,f"保持规则固定，连续 12 月块重抽的均值区间 [{b.low12:.1f}, {b.high12:.1f}] bp。最大三个月贡献 {z.top3_bp:.2f} bp，去掉后剩 {z.without_top3:.2f} bp。")
    note(f,.057,"尾部金额是各年分别取各自最差 5% 后按本数加权。2025 年样本略少。收益区间和重抽频率均基于历史样本。")
    return f


def main():
    s=pd.read_csv(HERE/"summary.csv").set_index("group")
    a=pd.read_csv(HERE/"annual.csv")
    b=pd.read_csv(HERE/"selection.csv").set_index("group").loc[s.index]
    with PdfPages(DEST/(HOME+".pdf"),metadata={"Title":"A 股已选对冲规则的收益归因与选样风险","Author":"Options hedge study"}) as pdf:
        for func,args in ((cash_page,(s,)),(trades_page,(s,)),(year_page,(s,a)),(risk_page,(b,))):
            f=func(*args)
            if func==trades_page:
                f.savefig(DEST/(HOME+".png"),dpi=150,facecolor="white")
            pdf.savefig(f)
            plt.close(f)
        for no,(g,z) in enumerate(s.iterrows(),5):
            f=appendix(g,z,b.loc[g],a[a.group==g],no)
            pdf.savefig(f)
            plt.close(f)


if __name__=="__main__":
    main()
