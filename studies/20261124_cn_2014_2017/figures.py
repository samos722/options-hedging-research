"""Render the two matched cohorts without changing either hedge."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("layout12",HERE.parent/"20261124_cn_winner_attribution/publish.py")
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
plt=v.plt
DEST=HERE.parents[1]/"deliverables"
STEM="13_cn_2014_2017"
YEARS=(2014,2017)
groups=list(v.NAMES)
colors=[v.TEAL,v.GOLD]


def absolute(a):
    f=v.page("2014 起息的十类组合都明显少亏；2017 优势大幅收窄",
             "圆点是每日对冲，菱形是该组合 10 号入选规则。横轴为每本的绝对平均净 P&L，以期权组合名义的 bp 表示。",1)
    f.text(.085,.798,"●  每日对冲",color=v.MUTED)
    f.text(.20,.798,"◆  入选规则",color=v.TEAL)
    for j,y in enumerate(YEARS):
        ax=f.add_axes([.16+.465*j,.21,.264,.51])
        vals=a.xs(y,level="year").loc[groups]
        d=vals.daily_mean_cny/(300*vals.names)
        s=vals.chosen_mean_cny/(300*vals.names)
        pos=np.arange(len(vals))
        ax.hlines(pos,d,s,color="#91AAA9",lw=2.5)
        ax.scatter(d,pos,color=v.MUTED,s=22,zorder=3)
        ax.scatter(s,pos,color=v.TEAL,s=27,marker="D",zorder=4)
        ax.set_yticks(pos,[v.NAMES[g] for g in groups] if j==0 else [""]*len(groups))
        ax.set_ylim(9.6,-.6);ax.axvline(0,color=v.INK,lw=.7)
        ax.set_title(f"{y} 年起息",loc="left",fontsize=14,weight="bold")
        ax.set_xlabel("绝对净 P&L（bp）");v.tidy(ax)
        for k,g in enumerate(groups):
            ax.text(1.04,k,f"{vals.loc[g,'gain']:+.1f}",va="center",transform=ax.get_yaxis_transform(),fontsize=10,color=v.INK)
        ax.text(1.03,1.03,"净增 bp",transform=ax.transAxes,fontsize=9)
    v.note(f,.125,"两个横轴按各年绝对损益范围分别标度。右侧数字直接给出入选规则减每日；2017 年十类中九类小幅领先，高成交额落后 1.27 bp。")
    v.note(f,.071,"每类每年 12 个起息月 × 每月 500 本，每本含 50、60 或 100 份一年期模型看涨期权。每份名义 300 万元，两种规则的合约与费用相同。")
    return f


def months(y):
    return pd.period_range(f"{y}-01",periods=24,freq="M")


def monthly_values(c,g,y):
    sub=c[(c.group==g)&(c.year==y)].copy()
    sub.index=pd.PeriodIndex(sub.realized_month.astype(str),freq="M")
    return sub.gain.reindex(months(y),fill_value=0).to_numpy()


def timeline(a,c):
    f=v.page("低成交额的差距集中在第二年的 7–9 月",
             "上图是市场收盘价格指数，下图是已实现的每月净增。每根柱用当年全部 6,000 本作分母，可直接加回该批账的平均改善。",2)
    root=HERE.parents[1]
    index=pd.read_csv(root/"data/prices/sh000300.csv",parse_dates=["date"]).set_index("date").close
    index=index.groupby(index.index.to_period("M")).last()
    for j,y in enumerate(YEARS):
        period=months(y);xp=np.arange(24);left=.09+j*.48
        ax=f.add_axes([left,.535,.392,.212])
        ax.set_title(f"{y} 年起息的 12 批账",fontsize=14,loc="left",weight="bold")
        ax.plot(xp,100*index.loc[period].to_numpy()/index.loc[period[0]-1],color=v.BLUE,lw=2)
        ax.set_ylim(58,240);ax.axhline(100,color=v.MUTED,lw=.6)
        ax.set_ylabel("沪深 300 指数\n起息年上月末＝100",fontsize=9)
        ax.tick_params(labelbottom=False);v.tidy(ax,"y")
        bx=f.add_axes([left,.245,.392,.221])
        val=monthly_values(c,"small",y)
        bx.bar(xp,val,color=np.where(val>=0,v.TEAL,v.RED),width=.74)
        bx.axhline(0,color=v.INK,lw=.8);bx.set_ylim(-42,95);bx.set_ylabel("比每日多赚（bp）",fontsize=9)
        v.tidy(bx,"y")
        ticks=[0,3,6,9,12,15,18,21]
        bx.set_xticks(ticks,[period[k].strftime("%y/%m") for k in ticks],fontsize=9)
        for plot in (ax,bx):
            plot.axvspan(17.5,20.5,color=v.GOLD,alpha=.17,zorder=0)
            plot.set_xlim(-.6,23.6)
        bx.text(19,87,f"季度净增 {val[18:21].sum():+.1f}",ha="center",fontsize=9,color=v.INK)
    v.note(f,.156,"金色区间是次年 7–9 月。2015 年这三个月贡献 +212.83 bp，同位置的 2018 年只有 +8.00 bp。",v.INK)
    v.note(f,.102,"两边都扣除该季度的实际贡献，两批账的净增变为 +33.76 和 +12.77 bp。图中展示两个主日历年；少量延期结清的现金仍计入全期。")
    v.note(f,.052,"2015 年 3–5 月沪深 300 上涨 35.49%，这批账反而落后每日 57.15 bp；7–9 月指数下跌 28.39%。指数为背景参照。")
    return f


def mechanism(a,c):
    f=v.page("为什么同样的调仓方式会产生不同结果？",
             "低成交额 100 股。每日已经减仓、现行仍持有的股票，上涨记正贡献；每日已经加仓、现行少持有的股票，下跌记正贡献。",3)
    both=a.loc["small"]
    ax=f.add_axes([.18,.39,.35,.37]);ys=np.arange(3)
    for j,y in enumerate(YEARS):
        row=both.loc[y]
        vals=[row.sell_bp,row.buy_bp,row.gap_bp]
        bars=ax.barh(ys+(j-.5)*.32,vals,.3,color=colors[j],label=str(y)+" 起息")
        ax.bar_label(bars,fmt="%+.0f",padding=3,fontsize=9)
    ax.set_yticks(ys,["推迟每日卖出","推迟每日买入","上次成交后的仓差"])
    ax.invert_yaxis();ax.set_xlim(-690,860);ax.set_xlabel("对股票持仓收益的贡献（bp）")
    ax.axvline(0,lw=.8,color=v.INK);v.tidy(ax);ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),frameon=False,ncols=2)
    columns=[("推迟卖出后的股票收益","post_sell_bp"),("推迟买入后的股票收益","post_buy_bp"),
             ("股票持仓贡献","holding"),("交易节费","saved"),("融资差","finance"),("净增合计","gain")]
    rows=[[name]+[f"{both.loc[y,col]:+.2f}" for y in YEARS] for name,col in columns]
    v.table(f.add_axes([.595,.385,.345,.37]),["单位 bp","2014","2017"],rows,[.55,.225,.225])
    v.note(f,.292,"表中前两行是按当时偏离名义加权的下一报价步股票收益。其余行为整本账贡献，两种单位口径不同。")
    v.note(f,.221,"2014 批次中，多留股票的后续涨幅大于少持股票的后续涨幅；2017 批次两侧股票都下跌，继续持股的亏损抵掉少持股的收益。",v.INK)
    v.note(f,.157,"2015 年 7–9 月两侧同时有利，推迟卖出 +82.22、推迟买入 +105.23、已有仓差 +22.57 bp。该季股票合计 +210.02 bp。")
    v.note(f,.097,"其中 +145.81 bp 落在相邻报价至少一端有涨跌停标记的区间，跨过缺报价日 +11.53，其余连续报价 +52.69 bp。")
    v.note(f,.051,"事件标记沿用原数据库，可能漏标。该分类描述收益出现在哪里，不能单独确定涨跌停制度或某项政策造成了收益。")
    return f


def concentration(a,c,d):
    f=v.page("十类共同经历了同一段行情","左图将两个起息年的净增差距，拆成次年 7–9 月与其余时间；右表只比较两年都入过该组合的股票。",4)
    ax=f.add_axes([.17,.24,.39,.53]);p=np.arange(len(groups))
    q=c[(c.realized_month//100==c.year+1)&(c.realized_month%100).between(7,9)].pivot(index=["group","realized_month"],columns="year",values="gain")
    qs=q.groupby(level=0).sum()
    event=(qs[2014]-qs[2017]).loc[groups]
    delta=d.loc[groups,"delta_gain"]
    ax.barh(p,event,color=v.TEAL,height=.53,label="次年 7–9 月的差额")
    ax.scatter(delta,p,color=v.INK,marker="D",s=24,label="全年完整差额",zorder=3)
    ax.hlines(p,np.minimum(event,delta),np.maximum(event,delta),color=v.GOLD,lw=3)
    ax.set_yticks(p,[v.NAMES[g] for g in groups]);ax.invert_yaxis();v.tidy(ax);ax.set_xlabel("2014 起息减 2017 起息（bp）")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.015),ncols=2,frameon=False,fontsize=9)
    rows=[[v.NAMES[g],int(d.loc[g,"common_names"]),f"{d.loc[g,'matched_2014']:+.1f}",f"{d.loc[g,'matched_2017']:+.1f}"] for g in groups]
    v.table(f.add_axes([.604,.238,.348,.54]),["同权重股票","只数","2014 持仓 bp","2017 持仓 bp"],rows,[.32,.13,.27,.28])
    v.note(f,.155,"共同股票按两年较小的原权重归一化。低成交额有 302 只共同股票，重加权后两年纯持仓收益为 +226.34、−4.80 bp。",v.INK)
    v.note(f,.10,"低成交额同敞口若跟随沪深 300，纯持仓贡献为 +52.80、−10.39 bp；改用中证 500 为 +62.71、−29.01 bp。对照假定一比一指数敞口。")
    v.note(f,.052,"归因来自深市存续股回测。两个起息年由读图后指定，季度窗口也按事后月账定位；十类组合股票及行情有重叠。")
    return f


def appendix(g,a,c,issued,no):
    b=a.loc[g]
    f=v.page(v.NAMES[g]+"  ·  入选规则与每日对冲",v.RULE[g]+"。两边使用同一批账，年度尾部各自取最差 300 本。",no)
    ax=f.add_axes([.09,.39,.42,.36])
    for j,y in enumerate(YEARS):
        subs=issued[(issued.group==g)&(issued.issued//100==y)].sort_values("issued")
        ax.plot(np.arange(1,13),subs.gain,color=colors[j],lw=2,marker="o",ms=3,label=str(y)+" 年起息")
    ax.axhline(0,lw=.7,color=v.INK);ax.legend(ncols=2,frameon=False,loc="lower left",bbox_to_anchor=(0,1.01))
    ax.set_xticks(np.arange(1,13));ax.set_xlabel("起息月份，每点 500 本");ax.set_ylabel("一年期账比每日多赚（bp）")
    v.tidy(ax,"y")
    rows=[]
    for y in YEARS:
        for name,tag in (("每日对冲","daily"),("入选规则","chosen")):
            z=b.loc[y];rows.append([str(y)+" "+name,f"{z[tag+'_mean_cny']/1e4:,.1f}",f"{z[tag+'_tail_cny']/1e4:,.1f}"])
    v.table(f.add_axes([.565,.536,.375,.223]),["策略","平均净 P&L（万元）","尾部（万元）"],rows,[.35,.35,.30])
    cols=[("相对每日净增","gain"),("其中节费","saved"),("相对每日尾差","tail_gain_bp")]
    v.table(f.add_axes([.565,.345,.375,.14]),["单位 bp","2014","2017"],[[k]+[f"{b.loc[y,col]:+.2f}" for y in YEARS] for k,col in cols],[.46,.27,.27])
    for j,y in enumerate(YEARS):
        z=b.loc[y]
        v.note(f,.265-.056*j,f"{y} 年股票持仓 {z.holding:+.2f} bp ＝ 推迟卖出 {z.sell_bp:+.2f} ＋ 推迟买入 {z.buy_bp:+.2f} ＋ 上次成交后的仓差 {z.gap_bp:+.2f}。",v.INK)
    q=[monthly_values(c,g,y)[18:21].sum() for y in YEARS]
    v.note(f,.137,f"次年 7–9 月对全年净增贡献分别为 {q[0]:+.2f} 和 {q[1]:+.2f} bp。去掉这三个月的已实现现金差，两年剩余 {b.loc[2014,'gain']-q[0]:+.2f} 和 {b.loc[2017,'gain']-q[1]:+.2f} bp。")
    v.note(f,.076,"删月保持原持仓路径与全年本数，仅用于衡量月份集中度。绝对盈亏含卖出期权、对冲、融资与原交易费用。")
    return f


def main():
    a=pd.read_csv(HERE/"annual.csv").set_index(["group","year"])
    c=pd.read_csv(HERE/"realized.csv")
    d=pd.read_csv(HERE/"difference.csv").set_index("group")
    cohort=pd.read_csv(HERE/"issuance.csv")
    with v.PdfPages(DEST/(STEM+".pdf"),metadata={"Title":"两批 A 股期权账的对冲损益差异"}) as pdf:
        for fn,args in ((absolute,(a,)),(timeline,(a,c)),(mechanism,(a,c)),(concentration,(a,c,d))):
            f=fn(*args)
            if fn in (timeline,mechanism):
                suffix="timeline" if fn==timeline else "trades"
                f.savefig(DEST/(STEM+"_"+suffix+".png"),dpi=150,facecolor="white")
            pdf.savefig(f);plt.close(f)
        for page_no,g in enumerate(groups,5):
            f=appendix(g,a,c,cohort,page_no);pdf.savefig(f);plt.close(f)


if __name__=="__main__":
    main()
