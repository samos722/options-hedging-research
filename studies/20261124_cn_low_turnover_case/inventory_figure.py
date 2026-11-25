"""Plot the actual hedge orders and mark holding P&L on the close when it accrued."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]/"deliverables"/"15_low_turnover_inventory.png"
INK,TEAL,RUST,GREY = "#193348","#00786D","#AF4937","#5F6D7A"


def draw():
    regular = Path("C:/Windows/Fonts/msyh.ttc")
    if regular.is_file():
        font_manager.fontManager.addfont(regular)
        font_manager.fontManager.addfont("C:/Windows/Fonts/msyhbd.ttc")
    plt.rcParams.update({"font.family":["Microsoft YaHei","sans-serif"],"font.size":9,"axes.unicode_minus":False})
    d = pd.read_csv(HERE/"inventory_path.csv")
    x = np.arange(len(d))
    labels = pd.to_datetime(d.date.astype(str)).dt.strftime("%m/%d")
    ix = dict(zip(d.date,x,strict=True))
    fig,axes = plt.subplots(3,1,figsize=(11.25,7.75),sharex=True,
                            gridspec_kw={"height_ratios":[1,1.12,1.06]})
    fig.subplots_adjust(top=.82,bottom=.16,left=.088,right=.97,hspace=.51)
    fig.text(.062,.942,"少卖的 1,600 股，第二天为何变成多持 4,100 股？",size=19,color=INK,weight="bold")
    stock_move = d.price.iloc[-1]/d.price.iloc[0]-1
    index_move = d.csi300.iloc[-1]/d.csi300.iloc[0]-1
    fig.text(.062,.899,f"单份 300 万元卖出 call  ·  2024 年 1 月 2–22 日  ·  300174 跌 {abs(stock_move):.2%}，沪深 300 跌 {abs(index_move):.2%}",size=10,color=GREY)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CCD8DC")
        ax.grid(axis="y",color="#E1E8E8",linewidth=.65)
        ax.tick_params(length=0,labelcolor=GREY,pad=5)
        ax.set_axisbelow(True)
        ax.set_xlim(-.32,len(x)-.56)
        for date in (20240105,20240112,20240119):
            ax.axvline(ix[date],color="#A4BFBB",ls=(0,(2,3)),lw=.9,zorder=0)
    def title(ax,text):
        ax.set_title(text,loc="left",fontweight="bold",color=INK,fontsize=11,pad=6)
    def legend(ax):
        ax.legend(loc="upper right",bbox_to_anchor=(1.005,1.29),frameon=False,ncols=2,handlelength=2,
                  columnspacing=1.4,fontsize=8.4,labelcolor=GREY)
    ax = axes[0]
    title(ax,"①  市场走势　｜　1 月 2 日收盘 = 100")
    ax.plot(x,d.price/d.price.iloc[0]*100,color=INK,lw=1.9,marker="o",ms=3,label="300174")
    ax.plot(x,d.csi300/d.csi300.iloc[0]*100,color="#8797A5",ls="--",lw=1.5,label="沪深 300")
    for date,offset in ((20240104,-12),(20240105,5),(20240108,-13)):
        j = ix[date]
        ax.annotate(f"{d.price.iloc[j]:.2f} 元",(j,d.price.iloc[j]/d.price.iloc[0]*100),
                    xytext=(2,offset),textcoords="offset points",fontsize=7.8,color=INK)
    ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
    legend(ax)
    ax = axes[1]
    title(ax,"②  两套收盘后持股　｜　万股")
    opened = d.daily_filled_shares.ne(0)|d.ww_filled_shares.ne(0)
    ax.step(x[opened],d.daily_filled_shares[opened]/1e4,where="post",lw=1.8,color="#9C633C",label="每日对冲")
    ax.step(x[opened],d.ww_filled_shares[opened]/1e4,where="post",lw=2.2,color=TEAL,label="周末条带")
    ax.scatter(x[opened],d.daily_filled_shares[opened]/1e4,s=9,color="#9C633C",zorder=4)
    fills = d.ww_order.ne(0)
    ax.scatter(x[fills],d.ww_filled_shares[fills]/1e4,s=25,color=TEAL,zorder=4)
    ax.set_ylim(9.28,11.20)
    ax.set_yticks([9.5,10,10.5,11])
    ax.text(ix[20240105]+.14,10.89,"周五卖 700 股",color=TEAL,fontsize=8.5)
    ax.text(ix[20240112]+.08,10.89,"带内，未动",color=TEAL,fontsize=8.5)
    legend(ax)
    ax = axes[2]
    title(ax,"③  前一收盘的仓差，在本日产生的股票价差　｜　元")
    ax.axhline(0,color="#6C7C83",lw=.75)
    ax.bar(x,d.holding_difference_cny,color=np.where(d.holding_difference_cny>=0,TEAL,RUST),width=.56,zorder=3)
    ax.set_ylim(-3800,3600)
    ax.set_yticks([-3000,0,3000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:,.0f}"))
    for date in (20240105,20240108):
        j = ix[date]
        amount = d.holding_difference_cny.iloc[j]
        ax.annotate(f"{amount:+,.0f}",(j,amount),xytext=(0,4 if amount>0 else -13),textcoords="offset points",
                    ha="center",fontsize=9,color=TEAL if amount>0 else RUST,weight="bold")
    ax.set_xticks(x,labels,fontsize=8)
    fig.text(.062,.085,"虚线为每周最后一个交易日。持股按模拟成交股数累加，1 月 3 日开仓；两套规则都使用上一次可见收盘的信号。",fontsize=9,color=INK)
    result = d.cumulative_cny.iloc[-1]
    fig.text(.062,.051,f"区间持仓价差累计 {result:+,.0f} 元。价差以原回测复权行情计，不含费用与融资。绿色为条带多赚，红色为条带多亏。",fontsize=9,color=GREY)
    fig.savefig(DEST,facecolor="white",dpi=170)
    plt.close(fig)
    return DEST
