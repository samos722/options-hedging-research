"""Render the 30 paired stock-only frequencies from the corrected round-29 table."""

from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = HERE.parent / "20261125_cn_random100_grid/grid_summary.csv"
INK, MUTED, TEAL, RUST = "#172f38", "#4c606a", "#006e64", "#a14c2c"
PALE, GRIDLINE = "#e4f3ee", "#d9e1e4"
PAGE = (11.69,8.27)
METRICS = ["net","fee","paired_es","dual_years"]


def source():
    data = pd.read_csv(GRID).query("etf == 0").set_index(["period","ww"]).sort_index()
    expected = pd.MultiIndex.from_product([range(1,31), [0,1]],names=data.index.names)
    pd.testing.assert_index_equal(data.index,expected)
    assert (data[["etf_gross","etf_funding","etf_linear_paid","etf_impact_paid"]]==0).all().all()
    assert list(data[data.dual_years.eq(13)].index)==[(14,1),(15,1)]
    return data


def signed(number):
    if abs(number)<.005:
        return "0.00"
    return f"{number:+.2f}".replace("-","−")


def format_table(data):
    table=pd.DataFrame(index=range(1,31))
    table.index.name="错峰周期（本股有效报价日）"
    for ww,label in ((0,"不查周末"),(1,"周末查WW")):
        sub=data.xs(ww,level="ww")
        for metric,title in zip(METRICS,["平均净增_bp","净节费_bp","配对尾均_bp","双过年数_共13年"]):
            table[f"{label}_{title}"]=sub[metric]
    gain=data.xs(1,level="ww")[METRICS]-data.xs(0,level="ww")[METRICS]
    for key,name in (("net","加查增加的平均净损益_bp"),("paired_es","加查提高的配对尾均_bp")):
        table[name]=gain[key]
    return table


def header(fig,title,sub):
    fig.text(.065,.935,title,fontsize=23,weight="bold",color=INK,va="top")
    fig.text(.066,.872,sub,fontsize=11,color=MUTED,va="top")


def chart(data):
    fig=plt.figure(figsize=PAGE,facecolor="white")
    header(fig,"随机 100：错峰多久，周末要不要加查 WW？",
           "纯股票对冲  ·  25 号修正数据  ·  相同的 77,000 本账  ·  基准为每日逐股 Delta")
    handles=[Line2D([],[],color=TEAL,marker="o",lw=2.2,ms=4,label="周末加查 WW"),
             Line2D([],[],color=RUST,marker="s",ls="--",lw=1.8,ms=4,label="不额外查周末"),
             Line2D([],[],color=TEAL,marker="o",ls="none",mfc="white",mew=2,ms=8,label="13 个起息年全部达标")]
    fig.legend(handles=handles,ncol=3,frameon=False,loc="upper left",bbox_to_anchor=(.060,.825),
               borderaxespad=0,columnspacing=2.4,handlelength=3,fontsize=10)
    axes=[fig.add_axes((.105,.492,.833,.220)),fig.add_axes((.105,.175,.833,.220))]
    for ax,metric,title,limits,ticks in zip(axes,["net","paired_es"],
            ["平均每本净增（bp）","同账差额最差 5% 的均值（bp，越接近零，亏差越小）"],
            [(-5,86),(-280,14)],[[0,20,40,60,80],[-250,-200,-150,-100,-50,0]]):
        ax.axvspan(13.65,15.35,color=PALE,zorder=0)
        for w,color,style,marker in ((0,RUST,"--","s"),(1,TEAL,"-","o")):
            x=data.xs(w,level="ww")
            ax.plot(x.index,x[metric],ls=style,color=color,marker=marker,ms=3.4,lw=1.9)
            ok=x[x.dual_years.eq(13)]
            ax.scatter(ok.index,ok[metric],s=59,facecolor="white",edgecolor=color,lw=1.9,zorder=5)
        ax.set(xlim=(.7,30.3),ylim=limits,yticks=ticks,xticks=[1,5,10,15,20,25,30])
        ax.set_title(title,loc="left",fontsize=12.3,color=INK,weight="bold",pad=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color(GRIDLINE)
        ax.grid(axis="y",color=GRIDLINE,linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.8,color=GRIDLINE,labelcolor=MUTED,labelsize=9)
    axes[-1].set_xlabel("每只股票的错峰周期（有效报价日）",labelpad=7,color=INK)
    fig.text(.065,.063,"14 日与 15 日加查 WW 通过全部年度门槛。15 日加查后，平均净增提高 14.74 bp，配对尾均改善 86.65 bp。",
             fontsize=11,color=INK,weight="bold")
    fig.text(.065,.030,"整本名义 3 亿元，1 bp 为 3 万元。周末仅对未轮到的股票加查，越界调至最近带边。",fontsize=9,color=MUTED)
    return fig


def table_page(table):
    fig=plt.figure(figsize=PAGE,facecolor="white")
    ax=fig.add_axes([0,0,1,1]); ax.set_axis_off(); ax.set(xlim=(0,1),ylim=(0,1))
    header(fig,"1–30 日纯股票错峰对照","每行的两种规则使用相同周期、股票和账本。净增、节费、尾均均按整本 bp／本列示。")
    x0,x1=.065,.944
    widths=np.array([.063,.093,.082,.10,.08,.093,.082,.10,.08,.11,.117])
    edges=x0+(x1-x0)*np.r_[0,np.cumsum(widths/widths.sum())]
    def rect(x,y,w,h,color):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor="none"))
    def middle(i,j):
        return (edges[i]+edges[j])/2
    for i,j,label,col in ((0,1,"周期",INK),(1,5,"不额外查周末",RUST),(5,9,"周末加查 WW",TEAL),
                           (9,11,"加查减去不查",INK)):
        rect(edges[i],.791,edges[j]-edges[i],.037,col)
        ax.text(middle(i,j),.810,label,color="white",size=10,weight="bold",va="center",ha="center")
    h=.02155
    headers=["报价日","净增","节费","尾均","达标年","净增","节费","尾均","达标年","净增差","尾均差"]
    rect(x0,.761,x1-x0,.030,"#e9eeee")
    for i,title in enumerate(headers):
        ax.text(middle(i,i+1),.776,title,color=INK,size=9,ha="center",va="center")
    for j,(period,row) in enumerate(table.iterrows()):
        y=.761-(j+1)*h
        highlight=int(row.iloc[7])==13
        if highlight or j%2==1:
            rect(x0,y,x1-x0,h,PALE if highlight else "#f5f7f7")
        vals=[str(period)]+[f"{int(v)}/13" if k in (3,7) else signed(v) for k,v in enumerate(row)]
        for i,val in enumerate(vals):
            ax.text(middle(i,i+1),y+h/2,val,ha="center",va="center",size=8.5,
                    weight="bold" if highlight and i in (0,5,7,8) else "normal",
                    color=TEAL if highlight and i in (0,5,7,8) else INK)
    for col in (1,5,9):
        ax.plot([edges[col]]*2,[.761-30*h,.791],color="#c6d2d4",lw=.65)
    fig.text(x0,.073,"达标年：当年平均净损益至少持平每日，且候选与每日各自最差 5% 账本的平均净损益由候选严格领先。",fontsize=9,color=INK)
    fig.text(x0,.043,"尾均：相同账本中，候选减每日的差额最差 5% 的均值。1 日两种操作均等同每日，严格领先年数为零。差额用未取整值计算。",fontsize=9,color=MUTED)
    return fig


def main():
    fonts=font_manager.get_font_names()
    family=next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts)
    mpl.rcParams.update({"font.family":family,"font.size":10,"axes.unicode_minus":False,"pdf.fonttype":42,
                         "pdf.compression":7,"savefig.facecolor":"white"})
    data=source()
    table=format_table(data)
    table.to_csv(HERE/"frequency_table.csv",encoding="utf-8-sig",float_format="%.8f",lineterminator="\n")
    graph=chart(data)
    graph.savefig(HERE/"frequency.png",dpi=155)
    path=ROOT/"deliverables/31_cn_random100_frequency.pdf"
    with PdfPages(path,metadata={"Title":"随机 100：错峰周期与周末 WW 的对比","Author":"Options Hedge Study",
                                "CreationDate":None,"ModDate":None}) as pdf:
        pdf.savefig(graph)
        page=table_page(table)
        pdf.savefig(page)
        plt.close(page)
    plt.close(graph)


if __name__=="__main__":
    main()
