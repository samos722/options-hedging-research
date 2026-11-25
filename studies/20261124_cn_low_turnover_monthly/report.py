"""Render the trader readout, both position charts and the full 155-month appendix."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "deliverables"
TEAL, NAVY, RED, MUTED, GRID = "#007b77", "#233955", "#ae4932", "#4b6070", "#d6e0e4"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
else:
    mpl.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
mpl.rcParams.update({"pdf.fonttype":42, "font.size":10, "text.color":NAVY, "axes.labelcolor":NAVY,
                     "xtick.color":MUTED, "ytick.color":MUTED, "axes.unicode_minus":False})


def page(title, sub, num):
    f = plt.figure(figsize=(10.4,8.0), facecolor="white")
    f.text(.076,.951,title,fontsize=22,weight="bold",va="top")
    f.text(.077,.892,sub,fontsize=10.4,color=MUTED,va="top")
    f.text(.076,.029,"A 股个股期权模拟账   /   低成交额 100 股   /   研究 16",color=MUTED,fontsize=8.5)
    f.text(.94,.029,f"{num} / 6",ha="right",fontsize=8.5,color=MUTED)
    return f


def grid(ax):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.grid(axis="y",color=GRID,linewidth=.7)
    ax.set_axisbelow(True)
    ax.margins(x=0)


def overview(table):
    f = page("155 个起息月里，6 个月尾部落后", "固定 15 号低成交额周末两倍 WW 条带；每月与每日对冲比较同一批 500 本，沿用原费率。",1)
    for x,n,label in [(.08,f"{table.mean_loss.sum()} / 155","平均净 P&L 落后"),(.38,f"{table.tail_loss.sum()} / 155","最差 25 本均值落后"),(.69,f"{table.pass_both.sum()} / 155","均值、尾部同时通过")]:
        f.text(x,.780,n,fontsize=29,weight="bold",color=TEAL if x!=.38 else RED)
        f.text(x,.735,label,fontsize=11)
    f.text(.08,.665,"全部未通过月份",fontsize=14,weight="bold")
    fail = table.loc[~table.pass_both]
    names = ["起息月","每日尾部","条带尾部","尾部差","全批平均差","全批节费"]
    vals = [[f"{int(r.issued)//100}-{int(r.issued)%100:02}",f"{r.daily_tail:+.2f}",f"{r.rule_tail:+.2f}",
             f"{r.tail_gain:+.3f}",f"{r.mean_gain:+.2f}",f"{r.saved:+.2f}"] for r in fail.itertuples()]
    ax = f.add_axes([.076,.378,.86,.25])
    ax.axis("off")
    cell = ax.table(cellText=vals,colLabels=names,loc="center",bbox=[0,0,1,1],cellLoc="center")
    cell.auto_set_font_size(False)
    cell.set_fontsize(10)
    for (r,c), box in cell.get_celld().items():
        box.set_linewidth(.55)
        box.set_edgecolor("white")
        box.set_facecolor("#e2e9ec" if r==0 else ("#faf0eb" if vals[r-1][0]=="2023-08" else "#f5f8f8"))
        if c==3 and r>0:
            box.get_text().set_color(RED)
    f.text(.08,.34,"单位为 bp；差额均为条带减每日。2018-05 按未舍入数计输。",fontsize=9.4,color=MUTED)
    f.text(.08,.279,"2023-08 同时是均值与尾部最弱的起息月",fontsize=15,weight="bold")
    f.text(.08,.232,"全批 500 本平均少亏 2.14 bp，其中省费 17.90 bp，股票持仓与融资合计损失 15.77 bp。", fontsize=10.8)
    f.text(.08,.189,"固定条带最差 25 本，持仓 −65.21、融资 −1.21、节费 +17.95，同账净差 −48.47 bp。",fontsize=10.8)
    f.text(.08,.148,"两边各自最差 25 本有 17 本重合。换回每日自身最差 25 本，尾差回升 9.06 bp 至 −39.41 bp。",fontsize=10.8)
    f.text(.08,.081,"全期 13 个起息年均过年度双门槛。年度尾部将全年所有账重新排序；一个亏差月可与年度通过并存。",fontsize=9.6,color=MUTED)
    return f


def cohort_chart(d):
    f = page("2023-08 起息批次：压力出现在持有期内", "固定条带最差 25 本，用完全相同的股票和权重重放每日对冲。浅橙色为持仓差额最差的实际月份。",2)
    axes = f.subplots(3,1,sharex=True)
    f.subplots_adjust(left=.105,right=.92,top=.806,bottom=.17,hspace=.46)
    dates = d.date
    for ax in axes:
        grid(ax)
        ax.axvspan(pd.Timestamp("2024-04-01"),pd.Timestamp("2024-04-30"),color="#f9e5d9",alpha=.75)
    for ax, lines, unit in [
        (axes[0],[("basket","尾部账标的组合",TEAL),("csi300","沪深 300",NAVY)],"起息 = 100"),
        (axes[1],[("rule_stock_pct","周末条带",TEAL),("daily_stock_pct","每日对冲",NAVY)],"初始名义的 %"),
        (axes[2],[("cum_holding","累计股票持仓损益差",RED),("cum_net","累计净 P&L 差",TEAL)],"bp")]:
        for col,label,color in lines:
            ax.plot(dates,d[col],label=label,color=color,lw=1.65)
        ax.set_ylabel(unit)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False,borderpad=0,fontsize=9)
    axes[1].fill_between(dates,d.rule_stock_pct,d.daily_stock_pct,color=TEAL,alpha=.13)
    axes[2].axhline(0,color=MUTED,lw=.65)
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    f.text(.105,.092,"持仓为成交后股票市值 ÷ 初始名义；停牌沿用最近报价。最下图是同 25 本的差额，期末为 −48.47 bp。",fontsize=9.1,color=MUTED)
    return f


def single_chart(stock):
    f = page("周五未买成，遇到连续上涨：300641 的两套持仓", "2024 年 4 月实际行情；每条线对应一笔 300 万元名义卖出看涨期权的股票对冲。",3)
    axes = f.subplots(2,1,sharex=True)
    f.subplots_adjust(left=.10,right=.92,top=.79,bottom=.34,hspace=.35)
    for ax in axes:
        grid(ax)
        ax.axvspan(pd.Timestamp("2024-04-12"),pd.Timestamp("2024-04-19"),color="#f9e5d9",alpha=.7)
    axes[0].plot(stock.date,stock.price,color=NAVY,lw=1.7,marker="o",ms=3.6)
    axes[0].set_ylabel("收盘价（元）")
    axes[1].step(stock.date,stock.daily_shares/10000,where="post",label="每日对冲",color=NAVY,lw=1.8)
    axes[1].step(stock.date,stock.rule_shares/10000,where="post",label="周末条带",color=TEAL,lw=2.2)
    axes[1].set_ylabel("收盘后持股（万股）")
    axes[1].legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False,borderpad=0)
    axes[1].set_xticks(pd.to_datetime(["2024-04-01","2024-04-08","2024-04-12","2024-04-17","2024-04-19","2024-04-26","2024-04-30"]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    f.text(.08,.245,"4 月 12 日周五涨停，回测限制买入。15 日周一，每日对冲补买 22.65 万股；条带要等到周五再检查。",fontsize=10.6)
    f.text(.08,.198,"17 日收盘，每日持 51.89 万股，条带持 18.57 万股。次日从 10.60 涨到 12.13 元，条带少赚约 51.0 万元。",fontsize=10.6)
    f.text(.08,.151,"19 日周五条带补买 34.89 万股。此前少持的股票已经上涨，这段对冲收益无法补回。",fontsize=10.6)
    f.text(.08,.094,"此股出现在 25/25 本尾部账、209/500 本全批账中。4 月它贡献 −53.06 bp，其他股票合计 +14.41 bp。",fontsize=9.5,color=MUTED)
    return f


def april_correlation(path):
    f = page("2024 年 4 月，300641 和其余持仓涨跌不同步",
             "2023-08 起息，固定原条带最差 25 本。每本剔除 300641 后，其余 99 股按起息份额汇总。",4)
    dates = path.date
    stock_ret = path.stock_index.pct_change().iloc[1:]*100
    rest_ret = path.rest_index.pct_change().iloc[1:]*100
    ax = f.add_axes([.095,.52,.368,.255])
    grid(ax)
    ax.plot(dates,path.stock_index,color=RED,lw=2,label="300641")
    ax.plot(dates,path.rest_index,color=TEAL,lw=1.9,label="其余持仓")
    ax.set_yscale("log")
    ax.set_yticks([90,100,150,250,450],["90","100","150","250","450"])
    ax.minorticks_off()
    ax.set_title("两边标的价格（3 月末 = 100，对数轴）",loc="left",fontsize=11,pad=12)
    ax.legend(loc="upper left",frameon=False,fontsize=8.8)
    scatter = f.add_axes([.574,.52,.34,.255])
    grid(scatter)
    scatter.axhline(0,color=GRID,lw=.8)
    scatter.axvline(0,color=GRID,lw=.8)
    scatter.scatter(rest_ret,stock_ret,color=NAVY,s=27,alpha=.65)
    focus = np.flatnonzero(dates.iloc[1:].eq(pd.Timestamp("2024-04-18"))).item()
    x,y=rest_ret.iloc[focus],stock_ret.iloc[focus]
    scatter.scatter([x],[y],s=48,color=RED)
    scatter.annotate("4/18",(x,y),xytext=(5,5),textcoords="offset points",fontsize=8,color=RED)
    scatter.margins(.12)
    scatter.set_title(f"每日涨跌的相关系数 {stock_ret.corr(rest_ret):+.2f}（20 天）",loc="left",fontsize=11,pad=12)
    scatter.set_xlabel("其余持仓日收益（%）",fontsize=9)
    scatter.set_ylabel("300641 日收益（%）",fontsize=9)
    pnl = f.add_axes([.095,.17,.72,.222])
    grid(pnl)
    pnl.axhline(0,color=GRID,lw=.8)
    for col,label,color,ls in [("stock_cash_bp","300641",RED,"-"),("rest_cash_bp","其余股票",TEAL,"-"),
                               ("total_cash_bp","合计",NAVY,"--")]:
        cum=path[col].cumsum()
        pnl.plot(dates,cum,color=color,ls=ls,lw=1.9)
        pnl.annotate(f"{label} {cum.iloc[-1]:+.2f}",(dates.iloc[-1],cum.iloc[-1]),xytext=(6,0),
                     va="center",textcoords="offset points",color=color,fontsize=9,annotation_clip=False)
    pnl.set_title("累计股票持仓损益差（条带减每日，bp）",loc="left",fontsize=11,pad=9)
    for a in (ax,pnl):
        a.set_xticks(pd.to_datetime(["2024-04-01","2024-04-08","2024-04-15","2024-04-22","2024-04-30"]))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    f.text(.095,.085,"300641 出现在全部 25 本尾部账中。其他股票合计挽回 14.41 bp；下图只计股票价格变动的贡献。",fontsize=9.8,color=MUTED)
    return f


def cohort_correlations(months, stats):
    f = page("起息前股票越同步，尾部就越容易失守吗？",
             "每个点是一个起息月。先用前 60 个交易日计算每本的平均股票两两相关，再对同月 500 本取平均。",5)
    ax = f.add_axes([.10,.525,.815,.275])
    grid(ax)
    failed = months.tail_gain<0
    ax.axhline(0,color=NAVY,lw=.9)
    ax.scatter(months.rho[~failed],months.tail_gain[~failed],s=20,color="#669598",alpha=.62)
    ax.scatter(months.rho[failed],months.tail_gain[failed],s=40,color=RED,zorder=4,label="尾部落后每日")
    ax.set(xlabel="起息前平均两两相关系数",ylabel="月度尾差（bp）")
    ax.margins(x=.035)
    ax.set_title("155 个月的尾差分布，橙点为尾部落后每日的月份",loc="left",fontsize=12,pad=9)
    grouped = months.groupby("third",observed=True).tail_gain
    loss_counts = [(int((grouped.get_group(k)<0).sum()),len(grouped.get_group(k))) for k in ("low","middle","high")]
    detail = "、".join(f"{n}/{d}" for n,d in loss_counts)
    f.text(.10,.406,f"低、中、高相关的月份分别有 {detail} 个失守。低组 5 次均来自持有期重叠的 2023 年 5–9 月。",fontsize=10)
    comp = f.add_axes([.16,.184,.655,.11])
    comp.axvline(0,color=MUTED,lw=.9,ls="--")
    indexed = stats.set_index(["block_months","metric"])
    for y,metric in enumerate(["within_tail_bp","within_mean_bp"]):
        est=indexed.loc[(0,metric),"estimate"]
        ci=indexed.loc[(12,metric)]
        comp.plot([ci.low,ci.high],[y,y],color=TEAL,lw=3,solid_capstyle="round")
        comp.scatter(est,y,s=46,color=NAVY,zorder=4)
        comp.text(1.025,y,f"{est:+.2f}  [{ci.low:+.2f}, {ci.high:+.2f}]",transform=comp.get_yaxis_transform(),va="center",fontsize=9)
    comp.spines[["top","right","left"]].set_visible(False)
    comp.spines["bottom"].set_color(GRID)
    comp.set_ylim(-.45,1.45)
    comp.set_xlim(-2.7,2.8)
    comp.set_yticks([0,1],["尾差","均值差"])
    comp.tick_params(length=0)
    comp.set_xlabel("同月高相关组减低相关组（bp）",fontsize=9)
    f.text(.10,.325,"同一个月起息，高、低相关各取 160 本，各自最差 8 本算尾部",fontsize=11,weight="bold")
    f.text(.10,.083,"横线为连续 12 个起息月作一块的 95% 重抽区间。两段都跨过零；本样本无法确定差异方向。",fontsize=9.7,color=MUTED)
    return f


def appendix(table):
    f = page("附录   /   逐月看平均与尾部", "低成交额 100 股。每格上行为平均净 P&L 差，下行为各自最差 25 本的净 P&L 均值差，单位 bp。",6)
    ax = f.add_axes([.109,.151,.827,.664])
    ax.set_xlim(-.5,11.5)
    ax.set_ylim(12.5,-.5)
    ax.xaxis.tick_top()
    ax.set_xticks(range(12),[f"{j} 月" for j in range(1,13)])
    ax.set_yticks(range(13),[str(y) for y in range(2013,2026)])
    ax.tick_params(length=0,pad=5,labelsize=9.2)
    ax.spines[:].set_visible(False)
    for row in table.itertuples():
        y,m = divmod(int(row.issued),100)
        x,yi = m-1,y-2013
        ax.add_patch(Rectangle((x-.485,yi-.475),.97,.95,color="#f8dfd2" if not row.pass_both else "#eaf2f1",lw=0))
        for offset,val in [(-.18,row.mean_gain),(.18,row.tail_gain)]:
            label = f"{val:+.1f}" if abs(val)>=.1 else f"{val:+.3f}"
            ax.text(x,yi+offset,label,va="center",ha="center",fontsize=7.7,color=RED if val<0 else NAVY)
    ax.text(11,12,"—",ha="center",va="center",color=MUTED)
    f.text(.109,.085,"橙底为月度双门槛未过。2025 年已结清 11 个起息月、5,500 本，其余年份各 12 个月、6,000 本。",fontsize=9.6,color=MUTED)
    return f


if __name__ == "__main__":
    table = pd.read_csv(HERE/"monthly.csv")
    daily = pd.read_csv(HERE/"daily_path.csv",parse_dates=["date"])
    stock = pd.read_csv(HERE/"stock_path.csv",parse_dates=["date"])
    corr_path = pd.read_csv(HERE/"corr_april.csv",parse_dates=["date"])
    corr_months = pd.read_csv(HERE/"corr_months.csv")
    stats = pd.read_csv(HERE/"corr_associations.csv")
    pdf_path = OUT/"16_low_turnover_monthly.pdf"
    staging = pdf_path.with_suffix(".partial.pdf")
    with PdfPages(staging, metadata={"Title":"低成交额周末 WW 的 155 个起息月"}) as pdf:
        for fig,png in [(overview(table),None),(cohort_chart(daily),"16_low_turnover_worst_cohort"),
                        (single_chart(stock),"16_low_turnover_worst_stock"),
                        (april_correlation(corr_path),"16_stock_vs_rest"),
                        (cohort_correlations(corr_months,stats),"16_correlation_and_tail"),(appendix(table),None)]:
            pdf.savefig(fig)
            if png:
                fig.savefig(OUT/f"{png}.png",dpi=165)
            plt.close(fig)
    staging.replace(pdf_path)
