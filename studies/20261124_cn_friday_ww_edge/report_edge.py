"""Render the low-turnover rule comparison, the annual tests and the 155-month appendix."""
from importlib import import_module
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
layout = import_module("20261124_cn_friday_limit_retry.report")


def table(fig, area, headers, values):
    ax = fig.add_axes(area)
    ax.axis("off")
    result = ax.table(cellText=values,colLabels=headers,bbox=[0,0,1,1],cellLoc="center")
    result.auto_set_font_size(False)
    result.set_fontsize(10)
    for (r,c),cell in result.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dfebeb" if r==0 else ("#eef5f3" if r%2 else "#f6f8f8"))


def start(monthly, annual, p):
    f=layout.page("补至最新 WW 带边，仍有两个起息年失守",
                  "低成交额 100 股，77,500 本。每月用相同的 500 本，各取本策略最差 25 本计算尾差。",1,18)
    bad = monthly.old_tail_gain<=0
    new_bad = monthly.edge_tail_gain<=0
    for x,num,caption in ((.08,f"{(bad&~new_bad).sum()} / {bad.sum()}","原失守月尾部转正"),
                          (.39,f"{(~bad&new_bad).sum()} / {(~bad).sum()}","原通过月新增尾部失守"),
                          (.69,f"{annual.edge_pass.sum()} / 13","年度均值和尾部双通过")):
        f.text(x,.766,num,fontsize=28,color=layout.TEAL if x==.08 else layout.RED,weight="bold")
        f.text(x,.72,caption,fontsize=11)
    f.text(.08,.647,"原来失守的六个月",fontsize=14,weight="bold")
    values=[[f"{r.issued//100}-{r.issued%100:02}",f"{r.old_tail_gain:+.3f}",f"{r.full_tail_gain:+.2f}",
             f"{r.edge_tail_gain:+.2f}",f"{r.edge_gain:+.2f}"] for r in monthly[bad].itertuples()]
    table(f,[.08,.362,.84,.255],["起息月","原规则尾差","全 Delta 尾差","带边尾差","带边平均净差"],values)
    f.text(.08,.323,"单位 bp，各差额均相对每日对冲。四个转正月的平均净 P&L 也同时通过。",color=layout.MUTED,fontsize=9.6)
    f.text(.08,.25,f"每本相对每日节费 {p.edge_saved:.2f} bp，占平均净改善 {p.edge_gain:.2f} bp 的 {p.edge_saved/p.edge_gain:.1%}。",fontsize=14,weight="bold")
    f.text(.08,.198,f"线性费税少付 {p.edge_saved_linear:.2f} bp，模型冲击少付 {p.edge_saved_impact:.2f} bp，每本合计约 {p.edge_saved*3:.2f} 万元。",fontsize=11)
    f.text(.08,.148,f"相比原规则，持仓损益 {p.stock_change:+.2f} bp、融资 {p.funding_change:+.2f} bp、节费变化 {p.savings_change:+.2f} bp。",fontsize=11)
    f.text(.08,.084,"2025 年包含 11 个已结清起息月。原规则 13/13 年通过，在逐年约束下继续保留。",color=layout.MUTED,fontsize=9.7)
    return f


def yearly(a, p, ticket, m):
    f=layout.page("逐年重排后，2014 和 2017 年尾部落后每日",
                  "完整年份用 6,000 本、各取最差 300 本；2025 年用 5,500 本、各取最差 275 本。单位 bp。",2,18)
    values=[[str(r.year),f"{r.old_tail_gain:+.2f}",f"{r.full_tail_gain:+.2f}",f"{r.edge_tail_gain:+.2f}",
             f"{r.edge_gain:+.2f}",f"{r.edge_saved:.2f}"] for r in a.itertuples()]
    table(f,[.08,.413,.84,.408],["起息年","原规则尾差","全 Delta 尾差","带边尾差","带边平均净差","带边节费"],values)
    t=ticket.set_index("date").loc[20240415]
    f.text(.08,.351,"300641 在 2024 年 4 月 15 日实际少买多少",fontsize=14,weight="bold")
    f.text(.08,.30,f"最新 Delta {t.delta_signal:.4f}，WW 半带宽 {t.half_width:.4f}，买入下边界 {t.lower_edge:.4f}。",fontsize=11)
    f.text(.08,.255,f"带边补买 {t.edge_order_shares/10000:.2f} 万股，比全 Delta 少买 {(t.full_shares-t.edge_shares)/10000:.2f} 万股。",fontsize=11)
    f.text(.08,.208,f"全样本 {m.blocked_fridays.sum():,} 次周五受阻，{m.catchup_fills.sum():,} 次随后买入，{m.no_shortfall.sum()} 次已无须补买，{m.expired.sum()} 次到期。",fontsize=10.6)
    f.text(.08,.143,f"相比全 Delta，补至带边平均净 P&L 增加 {p.edge_gain-p.full_gain:.2f} bp，额外节费 {p.edge_saved-p.full_saved:.3f} bp。",fontsize=11)
    f.text(.08,.084,"涨停与可买按原回测报价和涨跌停标记判断。两种补仓方式均由已观察到的案例提出。",color=layout.MUTED,fontsize=9.6)
    return f


if __name__=="__main__":
    monthly=pd.read_csv(HERE/"monthly.csv")
    annual=pd.read_csv(HERE/"annual.csv")
    p=pd.read_csv(HERE/"pooled.csv").iloc[0]
    ticket=pd.read_csv(HERE/"ticket_300641.csv")
    appendix=monthly.rename(columns={"edge_gain":"retry_gain","edge_tail_gain":"retry_tail_gain"})
    with PdfPages(layout.OUT/"18_friday_ww_edge.pdf",metadata={"Title":"周五涨停后补至最新 WW 下边界"}) as pdf:
        for fig in (start(monthly,annual,p),yearly(annual,p,ticket,monthly),layout.appendix(appendix,18,"补至带边后")):
            pdf.savefig(fig)
            plt.close(fig)
