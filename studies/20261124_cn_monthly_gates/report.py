"""Publish the portfolio-by-portfolio comparison and one monthly appendix per portfolio."""
from importlib import import_module
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
layout = import_module("20261124_cn_fee_objective.publish")
GROUPS = ["r50","r100","div","large","small","highvol","lowvol","ind_equip","ind_mat","ind_elec"]
RED = "#A24132"


def overview(v,choices):
    count = int((choices.both_perfect>0).sum())
    title = "十类组合均未找到 155 个起息月全过的固定规则" if count==0 else f"{count} 类组合有固定规则通过全部 155 个起息月和 13 年"
    v.start(title,
            "按原费率复核每类 543 个设置。十类的平均净 P&L 第一名均通过 13 个起息年，表中为它们逐月通过的次数。")
    v.txt(40,121,"组合",11,layout.MUTED)
    v.txt(150,121,"当前 P&L 规则",11,layout.MUTED)
    for x,t in [(355,"均值过"),(415,"尾部过"),(485,"双过")]:
        v.txt(x,121,t,11,layout.MUTED,right=True)
    v.txt(520,121,"保留年度门槛后月度双过最多者",10,layout.MUTED)
    v.txt(855,121,"双过月数",11,layout.MUTED,right=True)
    for i,g in enumerate(GROUPS):
        r=choices.loc[g]
        y=154+31*i
        v.txt(40,y,layout.NAMES[g],12,bold=True)
        v.txt(150,y,r.pnl_rule,11)
        for x,c in ((355,r.pnl_mean_months),(415,r.pnl_tail_months),(485,r.pnl_months)):
            v.txt(x,y,c,11,right=True)
        v.txt(520,y,r.best_rule,11)
        v.txt(855,y,f"{r.best_months}/155",12,layout.TEAL,bold=True,right=True)
        v.line(40,y+9,855,y+9)
    v.note(480,"每个起息月有 500 本一年期组合账。平均净 P&L 至少持平每日，双方各自最差 25 本的平均净 P&L 差须大于零。")
    v.note(503,"年度将全年 6,000 本重新排序后取最差 300 本。2025 年已有 11 个起息月、5,500 本，年度取最差 275 本。")
    v.note(526,"低成交额有两条规则同达 153 个月。通过数相同时列全期均值较高者。每日对冲自身的尾差为零。")
    v.note(549,"后附十页分组合结果。全部 5,430 个设置的通过数、全期收益、费用和最弱月余量见 all_rules.csv。")
    v.end()


def portfolio(v,g,r,group,detail):
    v.start(layout.NAMES[g]+"   /   月度双通过最多的固定规则",
            "各年均值及尾部均达标的规则内排名。表中展示 P&L 第一、月度通过最多及其余靠前规则。")
    sort=group[group.annual_pass==13].sort_values(["joint_pass","gain_bp","rule"],ascending=[False,False,True])
    labels=list(dict.fromkeys([r.pnl_rule,r.best_rule]+sort.rule.tolist()))[:5]
    for x,t in [(40,"固定规则"),(345,"全期平均净增 bp"),(450,"其中节费 bp"),(570,"最弱月均差"),(687,"最弱月尾差"),(850,"月度双过")]:
        v.txt(x,113,t,10,layout.MUTED,right=x!=40)
    for i,label in enumerate(labels):
        q=group[group.rule==label].iloc[0]
        y=135+20*i
        v.txt(40,y,label,10.5,bold=label==r.best_rule)
        for x,c in ((345,q.gain_bp),(450,q.saved_bp),(570,q.worst_month_mean_bp),(687,q.worst_month_tail_bp)):
            v.txt(x,y,f"{c:+.2f}",10,RED if c<0 else layout.INK,right=True)
        v.txt(850,y,f"{q.joint_pass}/155",10,right=True)
    v.txt(40,252,"逐月双门槛   /   "+r.best_rule,15,bold=True)
    for j in range(12):
        v.txt(124+j*64,276,f"{j+1} 月",10,layout.MUTED,right=True)
    chosen=detail[(detail.group==g)&(detail.rule==r.best_rule)].set_index("issued")
    for i,year in enumerate(range(2013,2026)):
        y=297+19*i
        v.txt(40,y,str(year),11)
        for j in range(12):
            m=year*100+j+1
            if m not in chosen.index:
                v.txt(124+j*64,y,"—",9,layout.MUTED,right=True)
                continue
            row=chosen.loc[m]
            v.rect(76+j*64,y-13,61,17,"#E7F1EF" if row.joint else "#F5DED4")
            v.txt(131+j*64,y,f"{row.tail_gain:+.1f}",9,layout.INK if row.joint else RED,right=True)
    v.note(563,"格内为尾差（bp），橙色为均值或尾部未通过，按未舍入数判定。逐月两项数值见 selected_months.csv。")
    v.end()


if __name__=="__main__":
    choices=pd.read_csv(HERE/"decisions.csv").set_index("group")
    summary=pd.read_csv(HERE/"all_rules.csv")
    details=pd.read_csv(HERE/"selected_months.csv")
    v=layout.Report(layout.DEST/"19_cn_monthly_gates.pdf","十类 A 股组合的 155 个起息月验收")
    overview(v,choices)
    for group in GROUPS:
        portfolio(v,group,choices.loc[group],summary[summary.group==group],details)
    v.c.save()
