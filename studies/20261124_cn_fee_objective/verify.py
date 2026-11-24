"""Offline verification from committed tables; optional independent sort on the winning book ledgers."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
def read(name):
    with (HERE/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def close(a,b,tol=2e-7):
    assert abs(float(a)-float(b))<=tol,(a,b)

def verify():
    groups = defaultdict(list)
    for r in read("annual"):
        groups[r["group"],r["rule"]].append(r)
    summary = {(r["group"],r["rule"]):r for r in read("summary")}
    picks = {r["group"]:r for r in read("decisions")}
    assert len(picks)==10 and set(groups)==set(summary)
    for key,rows in groups.items():
        assert sorted(int(r["year"]) for r in rows)==list(range(2013,2026))
        s = summary[key]
        for r in rows:
            n = 5500 if r["year"]=="2025" else 6000
            assert int(r["books"])==n and int(r["tail_books"])==n//20
            close(r["saved_bp"],float(r["linear_saved_bp"])+float(r["impact_saved_bp"]))
        assert int(s["passed"])==sum(float(r["tail_gain_bp"])>0 for r in rows)
        assert int(s["books"])==77500
        close(s["worst_tail_bp"],min(float(r["tail_gain_bp"]) for r in rows))
        for col in ("gain_bp","saved_bp","linear_saved_bp","impact_saved_bp","mean_cny","tail_cny"):
            close(s[col],sum(int(r["books"])*float(r[col]) for r in rows)/77500,2e-6)
    for r in read("fund_summary"):
        rule = "ETF"+r["code"]+"_"+r["rule"]
        if int(r["full_years"])==13:
            s = summary[r["group"],rule]
            assert int(s["passed"])==int(r["full_years_passed"]) and int(r["books"])==77500
            close(s["saved_bp"],r["saved_bp"])
            close(s["worst_tail_bp"],r["worst_observed_bp"])
        else:
            assert (r["group"],rule) not in summary
    for g,p in picks.items():
        eligible = [r for (group,_),r in summary.items() if group==g and r["scope"]=="physical" and int(r["passed"])==13]
        possible = [r for r in eligible if float(r["saved_bp"])>0]
        assert len(possible)==int(p["eligible"])
        actual = summary[g,p["rule"]]
        assert int(actual["passed"])==13
        close(p["saved_bp"],max(float(r["saved_bp"]) for r in possible))
        close(p["linear_max_bp"],max(float(r["linear_saved_bp"]) for r in eligible))
        close(p["extra_saved_bp"],float(p["saved_bp"])-float(p["prior_saved_bp"]))
        close(p["gain_vs_prior_bp"],float(actual["gain_bp"])-float(summary[g,p["prior_rule"]]["gain_bp"]))
        assert 0<=float(p["all13_rate"])<=1
    print(f"Fee objective: {len(picks)} portfolios, {len(summary)} rule/portfolio rows, {sum(map(len,groups.values()))} yearly scores verified.")

def check_books():
    import numpy as np
    from score_fees import YEARS,year_cash,unit
    picks = {r["group"]:r for r in read("decisions")}
    rows = {(r["group"],r["rule"],int(r["year"])):r for r in read("annual")}
    for year in YEARS:
        for g,rules,cash in year_cash(year):
            i = rules.index("daily")
            for key in {picks[g]["rule"],picks[g]["prior_rule"],picks[g]["linear_winner"]}:
                j = rules.index(key)
                k = len(cash)//20
                d = np.sort(cash[:,i,0])[:k].mean()
                v = np.sort(cash[:,j,0])[:k].mean()
                a = rows[g,key,year]
                close(a["tail_gain_bp"],(v-d)/unit(g))
                saving = (cash[:,i,1:]-cash[:,j,1:]).mean(axis=0)/unit(g)
                close(a["saved_bp"],saving[0])
                close(a["linear_saved_bp"],saving[1])
    print("Sorted winning and comparator ledgers verified for every vintage year.")

if __name__=="__main__":
    verify()
    if "--books" in sys.argv:
        check_books()
