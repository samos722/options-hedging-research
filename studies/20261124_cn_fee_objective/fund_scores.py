"""Publish the archived fund experiments and scores on matched vintages with observable fund prices."""
from contextlib import ExitStack
import numpy as np
import pandas as pd
from paths import HERE, CACHE, old, obj
from funds import TICKERS,FUND_DIR
from inputs import P3
from score_fees import YEARS, unit, csv

def archive():
    files = {"final_etf236":["curve","curve_band","curve_sched","curve_sens"],
             "final_ind239":["curve"],
             "final_etfwk268":["curve","curve_510300","curve_159845_sub159845","curve_510500_sub159845"]}
    rows = []
    for study,names in files.items():
        for name in names:
            f = pd.read_csv(P3/study/(name+".csv"))
            if study=="final_ind239":
                f = f[f.book=="电子信息"].copy()
            f["source_table"] = study+"/"+name
            if "cost_daily" in f and "cost" in f:
                f["saved_bp_archive"] = f.cost_daily-f.cost
            rows.append(f)
    return pd.concat(rows,ignore_index=True)

def partial():
    annual,cover = [],[]
    for year in YEARS:
        with ExitStack() as stack:
            months = [year*100+j for j in range(1,12 if year==2025 else 13)]
            files = {m:stack.enter_context(np.load(CACHE/FUND_DIR/f"{m}.npz")) for m in months}
            controls = {m:stack.enter_context(np.load(old.CACHE/f"{m}.npz")) for m in months}
            for code in TICKERS:
                reference = "ind_elec" if code=="159939" else "r50"
                used = [m for m in months if code+"_"+reference in files[m]]
                cover.append(dict(code=code,year=year,available_months=len(used),planned_months=len(months),
                                  omitted_months=" ".join(str(m) for m in months if m not in used)))
                if not used:
                    continue
                rules = files[used[0]]["rules"].tolist()
                for g in obj.GROUPS:
                    if code=="159939" and g!="ind_elec":
                        continue
                    cash = np.concatenate([files[m][code+"_"+g] for m in used])
                    daily = np.concatenate([controls[m][g][:,0] for m in used])
                    k = len(daily)//20
                    tail = np.partition(cash[:,:,0],k-1,axis=0)[:k].mean(axis=0)
                    daily_es = np.partition(daily[:,0],k-1)[:k].mean()
                    gain = (cash[:,:,0]-daily[:,:1]).mean(axis=0)/unit(g)
                    saved = (daily[:,1:2]-cash[:,:,1]).mean(axis=0)/unit(g)
                    annual.append(pd.DataFrame(dict(code=code,group=g,year=year,rule=rules,books=len(daily),
                        full_cohort=len(used)==len(months),mean_cny=cash[:,:,0].mean(axis=0),tail_cny=tail,
                        saved_bp=saved,gain_bp=gain,tail_gain_bp=(tail-daily_es)/unit(g))))
    a = pd.concat(annual,ignore_index=True)
    keys = ["code","group","rule"]
    grouped = a.groupby(keys)
    s = a[["saved_bp","gain_bp","mean_cny","tail_cny"]].mul(a.books,axis=0).groupby([a[k] for k in keys]).sum().div(grouped.books.sum(),axis=0)
    s["books"] = grouped.books.sum()
    s["full_years"] = grouped.full_cohort.sum()
    s["full_years_passed"] = (a.full_cohort & (a.tail_gain_bp>0)).groupby([a[k] for k in keys]).sum()
    s["worst_observed_bp"] = grouped.tail_gain_bp.min()
    return a,s.reset_index(),pd.DataFrame(cover)

if __name__=="__main__":
    import sys
    check = "--check" in sys.argv
    a,s,c = partial()
    for name,table in (("fund_annual",a),("fund_summary",s),("fund_coverage",c),("archived_etf_tables",archive())):
        csv(table,name,check)
