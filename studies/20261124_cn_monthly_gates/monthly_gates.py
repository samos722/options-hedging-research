"""Re-rank the original monthly books for each policy and compare month and year acceptance."""
import argparse
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FEES = HERE.parent/"20261124_cn_fee_objective"
PRIOR = HERE.parent/"20261124_cn_fee_annual_pnl"
sys.path.insert(0,str(FEES))
import score_fees as fees


def cash_rows():
    annual = pd.read_csv(FEES/"annual.csv").set_index(["group","year","rule"]).sort_index()
    for year in fees.YEARS:
        months = np.arange(1,12 if year==2025 else 13)
        for g,names,cash in fees.year_cash(year):
            indices = [j for j,r in enumerate(names) if fees.scope(r)=="physical"]
            rules = np.array(names)[indices]
            assert len(set(rules))==len(rules)==543 and cash.shape[0]==500*len(months)
            d = np.flatnonzero(rules=="daily").item()
            net = np.ascontiguousarray(cash[:,:,0].T[indices])
            b = net.reshape(len(rules),len(months),500)
            gain = (b-b[d]).mean(axis=2)
            # Sort each 500-book distribution separately. Never sort the paired P&L differences.
            bottom = np.sort(b,axis=2)[:,:,:25]
            tail = (bottom-bottom[d]).mean(axis=2)
            unit = fees.unit(g)
            mcost = cash[:,:,1].T[indices].reshape(b.shape).mean(axis=2)
            saved = (mcost[d]-mcost)/unit
            # Independent annual tail selection using all books rather than monthly ES averages.
            k = net.shape[1]//20
            es = np.partition(net,k-1,axis=1)[:,:k].mean(axis=1)
            ref = annual.loc[(g,year)].loc[rules]
            np.testing.assert_allclose((es-es[d])/unit,ref.tail_gain_bp,atol=1e-7,rtol=0)
            np.testing.assert_allclose(gain.mean(axis=1)/unit,ref.gain_bp,atol=1e-7,rtol=0)
            np.testing.assert_allclose(saved.mean(axis=1),ref.saved_bp,atol=1e-7,rtol=0)
            assert np.all(tail[d]==0) and np.all(gain[d]==0)
            yield pd.DataFrame(dict(group=g,rule=np.repeat(rules,len(months)),issued=np.tile(year*100+months,len(rules)),
                                    mean_gain=gain.ravel()/unit,tail_gain=tail.ravel()/unit,saved=saved.ravel(),
                                    mean_ok=(gain>=0).ravel(),tail_ok=(tail>0).ravel(),joint=((gain>=0)&(tail>0)).ravel(),
                                    joint_cent=((gain>=0)&(tail>.01)).ravel()))
        print("Reconciled year",year,flush=True)


def grade(monthly):
    by = monthly.groupby(["group","rule"],sort=False)
    ledger = by.agg(months=("issued","size"),mean_pass=("mean_ok","sum"),tail_pass=("tail_ok","sum"),
                    joint_pass=("joint","sum"),joint_cent=("joint_cent","sum"),
                    gain_bp=("mean_gain","mean"),saved_bp=("saved","mean"),
                    worst_month_mean_bp=("mean_gain","min"),worst_month_tail_bp=("tail_gain","min"))
    assert (ledger.months==155).all() and len(ledger)==5430
    ref = pd.read_csv(PRIOR/"summary.csv").query("scope=='physical'").set_index(["group","rule"]).loc[ledger.index]
    np.testing.assert_allclose(ledger[["gain_bp","saved_bp"]],ref[["gain_bp","saved_bp"]],atol=1e-7,rtol=0)
    ledger = ledger.join(ref[["passed","worst_mean_bp","worst_tail_bp"]].rename(columns={"passed":"annual_pass",
                         "worst_mean_bp":"worst_year_mean_bp","worst_tail_bp":"worst_year_tail_bp"})).reset_index()
    decs, details = [], []
    for g,table in ledger.groupby("group",sort=False):
        annual = table[table.annual_pass==13]
        pnl = annual.sort_values(["gain_bp","saved_bp","rule"],ascending=[False,False,True]).iloc[0]
        best = annual.sort_values(["joint_pass","gain_bp","rule"],ascending=[False,False,True]).iloc[0]
        decs.append(dict(group=g,pnl_rule=pnl.rule,annual_pass=int(pnl.annual_pass),pnl_months=int(pnl.joint_pass),
                         pnl_mean_months=int(pnl.mean_pass),pnl_tail_months=int(pnl.tail_pass),
                         eligible_annual=len(annual),monthly_perfect=int((table.joint_pass==155).sum()),
                         monthly_tail_perfect=int((table.tail_pass==155).sum()),both_perfect=int((annual.joint_pass==155).sum()),
                         monthly_cent_perfect=int((table.joint_cent==155).sum()),max_months_any=int(table.joint_pass.max()),
                         best_rule=best.rule,best_months=int(best.joint_pass),best_mean_months=int(best.mean_pass),
                         best_tail_months=int(best.tail_pass),best_gain_bp=best.gain_bp,best_saved_bp=best.saved_bp,
                         best_worst_month_mean_bp=best.worst_month_mean_bp,best_worst_month_tail_bp=best.worst_month_tail_bp))
        keep = {pnl.rule,best.rule}
        if g=="small":
            keep.add("branch_WW_week_x2")
            keep.update(table.loc[table.joint_pass==table.joint_pass.max(),"rule"])
        details.append(monthly[(monthly.group==g)&monthly.rule.isin(keep)].copy())
    detail=pd.concat(details).sort_values(["group","rule","issued"])
    known = detail[(detail.group=="small")&(detail.rule=="branch_WW_week_x2")]
    ref16 = pd.read_csv(HERE.parent/"20261124_cn_low_turnover_monthly"/"monthly.csv")
    np.testing.assert_array_equal(known.issued, ref16.issued)
    np.testing.assert_allclose(known[["mean_gain","tail_gain","saved"]],ref16[["mean_gain","tail_gain","saved"]],atol=1e-7,rtol=0)
    return {"decisions":pd.DataFrame(decs),"all_rules":ledger,"selected_months":detail}


def store(frame,name,check):
    rendered = frame.to_csv(index=False,lineterminator="\n",float_format="%.9f")
    path=HERE/(name+".csv")
    if check:
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(rendered)),pd.read_csv(path),atol=1e-7,rtol=0)
    else:
        path.write_text(rendered,encoding="utf-8",newline="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    frames=grade(pd.concat(cash_rows(),ignore_index=True))
    for name,frame in frames.items():
        store(frame,name,args.check)
    print(frames["decisions"].to_string(index=False))
