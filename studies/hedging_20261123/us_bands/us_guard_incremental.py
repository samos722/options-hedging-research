"""Separate accumulated wealth shortfall from the stress caused by today's order."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from split_policy import HERE
from us_bands.us_guard_optimizer import TOL, choose, stress_values
from us_bands.us_guard_study import INDEX,allocations,registered,risks
from us_joint_hedge import BP,full_order
from us_joint_run import replay


def diagnose(m,book,inputs,scene,budget,ref,ref_order,reference):
    scale=BP/m.net_notional
    local_order=full_order(book,inputs)
    stress_ref,base_order=(book,local_order) if reference=="local" else (ref,ref_order)
    u,log=choose(m,book,inputs,scene,budget,stress_ref,base_order,optimize=True,guarded=reference!="es_only")
    base_stress,upper,_=stress_values(book,ref,ref_order,inputs[0],inputs[3],scene.first_rate,u[None,:],scale)
    local_stress,_,_=stress_values(book,book,local_order,inputs[0],inputs[3],scene.first_rate,
                                  np.stack([u,local_order]),scale)
    np.testing.assert_allclose(local_stress[-1],0,atol=1e-8)
    if reference=="global" and upper< -TOL:
        assert log["infeasible"] and log["relaxation_breach_bp"]>=-upper-2e-6
    local_full_es=scene.score(local_order[None,:],book)[0][0]
    return u,log|dict(global_sunk_impossible=upper< -TOL,global_upper_bp=upper,
                      exact_global_stress_bp=base_stress[0],exact_local_stress_bp=local_stress[0],
                      local_full_es_pass=(local_full_es-budget)*scale<=TOL)


def main(year,reconciled=False):
    from functools import partial
    policies={name:partial(diagnose,reference=ref) for name,ref in [
        ("quantity_es","es_only"),("quantity_guard","global"),("quantity_local_guard","local")]}
    methods=dict.fromkeys(["daily",*policies],0)
    windows,audits=[],[]
    for start,adv,cap,n,z in registered(year,reconciled):
        if z is None:
            continue
        if not(z.preclose_ready and z.etf_preclose_ready):
            raise RuntimeError(f"TAQ batch pending at {start}")
        fallback=not z.history_complete
        z.block_unknown_capacity=fallback or getattr(z,"block_unknown_capacity",False)
        for size,m in allocations(z):
            meta=dict(year=year,start=start,names=n,adv_band=adv,cap_band=cap,size_rule=size,fallback=fallback)
            w,j,trace=replay(m,"preclose",debug=True,fallback=fallback,additional=policies,method_budgets=methods)
            out=w.merge(risks(m,j,trace),on="method",validate="one_to_one")
            windows.append(out.assign(**meta))
            if "global_upper_bp" in j:
                active=j[j.global_upper_bp.notna()].copy()
                audits.append(active.assign(**meta))
    w=pd.concat(windows,ignore_index=True)
    d=pd.concat(audits,ignore_index=True)
    for flag in ("infeasible","global_sunk_impossible","local_full_es_pass"):
        d[flag]=d[flag].astype(bool)
    keys=INDEX+["start","method"]
    prefix=f"us_guard_{year}"+("_adjusted" if reconciled else "")
    orig=pd.read_csv(HERE/f"{prefix}_windows.csv.gz")
    common=orig[orig.method.isin(["daily","quantity_es","quantity_guard"])]
    both=w.merge(common,on=keys,suffixes=("_new","_old"),validate="one_to_one")
    assert len(both)==len(common)==len(w[w.method.ne("quantity_local_guard")])
    for c in ("net_gain_bp","cost_saved_bp","common_relative","alt_pnl_bp","tickets","infeasible"):
        np.testing.assert_allclose(both[c+"_new"],both[c+"_old"],atol=1e-7)
    for frame,suffix in [(w,"windows"),(d,"orders")]:
        frame.to_csv(HERE/f"{prefix}_incremental_{suffix}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rows=[]
    for key,g in w[w.method.ne("daily")].groupby(INDEX+["method"]):
        meta=dict(zip(INDEX+["method"],key))
        actions=d
        for attr,v in meta.items():
            actions=actions[actions[attr].eq(v)]
        failed=actions.infeasible
        relaxed=actions.relaxation_breach_bp>TOL
        rows.append(meta|dict(windows=len(g),decisions=len(actions),infeasible=int(failed.sum()),
            global_sunk_impossible=int(actions.global_sunk_impossible.sum()),relaxed_impossible=int(relaxed.sum()),
            unproven_integer_failures=int((failed & ~relaxed).sum()),full_passes_es=int(actions.local_full_es_pass.sum()),
            net_gain_bp=g.net_gain_bp.mean(),cost_saved_bp=g.cost_saved_bp.mean(),gross_bp=g.gross_holding_gain_bp.mean(),
            worst_loss_change_bp=g.daily_pnl_bp.min()-g.alt_pnl_bp.min(),common_shortfall_bp=g.common_relative.max(),
            daily_tickets=g.daily_tickets.mean(),tickets=g.tickets.mean()))
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/f"{prefix}_incremental_summary.csv",index=False)
    print(summary.query("size_rule=='fixed_total'").round(2).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("year",type=int,choices=[2022,2024])
    parser.add_argument("--reconciled",action="store_true")
    args=parser.parse_args()
    main(args.year,args.reconciled)
