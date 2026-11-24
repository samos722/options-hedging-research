"""Compare both quote archives on the same 121 dates, with other seven styles kept fixed."""
import numpy as np
import pandas as pd
from china_market_data.china_locked_recovered import es_extrema
from conditional_tail_policy import top_mean
from split_policy import HERE
from style_calendar_bounds import simultaneous


def matched(allocation,original,actions,ordinary,status):
    base_round,alt_round=allocation.split("_")
    subset=actions[(actions.baseline_round.eq("exact")&actions.candidate_round.eq("exact"))|
                   (actions.baseline_round.eq(base_round)&actions.candidate_round.eq(alt_round))]
    alternative=pd.concat([ordinary[ordinary.status.eq("complete")],subset.assign(status="complete")],ignore_index=True)
    assert alternative.signal.is_unique and len(set(alternative.signal)&set(status.signal))==len(alternative)
    compare=original.merge(alternative,on="signal",suffixes=("_first","_second"),validate="one_to_one")
    return alternative,compare


def total(part):
    base,alt=top_mean(part[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
    np.testing.assert_allclose(part.net_gain_bp,part.daily_loss_bp-part.alt_loss_bp,atol=1e-7)
    np.testing.assert_allclose(part.net_gain_bp,part.cost_saved_bp-part.D_bp,atol=1e-7)
    deltas=["commission_saved_bp","spread_saved_bp","impact_saved_bp","funding_saved_bp","stamp_tax_saved_bp"]
    np.testing.assert_allclose(part[deltas].sum(axis=1),part.cost_saved_bp,atol=1e-7)
    return dict(windows=len(part),net_gain_bp=part.net_gain_bp.mean(),cost_saved_bp=part.cost_saved_bp.mean(),
        holding_gain_bp=-part.D_bp.mean(),daily_es95_bp=base,alt_es95_bp=alt,es_change_bp=alt-base,
        daily_tickets=part.daily_fills.mean(),alt_tickets=part.alt_fills.mean(),infeasible=part.infeasible.sum(),
        decisions=part.decisions.sum(),**{field:part[field].mean() for field in deltas})


def main():
    original_all=pd.concat([pd.read_csv(HERE/f"china_locked_eras_{y}.csv.gz") for y in range(2019,2024)])
    current=original_all.query("names==50 and adv_band=='high' and cap_band=='large'")
    rest=original_all.query("status=='complete' and not (names==50 and adv_band=='high' and cap_band=='large')")
    ordinary=pd.concat([pd.read_csv(HERE/f"china_alt_ordinary_{y}.csv") for y in range(2019,2024)])
    actions=pd.read_csv(HERE/"china_alt_actions_windows.csv")
    old_actions=pd.read_csv(HERE/"china_locked_actions_windows.csv")
    old_ordinary=pd.concat([current.query("status=='complete'"),pd.read_csv(HERE/"china_locked_minute_missing.csv")])
    status=pd.concat([ordinary[["signal","status"]],pd.read_csv(HERE/"china_alt_actions_coverage.csv")[["signal","status"]]])
    assert status.signal.is_unique and set(status.signal)==set(current.signal) and len(status)==121
    status.sort_values("signal").to_csv(HERE/"china_alternate_coverage.csv",index=False)
    rows=[];bounds=[];sensitivity=[]
    control=pd.read_csv(HERE/"china_locked_minute_controls.csv").set_index("signal")
    fresh_action_controls=pd.read_csv(HERE/"china_alt_actions_controls.csv")
    assert len(fresh_action_controls)==5
    for day,row in control.iterrows():
        match=ordinary[ordinary.signal.eq(day)]
        assert len(match)==1 and match.iloc[0].status=="complete"
        for col in ("net_gain_bp","daily_loss_bp","alt_loss_bp","cost_saved_bp","daily_fills","alt_fills"):
            np.testing.assert_allclose(match[col].iloc[0],row[col],atol=1e-8)
    direct=pd.read_csv(HERE/"china_locked_vendor.csv").set_index("signal")
    for day,row in direct.iterrows():
        np.testing.assert_allclose(row.net_gain_bp,control.loc[day,"net_gain_bp"],atol=1e-8)
    for allocation in ("floor_floor","ceil_ceil","floor_ceil","ceil_floor"):
        b,a=allocation.split("_")
        old=pd.concat([old_ordinary,old_actions[old_actions.baseline_round.eq("exact")|(
            old_actions.baseline_round.eq(b)&old_actions.candidate_round.eq(a))]],ignore_index=True)
        alt,compare=matched(allocation,old,actions,ordinary,status)
        alt=alt.assign(names=50,adv_band="high",cap_band="large",method="local_guard_etf")
        if allocation=="floor_floor":
            keys=["signal","daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","D_bp","daily_fills","alt_fills"]
            cols=[k+s for k in keys[1:] for s in ("_first","_second")]
            compare[["signal"]+cols].sort_values("signal").to_csv(HERE/"china_alternate_pairs.csv",index=False)
        for label,part in [("first_common",old[old.signal.isin(compare.signal)]),
                           ("second_common",alt[alt.signal.isin(compare.signal)]),("second_all",alt)]:
            for period,group in [("pooled",part),*((str(y),g) for y,g in part.groupby("year"))]:
                form=len(current) if period=="pooled" else int(current.year.eq(int(period)).sum())
                rows.append(dict(source=label,allocation=allocation,period=period,scheduled=form)|total(group))
        all_eight=pd.concat([rest,alt],ignore_index=True)
        for block in [3,6]:
            joint=simultaneous(all_eight,original_all,block).assign(allocation=allocation)
            bounds.append(joint)
        if len(alt)==120:
            base,candidate=alt[["daily_loss_bp","alt_loss_bp"]].to_numpy().T
            for g in [0.,-1.,-5.,-10.,-25.,-alt.net_gain_bp.sum()]:
                lo,hi=es_extrema(base,candidate,g)
                sensitivity.append(dict(allocation=allocation,missing_gain_bp=g,full_mean_bp=(alt.net_gain_bp.sum()+g)/121,
                    es_change_lo=lo,es_change_hi=hi))
    pd.DataFrame(rows).to_csv(HERE/"china_alternate_summary.csv",index=False)
    pd.concat(bounds).to_csv(HERE/"china_alternate_bounds.csv",index=False)
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(HERE/"china_alternate_missing_risk.csv",index=False)
    print(pd.DataFrame(rows).query("allocation=='floor_floor' and period=='pooled'").round(5).to_string(index=False))


if __name__=="__main__":
    main()
