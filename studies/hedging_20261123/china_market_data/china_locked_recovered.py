"""Merge the original calendar and audited recoveries; bound the effect of one unknown paired book."""
import numpy as np
import pandas as pd

from china_intraday_styles import KEY
from conditional_tail_policy import top_mean
from split_policy import HERE
from style_calendar_bounds import simultaneous


def es_extrema(base,alt,gain):
    """Range of ES gaps when the unknown baseline loss is free and its paired net gain is fixed."""
    mass=.05*(len(base)+1)
    m=int(np.floor(mass))
    def knots(loss):
        ordered=np.sort(loss)[::-1]
        return ordered[[m-1,m]]
    # The unknown observation enters the fractional and then full tail at these two ranks.
    points=np.r_[knots(base),knots(alt)+gain]
    gaps=[top_mean(np.r_[alt,b-gain])[0]-top_mean(np.r_[base,b])[0] for b in points]
    return min(gaps),max(gaps)


def main():
    calendar=pd.concat([pd.read_csv(HERE/f"china_locked_eras_{y}.csv.gz") for y in range(2019,2024)])
    lead=(calendar.names==50)&calendar.adv_band.eq("high")&calendar.cap_band.eq("large")
    old=calendar[lead].sort_values("signal")
    minute=pd.read_csv(HERE/"china_locked_minute_missing.csv")
    actions=pd.read_csv(HERE/"china_locked_actions_windows.csv").assign(names=50,adv_band="high",cap_band="large",status="complete")
    case=actions[actions.baseline_round.ne("exact")]
    assert case.signal.nunique()==1
    excluded=pd.read_csv(HERE/"china_locked_actions_coverage.csv").query("status=='rights_subscription_and_contract_unresolved'")
    assert len(excluded)==1
    original=old[old.status.eq("complete")]
    old_other=calendar[~lead&calendar.status.eq("complete")]
    coverage=old[KEY+["year","phase","status"]].rename(columns={"status":"initial_status"}).copy()
    coverage["source"]=coverage.signal.map(dict.fromkeys(original.signal,"original"))
    coverage.loc[coverage.signal.isin(minute.signal),"source"]="alternate old-code stock minutes"
    coverage.loc[coverage.signal.isin(actions.signal),"source"]="disclosed stock or fund action"
    coverage.loc[coverage.signal.isin(excluded.signal),"source"]="unresolved paid rights and option terms"
    assert coverage.source.notna().all() and len(coverage)==121
    coverage.to_csv(HERE/"china_locked_recovered_coverage.csv",index=False)
    outcomes=[];bounds=[];sensitivity=[]
    for paired in case.itertuples():
        allocation=paired.baseline_round+"_"+paired.candidate_round
        recovered=pd.concat([original,minute,actions[actions.baseline_round.eq("exact")],
            case[(case.baseline_round==paired.baseline_round)&(case.candidate_round==paired.candidate_round)]],ignore_index=True)
        recovered=recovered.sort_values("signal")
        assert not recovered.duplicated(KEY).any() and set(recovered.signal)|set(excluded.signal)==set(old.signal)
        assert (recovered.terminal.iloc[:-1].to_numpy()<=recovered.signal.iloc[1:].to_numpy()).all()
        costs=["commission_saved_bp","spread_saved_bp","impact_saved_bp","stamp_tax_saved_bp","funding_saved_bp"]
        np.testing.assert_allclose(recovered[costs].sum(axis=1),recovered.cost_saved_bp,atol=1e-8)
        np.testing.assert_allclose(recovered.cost_saved_bp-recovered.D_bp,recovered.net_gain_bp,atol=1e-8)
        np.testing.assert_allclose(recovered.daily_loss_bp-recovered.alt_loss_bp,recovered.net_gain_bp,atol=1e-8)
        for period,part in [("pooled",recovered),*((str(y),g) for y,g in recovered.groupby("year"))]:
            base,alt=top_mean(part[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
            outcomes.append(dict(allocation=allocation,period=period,scheduled=len(old) if period=="pooled" else sum(old.year.eq(int(period))),
                names=50,adv_band="high",cap_band="large",method="local_guard_etf",windows=len(part),
                net_gain_bp=part.net_gain_bp.mean(),cost_saved_bp=part.cost_saved_bp.mean(),holding_gain_bp=-part.D_bp.mean(),
                daily_es95_bp=base,alt_es95_bp=alt,es_change_bp=alt-base,daily_tickets=part.daily_fills.mean(),
                alt_tickets=part.alt_fills.mean(),**{c:part[c].mean() for c in costs}))
        all_eight=pd.concat([old_other,recovered],ignore_index=True)
        for block in [3,6]:
            b=simultaneous(all_eight,calendar,block)
            b["allocation"]=allocation
            bounds.append(b)
        base,alt=recovered[["daily_loss_bp","alt_loss_bp"]].to_numpy().T
        target=-recovered.net_gain_bp.sum()
        for g in [target,-100.,-50.,-25.,-10.,-5.,0.,5.,10.,25.,50.,100.]:
            lo,hi=es_extrema(base,alt,g)
            sensitivity.append(dict(allocation=allocation,missing_gain_bp=g,
                full_calendar_gain_bp=(recovered.net_gain_bp.sum()+g)/len(old),es_change_min_bp=lo,es_change_max_bp=hi))
        # Report the smallest missing gain that meets the point ES budget for every possible common option mark.
        low,high=-1000.,1000.
        assert es_extrema(base,alt,low)[1]>0 and es_extrema(base,alt,high)[1]<=0
        for _ in range(48):
            mid=(low+high)/2
            if es_extrema(base,alt,mid)[1]>0: low=mid
            else: high=mid
        lo,hi=es_extrema(base,alt,high)
        sensitivity.append(dict(allocation=allocation,missing_gain_bp=high,full_calendar_gain_bp=(recovered.net_gain_bp.sum()+high)/len(old),
            es_change_min_bp=lo,es_change_max_bp=hi,case="point ES budget for every missing baseline loss"))
    pd.DataFrame(outcomes).to_csv(HERE/"china_locked_recovered_summary.csv",index=False)
    pd.concat(bounds).to_csv(HERE/"china_locked_recovered_bounds.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(HERE/"china_locked_recovered_missing_risk.csv",index=False)
    print(pd.DataFrame(outcomes).query("allocation=='floor_floor'").round(4).to_string(index=False))


if __name__=="__main__":
    main()
