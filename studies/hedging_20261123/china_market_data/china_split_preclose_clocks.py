"""Matched actual 2025 dates and common fractional scenarios, each clock's own daily benchmark."""
from itertools import product
import numpy as np
import pandas as pd

from china_market_data.china_split_universe import old_windows
from conditional_tail_policy import top_mean
from split_policy import HERE

FIELDS=["daily_loss_bp","alt_loss_bp","cost_saved_bp","D_bp","net_gain_bp","daily_fills","alt_fills"]


def clock_metrics(data,clock):
    values={k:data[k+"_"+clock].to_numpy() for k in FIELDS}
    d,a=values["daily_loss_bp"],values["alt_loss_bp"]
    np.testing.assert_allclose(d-a,values["net_gain_bp"],atol=1e-7)
    np.testing.assert_allclose(values["cost_saved_bp"]-values["D_bp"],d-a,atol=1e-7)
    de,ae=top_mean(np.stack([d,a]))
    return dict(daily_mean_pnl_bp=-d.mean(),paired_mean_pnl_bp=-a.mean(),cost_saved_bp=values["cost_saved_bp"].mean(),
            holding_gain_bp=-values["D_bp"].mean(),net_gain_bp=(d-a).mean(),daily_es95_bp=de,paired_es95_bp=ae,
            es_change_bp=ae-de,daily_tickets=values["daily_fills"].mean(),paired_tickets=values["alt_fills"].mean(),
            daily_worst_start=data.signal.iloc[d.argmax()],paired_worst_start=data.signal.iloc[a.argmax()])


def main():
    frozen=pd.read_csv(HERE/"china_preclose_2025_recent_coverage.csv")
    old=old_windows()
    known=old[old.signal.str.startswith("2025")].assign(daily_round="exact",paired_round="exact")
    additions=pd.read_csv(HERE/"china_split_universe_additions.csv")
    prior=pd.concat([known,additions[additions.signal.str.startswith("2025")]])
    near=pd.read_csv(HERE/"china_split_preclose_windows.csv")
    rows,all_windows=[],[]
    for b,a in product(["floor","ceil"],repeat=2):
        cols=["signal","terminal","phase"]+FIELDS
        def select(table):
            return table[table.daily_round.isin(["exact",b]) & table.paired_round.isin(["exact",a])][cols]
        joint=select(prior).merge(select(near),on=["signal","terminal","phase"],how="outer",validate="one_to_one",
                        suffixes=("_prior","_1430"),indicator=True)
        assert len(joint)==24 and joint._merge.eq("both").all() and set(joint.signal)==set(frozen.signal)
        joint=joint.drop(columns="_merge").merge(frozen,on=["signal","phase"],validate="one_to_one").sort_values("signal")
        joint["new_window"]=joint.status.ne("complete")
        assert joint.new_window.sum()==6
        case=dict(daily_round=b,paired_round=a)
        all_windows.append(joint.assign(**case))
        for label,data in [("all24",joint),("previous18",joint[~joint.new_window]),("added6",joint[joint.new_window])]:
            for phase,slice_ in [(-1,data),*list(data.groupby("phase"))]:
                base=clock_metrics(slice_,"prior")
                intraday=clock_metrics(slice_,"1430")
                row=dict(sample=label,phase=phase,windows=len(slice_),tail_mass=.05*len(slice_))|case
                row.update({"prior_"+k:v for k,v in base.items()})
                row.update({"at1430_"+k:v for k,v in intraday.items()})
                row.update({"clock_difference_"+k:intraday[k]-base[k] for k in base if not k.endswith("_start")})
                rows.append(row)
    detail=pd.concat(all_windows,ignore_index=True)
    detail.to_csv(HERE/"china_split_preclose_matched_windows.csv",index=False,float_format="%.12g")
    s=pd.DataFrame(rows)
    s.to_csv(HERE/"china_split_preclose_matched_summary.csv",index=False,float_format="%.12g")
    print(s.query("daily_round=='floor' and paired_round=='floor' and phase==-1")
          [["sample","windows","prior_cost_saved_bp","prior_holding_gain_bp","prior_net_gain_bp","prior_daily_es95_bp",
            "prior_paired_es95_bp","at1430_cost_saved_bp","at1430_holding_gain_bp","at1430_net_gain_bp",
            "at1430_daily_es95_bp","at1430_paired_es95_bp","clock_difference_es_change_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
