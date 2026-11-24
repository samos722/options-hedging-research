"""Exact finite-scenario seller-tail decomposition plus a sufficient gain-only risk bound."""
import numpy as np
import pandas as pd
from china_intraday_styles import KEY
from split_policy import HERE
from tail_attribution import tail_weights


def measure(daily, candidate, saving):
    g=daily-candidate
    qd,qa,qg=map(tail_weights,(daily,candidate,-g))
    difference=qa@candidate-qd@daily
    lower=-qd@g
    upper=-qa@g
    standalone=-qg@g
    assert lower-1e-8<=difference<=upper+1e-8 and upper<=standalone+1e-8
    return dict(windows=len(g),net_gain_bp=g.mean(),cost_saved_bp=saving.mean(),holding_gain_bp=(g-saving).mean(),
                daily_tail_gain_bp=qd@g,daily_tail_saving_bp=qd@saving,candidate_tail_gain_bp=qa@g,
                reordering_bp=difference-lower,es_change_bp=difference,relative_loss_es95_bp=standalone,
                seller_es_budget_met=difference<=1e-8,sufficient_relative_bound_met=standalone<=1e-8)


def main():
    china=pd.concat([pd.read_csv(HERE/f"china_locked_eras_{y}.csv.gz") for y in range(2019,2024)]).query("status=='complete'")
    action=pd.read_csv(HERE/"china_locked_actions_windows.csv").query(
        "baseline_round==candidate_round and baseline_round in ['floor','exact']")
    assert action.signal.is_unique
    missing=pd.read_csv(HERE/"china_locked_minute_missing.csv").query("status=='complete'")
    lead=china.query("names==50 and adv_band=='high' and cap_band=='large'")
    verified=pd.concat([lead,missing,action],ignore_index=True)
    assert verified.signal.is_unique and len(verified)==120
    results=[]
    for key,frame in china.groupby(KEY[1:]+["method"]):
        meta=dict(zip(KEY[1:]+["method"],key))
        if key[:3]==(50,"high","large"):
            frame=verified
        results.append(meta|dict(market="Shenzhen",period="2019-2023")|
            measure(frame.daily_loss_bp.to_numpy(),frame.alt_loss_bp.to_numpy(),frame.cost_saved_bp.to_numpy()))
    other=pd.read_csv(HERE/"china_alternate_pairs.csv")
    assert len(other)==120 and other.signal.is_unique
    results.append(dict(market="Shenzhen",period="2019-2023",names=50,adv_band="high",cap_band="large",
                        method="local_guard_etf",tape="second_stock_archive")|
        measure(other.daily_loss_bp_second.to_numpy(),other.alt_loss_bp_second.to_numpy(),other.cost_saved_bp_second.to_numpy()))
    us=pd.read_csv(HERE/"us_long_2025_preclose_windows.csv.gz").query(
        "size_rule=='oi_10pct' and boundary=='existing_mark' and allowance_bp==0 and method in ['joint','quantity_guard']")
    for (n,m),f in us.groupby(["names","method"]):
        assert f.start.is_unique
        results.append(dict(market="US",period="2025",names=n,adv_band="high",cap_band="large",method=m)|
            measure(-f.daily_pnl_bp.to_numpy(),-f.alt_pnl_bp.to_numpy(),f.cost_saved_bp.to_numpy()))
    tab=pd.DataFrame(results)
    tab.to_csv(HERE/"cross_market_tail_bounds.csv",index=False)
    print(tab[["market","names","adv_band","cap_band","method","windows","net_gain_bp","daily_tail_gain_bp",
               "reordering_bp","es_change_bp","relative_loss_es95_bp"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
