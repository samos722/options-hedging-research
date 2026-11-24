"""Select expected after-cost P&L under a matched absolute expected-shortfall budget."""
import numpy as np
import pandas as pd
from order_walkforward import CANDIDATES, KEY, METRICS, aggregate, resamples, walk
from split_policy import HERE

POLICIES = CANDIDATES+["frequency_etf"]
SCENARIOS = {"pnl_tail":("net_gain_bp",False,True),"cost_tail":("cost_saved_bp",False,True),
             "pnl_tail_and_tracking":("net_gain_bp",True,True)}


def load():
    base = pd.read_csv(HERE/"order_walkforward_candidates.csv.gz")
    etf = pd.read_csv(HERE/"size_long_policy_windows.csv.gz")
    etf = etf.loc[etf["mode"].eq("lag_limits_long"),KEY+["signal"]+METRICS].copy()
    etf["candidate"] = "frequency_etf"
    all_data = pd.concat([base,etf],ignore_index=True)
    assert not all_data.duplicated(KEY+["signal","candidate"]).any()
    groups = all_data.groupby(KEY+["signal"])
    assert groups.size().eq(len(POLICIES)).all()
    assert groups.daily_loss_bp.agg(lambda a:a.max()-a.min()).abs().max()<1e-7
    np.testing.assert_allclose(all_data.daily_loss_bp-all_data.alt_loss_bp,all_data.net_gain_bp,atol=1e-7)
    return all_data


def main():
    data = load()
    d = walk(data,POLICIES,SCENARIOS)
    d.to_csv(HERE/"net_tail_decisions.csv.gz",index=False,float_format="%.12g",
             compression={"method":"gzip","mtime":0})
    summary = aggregate(d,POLICIES)
    summary["point_es_within_budget"] = summary.es_increase_bp<=0
    summary["upper_95_esdiff_within_budget"] = summary.esdiff_hi<=0
    summary.to_csv(HERE/"net_tail_summary.csv",index=False)
    rows = []
    for key,g in d.groupby(KEY):
        x = g[g.scenario.eq("pnl_tail")].set_index("signal").sort_index()
        y = g[g.scenario.eq("cost_tail")].set_index("signal").sort_index()
        assert x.index.equals(y.index)
        net = (x.net_gain_bp-y.net_gain_bp).to_numpy()
        draws = resamples(len(x))
        lo,hi = np.quantile(net[draws].mean(1),[.025,.975])
        rows.append(dict(zip(KEY,key))|dict(windows=len(x),different_choices=(x.candidate!=y.candidate).sum(),
            pnl_minus_cost_objective_bp=net.mean(),lo=lo,hi=hi,
            difference_cost_saved_bp=(x.cost_saved_bp-y.cost_saved_bp).mean()))
    pd.DataFrame(rows).to_csv(HERE/"net_tail_objective_comparison.csv",index=False)
    print(summary.query("scenario=='pnl_tail' and size_rule=='fixed_total'")[
        ["adv_band","cap_band","names","windows","daily","cost_saved_bp","net_gain_bp","net_lo","net_hi",
         "es_increase_bp","esdiff_lo","esdiff_hi"]].round(2).to_string(index=False))


if __name__=="__main__":
    main()
