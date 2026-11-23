"""Decompose full-book empirical expected-shortfall differences on identical states."""
import numpy as np
import pandas as pd
from size_execution import tail
from order_walkforward import KEY
from split_policy import HERE


def tail_weights(loss, p=.05):
    loss = np.asarray(loss, dtype=float)
    if not len(loss) or not np.isfinite(loss).all() or not 0<p<=1:
        raise ValueError("finite losses and tail probability in (0,1] required")
    mass = len(loss)*p
    rank = int(np.ceil(mass))
    cutoff = np.partition(loss,len(loss)-rank)[len(loss)-rank]
    above, tied = loss>cutoff, loss==cutoff
    weight = above.astype(float)/mass
    weight[tied] = (mass-above.sum())/(mass*tied.sum())
    return weight


def decompose(g):
    base, alt = g.daily_loss_bp.to_numpy(),g.alt_loss_bp.to_numpy()
    gross, cost = g.D_bp.to_numpy(),g.cost_saved_bp.to_numpy()
    q0,q1 = tail_weights(base),tail_weights(alt)
    reorder = (q1-q0)@alt
    change = q1@alt-q0@base
    np.testing.assert_allclose([q0@base,q1@alt,q0@(gross-cost)+reorder],
                               [tail(base),tail(alt),change],atol=2e-7)
    assert reorder>=-1e-8 and change<=q1@(gross-cost)+2e-7
    row = dict(windows=len(g),base_es_bp=q0@base,alt_es_bp=q1@alt,es_change_bp=change,
        tail_gross_underperformance_bp=q0@gross,tail_cost_saved_bp=q0@cost,
        tail_net_gain_bp=q0@(cost-gross),reordering_bp=reorder,
        shared_tail_mass=np.minimum(q0,q1).sum(),mean_gain_bp=g.net_gain_bp.mean())
    for k in ["commission","spread","impact","funding"]:
        row["tail_"+k+"_saved_bp"] = q0@g[k+"_saved_bp"].to_numpy()
    return row,q0,q1


def main():
    data = pd.read_csv(HERE/"net_tail_decisions.csv.gz")
    rows,states = [],[]
    for key,g in data.groupby(KEY+["scenario"]):
        g = g.sort_values("signal")
        k = dict(zip(KEY+["scenario"],key))
        row,q0,q1 = decompose(g)
        rows.append({**k,**row})
        for i in np.flatnonzero((q0+q1)>0):
            states.append({**k,**g.iloc[i][["signal","candidate","daily_loss_bp","alt_loss_bp",
                "net_gain_bp","D_bp","cost_saved_bp"]].to_dict(),"baseline_weight":q0[i],"candidate_weight":q1[i]})
    out = pd.DataFrame(rows)
    out.to_csv(HERE/"tail_attribution_summary.csv",index=False)
    pd.DataFrame(states).to_csv(HERE/"tail_attribution_states.csv",index=False)
    print(out.query("scenario=='pnl_tail' and size_rule=='fixed_total'")[
        ["adv_band","cap_band","names","tail_net_gain_bp","reordering_bp","es_change_bp","shared_tail_mass"]
    ].round(2).to_string(index=False))


if __name__=="__main__":
    main()
