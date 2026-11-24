"""Selection diagnostics using only the existing candidate ledgers and historical rolling choices."""
import argparse
import numpy as np
import pandas as pd

from trace import HERE,PICKS,ORDER
from evaluate_uplift import annual_books,rules_for


def save(frame,name,check):
    path = HERE/(name+".csv")
    if check:
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=2e-7,rtol=1e-12,check_dtype=False)
    else:
        frame.to_csv(path,index=False,float_format="%.9f",lineterminator="\n")


def circular_weights(length,block,rng):
    # Each draw contains 155 equally weighted intact issuance months.
    starts = rng.integers(length,size=(2000,(length+block-1)//block))
    sampled = ((starts[:,:,None]+np.arange(block))%length).reshape(len(starts),-1)[:,:length]
    return np.stack([np.bincount(ids,minlength=length) for ids in sampled])/length


def measure(check):
    source = HERE.parent/"20261124_cn_portfolio_uplift"
    rolling = pd.read_csv(source/"rolling.csv").query("menu=='expanded'")
    annual = pd.read_csv(source/"annual.csv")
    prior_boot = pd.read_csv(HERE.parent/"20261124_cn_book_trigger/summary.csv").query("rule=='current'").set_index("group")
    blocks = {b:circular_weights(155,b,np.random.default_rng([12024,b])) for b in (12,24)}
    histories = {g:[] for g in ORDER}
    for y in range(2013,2026):
        for g,cash in annual_books(y):
            unit = 300*int(annual[annual.group==g].names.iloc[0])
            net = cash[:,:,0]/unit
            histories[g].append(net.reshape(-1,500,net.shape[1]).mean(axis=1))
    summary = []
    for g in ORDER:
        rules = rules_for(g)
        net = np.concatenate(histories[g])
        chosen,prior = (rules.index(PICKS.loc[g,c]) for c in ("rule","prior_rule"))
        daily = rules.index("daily")
        assert net.shape==(155,len(rules))
        gains = net[:,chosen]-net[:,daily]
        diffs = net-net[:,prior:prior+1]
        lift = diffs[:,chosen].mean()
        walk = rolling[rolling.group==g].sort_values("year")
        same_years = annual[(annual.group==g)&(annual.rule==rules[chosen])&(annual.year>=2016)].sort_values("year")
        np.testing.assert_array_equal(walk.year,same_years.year)
        np.testing.assert_array_equal(walk.books,same_years.books)
        s = dict(group=g,rule=rules[chosen],prior=rules[prior],menu=len(rules),lift=lift,
                 lift_saved=PICKS.loc[g,"incremental_saved_bp"],lift_other=PICKS.loc[g,"incremental_other_bp"],
                 fixed_gain=np.average(same_years.gain_bp,weights=walk.books),
                 rolling_gain=np.average(walk.gain_bp,weights=walk.books),
                 rolling_saved=np.average(walk.saved_bp,weights=walk.books),
                 rolling_pass=int((walk.tail_gain_bp>0).sum()),rolling_matched=int((walk.rule==rules[chosen]).sum()),
                 tail_boot=prior_boot.loc[g,"tail_all_rate"])
        np.testing.assert_allclose([gains.mean(),lift],[PICKS.loc[g,"gain_bp"],PICKS.loc[g,"uplift_bp"]],atol=1e-7)
        for b,W in blocks.items():
            draws = W@gains
            lo,hi = np.quantile(draws,[.025,.975])
            s.update({f"low{b}":lo,f"high{b}":hi})
            maxima = (W@(diffs-diffs.mean(axis=0))).max(axis=1)
            s[f"p{b}"] = (1+np.count_nonzero(maxima>=lift))/(1+len(W)) if lift>1e-8 else np.nan
        summary.append(s)
    save(pd.DataFrame(summary),"selection",check)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    measure(p.parse_args().check)
