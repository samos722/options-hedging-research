"""Re-rank the frozen report 14 menu with an annual mean-net-P&L floor."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "20261124_cn_fee_objective"
sys.path.insert(0, str(PRIOR))
import score_fees as fees


def aggregate(annual):
    table = fees.aggregate(annual).rename(columns={"passed":"tail_passed","worst_year":"worst_tail_year"})
    annotated = annual.assign(mean_ok=annual.gain_bp.ge(0),
                              joint_ok=annual.gain_bp.ge(0) & annual.tail_gain_bp.gt(0))
    by = annotated.groupby(["group","rule"],sort=False)
    floors = annotated.loc[by.gain_bp.idxmin(),["group","rule","year","gain_bp"]].rename(
        columns={"year":"worst_mean_year","gain_bp":"worst_mean_bp"})
    counts = by[["mean_ok","joint_ok"]].sum().rename(columns={"mean_ok":"mean_passed","joint_ok":"passed"})
    return table.merge(floors,on=["group","rule"],validate="one_to_one").join(counts,on=["group","rule"])


def choices(summary, annual):
    old = pd.read_csv(PRIOR/"decisions.csv").set_index("group")
    records = []
    for g,table in summary.groupby("group",sort=False):
        winner = fees.choose(table)
        linear = fees.choose(table,"linear_saved_bp")
        prior = table[table.rule==old.loc[g,"rule"]].iloc[0]
        pnl10 = table[table.rule==old.loc[g,"prior_rule"]].iloc[0]
        daily = table[table.rule=="daily"].iloc[0]
        old_years = annual[(annual.group==g)&(annual.rule==prior.rule)]
        failures = old_years[old_years.gain_bp<0]
        allowed = table[(table.scope=="physical")&(table.saved_bp>0)]
        fee = winner.saved_bp
        records.append(dict(group=g,rule=winner.rule,prior_rule=prior.rule,changed=winner.rule!=prior.rule,
            tested=int((table.scope=="physical").sum()),tail_eligible=int((allowed.tail_passed==13).sum()),
            eligible=int((allowed.passed==13).sum()),passed=winner.passed,
            worst_mean_bp=winner.worst_mean_bp,worst_mean_year=winner.worst_mean_year,
            worst_tail_bp=winner.worst_tail_bp,worst_tail_year=winner.worst_tail_year,
            gain_bp=winner.gain_bp,saved_bp=fee,saved_cny=fee*fees.unit(g),
            linear_saved_bp=winner.linear_saved_bp,impact_saved_bp=winner.impact_saved_bp,
            holding_finance_bp=winner.gain_bp-fee,pct_cost_saved=100*fee*fees.unit(g)/daily.cost_cny,
            fee_share_of_net_pct=100*fee/winner.gain_bp if winner.gain_bp>0 else np.nan,
            prior_saved_bp=prior.saved_bp,saving_given_up_bp=prior.saved_bp-fee,
            pnl_vs_prior_bp=winner.gain_bp-prior.gain_bp,prior_worst_mean_bp=prior.worst_mean_bp,
            prior_mean_failed_years=",".join(failures.year.astype(str)),linear_winner=linear.rule,
            linear_max_bp=linear.linear_saved_bp,pnl10_rule=pnl10.rule,
            fee_vs_pnl10_bp=fee-pnl10.saved_bp,pnl_vs_pnl10_bp=winner.gain_bp-pnl10.gain_bp))
    return pd.DataFrame(records)


def rolling(annual):
    calendar = pd.read_csv(fees.obj.HERE/"training_calendar.csv")
    rows = []
    for g,data in annual.groupby("group",sort=False):
        for year in range(2016,2026):
            seen = calendar[(calendar.group==g)&(calendar.year<year)&(calendar.available_after_close<year*10000+101)]
            hist = data[data.year.isin(seen.year)]
            assert len(seen)==hist.year.nunique()>0
            pick = fees.choose(aggregate(hist))
            r = data[(data.year==year)&(data.rule==pick.rule)].iloc[0]
            rows.append(dict(group=g,year=year,known_years=len(seen),rule=pick.rule,gain_bp=r.gain_bp,
                             tail_gain_bp=r.tail_gain_bp,saved_bp=r.saved_bp,mean_ok=r.gain_bp>=0,
                             tail_ok=r.tail_gain_bp>0,joint_ok=(r.gain_bp>=0 and r.tail_gain_bp>0)))
    return pd.DataFrame(rows)


def month_tests(picks, annual):
    rng = np.random.default_rng(1414)
    boots = 1000
    annual_idx = annual.set_index(["group","year","rule"]).sort_index()
    candidates = {g:list(dict.fromkeys([r.rule,r.prior_rule,r.linear_winner]))
                  for g,r in picks.set_index("group").iterrows()}
    all_years = {(g,k):np.ones((boots,2),bool) for g,names in candidates.items() for k in names}
    saved_total = {key:np.zeros(boots) for key in all_years}
    records = []
    for year in fees.YEARS:
        m = 11 if year==2025 else 12
        draws = rng.integers(m,size=(boots,m))
        weights = np.stack([np.bincount(row,minlength=m) for row in draws])
        for g,labels,cash in fees.year_cash(year):
            u = fees.unit(g)
            net = cash[:,:,0]
            ix = labels.index("daily")
            k = len(net)//20
            # Independent reconstruction of every annual gate from the 500-book monthly blocks.
            means = net.mean(axis=0)
            tails = np.partition(net,k-1,axis=0)[:k].mean(axis=0)
            gains,tail_gains = (means-means[ix])/u,(tails-tails[ix])/u
            source = annual_idx.loc[(g,year)].loc[labels]
            for true,col in ((gains,"gain_bp"),(tail_gains,"tail_gain_bp")):
                np.testing.assert_allclose(true,source[col],rtol=0,atol=1e-7)
            np.testing.assert_array_equal(gains>=0,source.gain_bp>=0)
            np.testing.assert_array_equal(tail_gains>0,source.tail_gain_bp>0)
            def resample_es(x):
                order = np.argsort(x,kind="stable")
                return fees.resampled_tail(x[order],order//500,weights,k)
            base_es = resample_es(net[:,ix])
            for rule in candidates[g]:
                j = labels.index(rule)
                mean = weights @ (net[:,j]-net[:,ix]).reshape(m,500).mean(axis=1)/(m*u)
                tail = (resample_es(net[:,j])-base_es)/u
                saved_total[g,rule] += weights @ (cash[:,ix,1]-cash[:,j,1]).reshape(m,500).mean(axis=1)/u
                ok = np.column_stack((mean>=0,tail>0))
                all_years[g,rule] &= ok
                records.append(dict(group=g,rule=rule,year=year,mean_rate=ok[:,0].mean(),tail_rate=ok[:,1].mean(),
                                    joint_rate=ok.all(axis=1).mean(),mean_p025=np.quantile(mean,.025),
                                    mean_p975=np.quantile(mean,.975),tail_p025=np.quantile(tail,.025),
                                    tail_p975=np.quantile(tail,.975)))
        print("Reconciled the menu and resampled",year,flush=True)
    summary = []
    for (g,rule),ok in all_years.items():
        lo,hi = np.quantile(saved_total[g,rule]/155,[.025,.975])
        summary.append(dict(group=g,rule=rule,mean_all13_rate=ok[:,0].mean(),tail_all13_rate=ok[:,1].mean(),
                            joint_all13_rate=ok.all(axis=1).mean(),saved_p025=lo,saved_p975=hi))
    return pd.DataFrame(summary),pd.DataFrame(records)


def write(df,name,check):
    from io import StringIO
    path = HERE/(name+".csv")
    rendered = df.to_csv(index=False,float_format="%.9f",lineterminator="\n")
    if check:
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(rendered)),pd.read_csv(path),rtol=1e-12,atol=1e-7)
    else:
        path.write_bytes(rendered.encode("utf-8"))


def main(check):
    annual = pd.read_csv(PRIOR/"annual.csv")
    assert not annual.duplicated(["group","rule","year"]).any()
    summary = aggregate(annual)
    picks = choices(summary,annual)
    walk = rolling(annual)
    boots,by_year = month_tests(picks,annual)
    old = boots.rename(columns={"rule":"prior_rule","joint_all13_rate":"prior_joint_rate"})
    picks = picks.merge(boots,on=["group","rule"],validate="one_to_one").merge(
        old[["group","prior_rule","prior_joint_rate"]],on=["group","prior_rule"],validate="one_to_one")
    picks = picks.join(walk.groupby("group").joint_ok.sum().rename("rolling_joint"),on="group")
    selected = annual.merge(picks[["group","rule"]],on=["group","rule"],validate="many_to_one")
    for df,name in ((summary,"summary"),(picks,"decisions"),(selected,"selected_annual"),(walk,"rolling"),
                    (boots,"bootstrap"),(by_year,"bootstrap_annual")):
        write(df,name,check)
    print(picks[["group","rule","saved_bp","worst_mean_bp","joint_all13_rate","rolling_joint"]].to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    main(p.parse_args().check)
