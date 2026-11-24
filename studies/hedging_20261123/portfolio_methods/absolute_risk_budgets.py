"""Re-optimize expected net gain with progressively larger absolute loss allowances."""
import numpy as np
import pandas as pd
from portfolio_methods.net_tail_selection import load, POLICIES
from order_walkforward import KEY, walk, aggregate
from split_policy import HERE


def main():
    budgets = {"plus_"+str(n):n for n in [0,5,10,25]}
    scenarios = {k:("net_gain_bp",False,True) for k in budgets}
    dates = walk(load(),POLICIES,scenarios,budgets)
    dates["allowance_bp"]=dates.scenario.map(budgets)
    base = pd.read_csv(HERE/"net_tail_decisions.csv.gz")
    orig = base[base.scenario.eq("pnl_tail")].merge(dates[dates.allowance_bp.eq(0)],
        on=KEY+["signal"],suffixes=("_old","_new"),validate="one_to_one")
    assert len(orig)==len(dates)//4 and orig.candidate_old.eq(orig.candidate_new).all()
    assert (dates.train_es_increase_bp<=dates.allowance_bp+1e-8).all()
    dates.to_csv(HERE/"absolute_budget_decisions.csv.gz",index=False,float_format="%.12g",
                 compression={"method":"gzip","mtime":0})
    result = aggregate(dates,POLICIES)
    result["allowance_bp"]=result.scenario.map(budgets)
    result["excess_over_budget_bp"]=result.es_increase_bp-result.allowance_bp
    result["upper_excess_over_budget_bp"]=result.esdiff_hi-result.allowance_bp
    result.to_csv(HERE/"absolute_budget_summary.csv",index=False)
    fixed = result[result.size_rule.eq("fixed_total")]
    print(fixed.groupby("allowance_bp").agg(min_gain=("net_gain_bp","min"),max_gain=("net_gain_bp","max"),
        point_pass=("excess_over_budget_bp",lambda v:sum(v<=0)),upper_pass=("upper_excess_over_budget_bp",lambda v:sum(v<=0))).round(2))


if __name__=="__main__":
    main()
