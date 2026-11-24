"""Transfer a full-account stress constraint to the matched Shenzhen portfolio styles."""
import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_intraday_styles import KEY
from china_preclose_pilot import intraday_window
from conditional_tail_policy import Selector, top_mean
from size_execution import BP, CAPITALS, account, compare, matched_groups, prepared_books
from split_policy import HERE
from style_calendar_bounds import simultaneous


def evaluate(entry, cov, path, scenes, _, execution, taxes):
    capital = CAPITALS["fixed_total"]
    names = len(path.members)
    args = (path, capital, 1, np.zeros((2,names)), "lag_limits_long")
    settings = dict(sell_tax=taxes,execution=execution)
    reference, daily_orders = [], []
    daily = account(*args,state_history=reference,audit=daily_orders,**settings)
    records = []
    for method in ("local_guard_etf","whole_guard_etf"):
        policy = Selector(cov,capital,scenes,reference,method)
        states, orders = [], []
        result = account(*args,state_history=states,audit=orders,joint_policy=policy,**settings)
        # Reprice both self-financing accounts at the two extreme common returns.
        for k,log in enumerate(policy.log, start=1):
            if method != "whole_guard_etf":
                break
            scene = scenes[k-1]
            spot = path.preclose_prices[k]
            capacity = np.where(path.preclose_tradable[k],.01*path.adv[k-1]/(capital*spot),0.)
            def shocked_wealth(state, submitted):
                held, cash = state
                order = execution.round_order(np.clip(submitted,-capacity,capacity),held,capacity)
                value = order*spot
                charge = (abs(value)*np.r_[np.full(names,.0005),.0001,.0001] +
                          np.maximum(-value,0.)*scene.sell_tax +
                          .2*path.sigma*abs(value)*np.sqrt(abs(value)*capital/path.adv[k-1]))
                fee = charge.sum() + execution.per_asset_supplement(order,spot,k).sum()
                cash += held @ path.cash_dividends[k] - max(-cash,0.)*scene.first_rate - value.sum() - fee
                return cash + np.array([.90,1.10])*((held+order)@spot)
            diff = (shocked_wealth(states[k-1],orders[k-1][0]) -
                    shocked_wealth(reference[k-1],daily_orders[k-1][0]))
            stress = -diff.min()*BP
            np.testing.assert_allclose(stress,log["whole_stress_shortfall_bp"],atol=1e-8)
            if not log["infeasible"]:
                assert stress <= 2e-8 and log["excess"] <= 2e-8
        metrics = compare(daily,result)
        records.append(dict(method=method,net_gain_bp=metrics["net_gain_bp"],cost_saved_bp=metrics["cost_saved_bp"],
            gross_holding_gain_bp=-metrics["D_bp"],daily_loss_bp=-daily["net"]*BP,alt_loss_bp=-result["net"]*BP,
            infeasible=sum(r["infeasible"] for r in policy.log),decisions=len(policy.log),
            daily_tickets=daily["fills"],alt_tickets=result["fills"]))
    return records


def main():
    def groups(adv,cap,date):
        return (g for g in matched_groups(adv,cap,date) if g[:2] == ("high","large"))

    output = []
    cash = CashDistributions.load()
    for year in (2024,2025):
        original = pd.read_csv(HERE/f"china_intraday_styles_{year}_windows.csv.gz").query(
            "method=='local_guard_etf' and adv_band=='high' and cap_band=='large'").set_index(KEY)
        source = inputs(year)
        dates = sorted(original.index.unique("signal"))
        for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=dates,group_builder=groups,**source):
            key = tuple(entry[f] for f in KEY)
            if key not in original.index:
                continue
            assert cash.reconcile(path)[0] == "complete"
            rows = intraday_window(entry,cov,path,source,True,evaluate)
            base = original.loc[key]
            shared = ["net_gain_bp","cost_saved_bp","daily_loss_bp","alt_loss_bp"]
            np.testing.assert_allclose([rows[0][s] for s in shared],base[shared].to_numpy(float),atol=1e-8)
            output.extend(dict(zip(KEY,key)) | dict(year=year) | row for row in rows)
        assert sum(r["year"] == year for r in output) == 2*len(original)
    w = pd.DataFrame(output)
    assert not w.duplicated(KEY+["method"]).any()
    np.testing.assert_allclose(w.net_gain_bp,w.cost_saved_bp+w.gross_holding_gain_bp,atol=1e-8)
    w.to_csv(HERE/"china_full_stress_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    results = []
    for period, frame in [(str(y),g) for y,g in w.groupby("year")] + [("pooled",w)]:
        for (names,method),g in frame.groupby(["names","method"]):
            b,a = top_mean(g[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
            results.append(dict(period=period,names=names,method=method,windows=len(g),net_gain_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),gross_holding_gain_bp=g.gross_holding_gain_bp.mean(),
                daily_es95_bp=b,alt_es95_bp=a,es_change_bp=a-b,infeasible=g.infeasible.sum(),decisions=g.decisions.sum(),
                daily_tickets=g.daily_tickets.mean(),alt_tickets=g.alt_tickets.mean()))
    summary = pd.DataFrame(results)
    summary.to_csv(HERE/"china_full_stress_summary.csv",index=False)
    calendar = pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_coverage.csv") for y in (2024,2025)])
    previous = pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_windows.csv.gz") for y in (2024,2025)])
    family = pd.concat([previous,w[w.method.eq("whole_guard_etf")]],ignore_index=True)
    assert not family.duplicated(KEY+["method"]).any()
    bounds = pd.concat([simultaneous(family,calendar,block) for block in (3,6)])
    assert len(bounds)==2*34
    bounds.to_csv(HERE/"china_full_stress_bounds.csv",index=False)
    print(summary.round(3).to_string(index=False))


if __name__=="__main__":
    main()
