"""Choose pre-submitted stock and ETF orders by scenario net wealth and absolute ES."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from order_selection import largest_prefix, prune_orders
from order_walkforward import KEY, resamples
from size_execution import BP, CAPITALS, FUNDS, account, compare, prepared_books
from split_policy import HERE
from tail_attribution import decompose

METHODS = ["mean_etf","mean_stock","zero_drift_etf"]
RATE = .03/365


def top_mean(losses, p=.05):
    a = np.atleast_2d(losses)
    if a.shape[1] == 0 or not 0 < p <= 1:
        raise ValueError("expected scenarios and tail probability in (0, 1]")
    if p == 1:
        return a.mean(axis=1)
    mass = p*a.shape[1]
    whole = int(mass)
    # Only the largest floor(mass) and one fractional boundary are needed.
    last = a.shape[1]-whole-1
    ranked = np.partition(a,last,axis=1)
    return (ranked[:,last+1:].sum(1)+(mass-whole)*ranked[:,last])/mass


def etf_cover(gap, cross, F, lower, upper):
    """Variance-minimizing two-ETF holdings, bounded in marked notional units."""
    linear = gap@cross
    try:
        target = np.linalg.solve(F,linear)
    except np.linalg.LinAlgError:
        # Collinear funds have multiple unconstrained minimizers under a sample covariance.
        target = np.linalg.lstsq(F,linear,rcond=None)[0]
    if np.all((target>=lower)&(target<=upper)):
        return target
    candidates = []
    for j in (0,1):
        i = 1-j
        for edge in [lower[j],upper[j]]:
            z = np.empty(2)
            z[j] = edge
            # A zero-variance fund has zero covariance with every return in this sample.
            free = (linear[i]-F[i,j]*edge)/F[i,i] if F[i,i] > 0 else 0.
            z[i] = np.clip(free,lower[i],upper[i])
            candidates.append(z)
    points = np.array(candidates)
    values = ((points@F)*points).sum(1)-2*(points@linear)
    return points[np.argmin(values)]


@dataclass
class Scenarios:
    first_prices: np.ndarray
    second_prices: np.ndarray
    option_value: np.ndarray
    trade_spread: np.ndarray
    impact_unit: np.ndarray
    sell_tax: np.ndarray | None = None
    first_rate: float = RATE
    second_rate: float = RATE
    execution: object | None = None
    decision: int = 0
    known_cash_per_unit: np.ndarray | None = None

    def wealth_and_cost(self,orders,held,cash,capital):
        """All candidate orders have fixed units submitted before observing the first shock."""
        magnitude = abs(orders)
        cost = magnitude@self.trade_spread.T+(magnitude**1.5)@self.impact_unit.T*np.sqrt(capital)
        if self.execution is not None:
            cost+=self.execution.extra(orders,self.first_prices,self.decision)
        if self.sell_tax is not None:
            cost += np.maximum(-orders,0.)@(self.first_prices*self.sell_tax).T
        cash_at_first=cash-self.first_rate*max(-cash,0.)
        if self.known_cash_per_unit is not None:
            cash_at_first+=held@self.known_cash_per_unit
        first_cash = cash_at_first-orders@self.first_prices.T-cost
        interest = self.second_rate*np.maximum(-first_cash,0.)
        cash_gain = orders@(self.second_prices-self.first_prices).T
        before = cash_at_first+self.second_prices@held-self.option_value
        wealth = before[None,:]+cash_gain-cost-interest
        return wealth,cost+interest

    def score(self,orders,held,cash,capital):
        wealth,cost=self.wealth_and_cost(orders,held,cash,capital)
        return top_mean(-wealth),wealth.mean(1),-cost.mean(1)


def scenarios(path):
    n = len(path.sigma)-len(FUNDS)
    first = 1+path.history_returns[:-1]
    second = first*(1+path.history_returns[1:])
    fees = np.r_[np.full(n,.0005),np.full(len(FUNDS),.0001)]
    output = []
    for s in range(len(path.prices)-2):
        mark = path.prices[s]
        p1,p2 = first*mark,second*mark
        calls = path.option_value(p2[:,:n],s+2)
        output.append(Scenarios(p1,p2,calls,p1*fees,p1**1.5*(.2*path.sigma/np.sqrt(path.adv[s]))))
    return output


class Selector:
    def __init__(self,cov,capital,scenes,ref_states,method,allow_funds=True):
        n = len(cov)-len(FUNDS)
        self.stock_cov = np.ascontiguousarray(cov[:n,:n])
        self.cross, self.fund_cov = cov[:n,n:],cov[n:,n:]
        self.sigma = np.sqrt(self.stock_cov.diagonal())
        self.capital,self.scenes,self.reference,self.method = capital,scenes,ref_states,method
        self.allow_funds=allow_funds
        self.log = []

    def __call__(self,k,T,spot,held,delta,capacity,adv,cash,receivable_gap=0.):
        n = len(delta)
        need = delta-held[:n]
        full = np.clip(need,-capacity[:n],capacity[:n])
        etf_held,etf_capacity = held[n:],capacity[n:]
        close_etf = np.clip(-etf_held,-etf_capacity,etf_capacity)
        if k==T:
            return np.r_[full,close_etf]
        scene = self.scenes[k-1]
        ref_position,ref_cash = self.reference[k-1]
        ref_order = np.r_[np.clip(delta-ref_position[:n],-capacity[:n],capacity[:n]),np.zeros(2)]
        if scene.execution is not None:
            ref_order=scene.execution.round_order(ref_order,ref_position,capacity)
        budget = scene.score(ref_order[None,:],ref_position,ref_cash,self.capital)[0][0] + receivable_gap
        if self.method=="paired_orders":
            from paired_orders import candidates,select
            order=scene.execution.round_order(np.r_[full,close_etf],held,capacity)
            value=order*spot
            stock_value=value[:n]
            charges=(abs(stock_value)*(.0005+.2*self.sigma*np.sqrt(abs(stock_value)*self.capital/adv[:n]))+
                     np.maximum(-stock_value,0.)*scene.sell_tax[:n]+
                     scene.execution.per_asset_supplement(order,spot,k)[:n])
            choices=candidates(order,stock_value,charges,self.stock_cov)
            risk,_,_=scene.score(choices,held,cash,self.capital)
            index,failed=select(risk,budget,1e-12)
            self.log.append(dict(infeasible=failed,excess=(risk[index]-budget)*BP,
                                 stock="paired",overlay="close",etf_order=False,
                                 pairs=index,available_pairs=len(choices)-1))
            return choices[index].copy()
        x,q = need*spot[:n],full*spot[:n]
        cap_var = (.0005**2)/T
        cost = abs(q)*(.0005+.2*self.sigma*np.sqrt(abs(q)*self.capital/adv[:n]))
        marginal,_ = prune_orders(x,q,cost,self.stock_cov,cap_var)
        largest,_ = largest_prefix(x,q,self.stock_cov,cap_var)
        stock_choices = [np.zeros_like(full),full/2,full,full*largest,full*marginal]
        lo = np.maximum(0.,etf_held-etf_capacity)*spot[n:]
        hi = (etf_held+etf_capacity)*spot[n:]
        orders,labels = [],[]
        for label,stock in zip(["hold","half","full","largest","marginal"],stock_choices):
            fund_orders = [("keep",np.zeros(2))]
            if self.method!="mean_stock" and self.allow_funds:
                cover = etf_cover(x-stock*spot[:n],self.cross,self.fund_cov,lo,hi)
                fund_orders += [("close",close_etf),("cover",cover/spot[n:]-etf_held)]
            for overlay,etf in fund_orders:
                order = np.r_[stock,etf]
                order[abs(order)<1e-14]=0.
                labels.append((label,overlay))
                orders.append(order)
        orders = np.asarray(orders)
        if scene.execution is not None:
            orders=scene.execution.round_order(orders,held,capacity)
        es,mean,carry = scene.score(orders,held,cash,self.capital)
        excess = es-budget
        stress_log = {}
        if self.method in ("local_guard_etf", "whole_guard_etf"):
            baseline=np.r_[full,close_etf]
            if scene.execution is not None:
                baseline=scene.execution.round_order(baseline,held,capacity)
            def fee(order):
                value=abs(order)*spot
                linear=np.r_[np.full(n,.0005),np.full(len(spot)-n,.0001)]
                sigma=np.sqrt(np.r_[self.stock_cov.diagonal(),self.fund_cov.diagonal()])
                cost=(value*linear+.2*sigma*value*np.sqrt(value*self.capital/adv)).sum(axis=-1)
                if scene.sell_tax is not None:
                    cost+=np.maximum(-order,0.)@(spot*scene.sell_tax)
                if scene.execution is not None:
                    cost+=scene.execution.extra(np.atleast_2d(order),spot[None,:],k)[:,0].reshape(np.shape(cost))
                return cost
            if self.method == "whole_guard_etf":
                difference = held - ref_position
                accrued_cash = cash - ref_cash - scene.first_rate * (max(-cash,0.) - max(-ref_cash,0.))
                if scene.known_cash_per_unit is not None:
                    accrued_cash += difference @ scene.known_cash_per_unit
                wealth_gap = accrued_cash + difference @ spot + receivable_gap
                exposure = (difference + orders - ref_order) @ spot
                adverse = fee(orders) - fee(ref_order) - wealth_gap + .10 * abs(exposure)
                stress_log["whole_stress_shortfall_bp"] = adverse * BP
            else:
                adverse=fee(orders)-fee(baseline)+.10*abs((orders-baseline)@spot)
            excess=np.maximum(excess,adverse)
        eligible = excess<=1e-12
        turnover = abs(orders)@spot
        score = carry if self.method=="zero_drift_etf" else mean
        if eligible.any():
            # Use minimum turnover for equal economic objectives at machine precision.
            top = score[eligible].max()
            tied = eligible&(score>=top-1e-14)
        else:
            tied = excess<=excess.min()+1e-14
        pick = np.argmin(np.where(tied,turnover,np.inf))
        selected_stress = {name: float(values[pick]) for name, values in stress_log.items()}
        self.log.append(dict(infeasible=not eligible.any(),excess=(es[pick]-budget)*BP,
            stock=labels[pick][0],overlay=labels[pick][1],etf_order=abs(orders[pick,n:]).max()>1e-14,
            **selected_stress))
        return orders[pick].copy()


def replay(cov,path,capital,methods=METHODS,scenes=None,audits=None,sell_tax=None,execution=None):
    zero = np.zeros((len(FUNDS),len(cov)-len(FUNDS)))
    reference = []
    daily = account(path,capital,1,zero,"lag_limits_long",state_history=reference,sell_tax=sell_tax,execution=execution)
    if scenes is None:
        scenes = scenarios(path)
    rows = []
    for method in methods:
        choose = Selector(cov,capital,scenes,reference,method)
        audit = [] if audits is not None else None
        states = []
        book = account(path,capital,1,zero,"lag_limits_long",joint_policy=choose,audit=audit,state_history=states,sell_tax=sell_tax,execution=execution)
        if audits is not None:
            audits[method]=audit
        pair = compare(daily,book)
        calendar_days = path.calendar_days.sum()
        for name,ledger,balances in [("daily",daily,reference),("alt",book,states)]:
            debt = np.maximum(0.,[-cash for _,cash in balances])
            average = np.dot(debt[:-1],path.calendar_days)/calendar_days
            np.testing.assert_allclose(average,ledger["funding"]*365/(.03*calendar_days),atol=1e-12)
            pair[name+"_mean_debt_pct"] = 100*average
            pair[name+"_peak_debt_pct"] = 100*debt.max()
        log = choose.log
        counts = {f"stock_{kind}":sum(r["stock"]==kind for r in log)
                  for kind in ["hold","half","full","largest","marginal"]}
        pair.update(method=method,decisions=len(log),infeasible=sum(r["infeasible"] for r in log),
                    nonzero_etf_days=sum(r["etf_order"] for r in log),sum_excess_bp=sum(r["excess"] for r in log),
                    **counts)
        if method=="paired_orders":
            pair.update(deferred_pairs=sum(r["pairs"] for r in log),
                        eligible_pairs=sum(r["available_pairs"] for r in log))
            # Use positions held before each realized return, including cash dividends.
            delta_units=np.stack([a[0]-b[0] for a,b in zip(states[:-1],reference[:-1])])
            relative_value=delta_units*path.prices[:-1]
            r=(np.diff(path.prices,axis=0)+path.cash_dividends[1:])/path.prices[:-1]
            nf=len(FUNDS)
            beta=np.linalg.solve(cov[-nf:,-nf:],cov[-nf:,:-nf]).T
            factor_position=relative_value[:,:-nf]@beta+relative_value[:,-nf:]
            factor_bp=BP*np.sum(factor_position*r[:,-nf:])
            residual=r[:,:-nf]-r[:,-nf:]@beta.T
            residual_bp=BP*np.sum(relative_value[:,:-nf]*residual)
            np.testing.assert_allclose(factor_bp+residual_bp,-pair["D_bp"],atol=1e-8)
            pair.update(factor_holding_bp=factor_bp,residual_holding_bp=residual_bp)
        rows.append(pair)
    return rows


def summarize(data):
    results = []
    for cutoff in ["all","matched_86"]:
        subset = data if cutoff=="all" else data[data.signal>="2018-12-13"]
        for key,g in subset.groupby(KEY+["method"]):
            row,_,_ = decompose(g)
            row.update(infeasible_share=g.infeasible.sum()/g.decisions.sum(),
                etf_trade_share=g.nonzero_etf_days.sum()/g.decisions.sum(),
                mean_saved_bp=g.cost_saved_bp.mean(),daily_fills=g.daily_fills.mean(),alt_fills=g.alt_fills.mean(),
                terminal_residual_bp=g.residual_bp.mean(),
                **{col:g[col].mean() for col in ["daily_mean_debt_pct","alt_mean_debt_pct",
                    "daily_peak_debt_pct","alt_peak_debt_pct","commission_saved_bp","spread_saved_bp",
                    "impact_saved_bp","funding_saved_bp"]})
            idx = resamples(len(g))
            g = g.sort_values("signal")
            g0,g1 = g.daily_loss_bp.to_numpy(),g.alt_loss_bp.to_numpy()
            effects = top_mean(g1[idx])-top_mean(g0[idx])
            row["es_diff_lo"], row["es_diff_hi"] = np.quantile(effects,[.025,.975])
            net = g.net_gain_bp.to_numpy()
            row["net_lo"],row["net_hi"] = np.quantile(net[idx].mean(1),[.025,.975])
            # An influence diagnostic, kept separate from the main series.
            kept = g.signal.ne("2024-09-20").to_numpy()
            row["es_change_without_sep24_bp"] = float((top_mean(g1[kept])-top_mean(g0[kept]))[0])
            row["net_without_sep24_bp"] = net[kept].mean()
            results.append(dict(zip(KEY+["method"],key))|{"period":cutoff}|row)
    return pd.DataFrame(results)


def main():
    rows = []
    for entry,cov,path in prepared_books():
        if path is None:
            continue
        scenes = scenarios(path)
        cache = {}
        for size_rule,size in CAPITALS.items():
            capital = size if size_rule=="fixed_total" else size*entry["names"]
            if capital not in cache:
                cache[capital]=replay(cov,path,capital,scenes=scenes)
            rows.extend({**entry,"size_rule":size_rule,"capital_cny":capital,**r} for r in cache[capital])
    data = pd.DataFrame(rows)
    assert len(data)==122*8*len(METHODS)*len(CAPITALS)
    assert not data.duplicated(KEY+["signal","method"]).any()
    data.to_csv(HERE/"conditional_tail_windows.csv.gz",index=False,float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    out = summarize(data)
    out.to_csv(HERE/"conditional_tail_summary.csv",index=False)
    print(out.query("size_rule=='fixed_total' and period=='matched_86' and method=='mean_etf'")[
        ["adv_band","cap_band","names","windows","mean_gain_bp","mean_saved_bp","es_change_bp","infeasible_share"]
    ].round(3).to_string(index=False))


if __name__=="__main__":
    main()
