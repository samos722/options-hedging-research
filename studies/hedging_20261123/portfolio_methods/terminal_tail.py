"""Scenario terminal wealth with a return to daily hedging after the current decision."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import ndtr
from conditional_tail_policy import RATE, replay, summarize, top_mean
from size_execution import prepared_books
from split_policy import HERE


@njit(cache=True)
def terminal_wealth(orders,held,cash,capital,price,delta,adv,sigma,final_call):
    horizon,count,assets = price.shape[0]-1,price.shape[1],price.shape[2]
    wealth = np.empty((len(orders),count))
    costs = np.empty_like(wealth)
    impact = .2*sigma*np.sqrt(capital/adv)
    cap = .01*adv/capital
    for j in range(count):
        for m in range(len(orders)):
            bank = cash
            charges = 0.
            position = held.copy()
            for step in range(1,horizon+1):
                funding = RATE*max(-bank,0.)
                bank -= funding
                charges += funding
                for i in range(assets):
                    if step==1:
                        q = orders[m,i]
                    else:
                        target = delta[step-1,j,i] if i<assets-2 else 0.
                        limit = cap[i]/price[step-1,j,i]
                        q = max(-limit,min(limit,target-position[i]))
                    if abs(q)<1e-14:
                        continue
                    value = q*price[step,j,i]
                    mag = abs(value)
                    rate = .0005 if i<assets-2 else .0001
                    cost = mag*(rate+impact[i]*np.sqrt(mag))
                    bank -= value+cost
                    charges += cost
                    position[i] += q
            wealth[m,j] = bank+position@price[-1,j]-final_call[j]
            costs[m,j] = charges
    return wealth,costs


@dataclass
class TerminalScene:
    p: np.ndarray
    delta: np.ndarray
    adv: np.ndarray
    sigma: np.ndarray
    final_call: np.ndarray

    def score(self,orders,held,cash,capital):
        wealth,cost = terminal_wealth(orders,held,cash,capital,self.p,self.delta,self.adv,self.sigma,self.final_call)
        return top_mean(-wealth),wealth.mean(1),-cost.mean(1)


def terminal_scenes(path):
    full = len(path.prices)-1
    ret = path.history_returns
    n = len(path.sigma)-2
    result = []
    for s in range(full-1):
        left = full-s
        count = len(ret)-left+1
        paths = [np.broadcast_to(path.prices[s],(count,n+2))]
        for k in range(left):
            paths.append(paths[-1]*(1+ret[k:k+count]))
        p = np.stack(paths)
        horizons = np.arange(s,s+left)
        scales = path.sigma[:n]*np.sqrt(path.expiry_days-horizons[:,None,None])
        deltas = ndtr(np.log(p[:-1,:,:n]/path.strike)/scales+.5*scales)
        deltas *= 1/n if path.weights is None else path.weights
        result.append(TerminalScene(p,np.ascontiguousarray(deltas),path.adv[s],path.sigma,
                                    path.option_value(p[-1,:,:n],full)))
    return result


def main():
    rows = []
    for entry,cov,path in prepared_books():
        if path is None or entry["adv_band"]!="high" or entry["names"]!=100:
            continue
        r, = replay(cov,path,150e6,["mean_etf"],terminal_scenes(path))
        rows.append({**entry,**r,"size_rule":"fixed_total","method":"terminal_mean_etf"})
    data = pd.DataFrame(rows)
    assert len(data)==244
    data.to_csv(HERE/"terminal_tail_windows.csv.gz",index=False,float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    out = summarize(data)
    out.to_csv(HERE/"terminal_tail_summary.csv",index=False)
    print(out.query("period=='matched_86'")[["cap_band","mean_gain_bp","mean_saved_bp","es_change_bp",
        "es_diff_lo","es_diff_hi","infeasible_share","es_change_without_sep24_bp"]].round(2).to_string(index=False))


if __name__=="__main__":
    main()
