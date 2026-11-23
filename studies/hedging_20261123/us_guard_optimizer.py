"""Whole-share candidates from a continuous upper bound with full-book ES and shock constraints."""
from functools import partial

import numpy as np
from scipy.optimize import linprog

from us_joint_hedge import BP, EQUITY_SLIPPAGE, commission

SHOCK = .10
TOL = 1e-7  # basis points of initial notional


def stress_values(book, ref, ref_order, spot, half, first_rate, orders, scale):
    """Dollar wealth advantage immediately after a common shock, including actual ticket minima."""
    def before(b):
        return b.cash-first_rate*max(0.,-b.cash)+b.receivable+spot@b.held
    unit = spot*(half+EQUITY_SLIPPAGE)
    ref_fee = commission(ref_order)+abs(ref_order)@unit
    pre = (before(book)-before(ref)+ref_fee)*scale
    gap = (book.held-ref.held-ref_order)@spot*scale
    fee = (commission(orders)+abs(orders)@unit)*scale
    exposure = gap+orders@spot*scale
    return pre-fee-SHOCK*abs(exposure), pre, gap


class TradeProblem:
    def __init__(self, m, book, inputs, scene, budget, ref, ref_order, guarded):
        self.spot, self.target, limits, self.half, live = inputs
        assert live
        self.held = book.held
        self.n = n = m.n
        scale = self.scale = BP/m.net_notional
        spot = self.spot
        gap = self.target-book.held[:n]
        self.shortfall = gap>0
        funds = book.held[n:]
        self.fund_floor = np.maximum(0,funds-limits[n:])@spot[n:]
        maximum_fund = np.maximum(gap,0)@spot[:n]+self.fund_floor
        stock_full = np.clip(gap,-limits[:n],limits[:n])
        # Buy/sell directions have separate upper bounds and an exact sign.
        lower = np.r_[np.minimum(0,stock_full), -np.minimum(funds,limits[n:])]
        upper = np.r_[np.maximum(0,stock_full), np.minimum(limits[n:],np.floor(maximum_fund/spot[n:]))]
        self.low, self.high = lower,upper
        self.assets = np.r_[np.flatnonzero(upper>0), np.flatnonzero(lower<0)]
        self.sign = np.r_[np.ones(np.count_nonzero(upper>0)), -np.ones(np.count_nonzero(lower<0))]
        sizes = np.r_[upper[upper>0], -lower[lower<0]]
        asset, sign = self.assets,self.sign
        q = len(asset)
        paths = len(scene.liability)
        f, eta, z, relax = q, q+1, q+2, q+2+paths
        self.relax = relax
        self.fee_bp = fee = self.half[asset]+EQUITY_SLIPPAGE+np.maximum(.005,.35/sizes)/spot[asset]
        ret = ((scene.p2-scene.p1)/spot)[:,asset]*sign
        cash = book.cash-max(0.,-book.cash)*scene.first_rate
        baseline = (cash+book.receivable+scene.p2@book.held-scene.liability-getattr(book,"origin",0.))*scale
        self.mean0 = baseline.mean()
        self.objective = np.zeros(relax+1)
        self.objective[:q] = fee-ret.mean(axis=0)
        self.objective[f] = scene.second_rate
        n_rows = paths+3+2*int(guarded)
        a = np.zeros((n_rows,relax+1)); b = np.zeros(n_rows)
        # Excesses above VaR and the fractional-mass ES epigraph.
        a[:paths,:q] = fee-ret
        a[:paths,f] = scene.second_rate
        a[:paths,eta] = -1
        a[:paths,z:relax] = -np.eye(paths)
        b[:paths] = baseline
        a[paths,eta] = 1
        a[paths,z:relax] = 1/(.05*paths)
        a[paths,relax] = -1
        b[paths] = budget*scale
        # Funding is charged on negative post-order cash.
        a[paths+1,:q] = sign+fee
        a[paths+1,f] = -1
        b[paths+1] = cash*scale
        # An ETF purchase competes with individual stock purchases for the same uncovered dollars.
        covers = np.r_[self.shortfall, [True,True]]
        a[paths+2,:q] = covers[asset]*sign
        b[paths+2] = (maximum_fund-funds@spot[n:])*scale
        if guarded:
            _, pre, gap0 = stress_values(book,ref,ref_order,spot,self.half,scene.first_rate,
                                        np.zeros((1,len(spot))),scale)
            for row, direction in [(paths+3,1),(paths+4,-1)]:
                a[row,:q] = fee + direction*SHOCK*sign
                a[row,relax] = -1
                b[row] = pre-direction*SHOCK*gap0
        self.a, self.b = a,b
        self.bounds = [(0,size*price*scale) for size,price in zip(sizes,spot[asset])]
        self.bounds += [(0,None),(None,None)] + [(0,None)]*paths + [(0,0)]

    def solve(self):
        def solve(c):
            return linprog(c,A_ub=self.a,b_ub=self.b,bounds=self.bounds,method="highs-ds")
        result = solve(self.objective)
        slack = 0.
        if result.status == 2:
            self.bounds[-1]=(0,None)
            obj = np.zeros_like(self.objective)
            obj[-1]=1
            feasibility = solve(obj)
            if not feasibility.success:
                raise ArithmeticError(feasibility.message)
            slack = max(0.,feasibility.fun)
            self.bounds[-1]=(0,slack+TOL)
            result = solve(self.objective)
        if not result.success:
            raise ArithmeticError(result.message)
        units = np.zeros_like(self.spot)
        values = self.sign*result.x[:len(self.assets)]/(self.spot[self.assets]*self.scale)
        np.add.at(units,self.assets,values)
        return units, slack, self.mean0-result.fun

    def admissible(self, orders):
        tol = 1e-7
        gap = self.target-self.held[:self.n]
        remaining = (np.maximum(gap-orders[:,:self.n],0)@self.spot[:self.n]) + self.fund_floor
        fund = (self.held[self.n:]+orders[:,self.n:])@self.spot[self.n:]
        return ((orders>=self.low-tol)&(orders<=self.high+tol)).all(axis=1) & (fund<=remaining+tol)


def choose(m, book, inputs, scene, budget, ref, ref_order, *, optimize, guarded):
    orders, labels = m.menu(book.held,inputs,True)
    spot = inputs[0]
    scale = BP/m.net_notional
    bound = slack = np.nan
    if optimize:
        problem = TradeProblem(m,book,inputs,scene,budget,ref,ref_order,guarded)
        u,slack,bound = problem.solve()
        candidates = [np.rint(u),np.trunc(u),np.sign(u)*np.ceil(np.abs(u))]
        for share in [.25,.50,.75]:
            full = np.r_[np.clip(inputs[1]-book.held[:m.n],-inputs[2][:m.n],inputs[2][:m.n]),
                         -np.minimum(book.held[m.n:],inputs[2][m.n:])]
            candidates.append(np.rint(share*u+(1-share)*full))
        orders = np.vstack([orders,candidates])
        labels += [("quantity_lp","quantity_lp")]*len(candidates)
        valid = problem.admissible(orders)
        orders = orders[valid]
        labels = [label for label, keep in zip(labels,valid) if keep]
    risk, mean = scene.score(orders,book)
    es_excess = (risk-budget)*scale
    stress, _, _ = stress_values(book,ref,ref_order,spot,inputs[3],scene.first_rate,orders,scale)
    breach = np.maximum(es_excess, -stress) if guarded else es_excess
    feasible = breach<=TOL
    eligible = feasible if feasible.any() else breach<=breach.min()+TOL
    mean_bp = mean*scale
    best = eligible & (mean_bp>=mean_bp[eligible].max()-TOL)
    i = np.argmin(np.where(best, np.abs(orders)@spot, np.inf))
    if optimize and feasible[i] and slack<=TOL:
        assert mean_bp[i]<=bound+1e-5
    return orders[i], dict(stock=labels[i][0], overlay=labels[i][1], infeasible=not feasible.any(),
             forecast_excess_usd=risk[i]-budget, forecast_common_adverse_bp=-stress[i],
             exact_combined_breach_bp=max(0.,breach[i]), relaxation_breach_bp=slack,
             relaxed_objective_gap_bp=bound-mean_bp[i] if optimize and feasible[i] and slack<=TOL else np.nan)


RULES = {
    "menu_guard": partial(choose,optimize=False,guarded=True),
    "quantity_es": partial(choose,optimize=True,guarded=False),
    "quantity_guard": partial(choose,optimize=True,guarded=True)
}
