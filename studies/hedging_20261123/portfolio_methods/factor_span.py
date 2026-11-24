"""Diagnostic lower bound for matching systematic curvature with stocks/one ETF.

This deliberately demanding equality hedge is NOT the proposed optimal strategy.
Costs below omit impact, funding and finite-book idiosyncratic risk, so they are
optimistic bounds on this particular equality problem, not on all hedges.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from split_policy import HERE


def run():
    rows = []
    for n in (50, 100):
        for spread in (0., .1, .3, .6):
            stock_beta = .15*np.linspace(1-spread, 1+spread, n)
            vol = np.sqrt(stock_beta**2+.20**2)
            for maturity in (30, 252):
                tau = maturity/252
                gamma = np.exp(-.5*(.5*vol*np.sqrt(tau))**2)/np.sqrt(2*np.pi)/(vol*np.sqrt(tau))
                target = np.mean(gamma*stock_beta**2)
                for etf in (False, True):
                    beta = np.r_[stock_beta, .15] if etf else stock_beta
                    fee = np.r_[np.full(n, .0005), .0001] if etf else np.full(n, .0005)
                    # u has zero first-order factor loading but supplies the missing
                    # second Hermite coefficient of the delta-hedged option book.
                    A = np.vstack([beta, beta**2])
                    rhs = np.array([0., target])
                    res = linprog(np.r_[fee, fee], A_eq=np.c_[A, -A], b_eq=rhs,
                                  bounds=(0, None), method="highs")
                    row = dict(n=n, beta_spread=spread, maturity_days=maturity, include_etf=etf,
                               systematic_gamma_target=target, status=res.status, feasible=res.success)
                    if res.success:
                        u = res.x[:len(beta)]-res.x[len(beta):]
                        err = np.max(np.abs(A@u-rhs))
                        assert err < 1e-9
                        row.update(min_fee_bp=res.fun*1e4, adjustment_turnover=np.abs(u).sum(),
                                   largest_abs_stock_adjustment=np.abs(u[:n]).max(), equality_error=err)
                        # Two equality constraints admit a basic solution with two
                        # signed assets. Independently enumerate all feasible pairs;
                        # the best pair need NOT use the lowest available beta.
                        pair_costs = []
                        for i in range(len(beta)):
                            for j in range(i+1, len(beta)):
                                if beta[i] != beta[j]:
                                    pair_costs.append(target/abs(beta[j]-beta[i])*(fee[i]/beta[i]+fee[j]/beta[j]))
                        np.testing.assert_allclose(res.fun, min(pair_costs), atol=1e-10, rtol=1e-9)
                    else:
                        assert spread == 0 and res.status == 2
                    rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(HERE/"factor_span.csv", index=False)
    print(d[(d.n==100)&(d.maturity_days==30)][[
        "beta_spread", "include_etf", "feasible", "min_fee_bp", "adjustment_turnover"]].to_string(index=False))


if __name__ == "__main__":
    run()
