"""Synthetic mechanism check: diversification of a delta-neutral short-call book.

Fixed total issuance notional, no drift, rates, dividends or trading costs.
Gaussian quadratic expansion is checked against exact Black-Scholes repricing
under correlated GBM. This is NOT a strategy or a historical backtest.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr

from split_policy import HERE

SEED, PATHS, BLOCK = 2026112302, 60000, 5000


def bs(spot, vol, tau):
    d1 = (np.log(spot) + .5*vol*vol*tau)/(vol*np.sqrt(tau))
    d2 = d1-vol*np.sqrt(tau)
    return spot*ndtr(d1)-ndtr(d2)


def simulate():
    rows = []
    # Paired random numbers across n=50/100 and across horizons; not independent trials.
    for rho in (0.0, .3, .7):
        rng = np.random.default_rng(SEED)
        acc = {(n, vol, hd): ([], []) for n in (50, 100) for vol in (.2, .6) for hd in (1, 5, 10)}
        for start in range(0, PATHS, BLOCK):
            size = min(BLOCK, PATHS-start)
            z0 = rng.normal(size=(size, 1))
            z = np.sqrt(rho)*z0+np.sqrt(1-rho)*rng.normal(size=(size, 100))
            for vol in (.2, .6):
                tau = 30/252
                delta = ndtr(.5*vol*np.sqrt(tau))
                gamma = np.exp(-.5*(.5*vol*np.sqrt(tau))**2)/np.sqrt(2*np.pi)/(vol*np.sqrt(tau))
                c0 = bs(1., vol, tau)
                for hd in (1, 5, 10):
                    h = hd/252
                    x = vol*np.sqrt(h)*z
                    s1 = np.exp(x-.5*vol*vol*h)
                    exact = bs(s1, vol, tau-h)-c0-delta*(s1-1)
                    approx = .5*gamma*(x*x-vol*vol*h)
                    for n in (50, 100):
                        a, b = acc[n, vol, hd]
                        a.append(approx[:, :n].mean(1))
                        b.append(exact[:, :n].mean(1))
        for (n, vol, hd), (a, b) in acc.items():
            quad, exact = np.concatenate(a), np.concatenate(b)
            tau, h = 30/252, hd/252
            gamma = np.exp(-.5*(.5*vol*np.sqrt(tau))**2)/np.sqrt(2*np.pi)/(vol*np.sqrt(tau))
            var_theory = .5*gamma**2*vol**4*h**2*(rho*rho+(1-rho*rho)/n)
            # E[quad]=0: mean(quad^2) is an unbiased second-moment estimator.
            variance_se = np.std(quad*quad, ddof=1)/np.sqrt(PATHS)
            zscore = (np.mean(quad*quad)-var_theory)/variance_se
            assert abs(zscore) < 5, (n, rho, vol, hd, zscore)
            # Exact option price is a martingale here. Verify no manufactured alpha.
            exact_mean_se = exact.std(ddof=1)/np.sqrt(PATHS)
            assert abs(exact.mean()) < 5*exact_mean_se
            worst = np.sort(exact)[-PATHS//20:]
            rows.append(dict(n=n, rho=rho, vol=vol, horizon_days=hd, maturity_days=30,
                paths=PATHS, quad_sd_theory_bp=np.sqrt(var_theory)*1e4, quad_sd_mc_bp=quad.std(ddof=1)*1e4,
                quadratic_second_moment_z=zscore, exact_sd_bp=exact.std(ddof=1)*1e4,
                exact_mean_loss_bp=exact.mean()*1e4, exact_mean_se_bp=exact_mean_se*1e4,
                exact_loss_ES95_bp=worst.mean()*1e4,
                systematic_variance_fraction=rho*rho/(rho*rho+(1-rho*rho)/n)))
    out = pd.DataFrame(rows)
    out.to_csv(HERE/"gamma_mechanism.csv", index=False)
    return out


if __name__ == "__main__":
    d = simulate()
    print(d[(d.vol==.2)&(d.horizon_days==5)][[
        "n", "rho", "quad_sd_theory_bp", "exact_sd_bp", "exact_loss_ES95_bp", "systematic_variance_fraction"]].to_string(index=False))
    print("Largest absolute quadratic moment z score:", d.quadratic_second_moment_z.abs().max())
