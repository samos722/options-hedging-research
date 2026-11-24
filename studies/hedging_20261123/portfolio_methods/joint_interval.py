"""Frozen finite-interval stock/ETF hedges. Run directly with numpy, scipy and pandas."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

HERE = Path(__file__).resolve().parents[1]
STATES, BRANCHES, DAYS, BOOTS = 96, 256, 5, 499
LEVELS = (300, 3000)
METHODS = ("stocks", "overlay", "joint_linear", "joint_exact")


def bs(spot, vol, days):
    scale = vol * np.sqrt(days / 252)
    d1 = np.log(spot) / scale + scale / 2
    return spot * ndtr(d1) - ndtr(d1 - scale), ndtr(d1)


def geometry(n, sectors):
    group = np.arange(n) % sectors
    load = np.zeros((n + 1 + sectors, 1 + sectors))
    load[:, 0] = .16
    load[np.arange(n), 1 + group] = .14
    load[n + 1:, 1:] = np.eye(sectors) * .14
    idio = np.r_[np.full(n, .24), .035, np.full(sectors, .055)]
    shared = load @ load.T
    cov = shared + np.diag(idio ** 2)
    h = DAYS / 252
    # Covariance of simple returns is low rank plus a positive diagonal.
    values, vectors = np.linalg.eigh(np.expm1(shared * h))
    keep = values > 1e-13
    basis = vectors[:, keep] * np.sqrt(values[keep])
    diagonal = np.exp(shared.diagonal() * h) * np.expm1(idio ** 2 * h)
    A = np.expm1(cov*h)
    np.testing.assert_allclose(basis @ basis.T + np.diag(diagonal), A, atol=1e-14)
    return load, idio, cov, A, basis, diagonal


def solve(k, basis, diagonal, held, lo, hi, fee, risk):
    # Minimize (1/2) u'Au - k'u + fee/risk |u-held| with box constraints.
    penalty = fee / risk
    def dual(z):
        v = k - basis @ z
        residual = v - diagonal * held
        u = np.clip(held + np.sign(residual) * np.maximum(abs(residual)-penalty, 0.)/diagonal, lo, hi)
        value = .5*(z@z) + (v-.5*diagonal*u)@u - penalty@abs(u-held)
        return value, z - u @ basis, u
    def objective(z):
        value, grad, _ = dual(z)
        return value*1e6, grad*1e6
    fit = minimize(objective, held @ basis, method="L-BFGS-B", jac=True,
                   options={"gtol":1e-6, "ftol":1e-15,"maxiter":250,"maxls":50})
    _, grad, u = dual(fit.x)
    if np.max(abs(grad)) > 1e-7 or not np.all(np.isfinite(u)):
        raise RuntimeError(f"Unresolved dual residual {np.max(abs(grad))}: {fit.message}")
    return u


def shock(rng, load, idio, days, shape):
    common = rng.standard_normal((*shape, load.shape[1]))
    residual = rng.standard_normal((*shape, len(idio)))
    variance = np.sum(load**2, axis=1) + idio**2
    t = days/252
    return np.exp((common @ load.T + residual*idio)*np.sqrt(t) - .5*t*variance)


def tail(loss):
    count = loss.shape[-1]
    mass = count*.05
    width = int(np.ceil(mass))
    worst = np.partition(loss, count-width, axis=-1)[..., -width:]
    return (worst.sum(axis=-1) - (width-mass)*worst.min(axis=-1))/mass


def run(n, sectors):
    load, idio, cov, A, basis, diag = geometry(n, sectors)
    vol = np.sqrt(cov.diagonal()[:n])
    fee = np.r_[np.full(n,.0005),np.full(sectors+1,.0001)]
    # Names and ETFs are indexed consistently for decisions and realized returns.
    s = slice(0,n)
    e = slice(n,None)
    old_shares = bs(np.ones(n),vol,35)[1]/n
    estimates = ("daily", "five_day", "hold", *(f"{m}_{l}" for l in LEVELS for m in METHODS))
    # metrics: net seller loss, total fee, initial fee, pre-fee loss, dollar turnover
    records = {m:np.empty((STATES,BRANCHES,5)) for m in estimates}
    gains = {l:[] for l in LEVELS}
    rng = np.random.default_rng([20261123,23,n,sectors])
    for state in range(STATES):
        spot = shock(rng,load,idio,5,())[:n]
        c0, delta = bs(spot, vol, 30)
        held = np.r_[spot*old_shares, np.zeros(sectors+1)]
        target = np.r_[spot*delta/n, np.zeros(sectors+1)]
        # Exponential Gaussian tilt, valid under zero rate and martingale GBM.
        k = (bs(spot[:,None]*np.exp(cov[:n,:]*DAYS/252),vol[:,None],30)[0]-c0[:,None]).mean(0)
        kl = A @ target
        lo = np.r_[np.zeros(n),np.full(sectors+1,-.1)]
        hi = np.r_[spot/n,np.full(sectors+1,.1)]
        decisions = {"daily":target.copy(), "five_day":target.copy(), "hold":held.copy()}
        for level in LEVELS:
            stock = solve(kl[s],basis[s],diag[s],held[s],lo[s],hi[s],fee[s],level)
            etf = solve(kl[e]-A[e,s]@stock,basis[e],diag[e],held[e],lo[e],hi[e],fee[e],level)
            decisions[f"stocks_{level}"] = np.r_[stock,np.zeros(sectors+1)]
            decisions[f"overlay_{level}"] = np.r_[stock,etf]
            for m, t in (("joint_linear",kl),("joint_exact",k)):
                decisions[f"{m}_{level}"] = solve(t,basis,diag,held,lo,hi,fee,level)
            def score(u, t):
                return level*(.5*u@A@u-t@u)+fee@abs(u-held)
            linear, exact = (decisions[f"{m}_{level}"] for m in ("joint_linear","joint_exact"))
            gain = (score(linear,k)-score(exact,k))*1e4
            assert gain >= -1e-6 and score(linear,kl)<=score(decisions[f"overlay_{level}"],kl)+1e-9
            gains[level].append(gain)
        # No future market draws have been used to choose the above orders.
        moves = shock(rng,load,idio,1,(DAYS,BRANCHES))
        ratios = moves.cumprod(axis=0)
        end_spot = spot * ratios[-1,:,:n]
        c1, end_delta = bs(end_spot,vol,25)
        end_target = np.column_stack([end_spot*end_delta/n,np.zeros((BRANCHES,sectors+1))])
        liability = (c1-c0).mean(1)
        for method, u in decisions.items():
            initial_cost = fee@abs(u-held)
            fees = np.full(BRANCHES, initial_cost)
            turn = np.full(BRANCHES,abs(u-held).sum())
            if method == "daily":
                current = np.broadcast_to(u,(BRANCHES,len(u))).copy()
                hedge = np.zeros(BRANCHES)
                for step, move in enumerate(moves):
                    hedge += np.sum(current*(move-1),axis=1)
                    current *= move
                    if step < DAYS-1:
                        price = spot*ratios[step,:,:n]
                        qty = bs(price,vol,29-step)[1]/n
                        new = price*qty
                        traded = abs(new-current[:,:n])
                        fees += traded@fee[:n]
                        turn += traded.sum(1)
                        current[:,:n] = new
            else:
                hedge = (ratios[-1]-1)@u
                current = ratios[-1]*u
            last = abs(end_target-current)
            fees += last@fee
            turn += last.sum(1)
            gross = liability-hedge
            records[method][state] = np.column_stack((gross+fees,fees,np.full(BRANCHES,initial_cost),gross,turn))
    rows, pairs = [], []
    for method, x in records.items():
        loss, cost, first, gross, turnover = x.reshape(-1,5).T
        rows.append(dict(names=n,sectors=sectors,method=method,mean_cost_bp=cost.mean()*1e4,
            entry_cost_bp=first.mean()*1e4,mean_gross_loss_bp=gross.mean()*1e4,
            mean_net_loss_bp=loss.mean()*1e4,net_ES95_bp=tail(loss)*1e4, gross_ES95_bp=tail(gross)*1e4,
            mean_turnover=turnover.mean(),mean_exact_objective_gain_bp=(np.mean(gains[int(method.split('_')[-1])]) if method.startswith("joint_exact") else np.nan)))
    boot = np.random.default_rng([20261123,24,n,sectors]).integers(0,STATES,size=(BOOTS,STATES))
    def metrics(data):
        cost = data[:,:,1].mean(1)
        avg = data[:,:,0].mean(1)
        tails = np.concatenate([tail(data[b,:,0].reshape(len(b),-1)) for b in np.array_split(boot,25)])
        return np.column_stack([cost[boot].mean(1),tails,avg[boot].mean(1)])*1e4
    boots = {m:metrics(x) for m,x in records.items()}
    for method in estimates:
        refs = ["daily"] if method != "daily" else []
        if method.startswith("joint_exact"): refs.append(method.replace("exact","linear"))
        if method.startswith("joint_linear"): refs.append(method.replace("joint_linear","overlay"))
        for ref in refs:
            diff = boots[method]-boots[ref]
            low,high = np.percentile(diff,[2.5,97.5],axis=0)
            a,b = records[method],records[ref]
            point = np.array([(a[:,:,1]-b[:,:,1]).mean(),tail(a[:,:,0].ravel())-tail(b[:,:,0].ravel()),(a[:,:,0]-b[:,:,0]).mean()])*1e4
            row = dict(names=n,sectors=sectors,method=method,reference=ref)
            spread = a[:,:,0]-b[:,:,0]
            spread_tails = np.concatenate([tail(spread[batch].reshape(len(batch),-1)) for batch in np.array_split(boot,25)])*1e4
            row["ES95_of_relative_net_loss_bp"] = tail(spread.ravel())*1e4
            row["relative_ES95_lo"],row["relative_ES95_hi"] = np.quantile(spread_tails,[.025,.975])
            for j, label in enumerate(["cost","ES95","net_loss"]):
                row[label+"_difference_bp"],row[label+"_lo"],row[label+"_hi"] = point[j],low[j],high[j]
            row["both_improve"] = high[0]<0 and high[1]<0
            pairs.append(row)
    return rows,pairs


if __name__ == "__main__":
    summaries, comparisons = [], []
    for names, sectors in [(50,1),(50,5),(100,1),(100,5)]:
        r,p = run(names,sectors)
        summaries.extend(r)
        comparisons.extend(p)
        print(f"Finished {names} stocks, {sectors} sectors", flush=True)
    pd.DataFrame(summaries).to_csv(HERE/"joint_interval_results.csv",index=False)
    pd.DataFrame(comparisons).to_csv(HERE/"joint_interval_pairs.csv",index=False)
