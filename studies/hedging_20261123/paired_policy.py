"""Ten-day risk-budget decision using the frozen theory, followed by common-horizon replay."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from portfolio_methods.paired_theory_test import load_panels
from split_policy import HERE


def choose(cov, cross, F, n, budget, T=10, fractional=False):
    sigma = np.sqrt(cov.diagonal())
    # Initial expiry of 30 market days in both the pricing and the forecast.
    gamma = np.exp(-.5*(.5*sigma*np.sqrt(30))**2)/np.sqrt(2*np.pi)/(n*sigma*np.sqrt(30))
    generated = gamma[:,None]*cov*gamma[None,:]
    choices = []
    projection = np.linalg.solve(F,cross.T)
    stock_unit = .0005*np.sum(gamma*sigma)
    etf_unit = .0001*np.sqrt(np.maximum(np.diag(projection@generated@projection.T),0.)).sum()
    for h in (1,2,5,10):
        mult = 1e8*T*(h-1)/2
        v0 = mult*np.sum(cov*generated)
        v1 = mult*np.sum((cov-cross@projection)*generated)
        if fractional:
            if v0 <= budget**2:
                alphas = [0.]
            elif v1 <= budget**2:
                alphas = [1-np.sqrt((budget**2-v1)/(v0-v1))]
            else:
                continue
        else:
            alphas = [0.,1.]
        for alpha in alphas:
            sd = np.sqrt(v1+(1-alpha)**2*(v0-v1))
            cash = 1e4*(T/h)*np.sqrt(2/np.pi)*((h-np.sqrt(h))*stock_unit-alpha*(h-1+np.sqrt(h-1))*etf_unit)
            if sd <= budget+1e-10:
                choices.append((cash,-h,-alpha,sd))
    cash,neg_h,neg_alpha,sd = max(choices)
    return -neg_h,-neg_alpha,sd,cash,-neg_alpha*projection


def execute(S,F,sigma,h,b):
    n = S.shape[1]
    S,F = S/S[0],F/F[0]
    fast = ndtr(.5*sigma*np.sqrt(30))/n
    slow = fast.copy()
    held_f = np.zeros(F.shape[1])
    D = fees = 0.
    for k in range(1,len(S)):
        D += (fast-slow)@(S[k]-S[k-1])-held_f@(F[k]-F[k-1])
        stdev = sigma*np.sqrt(30-k)
        next_fast = ndtr(np.log(S[k])/stdev+.5*stdev)/n
        next_slow = next_fast if k%h==0 else slow
        target_f = (b@((next_fast-next_slow)*S[k]))/F[k]
        fees += .0005*((abs(next_fast-fast)-abs(next_slow-slow))@S[k])-.0001*(abs(target_f-held_f)@F[k])
        fast,slow,held_f = next_fast,next_slow,target_f
    np.testing.assert_array_equal(fast,slow)
    np.testing.assert_array_equal(held_f,0.)
    return D*1e4,fees*1e4


def main(fractional=False):
    prefix = "paired_fractional" if fractional else "paired_policy"
    stock,traded,_,etf = load_panels(True)
    start = stock.index.searchsorted("2016-01-01")
    rows = []
    for j in range(start,len(stock)-10,20):
        t = stock.index[j]
        hist = stock.iloc[j-120:j+1]
        sr = hist.pct_change(fill_method=None)
        elig = ((hist>0).all() & sr.std().gt(1e-7) & traded.iloc[j] & (traded.iloc[j-119:j+1].sum()>=108))
        pool = np.flatnonzero(elig)
        if len(pool)<100 or etf.iloc[j-120:j+1].isna().any().any():
            continue
        names = np.random.default_rng([20261123,13,t.toordinal()]).choice(pool,100,replace=False)
        er = etf.iloc[j-120:j+1].pct_change(fill_method=None).iloc[1:].to_numpy()
        for n in (50,100):
            idx = names[:n]
            joint = np.cov(np.column_stack([sr.iloc[1:,idx],er]),rowvar=False)
            cov,cross,F = joint[:n,:n],joint[:n,n:],joint[n:,n:]
            for budget in (10.,25.):
                h,alpha,sd,saving,b = choose(cov,cross,F,n,budget,fractional=fractional)
                if fractional:
                    base = choose(cov,cross,F,n,budget)
                    assert saving >= base[3]-1e-10 and sd <= budget+1e-10
                    # Direct covariance of r-alpha*B' f checks the risk identity.
                    residual_cov = cov-cross@b-b.T@cross.T+b.T@F@b
                    sigma = np.sqrt(cov.diagonal())
                    gamma = np.exp(-.5*(.5*sigma*np.sqrt(30))**2)/np.sqrt(2*np.pi)/(n*sigma*np.sqrt(30))
                    check = 1e8*10*(h-1)/2*np.sum(residual_cov*gamma[:,None]*cov*gamma[None,:])
                    np.testing.assert_allclose(check,sd**2,rtol=1e-10,atol=1e-10)
                future = stock.iloc[j:j+11,idx].to_numpy()
                funds = etf.iloc[j:j+11].to_numpy()
                # Eligibility for evaluation is tested after making the decision.
                if not np.isfinite(future).all() or not np.isfinite(funds).all():
                    continue
                D,fee = execute(future,funds,np.sqrt(cov.diagonal()),h,b)
                d0,f0 = execute(future,funds,np.sqrt(cov.diagonal()),1,b)
                assert d0==f0==0.
                rows.append(dict(start=str(t.date()),names=n,budget_bp=budget,H=h,etf=alpha>0,alpha=alpha,pred_rms_bp=sd,
                    pred_fee_saved_bp=saving,D_bp=D,fee_saved_bp=fee,relative_net_bp=fee-D))
    data = pd.DataFrame(rows)
    data.to_csv(HERE/(prefix+"_decisions.csv"),index=False)
    summary = []
    for (n,budget),g in data.groupby(["names","budget_bp"]):
        d = g.D_bp.to_numpy()
        rng = np.random.default_rng(2026112315)
        starts = rng.integers(len(g),size=(1999,(len(g)+5)//6))
        draws = ((starts[:,:,None]+np.arange(6))%len(g)).reshape(len(starts),-1)[:,:len(g)]
        lo,hi = np.percentile(np.sqrt((d[draws]**2).mean(1)),[2.5,97.5])
        summary.append(dict(names=n,budget_bp=budget,windows=len(g),daily_choices=(g.H==1).sum(),
            etf_choices=g.etf.sum(),mean_pred_fee_saved_bp=g.pred_fee_saved_bp.mean(),
            mean_fee_saved_bp=g.fee_saved_bp.mean(),predicted_rms_bp=np.sqrt((g.pred_rms_bp**2).mean()),
            realized_rms_bp=np.sqrt((d**2).mean()),rms_lo=lo,rms_hi=hi,mean_relative_net_bp=g.relative_net_bp.mean()))
    result = pd.DataFrame(summary)
    result.to_csv(HERE/(prefix+"_results.csv"),index=False)
    print(result.round(3).to_string(index=False))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fractional",action="store_true")
    main(parser.parse_args().fractional)
