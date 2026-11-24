"""Independent test of the traces and closed-form turnover in their assumed model."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def check(h=5, n=50):
    rng = np.random.default_rng(26112361)
    exposures = np.zeros((n+2,3))
    exposures[:,0] = .009
    exposures[:n,1] = .006*(np.arange(n)%2==0)
    exposures[:n,2] = .006*(np.arange(n)%2==1)
    exposures[n+1,1] = .006
    shocks = np.r_[np.full(n,.016),.003,.004]
    covariance = exposures@exposures.T + np.diag(shocks**2)
    gamma = np.linspace(2,8,n)/n
    stock_cov, cross, fund_cov = covariance[:n,:n],covariance[:n,n:],covariance[n:,n:]
    projection = np.linalg.solve(fund_cov,cross.T)
    rows = []
    for e in (False,True):
        b = projection if e else np.zeros_like(projection)
        cost_samples, squared = [], []
        for _ in range(80):
            gap = np.zeros((1000,n))
            etf = np.zeros((1000,2))
            D = np.zeros(1000)
            saved = np.zeros(1000)
            for k in range(h):
                draw = rng.standard_normal((1000,3))@exposures.T+rng.standard_normal((1000,n+2))*shocks
                D += (gap*draw[:,:n]).sum(1)-(etf*draw[:,n:]).sum(1)
                change = draw[:,:n]*gamma
                gap += change
                new = gap@b.T if k+1<h else np.zeros_like(etf)
                saved += .0005*abs(change).sum(1)-.0001*abs(new-etf).sum(1)
                etf = new
            saved -= .0005*abs(gap).sum(1)
            cost_samples.extend(saved*1e4)
            squared.extend((D*1e4)**2)
        generated = np.diag(gamma)@stock_cov@np.diag(gamma)
        vr = h*(h-1)/2*np.trace((stock_cov-cross@b)@generated)*1e8
        cost = np.sqrt(2/np.pi)*1e4*((h-np.sqrt(h))*.0005*(gamma@np.sqrt(stock_cov.diagonal()))
            -(h-1+np.sqrt(h-1))*.0001*np.sqrt((b@generated@b.T).diagonal()).sum())
        for name,actual,pred in [("MSE_bp2",squared,vr),("cost_saved_bp",cost_samples,cost)]:
            se = np.std(actual,ddof=1)/np.sqrt(len(actual))
            z = (np.mean(actual)-pred)/se
            assert abs(z)<5
            rows.append(dict(H=h,names=n,etf=e,metric=name,paths=len(actual),predicted=pred,
                MC_mean=np.mean(actual),MC_se=se,z=z))
    return pd.DataFrame(rows)


if __name__=="__main__":
    output = check()
    output.to_csv(HERE/"paired_theory_mc.csv",index=False)
    print(output.round(5).to_string(index=False))
