"""Ex-ante sector betas, fixed-delta basis tracking and marked sector shocks."""
from argparse import ArgumentParser
from copy import copy

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from split_policy import HERE
from us_bands.us_guard_study import allocations
from us_portfolios.us_industry_study import PAIRS, instruments, raw
from us_joint_hedge import BP,call_value
from us_joint_run import Account,replay
from us_market_data.us_style_pool import starts


def loadings(z,market,fund_frames):
    etfs=pd.concat([frame.history_returns for frame in fund_frames],axis=1)
    etfs=etfs.loc[:,~etfs.columns.duplicated()]
    factors=etfs[["SPY","IGV"]].to_numpy()
    design=np.column_stack((np.ones(len(factors)),factors))
    beta=np.linalg.lstsq(design,market.history,rcond=None)[0][-1]
    by_name=dict(zip(market.assets,beta))
    np.testing.assert_allclose(by_name["SPY"],0.,atol=1e-10)
    if "IGV" in by_name:
        np.testing.assert_allclose(by_name["IGV"],1.,atol=1e-10)
    assert np.all(.10*np.abs(beta)<1)
    return beta


def tracking(z,m,tickers):
    stock=z.history_returns[z.names].to_numpy()
    funds=z.history_returns[list(tickers)].to_numpy()
    weight=100*m.contracts[0]*m.mid[0,:m.n]*m.signals["prior"][0]/m.net_notional
    y=stock@weight
    x=funds-funds.mean(axis=0)
    loading=nnls(x,y-y.mean())[0]
    residual=y-funds@loading
    future=(z.stock_returns.iloc[1:].to_numpy()@weight -
            z.etf_returns[list(tickers)].iloc[1:].to_numpy()@loading)
    return dict(train_residual_sd_bp=BP*residual.std(ddof=1),
                train_unhedged_sd_bp=BP*y.std(ddof=1),test_residual_rms_bp=BP*np.sqrt(np.mean(future**2)),
                spy_weight=float(loading[0]),second_weight=float(loading[1]) if len(loading)>1 else 0.)


def shocks(m,beta,clock,methods):
    _,journal,trace=replay(m,clock,debug=True,method_budgets=dict.fromkeys(methods,0))
    ledger=journal.set_index(["k","method"]).wealth_bp
    orders={(k,method):q for k,method,q in trace}
    holdings={method:Account(m).held.copy() for method in methods}
    worst={(method,sgn):-np.inf for method in methods for sgn in (-1,1)}
    relative=dict.fromkeys(methods,0.)
    scale=BP/m.net_notional
    for k in range(len(m.dates)-1):
        for method,h in holdings.items():
            if k:
                h*=m.splits[k]
                h+=orders[k,method]*m.tradeable[k]
        for sgn in (-1,1):
            move=m.mid[k]*beta*(sgn*.10)
            spot=m.mid[k,:m.n]
            years=(m.expiry-m.dates[k]).days.to_numpy()/365
            option=100*m.contracts[k]@(call_value(spot+move[:m.n],m.strikes[k],m.iv[k]+.10,years)
                                        -call_value(spot,m.strikes[k],m.iv[k],years))
            vals={}
            for method,h in holdings.items():
                marked=ledger.loc[k,method] if k else Account(m).pnl*scale
                vals[method]=marked+(h@move-option)*scale
                worst[method,sgn]=max(worst[method,sgn],-vals[method])
            for method in methods:
                relative[method]=max(relative[method],vals["daily"]-vals[method])
    return {key:dict(sector_down_loss_bp=worst[key,-1],sector_up_loss_bp=worst[key,1],
                    sector_paired_shortfall_bp=relative[key]) for key in methods}


def main(clock):
    rows=[]
    for start in starts():
        _,sector,controls,*_=raw(start)
        for label,ids in [("concentrated",sector),("matched",controls)]:
            panels=[instruments(start,ids[:50],p,clock) for p in PAIRS]
            if not all(z.history_complete and z.market_status=="complete" for z in panels):
                continue
            if clock=="preclose" and not all(z.preclose_ready for z in panels):
                raise RuntimeError(f"Missing late-day tape {start}")
            for j,z in enumerate(panels):
                for size,m in allocations(z):
                    if size=="per_name":
                        continue
                    beta=loadings(z,m,panels)
                    duos=PAIRS[j]
                    target="spy_qqq" if j==0 else "spy_igv"
                    meta=dict(start=start,book=label,clock=clock,names=m.n,size_rule=size)
                    risk=shocks(m,beta,clock,["daily","joint"])
                    if j==0:
                        rows.append(dict(**meta,method="daily",**risk["daily"]))
                        spy=copy(m); spy.adv=m.adv.copy(); spy.adv[:,-1]=0.
                        only=shocks(spy,beta,clock,["daily","joint"])
                        rows.append(dict(**meta,method="spy_only",**only["joint"],**tracking(z,m,["SPY"])))
                    rows.append(dict(**meta,method=target,**risk["joint"],**tracking(z,m,duos)))
    r=pd.DataFrame(rows)
    prefix="us_industry" if clock=="prior" else "us_industry_preclose"
    r.to_csv(HERE/f"{prefix}_basis.csv",index=False)
    print(r.groupby(["size_rule","book","method"]).test_residual_rms_bp.mean().round(2))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--clock",choices=["prior","preclose"],default="prior")
    main(parser.parse_args().clock)
