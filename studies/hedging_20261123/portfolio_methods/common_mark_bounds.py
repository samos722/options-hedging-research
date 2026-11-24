"""Sharp empirical ES difference bounds under a common, window-specific valuation revision."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from conditional_tail_policy import top_mean
from split_policy import HERE


def upper(base,alt,lo,hi,p=.05):
    base,alt,lo,hi=np.broadcast_arrays(*[np.asarray(v,dtype=float) for v in (base,alt,lo,hi)])
    if base.ndim!=1 or not len(base) or not np.isfinite([base,alt,lo,hi]).all() or (lo>hi).any():
        raise ValueError("Expected finite paired losses and ordered finite mark intervals")
    knots=np.unique(np.r_[base+lo,base+hi])
    changes=np.clip(knots[:,None]-base,lo,hi)
    delta=top_mean(alt+changes,p)-top_mean(base+changes,p)
    best=int(np.argmax(delta))
    return delta[best],changes[best]


def radius(base,alt,p=.05):
    """Infimum symmetric radius permitting a positive ES difference, in loss units."""
    tol=1e-8
    original=(top_mean(alt,p)-top_mean(base,p)).item()
    if original>tol:
        return 0.
    if top_mean(alt-base,p).item()<=tol:
        return np.inf
    # Flattening all daily losses attains the unrestricted upper bound ES(alt-base).
    lo,hi=0.,np.ptp(base)/2
    for _ in range(45):
        mid=(lo+hi)/2
        if upper(base,alt,-mid,mid,p)[0]>tol:
            hi=mid
        else:
            lo=mid
    return hi


def check():
    rng=np.random.default_rng(96123)
    for n,p in ((5,.2),(6,.25),(6,.5),(5,1.),(7,.12)):
        for run in range(4):
            b=rng.normal(size=n)
            a=b+rng.normal(size=n)
            if run==1:
                b[:3]=b[0]
            l=-rng.uniform(0,1,n)
            h=rng.uniform(0,2,n)
            # Enumerate extreme tail weights; each resulting problem is an ordinary LP.
            cap=min(1.,1/(n*p))
            whole=int(np.floor(1/cap+1e-12))
            part=1-whole*cap
            answers=[]
            for full in combinations(range(n),whole):
                for extra in set(range(n))-set(full) if part>1e-10 else [None]:
                    weight=np.zeros(n)
                    weight[list(full)]=cap
                    if extra is not None:
                        weight[extra]=part
                    obj=np.r_[-weight,1.,np.full(n,1/(n*p))]
                    program=linprog(obj,A_ub=np.c_[np.eye(n),-np.ones(n),-np.eye(n)],b_ub=-b,
                        bounds=[*zip(l,h),(None,None),*[(0,None)]*n],method="highs")
                    assert program.success
                    answers.append(weight@a-program.fun)
            best,shift=upper(b,a,l,h,p)
            np.testing.assert_allclose(best,max(answers),atol=1e-9)
            np.testing.assert_allclose(best,top_mean(a+shift,p)-top_mean(b+shift,p),atol=1e-10)
            d=np.ptp(b)/2
            np.testing.assert_allclose(upper(b,a,-d,d,p)[0],top_mean(a-b,p),atol=1e-9)
    print("Matched exhaustive tail-weight LPs including fractional tails, ties and asymmetric intervals")


def us_bounds():
    from us_bands.us_guard_study import registered,allocations
    rows=[]
    for start,adv,cap,n,data in registered(2022,reconciled=True):
        if (adv,cap,n)!=("low","small",100) or data is None:
            continue
        m=dict(allocations(data))["fixed_total"]
        half=100*np.sum(m.contracts*(m.option_ask-m.option_bid)/2,axis=1)/m.net_notional*10000
        rows.append(dict(signal=start,end_band_bp=half[-1],both_band_bp=half[0]+half[-1],nominal=m.net_notional))
    return pd.DataFrame(rows)


def china_bounds(signals):
    from china_historical import inputs
    from size_execution import prepared_books,matched_groups,call_price
    def target(adv,cap,day):
        return (g for g in matched_groups(adv,cap,day) if g[:3]==("low","small",100))
    result=[]
    for entry,_,path in prepared_books(cash_inputs=True,fixed_signals=sorted(signals),group_builder=target,**inputs(2025)):
        spot=path.raw_prices[-1,:-2]/path.raw_prices[0,:-2]
        vol=path.sigma[:-2]
        rem=path.expiry_days-(len(path.raw_prices)-1)
        mid=call_price(spot,vol,rem,path.strike).mean()
        limits=[call_price(spot,np.maximum(vol+d/np.sqrt(252),1e-9),rem,path.strike).mean() for d in [-.01,.01]]
        result.append(dict(signal=entry["signal"],lo_bp=(limits[0]-mid)*10000,hi_bp=(limits[1]-mid)*10000))
    return pd.DataFrame(result)


def analyze():
    summary,bands=[],[]
    def study(name,b,a,ranges):
        base,alt=np.asarray(b),np.asarray(a)
        difference=(top_mean(alt)-top_mean(base)).item()
        limit=radius(base,alt)
        for label,lo,hi in ranges+[(f"uniform_{d}",-d,d) for d in (0,1,5,10,25,50,100)]:
            worst,shift=upper(base,alt,lo,hi)
            best=-upper(alt,base,lo,hi)[0]
            np.testing.assert_allclose((base+shift)-(alt+shift),base-alt,atol=1e-10)
            summary.append(dict(study=name,window_count=len(base),uncertainty=label,
                net_gain_bp=np.mean(base-alt),base_case_es_diff_bp=difference,
                min_es_diff_bp=best,max_es_diff_bp=worst,first_adverse_radius_bp=limit,
                unrestricted_max_es_diff_bp=top_mean(alt-base).item()))
    group="adv_band=='low' and cap_band=='small' and names==100 and method=='paired_orders'"
    fixed=pd.concat([pd.read_csv(HERE/f"china_universe_{y}_windows.csv.gz") for y in range(2018,2026)]).query(group)
    extra=pd.read_csv(HERE/"china_action_audit_windows.csv").query(group+" and cohort>=2018")
    g=pd.concat([fixed,extra]).sort_values("signal")
    assert len(g)==140 and g.signal.is_unique
    study("CN_prior_paired",g.daily_loss_bp,g.alt_loss_bp,[])
    adds=HERE/"china_split_universe_additions.csv"
    if adds.exists():
        new=pd.read_csv(adds)
        ordinary=pd.concat([g,new[new.source.eq("ordinary_exact")]])
        assert len(ordinary)==169 and ordinary.signal.is_unique
        study("CN_prior_ordinary169",ordinary.daily_loss_bp,ordinary.alt_loss_bp,[])
        reorg=new[new.source.eq("reorganization_no_otc_discretion")]
        incomplete=new[~new.source.isin(["ordinary_exact","reorganization_no_otc_discretion"])]
        for scenario in incomplete.itertuples():
            full=pd.concat([ordinary,reorg,incomplete.loc[[scenario.Index]]])
            assert len(full)==171 and full.signal.is_unique
            study(f"CN_prior_171_{scenario.daily_round}_{scenario.paired_round}",full.daily_loss_bp,full.alt_loss_bp,[])
    china=pd.read_csv(HERE/"china_two_session_2025_windows.csv")
    cn=china_bounds(china.signal.unique())
    bands.extend(cn.assign(market="CN_model").to_dict("records"))
    for method,group in china.groupby("method"):
        g=group.merge(cn,on="signal",validate="one_to_one")
        assert len(g)==len(group)
        study("CN_1430_"+method,g.daily_loss_bp,g.alt_loss_bp,[("terminal_IV_1pt",g.lo_bp,g.hi_bp)])
    us=us_bounds()
    bands.extend(us.assign(market="US_listed").to_dict("records"))
    quotes=pd.read_csv(HERE/"us_paired_style_synchronized_windows.csv.gz")
    g=quotes.query("adv_band=='low' and cap_band=='small' and names==100 and method=='paired_orders' and size_rule=='fixed_total'")
    g=g.merge(us,left_on="start",right_on="signal",validate="one_to_one")
    assert len(g)==len(us)==9
    np.testing.assert_allclose(g.nominal,g.nominal_usd,atol=1e-5)
    study("US_1545_paired",-g.daily_pnl_bp,-g.alt_pnl_bp,
          [("terminal_quotes",-g.end_band_bp,g.end_band_bp),("both_quotes",-g.both_band_bp,g.both_band_bp)])
    pd.DataFrame(summary).to_csv(HERE/"common_mark_summary.csv",index=False)
    pd.DataFrame(bands).to_csv(HERE/"common_mark_inputs.csv",index=False)
    print(pd.DataFrame(summary).query("uncertainty in ['uniform_0','terminal_IV_1pt','both_quotes']")[
        ["study","uncertainty","min_es_diff_bp","max_es_diff_bp","first_adverse_radius_bp"]].round(3).to_string(index=False))


if __name__=="__main__":
    check()
    analyze()
