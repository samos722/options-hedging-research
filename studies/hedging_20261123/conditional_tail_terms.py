"""Change one call term or notional concentration, retaining each historical book."""
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.special import ndtri
from conditional_tail_policy import replay, summarize
from size_execution import prepared_books
from split_policy import HERE


def variants(path,entry):
    n = entry["names"]
    sigma = path.sigma[:n]
    yield "atm15",replace(path,expiry_days=15)
    yield "atm60",replace(path,expiry_days=60)
    scale = sigma*np.sqrt(30)
    for delta in [.25,.75]:
        strike = np.exp(.5*scale**2-ndtri(delta)*scale)
        marked = replace(path,strike=strike)
        np.testing.assert_allclose(marked.delta(np.ones(n),0)*n,delta)
        yield f"delta{int(100*delta)}",marked
    seed = [2026112329,pd.Timestamp(entry["signal"]).toordinal(),n,
            int(entry["adv_band"]=="high"),int(entry["cap_band"]=="large")]
    heavy = np.random.default_rng(seed).choice(n,10,replace=False)
    weights = np.full(n,.5/(n-10))
    weights[heavy]=.5/10
    yield "top10_half",replace(path,weights=weights)


def exposures(path):
    sigma = path.sigma[:-2]
    n = len(sigma)
    scale = sigma*np.sqrt(path.expiry_days)
    d1 = -np.log(path.strike)/scale+.5*scale
    weights = np.full(n,1/n) if path.weights is None else path.weights
    gamma = weights*np.exp(-d1*d1/2)/(np.sqrt(2*np.pi)*scale)
    return dict(effective_names=1/np.dot(weights,weights),initial_cash_gamma=gamma.sum(),
        initial_abs_delta=path.delta(np.ones(n),0).sum())


def main():
    rows = []
    for entry,cov,path in prepared_books():
        if path is None:
            continue
        for name,p in variants(path,entry):
            r, = replay(cov,p,150e6,methods=["mean_etf"])
            rows.append({**entry,**r,"size_rule":"fixed_total","method":name,**exposures(p)})
    data = pd.DataFrame(rows)
    assert len(data)==8*122*5
    data.to_csv(HERE/"conditional_terms_windows.csv.gz",index=False,float_format="%.12g",
                compression={"method":"gzip","mtime":0})
    out = summarize(data)
    for field in ["effective_names","initial_cash_gamma","initial_abs_delta"]:
        groups = ["adv_band","cap_band","names","method"]
        for sample in out.period.unique():
            d = data if sample=="all" else data[data.signal>="2018-12-13"]
            mask = out.period.eq(sample)
            out.loc[mask,field] = out[mask].set_index(groups).index.map(d.groupby(groups)[field].mean())
    out.to_csv(HERE/"conditional_terms_summary.csv",index=False)
    print(out.query("period=='matched_86' and adv_band=='high' and cap_band=='large' and names==100")[
        ["method","mean_gain_bp","es_change_bp","es_diff_lo","es_diff_hi","effective_names","initial_cash_gamma"]
    ].round(2).to_string(index=False))


if __name__=="__main__":
    main()
