"""Replay a single counterfactual on the existing fixed 25-name random-100 strategy."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "random100_weekend_gamma"
sys.path.insert(0, str(PRIOR))
from gamma_experiment import CMS, inputs, index_prices, market_window, stock_loadings, prev, CAPS, MODES
from gamma_replay import batch
from summary import es

UNIT = 30_000.
CAP = np.array([25])
MODE = np.array([0])
ON = int(np.flatnonzero((CAPS == 25) & (MODES == 0)).item())


def run():
    set_num_threads(5)
    panel = prev.load()
    assert (prev.OUT / "gaps.npy").exists()
    gaps = prev.overnight_prices(panel)
    market = index_prices()
    dest = HERE / "monthly"
    dest.mkdir(exist_ok=True)
    for ix, month in enumerate(prev.MONTHS):
        path = dest / f"{month}.npz"
        if path.exists():
            continue
        z = prev.prepare(panel, month)
        tape, returns, curvature, marks, week = inputs(z, gaps)
        weights = stock_loadings(z.hist, market_window(z, market))
        ids = z.books["r100"]
        args = tape, returns, curvature, marks, week, z.phase, weights
        # In the replay, this argument only bounds days on which the beta overlay may run.
        # All dates, signals, expiry, weekly measurements, orders and accounting retain their original clocks.
        raw_off, we_off = batch(*args, 0, ids, CAP, MODE)
        option = z.option[ids].sum(axis=1, keepdims=True)
        off = prev.cash_parts(raw_off, option)[:, 0]
        # Re-run the archived ON arm on three different books in every cohort.
        test = np.array([0, 249, 499])
        raw_on, we_on = batch(*args, z.dt-z.start, ids[test], CAP, MODE)
        with np.load(PRIOR/"monthly"/path.name) as old:
            dates = z.p.dates[z.ii[week >= 0]].to_numpy()
            np.testing.assert_array_equal(old["dates"], dates)
            np.testing.assert_allclose(prev.cash_parts(raw_on, option[test])[:, 0],
                                       old["cash"][test, ON], rtol=0., atol=.0001)
            np.testing.assert_array_equal(we_on[:, 0], old["we"][test, ON])
        assert off.shape == (500, 5) and np.isfinite(off).all() and np.isfinite(we_off).all()
        assert np.max(we_off[:,0,:,2]) <= 25
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, dates=dates, cash=off, we=we_off[:,0,:,:2])
        temp.replace(path)
        if ix % 24 == 0 or month==prev.MONTHS[-1]:
            print("verified through", month, "cohorts", ix+1, flush=True)


def summarize():
    jobs = list(prev.MONTHS)
    archive = prev.OUTPUTS / "20261125_cn_factorial288"
    parts, relative, gross, daily, old_rule, year_list = [], [], [], [], [], []
    months = []
    for month in jobs:
        name = f"{month}.npz"
        with np.load(HERE/"monthly"/name) as f, np.load(PRIOR/"monthly"/name) as g, np.load(archive/name) as base:
            np.testing.assert_array_equal(f["dates"], g["dates"])
            cash = np.stack([f["cash"], g["cash"][:,ON]], axis=1)/UNIT
            wk = np.stack([f["we"], g["we"][:,ON,:,:2]], axis=2).reshape(-1,2,2)
            prior = base["r100"]
            assert prior.shape==(500,289,5)
            daily.append(prior[:,-1,0]/UNIT)
            old_rule.append(prior[:,248,0]/UNIT)
            parts.append(cash)
            relative.append(wk[:,:,0].copy())
            gross.append(wk[:,:,1].copy())
            year_list.extend([month//100]*500)
            d = (cash[:,1]-cash[:,0]).mean(axis=0)
            months.append(dict(month=month,mean_on_minus_off_bp=d[0],stock_change_bp=d[4],
                               fee_tax_change_bp=d[1],impact_change_bp=d[2],financing_cost_change_bp=d[3]))
    ledgers = np.concatenate(parts)
    rel, marked = np.concatenate(relative), np.concatenate(gross)
    years = np.array(year_list)
    benchmark, old = np.concatenate(daily), np.concatenate(old_rule)
    assert ledgers.shape==(77000,2,5) and rel.shape==(3951500,2)
    net = ledgers[:,:,0]
    d = ledgers[:,1]-ledgers[:,0]
    np.testing.assert_allclose(d[:,0], d[:,4]-d[:,1]-d[:,2]-d[:,3], atol=1.e-9, rtol=0)
    np.testing.assert_allclose((old-benchmark).mean(),65.823461375,atol=1.e-8,rtol=0)
    np.testing.assert_allclose((net[:,1]-benchmark).mean(),35.259864823,atol=1.e-8,rtol=0)
    annual = []
    for year in np.unique(years):
        ix = years==year
        b = benchmark[ix]
        item = dict(year=year,daily_mean_bp=b.mean(),daily_own_es_bp=es(b))
        for i,arm in enumerate(["off","on"]):
            n=net[ix,i]
            item[arm+"_gain_bp"]=(n-b).mean()
            item[arm+"_own_es_bp"]=es(n)
            item[arm+"_paired_to_daily_es_bp"]=es(n-b)
            item[arm+"_pass"]=n.mean()>=b.mean() and es(n)>es(b)
        annual.append(item)
    annual=pd.DataFrame(annual)
    results=[]
    for i,arm in enumerate(["off","on"]):
        a = ledgers[:,i]
        results.append(dict(beta=arm,mean_gain_vs_daily_bp=(a[:,0]-benchmark).mean(),
                            paired_to_daily_es_bp=es(a[:,0]-benchmark),whole_book_own_es_bp=es(a[:,0]),
                            weekend_relative_es_bp=es(rel[:,i]),weekend_gross_marked_es_bp=es(marked[:,i]),
                            mean_fee_tax_bp=a[:,1].mean(),mean_impact_bp=a[:,2].mean(),
                            mean_financing_cost_bp=a[:,3].mean(),mean_stock_pnl_bp=a[:,4].mean(),
                            years_passing=int(annual[arm+"_pass"].sum())))
    results=pd.DataFrame(results).set_index("beta")
    results.loc["on_minus_off"]=results.loc["on"]-results.loc["off"]
    paired=dict(books=len(net),book_weeks=len(rel),old_rule_gain_vs_daily_bp=(old-benchmark).mean(),
                changed_regular_and_weekend_rules_bp=(net[:,0]-old).mean(),
                beta_only_change_bp=d[:,0].mean(),on_minus_off_own_paired_es_bp=es(d[:,0]),
                on_minus_off_weekend_paired_es_bp=es(rel[:,1]-rel[:,0]),
                years_less_mean_with_cap=int((annual.on_gain_bp<annual.off_gain_bp).sum()))
    np.testing.assert_allclose(paired["changed_regular_and_weekend_rules_bp"]+paired["beta_only_change_bp"],
                               (net[:,1]-old).mean(),atol=1.e-9)
    reference=pd.read_csv(PRIOR/"all_caps.csv")
    known=reference[(reference.cap==25)&~reference.gamma].iloc[0]
    np.testing.assert_allclose(results.loc["on",["weekend_relative_es_bp","weekend_gross_marked_es_bp"]],
                               [known.weekend_relative_es_bp,known.weekend_gross_marked_es_bp],atol=1.e-8,rtol=0)
    results.to_csv(HERE/"limits.csv",float_format="%.9f")
    annual.to_csv(HERE/"annual.csv",index=False,float_format="%.9f")
    pd.DataFrame(months).to_csv(HERE/"monthly_pairs.csv",index=False,float_format="%.9f")
    pd.DataFrame([paired]).to_csv(HERE/"bridge.csv",index=False,float_format="%.9f")
    print(results.to_string(), flush=True)
    print(paired, flush=True)
    print(annual.to_string(index=False), flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
        summarize()
