"""Matched ex-ante volatility portfolios at common cap and trading-value stratum weights."""
import numpy as np
import pandas as pd
from conditional_tail_policy import replay, summarize
from size_execution import prepared_books
from split_policy import HERE


def groups(adv,cap,signal,vol):
    data = pd.DataFrame({"adv":adv,"cap":cap,"vol":vol}).sort_values("adv",kind="stable")
    strata = []
    for sleeve in np.array_split(np.arange(len(data)),5):
        ranked = data.iloc[sleeve].sort_values("cap",kind="stable")
        for size in np.array_split(np.arange(len(ranked)),2):
            strata.append(ranked.iloc[size].sort_values("vol",kind="stable"))
    for high in [False,True]:
        sleeves = []
        for j,sl in enumerate(strata):
            half = len(sl)//2
            pool = sl.index[len(sl)-half:] if high else sl.index[:half]
            rng = np.random.default_rng([2026112390,signal.toordinal(),j,int(high)])
            sleeves.append(rng.permutation(pool))
        for n in [50,100]:
            k = n//10
            enough = min(map(len,sleeves))>=k
            names = np.concatenate([x[:k] for x in sleeves]) if enough else None
            yield "all",("high_vol" if high else "low_vol"),n,names


def main():
    rows,log = [],[]
    for entry,cov,path in prepared_books(group_builder=groups,include_group_vol=True):
        log.append(entry)
        if path is None:
            continue
        sig = path.sigma[:-2]
        rho = cov[:-2,:-2]/np.outer(sig,sig)
        n = len(sig)
        result, = replay(cov,path,150e6,["mean_etf"])
        rows.append({**entry,**result,"size_rule":"fixed_total","vol_median_annual":np.median(sig)*np.sqrt(252),
                     "avg_pairwise_corr":(rho.sum()-n)/(n*(n-1))})
    volume = pd.DataFrame(rows)
    assert len(volume)==len([e for e in log if e["status"]=="evaluated"])
    volume.to_csv(HERE/"conditional_vol_windows.csv.gz",index=False,float_format="%.12g",
                  compression={"method":"gzip","mtime":0})
    s = summarize(volume)
    for period in s.period.unique():
        select = volume if period=="all" else volume[volume.signal>="2018-12-13"]
        ix = s.period.eq(period)
        keys = ["cap_band","names"]
        for c in ["vol_median_annual","adv_median_cny","cap_median_source_units","avg_pairwise_corr"]:
            s.loc[ix,c]=s[ix].set_index(keys).index.map(select.groupby(keys)[c].median())
    s.to_csv(HERE/"conditional_vol_summary.csv",index=False)
    print(pd.DataFrame(log).status.value_counts().to_string())
    print(s.query("period=='matched_86'")[["cap_band","names","windows","vol_median_annual",
        "avg_pairwise_corr","mean_gain_bp","mean_saved_bp","es_change_bp","es_diff_lo","es_diff_hi"]].round(3).to_string(index=False))


if __name__=="__main__":
    main()
