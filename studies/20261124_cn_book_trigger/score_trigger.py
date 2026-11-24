"""Score each fixed challenger with the same whole-month resamples as the daily and current books."""
import argparse

import numpy as np
import pandas as pd
from numba import njit

from replay_trigger import CACHE, HERE, RULES, old, obj
from portfolio_paths import CACHE as path_cache, NEW
from asymmetric import EXTRA, EXTRA_CACHE

ORDER = ["small"]+[g for g in obj.GROUPS if g!="small"]
ALL = ["daily", "current"]+RULES
PICKS = pd.read_csv(HERE.parent/"20261124_cn_portfolio_uplift/decisions.csv").set_index("group")
B = 1000


def monthly_books(month):
    cache = CACHE/f"{month}.npz"
    with np.load(cache) as new, np.load(old.CACHE/cache.name) as base, np.load(path_cache/cache.name) as paths, np.load(EXTRA_CACHE/cache.name) as extra:
        assert int(new["signal_clock"])==2
        np.testing.assert_array_equal(new["rules"],RULES)
        stores = [(old.RULES,base),(NEW,paths),(EXTRA,extra)]
        for rules,archive in stores:
            np.testing.assert_array_equal(archive["rules"],rules)
        result = {}
        for g in ORDER:
            key = PICKS.loc[g,"rule"]
            current = next(archive[g][:,rules.index(key)] for rules,archive in stores if key in rules)
            result[g] = np.concatenate([base[g][:,0:1],current[:,None],new[g]],axis=1)
            assert result[g].shape==(500,5,2) and np.isfinite(result[g]).all()
    return result


@njit(cache=True)
def resampled_tail(sorted_net, month_ids, counts, k):
    result = np.empty(len(counts))
    for i in range(len(counts)):
        total, need = 0., k
        for ix in range(len(sorted_net)):
            take = min(counts[i,month_ids[ix]],need)
            total += take*sorted_net[ix]
            need -= take
            if need==0:
                break
        result[i] = total/k
    return result


def fmt_csv(df, name, check):
    path = HERE/(name+".csv")
    if check:
        pd.testing.assert_frame_equal(df,pd.read_csv(path),atol=8e-8,rtol=1e-13,check_dtype=False)
    else:
        df.to_csv(path,index=False,float_format="%.9f",lineterminator="\n")


def main(check=False):
    rng = np.random.default_rng(312)
    allpass = {g:np.ones((B,5),bool) for g in ORDER}
    increments = {g:np.zeros((B,5)) for g in ORDER}
    ann, yearboot = [], []
    for year in range(2013,2026):
        m = 11 if year==2025 else 12
        chunks = [monthly_books(year*100+i+1) for i in range(m)]
        draws = rng.integers(m,size=(B,m))
        counts = np.stack([np.bincount(draw,minlength=m) for draw in draws])
        n = m*500
        k = n//20
        for g in ORDER:
            unit = 300*(50 if g.startswith("ind_") or g=="r50" else 60 if g=="div" else 100)
            cash = np.concatenate([chunk[g] for chunk in chunks])
            net, fee = cash[:,:,0],cash[:,:,1]
            means, fees = net.mean(axis=0),fee.mean(axis=0)
            tails = np.partition(net,k-1,axis=0)[:k].mean(axis=0)
            month_means = net.reshape(m,500,5).mean(axis=1)
            boot_mean = counts @ month_means / m
            boot_tails = np.empty((B,5))
            for j,rule in enumerate(ALL):
                idx = np.argsort(net[:,j],kind="stable")
                boot_tails[:,j] = resampled_tail(net[idx,j],idx//500,counts,k)
                gain, saved = (means[j]-means[0])/unit, (fees[0]-fees[j])/unit
                inc, fs = (means[j]-means[1])/unit, (fees[1]-fees[j])/unit
                ann.append(dict(group=g,rule=rule,year=year,names=unit//300,books=n,tail_books=k,
                                mean_cny=means[j],tail_cny=tails[j],cost_cny=fees[j],gain_bp=gain,
                                saved_bp=saved,other_bp=gain-saved,tail_gain_bp=(tails[j]-tails[0])/unit,
                                uplift_bp=inc,incremental_saved_bp=fs,incremental_other_bp=inc-fs,
                                tail_vs_current_bp=(tails[j]-tails[1])/unit))
            # Independent direct expansion checks the frequency-weighted order statistic.
            for b in (0,271,999):
                expanded = net.reshape(m,500,5)[draws[b]].reshape(n,5)
                np.testing.assert_allclose(np.partition(expanded,k-1,axis=0)[:k].mean(axis=0),boot_tails[b],atol=1e-6,rtol=0)
            tail_bp = (boot_tails-boot_tails[:,:1])/unit
            allpass[g] &= tail_bp>0
            increments[g] += (boot_mean-boot_mean[:,1:2])/unit*n/77500
            for j,r in enumerate(ALL):
                yearboot.append(dict(group=g,rule=r,year=year,pass_rate=np.mean(tail_bp[:,j]>0),
                                     tail_p025_bp=np.quantile(tail_bp[:,j],.025),tail_p975_bp=np.quantile(tail_bp[:,j],.975)))
    annual = pd.DataFrame(ann)
    by_year = pd.DataFrame(yearboot)
    summary = []
    for (g,r),a in annual.groupby(["group","rule"],sort=False):
        j = ALL.index(r)
        s = dict(group=g,rule=r,current_rule=PICKS.loc[g,"rule"],books=a.books.sum(),
                 passed=int((a.tail_gain_bp>0).sum()),worst_year=int(a.loc[a.tail_gain_bp.idxmin(),"year"]),
                 worst_tail_bp=a.tail_gain_bp.min())
        for col in ("mean_cny","tail_cny","gain_bp","saved_bp","other_bp","tail_gain_bp","uplift_bp","incremental_saved_bp","incremental_other_bp"):
            s[col] = np.average(a[col],weights=a.books)
        s.update(saved_pct=100*s["saved_bp"]/s["gain_bp"] if s["gain_bp"]>0 else np.nan,
                 incremental_saved_pct=100*s["incremental_saved_bp"]/s["uplift_bp"] if s["uplift_bp"]>0 else np.nan,
                 tail_all_rate=allpass[g][:,j].mean(),mean_win_rate=(increments[g][:,j]>0).mean(),
                 joint_rate=(allpass[g][:,j] & (increments[g][:,j]>0)).mean(),
                 uplift_p025_bp=np.quantile(increments[g][:,j],.025),uplift_p975_bp=np.quantile(increments[g][:,j],.975))
        s["replacement_candidate"] = s["passed"]==13 and s["uplift_bp"]>0 and r in RULES
        if r=="current":
            for key in ("gain_bp","saved_bp","worst_tail_bp","passed","mean_cny"):
                np.testing.assert_allclose(s[key],PICKS.loc[g,key],rtol=0,atol=1e-6)
        summary.append(s)
    summary = pd.DataFrame(summary)
    for frame,name in ((annual,"annual"),(by_year,"bootstrap_annual"),(summary,"summary")):
        fmt_csv(frame,name,check)
    print(summary[summary.rule.isin(RULES)][["group","rule","passed","uplift_bp","incremental_saved_bp","tail_all_rate","joint_rate"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args().check)
