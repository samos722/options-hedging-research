"""Score matched book ledgers, compare to incumbent rules and diagnose month and time sensitivity."""
import argparse
from contextlib import ExitStack

import numpy as np
import pandas as pd

from portfolio_paths import CACHE, HERE, NEW, obj, old, previous
from asymmetric import EXTRA, EXTRA_CACHE, PARTS, prior_choices

ADDED = NEW + EXTRA
from score import compile_tables

YEARS = range(2013, 2026)
GROUPS = list(obj.GROUPS)


def rules_for(group):
    return (previous.ALL if group == previous.GROUP else old.RULES) + ADDED


def annual_books(year):
    months = [year*100+m for m in range(1,12 if year == 2025 else 13)]
    with ExitStack() as stack:
        def archives(folder):
            return [stack.enter_context(np.load(folder/f"{m}.npz")) for m in months]
        base, fresh = archives(old.CACHE), archives(CACHE)
        last = archives(EXTRA_CACHE)
        for archive in last:
            np.testing.assert_array_equal(archive["rules"], EXTRA)
        first, second = archives(previous.CACHE), archives(previous.CACHE/"mix")
        for archive in fresh:
            np.testing.assert_array_equal(archive["rules"], NEW)
        for archive in base:
            np.testing.assert_array_equal(archive["rules"], old.RULES)
        for archive in first:
            np.testing.assert_array_equal(archive["rules"], list(previous.SETTINGS))
        for archive in second:
            np.testing.assert_array_equal(archive["rules"], previous.MIX)
        extra_indices = [list(previous.SETTINGS).index(rule) for rule in previous.NEW]
        for group in GROUPS:
            parts = [np.concatenate([a[group] for a in base])]
            if group == previous.GROUP:
                parts.extend([np.concatenate([a["cash"][:,extra_indices,:2] for a in first]),
                              np.concatenate([a["cash"][:,:,:2] for a in second])])
            parts.append(np.concatenate([a[group] for a in fresh]))
            parts.append(np.concatenate([a[group] for a in last]))
            cash = np.concatenate(parts,axis=1)
            assert cash.shape == (500*len(months),len(rules_for(group)),2) and np.isfinite(cash).all()
            yield group,cash


def annual_scores(prior):
    rows = []
    for year in YEARS:
        for group,cash in annual_books(year):
            rules = rules_for(group)
            names = 60 if group=="div" else 50 if group=="r50" or group.startswith("ind_") else 100
            unit = names * old.ex.NOTIONAL/10000
            net,fees = cash[:,:,0],cash[:,:,1]
            n = len(net)
            k = n//20
            tail = np.partition(net,k-1,axis=0)[:k].mean(axis=0)
            mean = net.mean(axis=0)
            gains = (net-net[:,:1]).mean(axis=0)/unit
            saved = (fees[:,:1]-fees).mean(axis=0)/unit
            for j,r in enumerate(rules):
                rows.append(dict(group=group,rule=r,year=year,names=names,books=n,tail_books=k,
                                 mean_cny=mean[j],tail_cny=tail[j],daily_tail_cny=tail[0],
                                 gain_bp=gains[j],saved_bp=saved[j],other_bp=gains[j]-saved[j],
                                 tail_gain_bp=(tail[j]-tail[0])/unit,
                                 tail_vs_prior_bp=(tail[j]-tail[rules.index(prior[group])])/unit))
    return pd.DataFrame(rows)


def decisions(annual,prior):
    summary,choices = compile_tables(annual)
    indexed = summary.set_index(["group","rule"])
    extra = []
    for r in choices.itertuples():
        prior_rule = prior[r.group]
        base = indexed.loc[r.group,prior_rule]
        winner = indexed.loc[r.group,r.rule]
        assert r.passed == base.passed == 13
        if base.gain_bp == winner.gain_bp:
            choices.loc[choices.group==r.group,summary.columns] = summary[
                (summary.group==r.group)&(summary.rule==prior_rule)].values
            winner = base
        group = annual[(annual.group==r.group)&(annual.rule==winner.name[1])]
        uplift = winner.gain_bp-base.gain_bp
        saving = winner.saved_bp-base.saved_bp
        extra.append(dict(group=r.group,prior_rule=prior_rule,prior_gain_bp=base.gain_bp,
                          prior_worst_bp=base.worst_tail_bp,uplift_bp=uplift,incremental_saved_bp=saving,
                          incremental_other_bp=uplift-saving,incremental_saved_pct=100*saving/uplift if uplift else np.nan,
                          tail_better_than_prior_years=int((group.tail_vs_prior_bp>0).sum()),
                          mean_gain_cny=winner.gain_bp*group.names.iloc[0]*300,
                          incremental_gain_cny=uplift*group.names.iloc[0]*300))
    choices = choices.merge(pd.DataFrame(extra),on="group",validate="one_to_one")
    guard = annual.groupby(["group","rule"],as_index=False).tail_vs_prior_bp.min()
    guard = guard.merge(summary[["group","rule","gain_bp","passed"]],on=["group","rule"])
    guard = guard.merge(choices[["group","prior_gain_bp"]],on="group")
    strict = guard[(guard.tail_vs_prior_bp>=0)&(guard.passed==13)&(guard.gain_bp>guard.prior_gain_bp)]
    choices["higher_mean_with_no_year_below_prior"] = choices.group.map(strict.groupby("group").size()).fillna(0).astype(int)
    return summary,choices


def omission_diagnostics(choices):
    chosen = choices.set_index("group").rule.to_dict()
    rows = []
    for y in YEARS:
        for g,cash in annual_books(y):
            pair = cash[:,[0,rules_for(g).index(chosen[g])],0]
            unit = 300*(60 if g=="div" else 50 if g=="r50" or g.startswith("ind_") else 100)
            for month in range(len(cash)//500):
                other = np.concatenate((pair[:500*month],pair[500*(month+1):]))
                k = len(other)//20
                tails = np.partition(other,k-1,axis=0)[:k].mean(axis=0)
                rows.append(dict(group=g,rule=chosen[g],year=y,omit_month=month+1,
                                 tail_gain_bp=(tails[1]-tails[0])/unit))
    return pd.DataFrame(rows)


def rolling_test(a):
    dates = pd.read_csv(obj.HERE/"training_calendar.csv")
    rows = []
    for g,s in a.groupby("group",sort=False):
        for y in range(2016,2026):
            known = dates[(dates.group==g)&(dates.year<y)&(dates.available_after_close<y*10000+101)].year
            training = s[s.year.isin(known)]
            assert len(known) and training.year.nunique()==len(known)
            for menu,table in (("prior",training[~training.rule.isin(ADDED)]), ("expanded",training),
                               ("without_prior_mix",training[~training.rule.isin(PARTS)])):
                eligible = table.groupby("rule").tail_gain_bp.min()
                scores = table[table.rule.isin(eligible[eligible>0].index)].copy()
                if scores.empty:
                    rule = "daily"
                else:
                    scores["total"] = scores.gain_bp*scores.books
                    score = scores.groupby("rule").total.sum()/scores.groupby("rule").books.sum()
                    rule = score.sort_index().sort_values(ascending=False,kind="stable").index[0]
                obs = s[(s.year==y)&(s.rule==rule)].iloc[0]
                rows.append(dict(group=g,year=y,menu=menu,known_years=len(known),rule=rule,books=obs.books,
                                 gain_bp=obs.gain_bp,tail_gain_bp=obs.tail_gain_bp,saved_bp=obs.saved_bp))
    return pd.DataFrame(rows)


def check_prior(annual):
    eight = pd.read_csv(old.HERE/"annual.csv")
    nine = pd.read_csv(previous.HERE/"annual.csv")
    ref = pd.concat([eight[eight.group!=previous.GROUP],nine])
    cols = ["mean_cny","tail_cny","daily_tail_cny","gain_bp","saved_bp","tail_gain_bp"]
    keys = ["group","year","rule"]
    got = annual[~annual.rule.isin(ADDED)].set_index(keys)[cols].sort_index()
    expected = ref.set_index(keys)[cols].sort_index()
    pd.testing.assert_frame_equal(got,expected,atol=1e-6,rtol=0)


def main(check):
    prior = prior_choices()
    annual = annual_scores(prior)
    check_prior(annual)
    first_choices = decisions(annual[~annual.rule.isin(EXTRA)],prior)[1]
    registered = pd.read_csv(HERE/"round1_decisions.csv")
    pd.testing.assert_frame_equal(first_choices[registered.columns],registered,atol=2e-8,rtol=1e-14)
    summary,chosen = decisions(annual,prior)
    rolling = rolling_test(annual)
    omission = omission_diagnostics(chosen)
    for frame,name in ((annual,"annual"),(summary,"summary"),(chosen,"decisions"),(rolling,"rolling"),
                       (omission,"month_omission")):
        path = HERE/(name+".csv")
        if check:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=2e-8,rtol=1e-14)
        else:
            frame.to_csv(path,index=False,float_format="%.9f",lineterminator="\n")
    print(chosen[["group","prior_rule","rule","uplift_bp","incremental_saved_bp","worst_tail_bp"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args().check)
