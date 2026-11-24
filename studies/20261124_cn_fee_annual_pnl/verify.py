"""Verify the two annual gates and fee ranking from the committed year ledger, without the book cache."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"20261124_cn_fee_objective"


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def close(value, expected):
    assert isclose(float(value),float(expected),rel_tol=0,abs_tol=1e-7), (value,expected)


def check():
    groups = defaultdict(list)
    for r in read(PRIOR/"annual.csv"):
        groups[r["group"],r["rule"]].append(r)
    previous = {r["group"]:r for r in read(PRIOR/"decisions.csv")}
    old_summary = {(r["group"],r["rule"]):r for r in read(PRIOR/"summary.csv")}
    summary = {(r["group"],r["rule"]):r for r in read(HERE/"summary.csv")}
    assert len(summary)==5740 and set(groups)==set(summary)==set(old_summary)
    for key,series in groups.items():
        s = summary[key]
        assert len(series)==13 and {int(r["year"]) for r in series}==set(range(2013,2026))
        means = [float(r["gain_bp"]) for r in series]
        tails = [float(r["tail_gain_bp"]) for r in series]
        assert s["scope"]==old_summary[key]["scope"]
        assert int(s["passed"])==sum(m>=0 and t>0 for m,t in zip(means,tails))
        assert int(s["tail_passed"])==sum(t>0 for t in tails)
        assert int(s["mean_passed"])==sum(m>=0 for m in means)
        for prefix,values in (("mean",means),("tail",tails)):
            close(s["worst_"+prefix+"_bp"], min(values))
            assert s["worst_"+prefix+"_year"]==series[values.index(min(values))]["year"]
        weights = [5500 if r["year"]=="2025" else 6000 for r in series]
        assert all(w==int(r["books"])==int(r["tail_books"])*20 for r,w in zip(series,weights))
        for col in ("saved_bp","gain_bp","linear_saved_bp","impact_saved_bp"):
            close(s[col],sum(float(r[col])*w for r,w in zip(series,weights))/sum(weights))
    picks = read(HERE/"decisions.csv")
    assert len(picks)==len(previous)==len(set(r["group"] for r in picks))==10
    selected = read(HERE/"selected_annual.csv")
    assert len(selected)==130
    rolling = read(HERE/"rolling.csv")
    assert len({(r["group"],r["year"]) for r in rolling})==len(rolling)==100
    calendar = read(HERE.parent/"20261124_cn_annual_objective"/"training_calendar.csv")
    for p in picks:
        g = p["group"]
        menu = [s for (group,_),s in summary.items() if g==group and s["scope"]=="physical"]
        assert len(menu)==int(p["tested"])==543
        assert int(p["tail_eligible"])==sum(float(s["saved_bp"])>0 and int(s["tail_passed"])==13 for s in menu)
        assert int(p["eligible"])==sum(float(s["saved_bp"])>0 and int(s["passed"])==13 for s in menu)
        for metric,pick_col in (("saved_bp","rule"),("linear_saved_bp","linear_winner")):
            valid = [s for s in menu if int(s["passed"])==13 and float(s[metric])>0]
            maximum = max(float(s[metric]) for s in valid)
            tied = [s for s in valid if float(s[metric])>=maximum-1e-9]
            assert min(tied,key=lambda s:(-float(s["worst_tail_bp"]),s["rule"]))["rule"]==p[pick_col]
        assert p["prior_rule"]==previous[g]["rule"]
        any_changed = p["rule"]!=p["prior_rule"]
        assert (p["changed"]=="True")==any_changed
        failures = [r["year"] for r in groups[g,p["prior_rule"]] if float(r["gain_bp"])<0]
        assert ",".join(failures)==p["prior_mean_failed_years"]
        expected_rows = groups[g,p["rule"]]
        published = [r for r in selected if r["group"]==g]
        assert len(published)==len(expected_rows)
        for a,b in zip(published,expected_rows,strict=True):
            assert (a["group"],a["year"],a["rule"])==(b["group"],b["year"],b["rule"])
            for col in a.keys()-{"group","year","rule"}:
                close(a[col],b[col])
        for col in ("gain_bp","saved_bp","worst_mean_bp","worst_tail_bp","linear_saved_bp","impact_saved_bp"):
            close(p[col],summary[g,p["rule"]][col])
        close(p["saved_bp"],float(p["linear_saved_bp"])+float(p["impact_saved_bp"]))
        close(p["gain_bp"],float(p["saved_bp"])+float(p["holding_finance_bp"]))
        close(p["fee_share_of_net_pct"],100*float(p["saved_bp"])/float(p["gain_bp"]))
        close(p["saving_given_up_bp"],float(previous[g]["saved_bp"])-float(p["saved_bp"]))
        walk = [r for r in rolling if r["group"]==g]
        assert {int(r["year"]) for r in walk}==set(range(2016,2026))
        for r in walk:
            known = [c for c in calendar if c["group"]==g and c["year"]<r["year"] and c["available_after_close"]<r["year"]+"0101"]
            assert len(known)==int(r["known_years"])
            o = next(x for x in groups[g,r["rule"]] if x["year"]==r["year"])
            for col in ("gain_bp","tail_gain_bp","saved_bp"):
                close(r[col],o[col])
            assert (r["joint_ok"]=="True")==(float(o["gain_bp"])>=0 and float(o["tail_gain_bp"])>0)
        assert int(p["rolling_joint"])==sum(r["joint_ok"]=="True" for r in walk)
    boots = {(r["group"],r["rule"]):r for r in read(HERE/"bootstrap.csv")}
    for p in picks:
        row = boots[p["group"],p["rule"]]
        close(p["joint_all13_rate"],row["joint_all13_rate"])
        close(p["prior_joint_rate"],boots[p["group"],p["prior_rule"]]["joint_all13_rate"])
    reps = read(HERE/"bootstrap_annual.csv")
    assert len(reps)==13*len(boots)
    for key,r in boots.items():
        rate = float(r["joint_all13_rate"])
        assert 0<=rate<=min(float(r["mean_all13_rate"]),float(r["tail_all13_rate"]))<=1
        year_rows = [b for b in reps if (b["group"],b["rule"])==key]
        assert {int(b["year"]) for b in year_rows}==set(range(2013,2026))
        assert all(rate<=float(b["joint_rate"])<=min(float(b["mean_rate"]),float(b["tail_rate"]))<=1 for b in year_rows)
    print(f"Verified both gates on {13*len(summary):,} year/rule rows, both fee rankings, ten fixed decisions and 100 rolling outcomes.")


if __name__=="__main__":
    check()
