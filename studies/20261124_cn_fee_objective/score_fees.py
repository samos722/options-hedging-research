"""Score the entire menu with the same net ES gate, then rank by transaction expense."""
import argparse
from io import StringIO
from contextlib import ExitStack
from functools import lru_cache
import numpy as np
import pandas as pd
from paths import HERE,CACHE,NEW,MIX,obj,previous
import sys
sys.path.insert(0,str(HERE.parent/"20261124_cn_book_trigger"))
from score_trigger import resampled_tail, PICKS

YEARS = range(2013,2026)
FOLDERS = ["sleeves","stock","book","branch","overlay","archived","slow","calendar_grid"]
# These four EPU fixed cutoffs use 2016–2020 to set thresholds in earlier years.
RETROSPECTIVE = {"E1","E1q70","E1q90","E1l3"}
def scope(rule):
    if "_long_" in rule:
        return "index_proxy"
    if rule in RETROSPECTIVE or rule.startswith(("gamma284_","risk282_")):
        return "retrospective_threshold"
    return "physical"

@lru_cache(maxsize=1)
def complete_funds():
    from funds import FUND_DIR,TICKERS
    keep = {g:set(TICKERS) for g in obj.GROUPS}
    for y in YEARS:
        for j in range(1,12 if y==2025 else 13):
            with np.load(CACHE/FUND_DIR/f"{y*100+j}.npz") as f:
                for g in obj.GROUPS:
                    keep[g].intersection_update(code for code in TICKERS if code+"_"+g in f)
    return keep

def year_cash(year):
    from funds import FUND_DIR
    months = [year*100+j for j in range(1,12 if year==2025 else 13)]
    with ExitStack() as stack:
        src = {f:[stack.enter_context(np.load(CACHE/f/f"{m}.npz")) for m in months] for f in FOLDERS}
        labels = {f:src[f][0]["rules"].tolist() for f in src}
        for f,files in src.items():
            for z in files:
                np.testing.assert_array_equal(z["rules"],labels[f])
        labels_all = list(dict.fromkeys(sum(labels.values(),[])))
        ix = {f:np.array([labels_all.index(r) for r in names]) for f,names in labels.items()}
        funds = [stack.enter_context(np.load(CACHE/FUND_DIR/f"{m}.npz")) for m in months]
        checked = complete_funds()
        for g in obj.GROUPS:
            cash = np.full((len(months)*500,len(labels_all),3),np.nan)
            for f,files in src.items():
                for i,z in enumerate(files):
                    chunk = cash[500*i:500*(i+1)]
                    old = np.isfinite(chunk[0,ix[f],0])
                    v = z[g]
                    if old.any():
                        np.testing.assert_allclose(chunk[:,ix[f][old]],v[:,old],atol=.001,rtol=0)
                    chunk[:,ix[f]] = v
            assert np.isfinite(cash).all() and (cash[:,:,1]>=cash[:,:,2]-.001).all() and (cash[:,:,2]>=0).all()
            pieces = [cash]
            names = labels_all.copy()
            for code in sorted(checked[g]):
                fund_names = funds[0]["rules"].tolist()
                for store in funds:
                    np.testing.assert_array_equal(store["rules"],fund_names)
                pieces.append(np.concatenate([store[code+"_"+g] for store in funds]))
                names.extend(["ETF"+code+"_"+r for r in fund_names])
            cash = np.concatenate(pieces,axis=1) if len(pieces)>1 else cash
            assert np.isfinite(cash).all() and (cash[:,:,1]>=cash[:,:,2]-.001).all()
            yield g,names,cash

def unit(g):
    return 300*(50 if g.startswith("ind_") or g=="r50" else 60 if g=="div" else 100)

def annual_ledger():
    frames = []
    for y in YEARS:
        for g,rules,cash in year_cash(y):
            n,k = len(cash),len(cash)//20
            net = cash[:,:,0]
            es = np.partition(net,k-1,axis=0)[:k].mean(axis=0)
            pnl,cost,linear = cash.mean(axis=0).T
            d = rules.index("daily")
            bp = unit(g)
            frames.append(pd.DataFrame(dict(group=g,year=y,rule=rules,books=n,tail_books=k,
                mean_cny=pnl,tail_cny=es,cost_cny=cost,linear_cny=linear,gain_bp=(pnl-pnl[d])/bp,
                saved_bp=(cost[d]-cost)/bp,linear_saved_bp=(linear[d]-linear)/bp,
                impact_saved_bp=((cost[d]-linear[d])-(cost-linear))/bp,
                tail_gain_bp=(es-es[d])/bp,tail_bp=es/bp)))
        print("scored",y,flush=True)
    a = pd.concat(frames,ignore_index=True)
    for path,mask in ((HERE.parent/"20261124_cn_portfolio_uplift/annual.csv",None),
                      (HERE.parent/"20261124_cn_book_trigger/annual.csv",{"branch_final","branch_g025","cum_gamma"})):
        ref = pd.read_csv(path)
        if mask:
            ref = ref[ref.rule.isin(mask)]
        keys = ["group","rule","year"]
        cols = ["mean_cny","tail_cny","gain_bp","saved_bp","tail_gain_bp"]
        both = a.set_index(keys)[cols].loc[ref.set_index(keys).index]
        np.testing.assert_allclose(both,ref.set_index(keys)[cols],atol=.001,rtol=0)
    return a

def aggregate(a):
    cols = ["mean_cny","tail_cny","cost_cny","linear_cny","gain_bp","saved_bp","linear_saved_bp","impact_saved_bp","tail_gain_bp"]
    keys = ["group","rule"]
    group = a.groupby(keys,sort=False)
    weights = a[cols].multiply(a.books,axis=0)
    avg = weights.groupby([a.group,a.rule],sort=False).sum().div(group.books.sum(),axis=0)
    avg["books"] = group.books.sum()
    avg["years"] = group.year.size()
    avg["passed"] = a.tail_gain_bp.gt(0).groupby([a.group,a.rule],sort=False).sum()
    avg["worst_tail_bp"] = group.tail_gain_bp.min()
    avg["worst_year"] = a.loc[group.tail_gain_bp.idxmin(),"year"].to_numpy()
    avg["scope"] = [scope(r) for _,r in avg.index]
    avg["new_rule"] = [r in NEW or r in MIX for _,r in avg.index]
    return avg.reset_index()

def choose(table,metric="saved_bp"):
    allowed = table[(table.passed==table.years)&(table.scope=="physical")&(table[metric]>0)]
    if allowed.empty:
        return table[table.rule=="daily"].iloc[0]
    tied = allowed[allowed[metric]>=allowed[metric].max()-1e-9]
    return tied.sort_values(["worst_tail_bp","rule"],ascending=[False,True],kind="stable").iloc[0]

def decisions(summary):
    rows = []
    for g,table in summary.groupby("group",sort=False):
        win = choose(table)
        linear = choose(table,"linear_saved_bp")
        prior = table[table.rule==PICKS.loc[g,"rule"]].iloc[0]
        stock_only = choose(table[~table.rule.str.startswith("ETF")])
        retrospective = choose(table.assign(scope=table.scope.replace("retrospective_threshold","physical")))
        daily = table[table.rule=="daily"].iloc[0]
        rows.append(dict(group=g,rule=win.rule,prior_rule=prior.rule,tested=(table.scope=="physical").sum(),
            stock_only_rule=stock_only.rule,stock_only_saved_bp=stock_only.saved_bp,
            with_retrospective_rule=retrospective.rule,with_retrospective_saved_bp=retrospective.saved_bp,
            eligible=((table.passed==13)&(table.scope=="physical")&(table.saved_bp>0)).sum(),passed=win.passed,
            daily_cost_bp=daily.cost_cny/unit(g),saved_bp=win.saved_bp,saved_cny=win.saved_bp*unit(g),
            pct_cost_saved=100*win.saved_bp*unit(g)/daily.cost_cny,linear_saved_bp=win.linear_saved_bp,
            impact_saved_bp=win.impact_saved_bp,gain_bp=win.gain_bp,holding_finance_bp=win.gain_bp-win.saved_bp,
            prior_saved_bp=prior.saved_bp,extra_saved_bp=win.saved_bp-prior.saved_bp,
            gain_vs_prior_bp=win.gain_bp-prior.gain_bp,prior_worst_bp=prior.worst_tail_bp,
            worst_year=win.worst_year,worst_tail_bp=win.worst_tail_bp,linear_winner=linear.rule,
            linear_max_bp=linear.linear_saved_bp,new_rule=win.new_rule))
    return pd.DataFrame(rows)

def rolling(a):
    training = pd.read_csv(obj.HERE/"training_calendar.csv")
    rows = []
    for g,data in a.groupby("group",sort=False):
        for year in range(2016,2026):
            dates = training[(training.group==g)&(training.year<year)&(training.available_after_close<year*10000+101)]
            hist = data[data.year.isin(dates.year)]
            assert len(dates) and hist.year.nunique()==len(dates)
            winner = choose(aggregate(hist))
            obs = data[(data.year==year)&(data.rule==winner.rule)].iloc[0]
            rows.append(dict(group=g,year=year,known_years=len(dates),rule=winner.rule,
                             saved_bp=obs.saved_bp,gain_bp=obs.gain_bp,tail_gain_bp=obs.tail_gain_bp))
    return pd.DataFrame(rows)

def bootstrap(picks):
    rng = np.random.default_rng(1414)
    B = 1000
    passed = {g:np.ones(B,dtype=bool) for g in obj.GROUPS}
    fees = {g:np.zeros((B,2)) for g in obj.GROUPS}
    records = []
    by_group = picks.set_index("group")
    for y in YEARS:
        m = 11 if y==2025 else 12
        draws = rng.integers(m,size=(B,m))
        counts = np.stack([np.bincount(r,minlength=m) for r in draws])
        for g,rules,cash in year_cash(y):
            r = by_group.loc[g]
            ix = [rules.index(k) for k in ("daily",r.rule,r.prior_rule)]
            v = cash[:,ix]
            tails = []
            for net in v[:,:2,0].T:
                i = np.argsort(net,kind="stable")
                tails.append(resampled_tail(net[i],i//500,counts,len(v)//20))
            delta = (tails[1]-tails[0])/unit(g)
            passed[g] &= delta>0
            costs = counts @ v[:,:,1].reshape(m,500,3).mean(axis=1)/unit(g)
            fees[g][:,0] += costs[:,0]-costs[:,1]
            fees[g][:,1] += costs[:,2]-costs[:,1]
            records.append(dict(group=g,year=y,tail_pass=(delta>0).mean(),p025=np.quantile(delta,.025),p975=np.quantile(delta,.975)))
    rows = []
    for g in obj.GROUPS:
        total,extra = fees[g].T/155
        rows.append(dict(group=g,all13_rate=passed[g].mean(),saved_p025=np.quantile(total,.025),
                         saved_p975=np.quantile(total,.975),extra_p025=np.quantile(extra,.025),
                         extra_p975=np.quantile(extra,.975),extra_positive=(extra>1e-9).mean()))
    return pd.DataFrame(rows),pd.DataFrame(records)

def csv(frame,label,check):
    path = HERE/(label+".csv")
    if check:
        expected = pd.read_csv(StringIO(frame.to_csv(index=False,float_format="%.9f")))
        pd.testing.assert_frame_equal(expected,pd.read_csv(path),atol=5e-7,rtol=1e-12,check_dtype=False)
    else:
        frame.to_csv(path,index=False,lineterminator="\n",float_format="%.9f")

def main(check):
    a = annual_ledger()
    s = aggregate(a)
    p = decisions(s)
    rolling_scores = rolling(a)
    b,by_year = bootstrap(p)
    rolling_counts = rolling_scores.groupby("group").tail_gain_bp.agg(lambda v:(v>0).sum()).rename("rolling_pass")
    p = p.merge(b,on="group",validate="one_to_one").join(rolling_counts,on="group")
    for name,table in (("annual",a),("summary",s),("rolling",rolling_scores),("bootstrap_annual",by_year),("decisions",p)):
        csv(table,name,check)
    print(p[["group","rule","saved_bp","extra_saved_bp","gain_vs_prior_bp","all13_rate","rolling_pass"]].to_string(index=False))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args().check)
