"""Walk forward across previously settled ten-day books with rolling risk limits."""
import argparse
import numpy as np
import pandas as pd

from order_selection import replay_book
from size_execution import CAPITALS, prepared_books, tail
from split_policy import HERE

TRAIN = 36
BUDGET = 10.
CANDIDATES = ["daily","largest_first_5","marginal_5","largest_first_10","marginal_10"]
KEY = ["adv_band","cap_band","names","size_rule"]
METRICS = ["D_bp","cost_saved_bp","net_gain_bp","daily_loss_bp","alt_loss_bp",
           "daily_fills","alt_fills","residual_bp","commission_saved_bp","spread_saved_bp",
           "impact_saved_bp","funding_saved_bp"]


def build(books,base):
    base = base[base.rule.eq("marginal")][KEY+["signal"]+METRICS].copy()
    base["candidate"] = "marginal_10"
    daily = base.copy()
    daily["candidate"] = "daily"
    daily["alt_fills"] = daily.daily_fills
    daily["alt_loss_bp"] = daily.daily_loss_bp
    daily[[m for m in METRICS if m not in ["alt_fills","daily_fills","alt_loss_bp","daily_loss_bp"]]] = 0.
    rows = []
    for entry, cov, path in books:
        if path is None:
            continue
        cache = {}
        for size_rule,size in CAPITALS.items():
            capital = size if size_rule=="fixed_total" else size*entry["names"]
            if capital not in cache:
                variants = []
                for budget, selectors in [(5,("marginal","largest_first")),(10,("largest_first",))]:
                    for pair in replay_book(entry,cov,path,capital,selectors,budget_bp=budget):
                        variants.append({"candidate":f"{pair['rule']}_{budget}",**{m:pair[m] for m in METRICS}})
                cache[capital] = variants
            for v in cache[capital]:
                rows.append({k:entry[k] for k in ["adv_band","cap_band","names","signal"]} | {"size_rule":size_rule,**v})
    all_data = pd.concat([base,daily,pd.DataFrame(rows)],ignore_index=True)
    assert not all_data.duplicated(KEY+["signal","candidate"]).any()
    assert (all_data.groupby(KEY+["signal"]).size()==len(CANDIDATES)).all()
    return all_data.sort_values(KEY+["signal","candidate"])


def resamples(n):
    rng = np.random.default_rng(2026112308)
    anchors = rng.integers(n,size=(1999,(n+5)//6))
    return ((anchors[:,:,None]+np.arange(6))%n).reshape(len(anchors),-1)[:,:n]


ORIGINAL_SCENARIOS = {"tracking": ("cost_saved_bp",True,False),
                      "tracking_and_tail": ("cost_saved_bp",True,True)}


def rolling_actions(g, train=TRAIN, candidates=CANDIDATES, scenarios=ORIGINAL_SCENARIOS, tail_allowances=None):
    dates = sorted(g.signal.unique())
    sources = {k:g.pivot(index="signal",columns="candidate",values=k).loc[dates,candidates].to_numpy()
               for k in ["D_bp","net_gain_bp","cost_saved_bp","daily_loss_bp","alt_loss_bp"]}
    draws = resamples(train)
    actions = []
    for i in range(train,len(dates)):
        past = slice(i-train,i)
        upper = np.quantile(np.sqrt((sources["D_bp"][past]**2)[draws].mean(axis=1)),.95,axis=0)
        avg_cost = sources["cost_saved_bp"][past].mean(axis=0)
        es = np.array([tail(x) for x in sources["alt_loss_bp"][past].T])
        ref = tail(sources["daily_loss_bp"][past,0])
        for scenario,(objective,require_tracking,require_tail) in scenarios.items():
            admit = upper<=BUDGET if require_tracking else np.ones(len(upper),dtype=bool)
            if require_tail:
                room = 0. if tail_allowances is None else tail_allowances[scenario]
                admit &= es<=ref+room+1e-9
            assert admit[0]
            score = sources[objective][past].mean(axis=0)
            pick = np.argmax(np.where(admit,score,-np.inf))
            actions.append(dict(signal=dates[i],scenario=scenario,candidate=candidates[pick],
                last_train_signal=dates[i-1],first_train_signal=dates[i-train],
                train_rms_upper_bp=upper[pick],train_cost_saved_bp=avg_cost[pick],
                train_es_increase_bp=es[pick]-ref))
    return pd.DataFrame(actions)


def walk(data, candidates=CANDIDATES, scenarios=ORIGINAL_SCENARIOS, tail_allowances=None):
    all_decisions = []
    for key,g in data.groupby(KEY,sort=True):
        actions = rolling_actions(g,candidates=candidates,scenarios=scenarios,tail_allowances=tail_allowances)
        decisions = actions.merge(g,on=["signal","candidate"],how="left",validate="many_to_one")
        assert decisions.D_bp.notna().all()
        all_decisions.append(decisions)
    return pd.concat(all_decisions,ignore_index=True)


def aggregate(decisions, candidates=CANDIDATES):
    results = []
    for key,g in decisions.groupby(KEY+["scenario"],sort=True):
        g = g.sort_values("signal")
        draws = resamples(len(g))
        d,net,cost = (g[m].to_numpy() for m in ["D_bp","net_gain_bp","cost_saved_bp"])
        rms = np.sqrt((d**2).mean())
        rms_lo,rms_hi = np.quantile(np.sqrt((d*d)[draws].mean(1)),[.025,.975])
        net_lo,net_hi = np.quantile(net[draws].mean(1),[.025,.975])
        c_lo,c_hi = np.quantile(cost[draws].mean(1),[.025,.975])
        b = g.daily_loss_bp.to_numpy()
        a = g.alt_loss_bp.to_numpy()
        es_diff = tail(a)-tail(b)
        # Tail values use fractional mass when .05*n is not an integer.
        esdraw = np.array([tail(a[idx])-tail(b[idx]) for idx in draws])
        eslo,eshi = np.quantile(esdraw,[.025,.975])
        cols = ["daily_fills","alt_fills","residual_bp","commission_saved_bp","spread_saved_bp",
                "impact_saved_bp","funding_saved_bp"]
        results.append(dict(zip(KEY+["scenario"],key)) | dict(windows=len(g),rms_bp=rms,rms_lo=rms_lo,rms_hi=rms_hi,
            cost_saved_bp=cost.mean(),cost_lo=c_lo,cost_hi=c_hi,net_gain_bp=net.mean(),net_lo=net_lo,net_hi=net_hi,
            daily_es95_bp=tail(b),alt_es95_bp=tail(a),es_increase_bp=es_diff,esdiff_lo=eslo,esdiff_hi=eshi,
            relative_loss_es95_bp=tail(-net), **{c:g[c].mean() for c in cols},
            **{c:int((g.candidate==c).sum()) for c in candidates}))
    return pd.DataFrame(results)


def main(rebuild=False):
    cache = HERE/"order_walkforward_candidates.csv.gz"
    if rebuild or not cache.exists():
        raw = pd.read_csv(HERE/"order_selection_windows.csv.gz")
        data = build(prepared_books(),raw)
        data.to_csv(cache,index=False,float_format="%.13g",compression={"method":"gzip","mtime":0})
    data = pd.read_csv(cache)
    d = walk(data)
    d.to_csv(HERE/"order_walkforward_decisions.csv.gz",index=False,
             float_format="%.12g",compression={"method":"gzip","mtime":0})
    s = aggregate(d)
    s.to_csv(HERE/"order_walkforward_summary.csv",index=False)
    print(s.query("size_rule=='fixed_total'")[
        ["adv_band","cap_band","names","scenario","windows","rms_bp","cost_saved_bp","net_gain_bp","daily","es_increase_bp"]
    ].round(2).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true",help="rerun all additional candidate books")
    main(parser.parse_args().rebuild)
