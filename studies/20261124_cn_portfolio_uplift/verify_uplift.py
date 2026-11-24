"""Cross-check shares and fees on individual contracts, stock assignments and independent annual tails."""
import math

import numpy as np
import pandas as pd

from asymmetric import EXTRA, EXTRA_CACHE, PARTS, WIDTHS
from mixing import split_contracts

from evaluate_uplift import GROUPS, YEARS, annual_books, prior_choices, rules_for
from portfolio_paths import ALLOCATIONS, CACHE, CONTROLS, CORE, HERE, NEW, PAIRS, contract_paths, ex, obj, old, previous


def physical(i, args, raw, market, bi_calendar, end_calendar, rule):
    spot, sd, adv, limit, _, delta, _, gamma, fix, premium, days = args
    cash, fees, shares, opened = premium[i]*ex.NOTIONAL, 0., 0., False
    for t in range(1, len(raw[i])):
        idx = days[i,t]
        if idx < 0:
            break
        p0,p1 = raw[i,t-1:t+1]
        s0,s1 = spot[i,t-1:t+1]
        cash += shares*p0*(s1/s0-1-.02/252)
        prev_units, curr_units = ex.NOTIONAL*s0/p0, ex.NOTIONAL*s1/p1
        held = shares*curr_units/prev_units
        expiry = t >= fix[i]
        if expiry:
            order = -held
        else:
            gap = delta[i,t-1]-shares/prev_units
            week = end_calendar[idx]
            wed = market.index[idx].weekday()==2
            high = gamma[i,t-1]
            due = week
            bound = .05
            if rule in ("daily","band02"):
                due,bound = True,0. if rule=="daily" else .02
            elif rule in ("wk03","wk08","wk12","edge03","edge08"):
                bound = int(rule[-2:])/100
            elif rule.startswith("buy"):
                buy,sell = rule[3:].split("sell")
                bound = int(buy if gap>0 else sell)/100
            elif rule in ("bi0","bi1","bi_gamma"):
                due = week and ((bi_calendar[idx] == (rule!="bi1")) or (rule=="bi_gamma" and high))
            elif rule in ("wed_gamma","wed_stress","wedfri05"):
                extra = rule=="wedfri05" or (rule=="wed_gamma" and high) or (rule=="wed_stress" and market.stress.iat[idx-1])
                due = week or (wed and extra)
            if opened and (not due or abs(gap)<=bound):
                order = 0.
            else:
                adjustment = gap
                if opened and rule.startswith("edge"):
                    adjustment -= math.copysign(bound,gap)
                lots = math.copysign(math.floor(abs(adjustment)*prev_units/100+.5),adjustment)
                order = 100*max(lots,-math.floor(held/100+1e-9))
        if limit[i,t]*order>0:
            order=0.
        if order:
            amount = abs(order)*p1
            root = math.sqrt(amount/adv[i,t]+1e-10)
            fee = amount*((.0002 if order>0 else .0007)+.2*sd[i,t]*root*min(1.,root/math.sqrt(.001)))
            cash -= fee
            fees += fee
            opened = True
        shares = held+order
        if expiry and shares==0:
            return [cash,fees]
    raise ValueError("Contract failed to settle")


def check_paths():
    market = obj.market_inputs()
    periods = market.index.to_period("W-SUN")
    week_number = pd.factorize(periods,sort=False)[0]
    last = np.r_[np.diff(week_number)!=0,True]
    prices = ex.Quotes(obj.ROOT,market,ex.verified_table)
    checks = 0
    for month in ("2013-01","2015-06","2024-10"):
        ym = int(month.replace("-",""))
        with np.load(obj.base.MONTHS/f"{month}.npz",allow_pickle=True) as data, np.load(CACHE/f"{ym}.npz") as stored:
            z = dict(data)
            group_books = {g:ids[17] for g,ids in obj.memberships(z,ym) if g in GROUPS}
            unique = np.unique(np.concatenate(list(group_books.values())))
            args = obj.calendar_inputs({k:z[k][unique] for k in ("S","sd","adv","lim","mk","dm")},market)[4]
            raw = np.stack([prices.stock(str(z["code"][i]))[0,np.maximum(d,0)] for i,d in zip(unique,args[-1],strict=True)])
            simulated = contract_paths(args,raw,market)
            for key in CORE+CONTROLS:
                for i in (0,len(unique)//2,len(unique)-1):
                    result = physical(i,args,raw,market,week_number%2==0,last,key)
                    np.testing.assert_allclose(result,simulated[key][i],rtol=0,atol=.001)
                    checks += 1
            prior = prior_choices()
            menu = [(r,k,b) for r,k,b in old.MENU if r in prior.values()]
            spot,sd,adv,limit,week,delta,width,gamma,fix,option,day = args
            wed = np.array([market.index.weekday[np.maximum(v,0)]==2 for v in day])
            out,_ = ex.replay_menu(spot,sd,adv,limit,week,wed,delta,fix,option,day,raw,np.full_like(raw,np.nan),
                                   np.array([k for _,k,_ in menu]),np.array([b for _,_,b in menu]),width,gamma,market.easing.to_numpy())
            original = {r:out[:,1,j,:2] for j,(r,_,_) in enumerate(menu)}
            elec_rows = np.searchsorted(unique,group_books[previous.GROUP])
            split = split_contracts(*(v[elec_rows] for v in (spot,sd,adv,limit,delta,fix,option,day,raw)),np.array([.5]))
            grid = {r:np.array([physical(i,args,raw,market,week_number%2==0,last,r) for i in range(len(unique))]) for r in WIDTHS}
            checks += len(unique)*len(grid)
            for g,ids in group_books.items():
                loc = np.searchsorted(unique,ids)
                h = z["history"][ids].astype(float)
                corr = []
                for j,series in enumerate(h):
                    other = np.delete(h,j,axis=0).mean(axis=0)
                    denom = np.linalg.norm(series)*np.linalg.norm(other)
                    corr.append(abs(series @ other)/denom if denom else 0.)
                ordering = sorted(range(len(ids)),key=lambda j:z["code"][ids[j]])
                result = [simulated[r][loc].sum(axis=0) for r in CORE]
                def allocated(fast,slow,members):
                    return np.sum([simulated[fast if j in members else slow][i] for j,i in enumerate(loc)],axis=0)
                result.append(allocated("bi0","bi1",set(ordering[::2])))
                for pair,share,priority in ALLOCATIONS.values():
                    n,k = len(ids),len(ids)*share//100
                    if priority=="spread":
                        members = {ordering[math.ceil(j*n/k)-1] for j in range(1,k+1)}
                    else:
                        members = set(sorted(range(n),key=lambda j:corr[j],reverse=priority=="high")[:k])
                    result.append(allocated(*PAIRS[pair],members))
                np.testing.assert_allclose(result,stored[g][17],rtol=0,atol=.001)
                high = sorted(range(len(ids)),key=lambda j:-corr[j])
                base = (split[np.arange(len(ids)),0,np.isin(np.arange(len(ids)),high[:len(ids)//2]).astype(int),:2]
                        if g==previous.GROUP else original[prior[g]][loc])
                added = [values[loc].sum(axis=0) for values in grid.values()]
                for share,priority in PARTS.values():
                    n,k = len(ids),len(ids)*share//100
                    if priority=="spread":
                        take = {ordering[math.ceil(j*n/k)-1] for j in range(1,k+1)}
                    else:
                        take = set(sorted(range(n),key=lambda j:corr[j],reverse=priority=="high")[:k])
                    added.append(np.sum([simulated["buy03sell08"][i] if j in take else base[j]
                                         for j,i in enumerate(loc)],axis=0))
                with np.load(EXTRA_CACHE/f"{ym}.npz") as second:
                    np.testing.assert_allclose(added,second[g][17],rtol=0,atol=.001)
    print(f"Checked {checks} physical contract paths and {3*len(GROUPS)*(len(NEW)+len(EXTRA))} book allocations.")


def check_tails():
    annual = pd.read_csv(HERE/"annual.csv").set_index(["group","year","rule"]).sort_index()
    chosen = pd.read_csv(HERE/"decisions.csv").set_index("group")
    incumbents = prior_choices()
    for y in YEARS:
        for g,cash in annual_books(y):
            net = cash[:,:,0]
            k = len(cash)//20
            reference = annual.loc[(g,y)].loc[rules_for(g)]
            tail = np.sort(net,axis=0)[:k].mean(axis=0)
            np.testing.assert_allclose(reference.tail_cny,tail,atol=1e-6,rtol=0)
            np.testing.assert_allclose(reference.mean_cny,net.mean(axis=0),atol=1e-6,rtol=0)
            j = rules_for(g).index(chosen.loc[g,"rule"])
            assert tail[j]>tail[0]
    for g in GROUPS:
        by = annual.loc[g].reset_index()
        by["weighted"] = by.mean_cny*by.books
        means = by.groupby("rule").weighted.sum()/77500
        qualify = by.groupby("rule").tail_gain_bp.min()>0
        best = means[qualify].max()
        assert abs(means[chosen.loc[g,"rule"]]-best)<1e-6
        diff = best-means[incumbents[g]]
        assert abs(diff-chosen.loc[g,"incremental_gain_cny"])<1e-6
    print(f"Checked {len(annual)} sorted annual tails, means and all ten incumbent comparisons.")


if __name__=="__main__":
    check_paths()
    check_tails()
