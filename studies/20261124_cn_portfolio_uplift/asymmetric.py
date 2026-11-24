"""Replay asymmetric widths and a fixed assignment of whole contracts to an incumbent or new hedge."""
from itertools import product

import numpy as np
import pandas as pd

from portfolio_paths import CACHE, NEW, correlation_ranks, ex, obj, old, previous
from mixing import MIX_CACHE, split_contracts

EXTRA_CACHE = CACHE/"asymmetric"
WIDTHS = {f"buy{buy:02}sell{sell:02}":(buy/100,sell/100) for buy,sell in product((2,4),(6,10))}
PARTS = {f"replace_{share}_{order}":(share,order) for share,order in product((25,50,75),("high","low","spread"))}
EXTRA = list(WIDTHS)+list(PARTS)


def prior_choices():
    table = pd.read_csv(old.HERE/"decisions.csv").set_index("group").rule.to_dict()
    elec = pd.read_csv(previous.HERE/"decision.csv").iloc[0]
    table[elec.group] = elec.rule
    return table


def simulate(z,m,market,prices):
    groups = {g:a for g,a in obj.memberships(z,m) if g in obj.GROUPS}
    unique = np.unique(np.concatenate([a.ravel() for a in groups.values()]))
    args = obj.calendar_inputs({k:z[k][unique] for k in ("S","sd","adv","lim","mk","dm")},market)[4]
    spot,sd,adv,lim,week,delta,width,gamma,fix,option,day = args
    wed = obj.check_days(market,week,day,fix)[obj.WED]
    raw = np.stack([prices.stock(str(code))[0,np.maximum(d,0)] for code,d in zip(z["code"][unique],day,strict=True)])
    def replay(kinds,bands,widths):
        out,_ = ex.replay_menu(spot,sd,adv,lim,week,wed,delta,fix,option,day,raw,np.full_like(raw,np.nan),
                               np.array(kinds),np.array(bands),widths,gamma,market.easing.to_numpy())
        assert (out[:,1,:,3]==1).all()
        return out[:,1,:,:2]
    prior = prior_choices()
    menu = [(r,k,b) for r,k,b in old.MENU if r in prior.values()]
    incumbents = dict(zip([r for r,_,_ in menu],replay([k for _,k,_ in menu],[b for _,_,b in menu],
                                                        width).transpose(1,0,2),strict=True))
    primary = replay([ex.ASYMMETRIC_WEEK],[.03],np.full_like(spot,.08))[:,0]
    candidates = {r:replay([ex.ASYMMETRIC_WEEK],[buy],np.full_like(spot,sell))[:,0] for r,(buy,sell) in WIDTHS.items()}
    packed = {}
    with np.load(CACHE/f"{m}.npz") as first, np.load(old.CACHE/f"{m}.npz") as originals, np.load(MIX_CACHE/f"{m}.npz") as elec:
        for g,ids in groups.items():
            loc = np.searchsorted(unique,ids)
            n = ids.shape[1]
            upper,lower = correlation_ranks(z["history"],ids)
            rank = np.argsort(np.argsort(z["code"][ids],axis=1),axis=1)
            if g == previous.GROUP:
                assert prior[g]=="split_A50"
                used,local = np.unique(loc,return_inverse=True)
                paths = split_contracts(*(arr[used] for arr in (spot,sd,adv,lim,delta,fix,option,day,raw)),np.array([.5]))
                base = paths[local.reshape(ids.shape),0,(upper<n//2).astype(int),:2]
                control = elec["cash"][:,previous.MIX.index(prior[g]),:2]
            else:
                base = incumbents[prior[g]][loc]
                control = originals[g][:,old.RULES.index(prior[g])]
            np.testing.assert_allclose(base.sum(axis=1),control,atol=.001,rtol=0)
            fast = primary[loc]
            np.testing.assert_allclose(fast.sum(axis=1),first[g][:,NEW.index("buy03sell08")],atol=.001,rtol=0)
            vals = [path[loc].sum(axis=1) for path in candidates.values()]
            for share,order in PARTS.values():
                k = n*share//100
                sel = ((rank+1)*k//n>rank*k//n) if order=="spread" else ((upper if order=="high" else lower)<k)
                assert (sel.sum(axis=1)==k).all()
                vals.append(np.where(sel[:,:,None],fast,base).sum(axis=1))
            packed[g] = np.stack(vals,axis=1)
    tmp = EXTRA_CACHE/f"{m}.partial.npz"
    np.savez(tmp,rules=EXTRA,**packed)
    tmp.replace(EXTRA_CACHE/f"{m}.npz")


if __name__=="__main__":
    previous.run_months(EXTRA_CACHE,simulate)
