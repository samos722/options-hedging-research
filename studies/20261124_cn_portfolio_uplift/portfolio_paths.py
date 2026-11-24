"""Replay the registered stock-level schedules, then assign whole contracts within the original books."""
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_electronics_rotation"))
import electronics as previous

old, ex, obj = previous.previous, previous.ex, previous.obj
CACHE = obj.ROOT / "outputs" / HERE.name
CORE = ["wk03", "wk08", "wk12", "edge03", "edge08", "buy03sell08", "buy08sell03",
        "bi0", "bi1", "wed_gamma", "wed_stress", "bi_gamma"]
PAIRS = {"wed_week": ("wedfri05", "week05"), "band_week": ("band02", "week05"),
         "week_bi": ("week05", "bi0")}
ALLOCATIONS = {f"{pair}_{share}_{priority}": (pair, share, priority)
               for pair, share, priority in product(PAIRS, (10,25,50,75), ("high","low","spread"))}
NEW = CORE + ["bi_rotate"] + list(ALLOCATIONS)
CONTROLS = ["daily", "week05", "wedfri05", "band02"]
assert len(set(NEW)) == 49 and not set(NEW).intersection(previous.ALL)


def contract_paths(args, raw, market, split_fees=False):
    spot, sd, adv, limit, weekly, delta, width, gamma, fix, option, day = args
    flags = obj.check_days(market, weekly, day, fix)
    wed, bi = flags[obj.WED], flags[obj.BIWEEK]
    high = np.zeros_like(weekly, dtype=bool)
    high[:, 1:] = gamma[:, :-1]
    stress = market.stress.to_numpy()[np.maximum(day-1,0)] & (day > 0)
    def run(mask, kinds, bands, widths=width):
        out, _ = ex.replay_menu(spot,sd,adv,limit,mask,wed,delta,fix,option,day,raw,
                                np.full_like(raw,np.nan),np.array(kinds),np.array(bands),
                                widths,gamma,np.empty(0,dtype=bool),split_fees)
        assert (out[:, 1, :, 3] == 1).all()
        return out[:, 1][:,:,[0,1,4]] if split_fees else out[:, 1, :, :2]
    full = run(weekly, [ex.DAILY,ex.WEEK,ex.TWICE,ex.BAND,ex.WEEK,ex.WEEK,ex.WEEK,ex.EDGE,ex.EDGE],
               [0,.05,.05,.02,.03,.08,.12,.03,.08])
    result = dict(zip(CONTROLS + CORE[:5], full.transpose(1,0,2), strict=True))
    for name, buy, sell in (("buy03sell08",.03,.08), ("buy08sell03",.08,.03)):
        result[name] = run(weekly,[ex.ASYMMETRIC_WEEK],[buy],np.full_like(spot,sell))[:,0]
    for name, mask in (("bi0",bi), ("bi1",weekly & ~bi), ("wed_gamma",weekly | (wed & high)),
                       ("wed_stress",weekly | (wed & stress)), ("bi_gamma",bi | (weekly & high))):
        result[name] = run(mask,[ex.WEEK],[.05])[:,0]
    return result


def correlation_ranks(history, ids):
    returns = history[ids]
    rest = returns.sum(axis=1,keepdims=True)-returns
    numer = np.einsum("bnt,bnt->bn", returns, rest)
    denom = np.sqrt(np.einsum("bnt,bnt->bn", returns, returns)*np.einsum("bnt,bnt->bn", rest, rest))
    score = np.divide(abs(numer), denom, out=np.zeros_like(numer), where=denom>0)
    def ranks(values):
        return np.argsort(np.argsort(values,axis=1,kind="stable"),axis=1)
    return ranks(-score), ranks(score)


def mix_books(z, ids, loc, paths):
    n = ids.shape[1]
    codes = z["code"][ids]
    rank = np.argsort(np.argsort(codes,axis=1),axis=1)
    assert not (np.diff(np.sort(ids,axis=1),axis=1) == 0).any()
    upper, lower = correlation_ranks(z["history"], ids)
    cash = {key: array[loc] for key, array in paths.items()}
    rows = [cash[r].sum(axis=1) for r in CORE]
    def assign(mask, fast, slow):
        return np.where(mask[:,:,None],cash[fast],cash[slow]).sum(axis=1)
    rows.append(assign(rank%2 == 0,"bi0","bi1"))
    for pair, share, priority in ALLOCATIONS.values():
        k = n*share//100
        if priority == "spread":
            chosen = (rank+1)*k//n > rank*k//n
        else:
            chosen = (upper if priority == "high" else lower) < k
        assert (chosen.sum(axis=1)==k).all()
        rows.append(assign(chosen,*PAIRS[pair]))
    return np.stack(rows,axis=1)


def monthly(z, m, market, prices):
    groups = {g:a for g,a in obj.memberships(z,m) if g in obj.GROUPS}
    assert set(groups) == set(obj.GROUPS)
    unique = np.unique(np.concatenate([a.ravel() for a in groups.values()]))
    args = obj.calendar_inputs({k:z[k][unique] for k in ("S","sd","adv","lim","mk","dm")},market)[4]
    raw = np.stack([prices.stock(str(code))[0,np.maximum(day,0)]
                    for code,day in zip(z["code"][unique],args[-1],strict=True)])
    paths = contract_paths(args,raw,market)
    packed = {}
    with np.load(old.CACHE/f"{m}.npz") as base:
        for g,ids in groups.items():
            loc = np.searchsorted(unique, ids)
            saved = base[g]
            for r in CONTROLS:
                np.testing.assert_allclose(paths[r][loc].sum(axis=1),saved[:,old.RULES.index(r)],atol=.001,rtol=0)
            packed[g] = mix_books(z,ids,loc,paths)
    temporary = CACHE/f"{m}.partial.npz"
    np.savez(temporary,rules=NEW,**packed)
    temporary.replace(CACHE/f"{m}.npz")


if __name__ == "__main__":
    previous.run_months(CACHE, monthly)
