"""Physical board lots per sleeve, one net market order and fee per stock per close."""
import math

import numpy as np
from numba import njit

from electronics import CACHE, CONTROL, MIX, SETTINGS, ex, prepare, run_months, stock_path
from dynamic import linear_fee

MIX_CACHE = CACHE / "mix"
SHARES = (0., 1/3, .5, 2/3, 1.)


@njit(cache=True)
def intent(position, weight, target, band, opened, expiry, prev_units, live_units):
    if expiry:
        return -position
    diff = weight * target - position
    if opened and abs(diff) <= weight * band:
        return 0.
    lots = math.copysign(math.floor(abs(diff)*prev_units/100 + .5), diff)
    lots = max(lots, -math.floor(position*live_units/100 + 1e-9))
    return 100*lots/live_units


@njit(cache=True)
def split_contracts(spot, sd, adv, lim, delta, fix, option, day, raw, weights, split_fees=False):
    out = np.zeros((len(spot), len(weights), 2, 4 if split_fees else 3))
    for i in range(len(spot)):
        for j, w in enumerate(weights):
            for high in range(2):
                band_b = .0125 if high else .025
                qa, qb, fees, fills = 0., 0., 0., 0
                linear = 0.0
                net = option[i]
                open_a, open_b = False, False
                closed = False
                for t in range(1, len(day[i])):
                    if day[i,t] < 0:
                        break
                    s0, s1 = spot[i,t-1], spot[i,t]
                    net += (qa+qb)*(s1-s0-.02/252*s0)
                    expiry = t >= fix[i]
                    prev_units = ex.NOTIONAL*s0/raw[i,t-1]
                    live_units = ex.NOTIONAL*s1/raw[i,t]
                    a = intent(qa, w, delta[i,t-1], .02, open_a, expiry, prev_units, live_units)
                    b = intent(qb, 1-w, delta[i,t-1], band_b, open_b, expiry, prev_units, live_units)
                    external = a+b
                    if lim[i,t]*external <= 0:
                        qa += a
                        qb += b
                        open_a = open_a or a != 0
                        open_b = open_b or b != 0
                        if external != 0:
                            fee = ex.fee(external,s1,sd[i,t],adv[i,t])
                            net -= fee
                            fees += fee
                            if split_fees:
                                linear += linear_fee(external,s1)
                            fills += 1
                    if expiry and qa == 0 and qb == 0:
                        closed = True
                        break
                if not closed:
                    raise ValueError("Unclosed sleeve in fixed-weight replay")
                out[i,j,high,:3] = np.array([net*ex.NOTIONAL,fees*ex.NOTIONAL,fills])
                if split_fees:
                    out[i,j,high,3] = linear*ex.NOTIONAL
    return out


def monthly(z, m, market, prices):
    args, raw, loc, ranks, high, _ = prepare(z,m,market,prices)
    spot, sd, adv, lim, _, delta, _, _, fix, option, day = args
    paths = split_contracts(spot,sd,adv,lim,delta,fix,option,day,raw,np.array(SHARES))
    a = paths[loc,-1,0]
    b = paths[loc,0,high.astype(int)]
    with np.load(CACHE / f"{m}.npz") as cache:
        first = cache["cash"]
        for name, base in ((CONTROL,a),("b025_r1_corr",b)):
            np.testing.assert_allclose(base.sum(axis=1),first[:,list(SETTINGS).index(name)],rtol=0,atol=.002)
    mid_low = stock_path(args,raw,np.full_like(spot,(.02+.025)/2))
    mid_high = stock_path(args,raw,np.full_like(spot,(.02+.0125)/2))
    even = ranks % 2 == 0
    result = [np.where(high[:,:,None],mid_high[loc],mid_low[loc]).sum(axis=1),
              np.where(even[:,:,None],a,b).sum(axis=1),
              np.where(even[:,:,None],b,a).sum(axis=1)]
    for j in range(1,4):
        result.append(paths[loc,j,high.astype(int)].sum(axis=1))
    result = np.stack(result,axis=1)
    np.testing.assert_allclose(result[:,1,:2]+result[:,2,:2],a.sum(axis=1)[:,:2]+b.sum(axis=1)[:,:2],
                               rtol=0,atol=.002)
    tmp = MIX_CACHE / f"{m}.partial.npz"
    np.savez(tmp,rules=MIX,cash=result)
    tmp.replace(MIX_CACHE / f"{m}.npz")


if __name__ == "__main__":
    run_months(MIX_CACHE, monthly)
