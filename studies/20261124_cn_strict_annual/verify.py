"""Independent check in physical share units and against sorted matched annual books."""
import math

import numpy as np
import pandas as pd

from replay import CACHE, HERE, MENU, RULES, ex, obj


def physical(raw, args, i, rule, band, market):
    spot, sd, adv, limit, week, delta, width, gamma, fix, opt, day = args
    value, shares, fees, fills = opt[i] * ex.NOTIONAL, 0., 0., 0
    for t in range(1, len(raw)):
        d = day[i, t]
        if d < 0:
            break
        prev, price = raw[t-1], raw[t]
        s0, s1 = spot[i, t-1:t+1]
        unit = ex.NOTIONAL * s0 / prev
        live_unit = ex.NOTIONAL * s1 / price
        value += shares * prev * (s1/s0 - 1 - .02/252)
        pos = shares/unit
        inventory = pos * live_unit
        expiry = t >= fix[i]
        delta0 = delta[i,t-1]
        gap = delta0-pos
        desired = pos
        weekly = week[i,t]
        if not fills or rule == "daily":
            desired = delta0
        elif rule == "ww300" or (rule == "policy_band" and market.easing.iloc[d-1]) or (rule == "gamma_band" and gamma[i,t-1]):
            if weekly:
                desired = float(np.clip(pos, delta0-width[i,t-1], delta0+width[i,t-1]))
        elif rule in ("week05", "week00", "policy_band", "gamma_band", "wedfri05", "week05_edge"):
            if (weekly or (rule == "wedfri05" and market.index[d].weekday() == 2)) and abs(gap) > band:
                desired = delta0 if rule != "week05_edge" else delta0 - math.copysign(band, gap)
        elif rule == "band03_slow_sells" or rule.startswith("slow_sell"):
            desired = delta0 if gap > 0 or gap < -band else pos
        elif rule.startswith("slow_buy"):
            desired = delta0 if gap < 0 or gap > band else pos
        elif abs(gap) > band:
            desired = delta0
        if expiry:
            trade = -inventory
        else:
            diff = (desired - pos) * unit
            lots = math.copysign(math.floor(abs(diff)/100 + .5), diff)
            trade = 100 * max(lots, -math.floor(inventory/100 + 1e-9))
        if limit[i,t] * trade > 0:
            trade = 0
        if trade:
            amount = abs(trade) * price
            root = math.sqrt(amount/adv[i,t] + 1e-10)
            charge = amount * ((.0002 if trade > 0 else .0007) + .2*sd[i,t]*root*min(1.,root/math.sqrt(.001)))
            fees += charge
            value -= charge
            fills += 1
        shares = inventory + trade
        if expiry and not shares:
            return [value,fees,fills]
    raise ValueError("Open at end of history")


def main():
    market = obj.market_inputs()
    quotes = ex.Quotes(obj.ROOT, market, ex.verified_table)
    tested = 0
    for month in ("2013-01", "2015-06", "2020-03", "2024-10"):
        with np.load(obj.base.MONTHS / f"{month}.npz", allow_pickle=True) as z:
            ids = np.flatnonzero(z["dm"][:,0] == z["first_session"])[::101]
            a = obj.calendar_inputs({k:z[k][ids] for k in ("S","sd","adv","lim","mk","dm")}, market)[4]
            spot, sd, adv, limit, wk, delta, width, gamma, fix, opt, day = a
            raw = np.stack([quotes.stock(str(code))[0,np.maximum(d,0)] for code,d in zip(z["code"][ids],day,strict=True)])
            wed = obj.check_days(market,wk,day,fix)[obj.WED]
            out,_ = ex.replay_menu(spot,sd,adv,limit,wk,wed,delta,fix,opt,day,raw,np.full_like(raw,np.nan),
                                   np.array([k for _,k,_ in MENU]),np.array([b for _,_,b in MENU]),
                                   width,gamma,market.easing.to_numpy())
            for i in range(len(ids)):
                for r,(rule,_,band) in enumerate(MENU):
                    if out[i,1,r,3] != 1:
                        continue
                    check = physical(raw[i],a,i,rule,band,market)
                    np.testing.assert_allclose(check,out[i,1,r,:3],rtol=0,atol=.001)
                    tested += 1
    assert tested >= 250
    a = pd.read_csv(HERE / "annual.csv").set_index(["group","year","rule"])
    # Independent order statistics on the full annual matrix of all 19 rules.
    count = 0
    for year in range(2013,2026):
        for g in obj.GROUPS:
            parts = []
            for m in range(1,12 if year==2025 else 13):
                with np.load(CACHE / f"{year*100+m}.npz") as z:
                    parts.append(z[g])
            cash = np.concatenate(parts)
            k = len(cash)//20
            tail = np.partition(cash[:,:,0],k-1,axis=0)[:k].mean(axis=0)
            rec = a.loc[g,year,:].loc[RULES]
            np.testing.assert_allclose(tail,rec.tail_cny,rtol=0,atol=.00001)
            assert np.array_equal(tail > tail[0],rec.tail_gain_bp.to_numpy()>0)
            count += len(rec)
    print(f"Verified {tested} physical contract/rule replays and {count} annual tail means.")


if __name__ == "__main__":
    main()
