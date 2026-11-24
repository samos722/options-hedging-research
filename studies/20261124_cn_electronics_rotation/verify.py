"""Independent physical-share ledger and tail-order-statistic checks for the electronics extension."""
import math

import numpy as np
import pandas as pd

from summarize import UNIT, books
from electronics import ALL, CACHE, CONTROL, HERE, MIX, SETTINGS, WIDTHS, ex, obj, prepare, stock_path
from mixing import MIX_CACHE, split_contracts


def hand_replay(i, args, raw, pos_in_list, high_corr, settings):
    band, period, guard = settings
    spot, sd, adv, limit, _, delta, ww, gamma, fix, option, days = args
    net, charges, inventory, fills = option[i]*ex.NOTIONAL, 0., 0., 0
    for t in range(1, len(raw)):
        day = days[i,t]
        if day < 0:
            break
        prev, today = raw[t-1:t+1]
        s0, s1 = spot[i,t-1:t+1]
        net += inventory * prev * (s1/s0 - 1 - .02/252)
        yesterday_unit, today_unit = ex.NOTIONAL*s0/prev, ex.NOTIONAL*s1/today
        shares = inventory * (today_unit/yesterday_unit)
        expiry = t >= fix[i]
        if expiry:
            trade = -shares
        else:
            target = delta[i,t-1]
            gap = target - inventory/yesterday_unit
            b = (min(.04,max(.01,ww[i,t-1])) if band == "ww" else
                 band if isinstance(band,float) else WIDTHS[band])
            risk = ((guard in ("corr","either") and high_corr)
                    or (guard in ("gamma","either") and gamma[i,t-1]))
            scheduled = ((day-days[i,0]-pos_in_list) % period == 0)
            trigger = .5*b if risk else b if scheduled else 2*b
            trade = 0.
            if not fills or abs(gap) > trigger:
                unrounded = target*yesterday_unit - inventory
                lots = math.copysign(math.floor(abs(unrounded)/100+.5), unrounded)
                trade = 100 * max(lots, -math.floor(shares/100 + 1e-9))
        if trade * limit[i,t] > 0:
            trade = 0.
        if trade:
            gross = abs(trade)*today
            root = math.sqrt(gross/adv[i,t] + 1e-10)
            cost = gross*((.0002 if trade>0 else .0007) + .2*sd[i,t]*root*min(1.,root/math.sqrt(.001)))
            net -= cost
            charges += cost
            fills += 1
        inventory = shares + trade
        if expiry and inventory == 0:
            return np.array([net, charges, fills])
    raise ValueError("Physical replay did not close")


def split_physical(i, args, raw, high_corr, weight):
    spot, sd, adv, limit, _, delta, _, _, fix, option, days = args
    value, paid, fills = option[i]*ex.NOTIONAL, 0., 0
    shares = [0., 0.]
    opened = [False, False]
    for t in range(1, len(raw)):
        if days[i,t] < 0:
            break
        p0, p1 = raw[t-1:t+1]
        s0, s1 = spot[i,t-1:t+1]
        value += sum(shares)*p0*(s1/s0 - 1 - .02/252)
        prev_unit, unit = ex.NOTIONAL*s0/p0, ex.NOTIONAL*s1/p1
        inventory = [n*unit/prev_unit for n in shares]
        orders = []
        expiry = t >= fix[i]
        for k, (fraction, band) in enumerate(((weight,.02), (1-weight,.0125 if high_corr else .025))):
            if expiry:
                orders.append(-inventory[k])
                continue
            gap = delta[i,t-1] - shares[k]/(prev_unit*fraction)
            if opened[k] and abs(gap) <= band:
                orders.append(0.)
            else:
                lots = math.copysign(math.floor(abs(gap)*fraction*prev_unit/100+.5), gap)
                orders.append(100*max(lots,-math.floor(inventory[k]/100+1e-9)))
        external = sum(orders)
        if external*limit[i,t] > 0:
            shares = inventory
            continue
        shares = [inventory[k]+orders[k] for k in (0,1)]
        opened = [opened[k] or orders[k]!=0 for k in (0,1)]
        if external:
            gross = abs(external)*p1
            root = math.sqrt(gross/adv[i,t]+1e-10)
            fee = gross*((.0002 if external>0 else .0007)+.2*sd[i,t]*root*min(1.,root/math.sqrt(.001)))
            paid += fee
            value -= fee
            fills += 1
        if expiry and shares == [0.,0.]:
            return np.array([value,paid,fills])
    raise ValueError("Physical split failed to close")


def verify_split_endpoints(args, raw, indices):
    stock_args = tuple(array[indices] for array in args)
    spot, sd, adv, limit, _, delta, _, _, fix, option, days = stock_args
    raw = raw[indices]
    paths = split_contracts(spot, sd, adv, limit, delta, fix, option, days, raw, np.array([0., 1.]))
    for weight_index, risk, band in ((0, 0, .025), (0, 1, .0125), (1, 0, .02), (1, 1, .02)):
        reference = stock_path(stock_args, raw, np.full_like(spot, band))
        np.testing.assert_allclose(paths[:, weight_index, risk], reference, rtol=0, atol=.002)


def verify_books(focus):
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT, market, ex.verified_table)
    tested = 0
    for date in ("2013-01","2015-06","2020-03","2024-10"):
        m = int(date.replace("-", ""))
        with np.load(obj.base.MONTHS / f"{date}.npz", allow_pickle=True) as z:
            args, raw, loc, ranks, high, ids = prepare(z, m, market, prices)
            b = 17
            verify_split_endpoints(args, raw, loc[b])
            codes = list(z["code"][ids[b]].astype(str))
            positions = [sorted(codes).index(c) for c in codes]
            np.testing.assert_array_equal(positions, ranks[b])
            h = z["history"][ids[b]].astype(float)
            correlations = []
            for j in range(50):
                rest = np.delete(h, j, axis=0).mean(axis=0)
                denom = np.linalg.norm(rest)*np.linalg.norm(h[j])
                correlations.append(abs(h[j] @ rest)/denom if denom else 0.)
            top = sorted(range(50), key=lambda j:-correlations[j])[:25]
            np.testing.assert_array_equal(np.isin(range(50),top), high[b])
            with np.load(CACHE / f"{m}.npz") as cached:
                for rule in dict.fromkeys([focus if focus in SETTINGS else "b025_r1_corr", CONTROL,
                                            "bww_r2_gamma","b015_r3_corr","b025_r2_either"]):
                    j = list(SETTINGS).index(rule)
                    stock_cash = [hand_replay(i, args, raw[i], positions[k], k in top, SETTINGS[rule])
                                  for k,i in enumerate(loc[b])]
                    np.testing.assert_allclose(np.sum(stock_cash,axis=0), cached["cash"][b,j], rtol=0, atol=.002)
                    tested += len(stock_cash)
            with np.load(MIX_CACHE / f"{m}.npz") as cache:
                for j, rule in enumerate(MIX):
                    cash = []
                    for k,i in enumerate(loc[b]):
                        band_b = .0125 if k in top else .025
                        if j < 3:
                            base = (.02+band_b)/2 if j == 0 else (.02 if positions[k]%2 == j-1 else band_b)
                            result = hand_replay(i,args,raw[i],positions[k],False,(base,1,"none"))
                        else:
                            result = split_physical(i,args,raw[i],k in top,(1/3,.5,2/3)[j-3])
                        cash.append(result)
                    np.testing.assert_allclose(np.sum(cash,axis=0),cache["cash"][b,j],rtol=0,atol=.002)
                    tested += len(cash)
    return tested


def main():
    annual = pd.read_csv(HERE/"annual.csv").set_index(["year","rule"])
    focus = pd.read_csv(HERE/"decision.csv").rule.item()
    assert focus in ALL
    tested = verify_books(focus)
    passes = dict.fromkeys(ALL,0)
    for year in range(2013,2026):
        cash = books(year)
        net = cash[:,:,0]
        k = net.shape[0]//20
        tails = np.partition(net,k-1,axis=0)[:k].mean(axis=0)
        rows = annual.loc[year].loc[ALL]
        np.testing.assert_allclose(tails,rows.tail_cny,atol=1e-6,rtol=0)
        np.testing.assert_allclose(net.mean(axis=0),rows.mean_cny,atol=1e-6,rtol=0)
        np.testing.assert_allclose((tails-tails[0])/UNIT,
                                   rows.tail_same_book_saved_bp+rows.tail_cost_mix_bp+rows.tail_other_bp,
                                   atol=2e-8,rtol=0)
        for rule, benefit in zip(ALL, tails-tails[0], strict=True):
            passes[rule] += int(benefit>0)
    summary = pd.read_csv(HERE/"summary.csv").set_index("rule")
    assert all(summary.loc[r,"passed"]==count for r,count in passes.items())
    valid = [r for r,count in passes.items() if count==13]
    pick = max(valid, key=lambda r:summary.loc[r,"gain_bp"]) if valid else "daily"
    assert pd.read_csv(HERE/"decision.csv").rule.item()==pick
    print(f"Checked {tested} physical stock/rule replays and {13*len(ALL)} annual rule tails.")


if __name__=="__main__":
    main()
