"""Independent physical-share ledger and tail-order-statistic checks for the electronics extension."""
import math

import numpy as np
import pandas as pd

from electronics import ALL, CACHE, CONTROL, HERE, NEW, SETTINGS, WIDTHS, ex, obj, prepare
from summarize import UNIT, books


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
            b = WIDTHS[band] if band != "ww" else min(.04,max(.01,ww[i,t-1]))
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


def verify_books(focus):
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT, market, ex.verified_table)
    tested = 0
    for date in ("2013-01","2015-06","2020-03","2024-10"):
        m = int(date.replace("-", ""))
        with np.load(obj.base.MONTHS / f"{date}.npz", allow_pickle=True) as z:
            args, raw, loc, ranks, high, ids = prepare(z, m, market, prices)
            b = 17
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
                for rule in dict.fromkeys([focus, CONTROL, "bww_r2_gamma","b015_r3_corr","b025_r2_either"]):
                    j = list(SETTINGS).index(rule)
                    stock_cash = [hand_replay(i, args, raw[i], positions[k], k in top, SETTINGS[rule])
                                  for k,i in enumerate(loc[b])]
                    np.testing.assert_allclose(np.sum(stock_cash,axis=0), cached["cash"][b,j], rtol=0, atol=.002)
                    tested += len(stock_cash)
    return tested


def main():
    annual = pd.read_csv(HERE/"annual.csv").set_index(["year","rule"])
    focus = pd.read_csv(HERE/"month_omission.csv").rule.iloc[0]
    assert focus in NEW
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
