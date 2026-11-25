"""Score the 155 fixed low-turnover cohorts and trace the worst monthly ES difference."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_low_turnover_case"))
import analyze as a
from sources import csi300_closes
from timing import displaced_trades

CASH = ["holding", "funding", "linear", "impact"]
SIDE = ["more_up", "more_down", "less_up", "less_down"]


def score_months():
    rows = []
    annual = {}
    for period in pd.period_range("2013-01", "2025-11", freq="M"):
        m = int(period.strftime("%Y%m"))
        d = a.recorded("stock", "daily", m)
        w = a.recorded("archived", a.RULE, m)
        books = np.column_stack([d[:, 0], w[:, 0]]) / a.UNIT
        assert books.shape == (500, 2) and np.isfinite(books).all()
        with np.load(a.CACHE / f"{m}.npz") as archive:
            np.testing.assert_allclose(books, archive["books"], atol=1e-8, rtol=0)
        di, wi = np.argsort(books, axis=0, kind="stable")[:25].T
        daily, rule = books.T
        mean = (rule - daily).mean()
        tail = rule[wi].mean() - daily[di].mean()
        saved = (d[:, 1] - w[:, 1]).mean() / a.UNIT
        rows.append(dict(issued=m, books=len(rule), tail_books=len(wi),
                         daily_mean=daily.mean(), rule_mean=rule.mean(), mean_gain=mean,
                         daily_tail=daily[di].mean(), rule_tail=rule[wi].mean(), tail_gain=tail,
                         saved=saved, pre_cost_gain=mean-saved, overlap=len(np.intersect1d(di, wi)),
                         mean_loss=mean<0, tail_loss=tail<0, pass_both=mean>=0 and tail>0))
        annual.setdefault(period.year, []).append(books)
    old = pd.read_csv(a.HERE / "annual.csv").set_index("year")
    for year, blocks in annual.items():
        d = a.describe(np.concatenate(blocks))
        np.testing.assert_allclose([d["net"], d["tail_gain"]], old.loc[year, ["net", "tail_gain"]], atol=1e-7, rtol=0)
    return pd.DataFrame(rows)


def load_cohort(m, market):
    path = a.tr.obj.base.MONTHS / f"{m//100}-{m%100:02}.npz"
    if path.exists():
        with np.load(path, allow_pickle=True) as f:
            return dict(f)
    return next(z for month, z in a.tr.obj.base.prepare_2025(market, a.tr.obj.GROUPS) if month == m)


def cash_steps(i, stops, spot, base, band, sell, buy):
    t = np.arange(1, stops[i]+1)
    s = spot[i, :stops[i]+1]
    move = np.diff(s)
    diff = band[i, t, 0] - base[i, t, 0]
    gross = diff * move
    slow_sell = sell[i, t-1] * move
    slow_buy = -buy[i, t-1] * move
    side = [gross * mask for mask in ((diff>0)&(move>0), (diff>0)&(move<0),
                                      (diff<0)&(move>0), (diff<0)&(move<0))]
    return np.column_stack([gross, -diff*s[:-1]*.02/252, base[i,t,1:]-band[i,t,1:],
                            slow_sell, slow_buy, gross-slow_sell-slow_buy, *side]) * 10000


def replay(m, target):
    market = a.tr.obj.market_inputs()
    quotes = a.tr.ex.Quotes(a.tr.obj.ROOT, market, a.tr.ex.verified_table)
    z = load_cohort(m, market)
    _, ids, loc, raw, args, (base, ed, d), (band, ew, w) = a.paired_month(z, m, market, quotes)
    spot, *_, day = args
    ends = np.maximum(ed, ew)
    sell, buy = displaced_trades(base, band, ends)
    daily_worst = np.argsort(d[:,0], kind="stable")[:25]
    rule_worst = np.argsort(w[:,0], kind="stable")[:25]
    last = day[np.arange(len(ids)), ends]
    axis = np.arange(day[:,0].min(), last.max()+1)
    index = csi300_closes()
    assert index.index.equals(market.index)
    cols = CASH + ["slow_sell", "slow_buy", "residual"] + SIDE
    bridges, events = [], []
    for label, members in [("rule_worst_25", rule_worst), ("all_500", np.arange(500))]:
        weights = np.bincount(loc[members].ravel(), minlength=len(ids)) / loc[members].size
        path = np.zeros((len(axis), len(cols)))
        levels = np.zeros((len(axis), 3))
        for i in np.flatnonzero(weights):
            t = np.arange(ends[i]+1)
            dt = day[i, t]
            assert np.all(np.diff(dt)>0)
            cash = cash_steps(i, ends, spot, base, band, sell, buy)
            path[dt[1:]-axis[0], :] += weights[i]*cash
            if label == "all_500":
                continue
            # At a quote close t, t+1 carries the executed position into the next interval.
            # Closed hedges are zero. Between quotes the last quoted marks and shares carry forward.
            q = np.zeros((len(t), 2))
            for j, (hist, stop) in enumerate(((base, ed[i]), (band, ew[i]))):
                q[:stop,j] = hist[i,1:stop+1,0]
            prev = np.searchsorted(dt, axis, side="right")-1
            px = spot[i,np.maximum(prev,0)]
            levels[:,0] += weights[i]*np.where(prev>=0,px,1.)
            levels[:,1:] += weights[i]*np.where(prev[:,None]>=0, q[np.maximum(prev,0)]*px[:,None], 0.)
            prev_t = t[:-1]
            units = a.tr.ex.NOTIONAL * spot[i,prev_t] / raw[i,prev_t]
            ev = pd.DataFrame(dict(code=str(z["code"][ids[i]]), start=market.index[dt[:-1]],
                                   end=market.index[dt[1:]], weight=weights[i],
                                   price_before=raw[i,prev_t], price_after=raw[i,t[1:]],
                                   daily_shares=base[i,t[1:],0]*units, rule_shares=band[i,t[1:],0]*units,
                                   return_pct=(spot[i,t[1:]]/spot[i,prev_t]-1)*100,
                                   contract_holding_cny=cash[:,0]*a.tr.ex.NOTIONAL/1e4,
                                   book_contribution_bp=weights[i]*cash[:,0]))
            events.append(ev)
        df = pd.DataFrame(path, columns=cols, index=market.index[axis])
        paired = (w[members,0] - d[members,0]).mean()/a.UNIT
        saved = (d[members,1] - w[members,1]).mean()/a.UNIT
        adjustment = (d[members,0].mean() - d[daily_worst,0].mean()) / a.UNIT
        sums = df.sum()
        np.testing.assert_allclose([sums[CASH].sum(), sums.linear+sums.impact, sums[SIDE].sum(),
                                    sums.slow_sell+sums.slow_buy+sums.residual],
                                   [paired,saved,sums.holding,sums.holding], atol=1e-7, rtol=0)
        bridges.append(dict(sample=label, size=len(members), daily=d[members,0].mean()/a.UNIT,
                            rule=w[members,0].mean()/a.UNIT, paired=paired, saved=saved,
                            daily_tail_set_adjustment=adjustment, **sums.to_dict()))
        if label == "rule_worst_25":
            np.testing.assert_allclose(paired+adjustment, target.tail_gain, atol=1e-7, rtol=0)
            df["basket"],df["daily_stock_pct"],df["rule_stock_pct"] = (levels*100).T
            df["csi300"] = 100*index.to_numpy()[axis]/index.iloc[axis[0]]
            df["gap_pct"] = df.rule_stock_pct-df.daily_stock_pct
            df["cum_holding"] = df.holding.cumsum()
            df["cum_net"] = df[CASH].sum(axis=1).cumsum()
            detail = df
        else:
            np.testing.assert_allclose([paired,saved], [target.mean_gain,target.saved], atol=1e-7, rtol=0)
    months = detail.groupby(detail.index.to_period("M"))[cols].sum()
    monthly_prices = detail.groupby(detail.index.to_period("M"))[["basket","csi300"]].last()
    start = monthly_prices.shift(1)
    start.iloc[0] = detail.iloc[0][["basket","csi300"]]
    months[["basket_pct","csi300_pct"]] = (monthly_prices/start-1)*100
    months["net"] = months[CASH].sum(axis=1)
    pressure = months.holding.idxmin()
    ev = pd.concat(events, ignore_index=True)
    example = ev[ev.end.dt.to_period("M")==pressure].nsmallest(1,"book_contribution_bp").copy()
    np.testing.assert_allclose(ev.book_contribution_bp.sum(),detail.holding.sum(),atol=1e-8,rtol=0)
    # Quote-to-quote example selected by its contribution to the same 25 books.
    code = example.iloc[0].code
    i = np.flatnonzero(z["code"][ids].astype(str) == code).item()
    example["tail_books_holding_name"] = np.any(loc[rule_worst] == i, axis=1).sum()
    example["all_books_holding_name"] = np.any(loc == i, axis=1).sum()
    same_name = ev[ev.code==code]
    example["stock_month_contribution_bp"] = same_name.loc[same_name.end.dt.to_period("M")==pressure,"book_contribution_bp"].sum()
    example["stock_life_contribution_bp"] = same_name.book_contribution_bp.sum()
    t = np.arange(1, ends[i])
    at = market.index[day[i,t]]
    show = at.to_period("M") == pressure
    t, at = t[show], at[show]
    units = a.tr.ex.NOTIONAL * spot[i,t] / raw[i,t]
    ticket = pd.DataFrame(dict(date=at, code=code, price=raw[i,t],
                               daily_shares=base[i,t+1,0]*units, rule_shares=band[i,t+1,0]*units,
                               daily_order=(base[i,t+1,0]-base[i,t,0])*units,
                               rule_order=(band[i,t+1,0]-band[i,t,0])*units,
                               weekend_check=args[4][i,t], limit_flag=args[3][i,t],
                               delta_signal=args[5][i,t-1], half_width=args[6][i,t-1]*a.width_scale()))
    # The book attribution uses adjusted-price returns. The highlighted quote interval
    # is also shown at raw closing marks so any adjustment/rounding is visible.
    e = example.iloc[0]
    raw_cash = (e.rule_shares-e.daily_shares)*(e.price_after-e.price_before)
    example["holding_at_raw_closes_cny"] = raw_cash
    example["adjusted_minus_raw_cny"] = e.contract_holding_cny - raw_cash
    np.testing.assert_allclose((e.rule_shares-e.daily_shares)*e.price_before*e.return_pct/100,
                               e.contract_holding_cny, rtol=1e-9)
    np.testing.assert_allclose(ticket.set_index("date").loc[e.start, ["daily_shares","rule_shares"]].to_numpy(float),
                               [e.daily_shares,e.rule_shares], rtol=1e-9)
    # Keep the actual share equivalents even across corporate actions.
    return {"bridge":pd.DataFrame(bridges), "daily_path":detail.rename_axis("date").reset_index(),
            "realized_months":months.rename_axis("period").reset_index(), "stock_example":example, "stock_path":ticket}


def save(name, frame, check):
    path = HERE / f"{name}.csv"
    if check:
        from io import StringIO
        fresh = pd.read_csv(StringIO(frame.to_csv(index=False, float_format="%.9f")))
        pd.testing.assert_frame_equal(fresh, pd.read_csv(path), rtol=0, atol=1e-7)
    else:
        frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    table = score_months()
    worst = table.loc[table.tail_gain.idxmin()]
    for name, frame in {"monthly":table, **replay(int(worst.issued),worst)}.items():
        save(name, frame, check)
    print(f"{len(table)} months; mean losses {table.mean_loss.sum()}; tail losses {table.tail_loss.sum()}; worst {worst.issued}.")
