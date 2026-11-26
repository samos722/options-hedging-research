# K5: recompute the twenty case books of study 27, their per-stock contributions and the illustrated trading days.

import numpy as np
import pandas as pd

from replay30 import HERE, INDEX, MENU, N, PICKS, ROOT, arrays, choice, load, one, prepare
from replay30 import greeks

S27 = HERE.parent / "20261125_cn_book_cases"
S26 = ROOT / "outputs" / "20261125_cn_portfolio_picks"
PRICES = ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet"
RULES = np.array(list(MENU.values()), dtype=float)
NAMES = list(MENU)
pd.set_option("display.width", 250)


def tape(z, a, i, j):
    """Daily and rule positions of one contract on its quoted days. j < 0: the rule is not covered, daily side only."""
    close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
    T = close.shape[1]
    hold = [np.zeros(T), np.zeros(T)]
    parts = []
    for k, r in enumerate((0, max(j, 0))):
        parts.append(one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, RULES[r], hold[k]))
    q = np.flatnonzero(np.isfinite(close[i, : last[i] + 1]))
    f = pd.DataFrame(dict(t=q, date=z.p.dates[z.ii[q]], close=close[i, q], mid=z.mid[i, q], units=shares[i, q], delta=target[i, q], limit=lim[i, q], expiry=q >= fix[i],
                          daily=hold[0][q], rule=hold[1][q]))
    f["prev_date"], f["next_date"] = f.date.shift(), f.date.shift(-1)
    f["prev_close"], f["next_close"] = f.close.shift(), f.close.shift(-1)
    for k in ("daily", "rule"):
        before = f[k].shift().fillna(0.0)
        f[k + "_before_shares"], f[k + "_after_shares"] = before * f.units, f[k] * f.units
        f[k + "_trade_shares"] = (f[k] - before) * f.units
    f["gap_shares"] = (f.rule - f.daily) * f.units
    f["gap_value_cny"] = (f.rule - f.daily) * f.close * N
    f["next_stock_cny"] = ((f.rule - f.daily) * (f.next_close - f.close) * N).fillna(0.0)
    return f, parts


def pick_event(t, kind):
    """The illustrated day by the stated rule of study 27: the stock's best (worst) interval among days on which daily traded away from the rule."""
    valid = t.next_date.notna() & t.mid.notna() & t.prev_close.notna() & ~t.expiry
    active = t.daily_trade_shares.abs() > 1
    desired = (t.next_stock_cny > 0) & (t.gap_value_cny > 0) if kind == "gain" else t.next_stock_cny < 0
    diverged = (t.daily_trade_shares - t.rule_trade_shares) * t.gap_shares < -1
    for filt in (active & diverged, active, np.ones(len(t), dtype=bool)):
        c = t[valid & desired & filt]
        if len(c):
            break
    return c.loc[c.next_stock_cny.idxmax() if kind == "gain" else c.next_stock_cny.idxmin()]


def main():
    books = pd.read_csv(S27 / "case_books_cny.csv")
    events = pd.read_csv(S27 / "case_trades.csv", dtype={"code": str}).set_index(["group", "case"])
    stocks = pd.read_csv(S27 / "case_stock_cny.csv", dtype={"code": str})
    raw = pd.read_parquet(PRICES, columns=["code", "date", "close_qfq", "price_1430_qfq"])
    raw["code"] = raw.code.astype(str).str[:6]
    raw = raw.set_index(["code", "date"]).sort_index()
    p = load()
    rows, shown = [], []
    for month, cases in books.groupby("month"):
        z = prepare(p, month)
        a = arrays(z)
        codes = np.array([str(c)[:6].zfill(6) for c in z.p.codes[z.valid]])
        strike = z.strike[:, 0]
        with np.load(S26 / f"{month}.npz") as f:
            ledger = {g: f[g] for g in cases.group}
        for b in cases.itertuples():
            g, kind, k = b.group, b.case, b.book_number - 1
            e = events.loc[(g, kind)]
            ids = z.books[g][k]
            covered = g in PICKS
            pick = choice(g, ids[None])[0] if covered else np.full(len(ids), -1)
            tapes, cash = {}, np.zeros((2, 5))
            for i, j in zip(ids, pick):
                t, parts = tape(z, a, i, j)
                tapes[codes[i]] = t.assign(code=codes[i])
                cash += np.array([q[:5] for q in parts]) * N
            row = dict(group=g, case=kind, month=month, book_number=b.book_number, coverage=PICKS[g][1] if covered else "daily side and prices only")
            row["daily_net_gap_cny"] = abs(cash[0, 0] - b.daily_net)
            assert abs(cash[0, 0] - ledger[g][k, 0, 0]) < 0.01
            ref = stocks[(stocks.group == g) & (stocks.case == kind)].set_index("code")
            assert set(ref.index) == set(tapes), (g, kind)
            if covered:
                d = cash[1] - cash[0]
                per = pd.DataFrame({c: dict(price=t.next_stock_cny.sum(), over=t.next_stock_cny[t.gap_value_cny > 0].sum(), under=t.next_stock_cny[t.gap_value_cny < 0].sum())
                                    for c, t in tapes.items()}).T
                row["stock_rows"] = len(per)
                row["per_stock_gap_cny"] = np.abs(per[["price", "over", "under"]].to_numpy() - ref.loc[per.index, ["price_cny", "over", "under"]].to_numpy()).max()
                mine = dict(linear_saved=-d[1], impact_saved=-d[2], stock=d[4], over=per.over.sum(), under=per.under.sum(), stock_funding=-d[3])
                if PICKS[g][1] == "full":
                    mine.update(gain=d[0], rule_net=cash[1, 0])
                else:  # stock leg: fees of the stock leg differ from the book total by the ETF fees
                    mine.pop("linear_saved"), mine.pop("impact_saved")
                    row["etf_remainder_gap_cny"] = abs((b.gain - d[0]) - (b.etf + b.etf_funding + b.linear_saved + b.impact_saved + d[1] + d[2]))
                row["book_gap_cny"] = max(abs(v - getattr(b, key)) for key, v in mine.items())
                # the stock and the day, chosen again by the stated rule
                if kind == "gain":
                    positive = per[per.price > 0]
                    code = positive.over.idxmax()
                else:
                    code = per.price.idxmin()
                day = pick_event(tapes[code], kind)
                row["same_stock"], row["same_day"] = code == e.code, code == e.code and str(day.date.date()) == e.date
                row["rule_of_stock"] = NAMES[pick[list(ids).index(np.flatnonzero(codes == e.code)[0])]]
                row["rule_name_agrees"] = row["rule_of_stock"] == e.stock_rule
            t = tapes[e.code]
            day = t[t.date == pd.Timestamp(e.date)].iloc[0]
            s = strike[np.flatnonzero(codes == e.code)[0]]
            fields = dict(prev_close_qfq=day.prev_close * s, mid_qfq=day.mid * s, close_qfq=day.close * s, next_close_qfq=day.next_close * s, units=day.units, delta=day.delta,
                          daily_before_shares=day.daily_before_shares, daily_trade_shares=day.daily_trade_shares, daily_after_shares=day.daily_after_shares)
            if covered:
                fields.update(rule_before_shares=day.rule_before_shares, rule_trade_shares=day.rule_trade_shares, rule_after_shares=day.rule_after_shares,
                              gap_shares=day.gap_shares, gap_value_cny=day.gap_value_cny, next_stock_cny=day.next_stock_cny)
            row["dates_agree"] = str(day.prev_date.date()) == e.prev_date and str(day.next_date.date()) == e.next_date
            row["event_gap"] = max(abs(v - e[key]) for key, v in fields.items())
            row["event_gap_field"] = max(fields, key=lambda key: abs(fields[key] - e[key]))
            # prices straight from the delivered table
            table = [raw.loc[(e.code, pd.Timestamp(x))] for x in (e.prev_date, e.date, e.next_date)]
            row["table_price_gap"] = max(abs(table[0].close_qfq - e.prev_close_qfq), abs(table[1].price_1430_qfq - e.mid_qfq), abs(table[1].close_qfq - e.close_qfq),
                                         abs(table[2].close_qfq - e.next_close_qfq))
            move = e.next_close_qfq / e.close_qfq - 1
            if covered:
                both = pd.concat([v[(v.date == day.date) & (v.next_date == day.next_date)] for v in tapes.values()])
                matching = np.sign(both.next_close - both.close) == np.sign(move)
                side = np.sign(both.gap_value_cny) == np.sign(day.gap_value_cny)
                mine = dict(quoted_interval=len(both), same_move=matching.sum(), same_move_side=(side & matching).sum(), aligned_pnl=both.next_stock_cny[side & matching].sum(),
                            interval_stock=both.next_stock_cny.sum())
                row["interval_gap"] = max(abs(v - e[key]) for key, v in mine.items())
                whole = pd.concat(tapes.values())
                size = (whole.next_close / whole.close - 1).abs()
                live = whole[whole.gap_value_cny != 0]
                shown.append(dict(group=g, case=kind, month=month, book_number=b.book_number, code=e.code, date=e.date, next_move_pct=100 * move,
                                  shown_cny=day.next_stock_cny, stock_total_cny=per.price[e.code], book_stock_cny=d[4],
                                  shown_share_of_book_pct=100 * day.next_stock_cny / d[4],
                                  book_from_moves_9pct_up_cny=whole.next_stock_cny[size >= 0.09].sum(), book_from_moves_below_5pct_cny=whole.next_stock_cny[size < 0.05].sum(),
                                  intervals_with_gap=len(live), intervals_9pct_up=int((size[live.index] >= 0.09).sum()) if live.index.is_unique else int((live.next_close / live.close - 1).abs().ge(0.09).sum())))
            rows.append(row)
        print(month, flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "case_check.csv", index=False, float_format="%.6f")
    print(f.drop(columns=["month", "book_number"]).round(4).to_string(index=False))
    s = pd.DataFrame(shown)
    s.to_csv(HERE / "case_shown_intervals.csv", index=False, float_format="%.2f")
    print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
