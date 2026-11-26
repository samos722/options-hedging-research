# Reconciliation, summary statistics, attribution and the two case books per portfolio for the stock-only picks.

import sys

import numpy as np
import pandas as pd

import ledgers32 as L
import replay32 as r

HERE = r.HERE
SIZE, MONTHS = L.SIZE, L.MONTHS
BUCKETS = ["under 2%", "2% to 5%", "5% to 9%", "9% and above"]
EARLIER = pd.read_csv(HERE.parent / "20261125_cn_portfolio_picks" / "picks.csv").set_index("group").sid
CHOSEN = pd.read_csv(HERE / "picks.csv").set_index("group")
WEEKDAY = "一二三四五六日"
pd.set_option("display.width", 250)


def stack(sub, g):
    return np.stack([np.load(r.OUT / sub / f"{m}.npz")[g] for m in MONTHS])


def reconcile():
    rows = []
    for g, sid in r.PICKS.items():
        ref = L.ledger(g, [sid])
        mine = stack("real", g)
        mine = np.stack([mine[..., 0], mine[..., 1] + mine[..., 2]], axis=-1)
        rows.append(dict(group=g, sid=sid, books=mine.shape[0] * mine.shape[1], daily_gap_cny=np.abs(mine[:, :, 0] - ref[:, :, 0]).max(), rule_gap_cny=np.abs(mine[:, :, 1] - ref[:, :, 1]).max()))
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.9f")
    print(f.to_string(index=False))


def metrics():
    rows = []
    for g in SIZE:
        wanted = {"pick": CHOSEN.pick[g], "tail-margin key": CHOSEN.other[g], "study 26": EARLIER[g]}
        sids = [s for s in dict.fromkeys(wanted.values()) if s != "daily"]
        a = L.ledger(g, sids) if sids else None
        for role, sid in wanted.items():
            if sid == "daily":
                rows.append(dict(group=g, role=role, sid="daily"))
                continue
            j = 1 + sids.index(sid)
            rows.append(dict(group=g, role=role, sid=sid, rule=L.CATALOG.rule[sid], **L.metrics(g, a[:, :, [0, j], 0], a[:, :, [0, j], 1])))
        print(g, flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "metrics.csv", index=False, float_format="%.6f")
    print(f.drop(columns=["rule"]).round(2).to_string(index=False))


def attribution():
    rows, buckets, shuffles = [], [], []
    for g, sid in r.PICKS.items():
        unit = SIZE[g] * 300.0
        a = stack("real", g) / unit
        d = a[:, :, 1] - a[:, :, 0]
        over, under = d[..., 5:9].sum(-1), d[..., 9:13].sum(-1)
        assert abs(d[..., 5:].sum(-1) - d[..., 4]).max() < 1e-6
        low = np.argsort(d[..., 0].reshape(-1), kind="stable")[: d[..., 0].size // 20]
        items = dict(gain_bp=d[..., 0], linear_saved_bp=-d[..., 1], impact_saved_bp=-d[..., 2], stock_bp=d[..., 4], over_bp=over, under_bp=under, funding_bp=-d[..., 3])
        row = dict(group=g, sid=sid)
        for k, v in items.items():
            row[k], row["tail_" + k] = v.mean(), v.reshape(-1)[low].mean()
        row.update(positive_gain_months=int((d[..., 0].mean(1) > 0).sum()), positive_stock_months=int((d[..., 4].mean(1) > 0).sum()), positive_over_months=int((over.mean(1) > 0).sum()),
                   positive_under_months=int((under.mean(1) > 0).sum()), tail_books_over_negative=int((over.reshape(-1)[low] < 0).sum()), tail_books_under_negative=int((under.reshape(-1)[low] < 0).sum()))
        month = d[..., 4].mean(1)
        row["top5_month_share_of_positive"] = np.sort(month[month > 0])[-5:].sum() / month[month > 0].sum()
        rows.append(row)
        for b, name in enumerate(BUCKETS):
            buckets.append(dict(group=g, next_move=name, over_bp=d[..., 5 + b].mean(), under_bp=d[..., 9 + b].mean(), total_bp=d[..., 5 + b].mean() + d[..., 9 + b].mean()))
        shuffles.append(dict(group=g, path="real", saved_bp=-(d[..., 1] + d[..., 2]).mean(), stock_bp=d[..., 4].mean(), over_bp=over.mean(), under_bp=under.mean(), gain_bp=d[..., 0].mean()))
        for s in range(3):
            q = stack(f"shuffle{s}", g) / unit
            q = q[:, :, 1] - q[:, :, 0]
            shuffles.append(dict(group=g, path=f"shuffled {s}", saved_bp=-(q[..., 1] + q[..., 2]).mean(), stock_bp=q[..., 4].mean(), over_bp=q[..., 5:9].sum(-1).mean(),
                                 under_bp=q[..., 9:13].sum(-1).mean(), gain_bp=q[..., 0].mean()))
    f = pd.DataFrame(rows)
    f.to_csv(HERE / "sources.csv", index=False, float_format="%.6f")
    print(f.round(2).T.to_string())
    b = pd.DataFrame(buckets)
    b.to_csv(HERE / "buckets.csv", index=False, float_format="%.4f")
    print(b.pivot(index="group", columns="next_move", values="total_bp").loc[list(r.PICKS), BUCKETS].round(2).to_string())
    s = pd.DataFrame(shuffles)
    s.to_csv(HERE / "shuffle.csv", index=False, float_format="%.4f")
    print(s.round(2).to_string(index=False))


def book_paths(z, a, daily, g, k):
    ids = z.books[g][k]
    T = a[0].shape[1]
    paths = np.zeros((len(ids), T))
    if g == "lowvol":
        r.net_edge(ids[None], r.book_beta(z.hist, ids[None]), np.ascontiguousarray(z.mid), daily, paths, *a)
        labels = ["net_edge"] * len(ids)
    else:
        pick = r.choice(g, z, ids[None])[0]
        names = list(r.MENU)
        close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
        for row, (i, j) in enumerate(zip(ids, pick)):
            r.one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, r.RULES[j], paths[row])
        labels = [names[j] for j in pick]
    return ids, paths, labels


def tape(z, a, daily, i, path, label):
    close, target, width, shares, sd, adv, lim, fix, last = a[:9]
    q = np.flatnonzero(np.isfinite(close[i, : last[i] + 1]))
    dates = z.p.dates[z.ii[q]]
    f = pd.DataFrame(dict(date=dates, weekday=dates.dayofweek, weekend=a[12][q], close=close[i, q], mid=z.mid[i, q], units=shares[i, q], delta=target[i, q], width=width[i, q],
                          limit=lim[i, q], expiry=q >= fix[i], daily=daily[i, q], rule=path[q], label=label))
    if label == "net_edge":  # the book engine writes positions on signal days only
        quiet = ~(np.isfinite(target[i, q]) | (q >= fix[i]))
        f.loc[quiet, "rule"] = np.nan
        f["rule"] = f.rule.ffill().fillna(0.0)
    f["prev_date"], f["next_date"] = f.date.shift(), f.date.shift(-1)
    f["prev_close"], f["next_close"] = f.close.shift(), f.close.shift(-1)
    for k in ("daily", "rule"):
        before = f[k].shift().fillna(0.0)
        f[k + "_before"] = before
        f[k + "_trade_shares"] = (f[k] - before) * f.units
    f["gap"] = f.rule - f.daily
    f["gap_shares"] = f.gap * f.units
    f["gap_value_cny"] = f.gap * f.close * r.N
    f["next_move"] = f.next_close / f.close - 1
    f["next_stock_cny"] = (f.gap * (f.next_close - f.close) * r.N).fillna(0.0)
    return f


def cases():
    names = pd.read_csv(HERE.parent / "20261124_cn_1430_data" / "stock_listings.csv", dtype=str)
    names = dict(zip(names.code.str[:6], names.name))
    wanted = []
    for g in r.PICKS:
        a = stack("real", g)
        gain = a[:, :, 1, 0] - a[:, :, 0, 0]
        flat = gain.reshape(-1)
        typical = np.abs(flat - np.median(flat)).argmin()
        low = np.argsort(flat, kind="stable")[: len(flat) // 20]
        loss = low[np.abs(flat[low] - np.median(flat[low])).argmin()]
        for kind, at in (("typical", typical), ("loss", loss)):
            wanted.append(dict(group=g, case=kind, month=MONTHS[at // 500], book0=int(at % 500), parts=a[at // 500, at % 500]))
    wanted = pd.DataFrame(wanted)
    p = r.load()
    books, stocks, events = [], [], []
    for month, sub in wanted.groupby("month"):
        z = r.prepare(p, month)
        a = r.arrays(z)
        cash, daily = r.parts(*a, r.RULES)
        codes = np.array([str(c)[:6].zfill(6) for c in z.p.codes[z.valid]])
        strike = z.strike[:, 0]
        for c in sub.itertuples():
            g, unit = c.group, SIZE[c.group] * 300.0
            ids, paths, labels = book_paths(z, a, daily, g, c.book0)
            tapes = pd.concat([tape(z, a, daily, i, paths[row], labels[row]).assign(code=codes[i], strike=strike[i]) for row, i in enumerate(ids)], ignore_index=True)
            d = c.parts[1] - c.parts[0]
            assert abs(tapes.next_stock_cny.sum() - d[4]) < 0.01, (g, month, c.book0, tapes.next_stock_cny.sum(), d[4])
            size = tapes.next_move.abs()
            key = dict(group=g, case=c.case, month=month, book_number=c.book0 + 1)
            per = tapes.groupby("code").next_stock_cny.sum()
            books.append(dict(**key, gain_cny=d[0], gain_bp=d[0] / unit, linear_saved_cny=-d[1], impact_saved_cny=-d[2], stock_cny=d[4], over_cny=d[5:9].sum(), under_cny=d[9:13].sum(),
                              funding_cny=-d[3], daily_net_cny=c.parts[0, 0], rule_net_cny=c.parts[1, 0], stocks_positive=int((per > 0).sum()), stocks_negative=int((per < 0).sum()),
                              **{f"stock_{b}": tapes.next_stock_cny[(size >= lo) & (size < hi)].sum() for b, lo, hi in zip(("under2", "2to5", "5to9", "9up"), (0, 0.02, 0.05, 0.09), (0.02, 0.05, 0.09, 9))}))
            top = per.reindex(per.abs().sort_values(ascending=False).index).head(3)
            for rank, (code, value) in enumerate(top.items(), 1):
                t = tapes[tapes.code == code]
                stocks.append(dict(**key, rank=rank, code=code, name=names.get(code, ""), rule=t.label.iloc[0], stock_cny=value, over_cny=t.next_stock_cny[t.gap > 0].sum(),
                                   under_cny=t.next_stock_cny[t.gap < 0].sum(), days_over=int((t.gap > 0).sum()), days_under=int((t.gap < 0).sum()),
                                   from_moves_9up_cny=t.next_stock_cny[t.next_move.abs() >= 0.09].sum()))
            code, value = top.index[0], top.iloc[0]
            t = tapes[(tapes.code == code) & tapes.next_date.notna() & ~tapes.expiry]
            e = t.loc[(t.next_stock_cny * np.sign(value)).idxmax()]
            both = tapes[(tapes.date == e.date) & (tapes.next_date == e.next_date)]
            same = (np.sign(both.next_move) == np.sign(e.next_move)) & (np.sign(both.gap) == np.sign(e.gap))
            later = tapes[(tapes.code == code) & (tapes.date > e.date) & (tapes.rule_trade_shares * e.gap < 0) & (tapes.rule_trade_shares.abs() > 1)]
            events.append(dict(**key, code=code, name=names.get(code, ""), rule=e.label, date=e.date.date(), weekday=WEEKDAY[int(e.weekday)], weekend=bool(e.weekend), prev_date=e.prev_date.date() if pd.notna(e.prev_date) else "",
                               next_date=e.next_date.date(), prev_close=e.prev_close * e.strike, mid_1430=e.mid * e.strike, close=e.close * e.strike, next_close=e.next_close * e.strike,
                               move_to_1430_pct=100 * (e.mid / e.prev_close - 1) if pd.notna(e.prev_close) else np.nan, next_move_pct=100 * e.next_move, delta=e.delta, ww_width=e.width, limit=int(e.limit),
                               rule_gap_before=e.delta - e.rule_before, daily_trade_shares=e.daily_trade_shares, rule_trade_shares=e.rule_trade_shares, gap_shares=e.gap_shares, gap_value_cny=e.gap_value_cny,
                               interval_cny=e.next_stock_cny, interval_bp=e.next_stock_cny / unit, share_of_stock_pct=100 * e.next_stock_cny / value, share_of_book_stock_pct=100 * e.next_stock_cny / d[4],
                               book_quoted=len(both), book_same_move=int((np.sign(both.next_move) == np.sign(e.next_move)).sum()), book_same_move_and_side=int(same.sum()),
                               book_same_cny=both.next_stock_cny[same].sum(), book_interval_cny=both.next_stock_cny.sum(), next_closing_trade=later.date.iloc[0].date() if len(later) else ""))
        print(month, flush=True)
    order = {g: k for k, g in enumerate(r.PICKS)}
    for name, rows in (("case_books", books), ("case_stocks", stocks), ("case_events", events)):
        f = pd.DataFrame(rows)
        f = f.sort_values(["group", "case"], key=lambda s: s.map(order) if s.name == "group" else s.map({"typical": 0, "loss": 1}), kind="stable")
        f.to_csv(HERE / f"{name}.csv", index=False, float_format="%.6f")
        print(f.round(2).to_string(index=False))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["reconcile", "metrics", "attribution", "cases"]:
        dict(reconcile=reconcile, metrics=metrics, attribution=attribution, cases=cases)[name]()
