"""Recompute ETF examples and annual expected shortfalls with separate calculation paths."""

import json
import math
import numpy as np
import pandas as pd
from cohorts import load, prepare, CACHE, N, GROUPS
from market_sources import HERE, ROSTER
from etf_replay import fund, CODES
from score_intraday import months, STORES


def etf_scalar(z, ids, code, stock, tag, step, threshold, plans, stock_cash, names):
    from rules import FUND_STOCK

    fs = fund(code)
    hist = fs.r.reindex(z.p.ret_dates[z.rid - 60 : z.rid]).to_numpy().copy()
    hist -= hist.mean()
    betas = np.clip((z.hist[ids] * hist).sum(axis=1) / sum(hist**2), 0.25, 2.0)
    betas = np.where(np.abs(z.hist[ids]).sum(axis=1) > 0, betas, 1.0)
    end = z.dt - z.start
    expected = stock_cash[ids, names.index(stock)].sum(axis=0)
    held = 0.0
    cost = tax = profit = 0.0
    for t, date in enumerate(z.p.dates[z.start : z.dt + 1]):
        f = fs.loc[date]
        ref = f.mid
        shares = held / f.prev
        if t:
            profit += held * f.r - abs(held) * (0.08 if held < 0 else 0.02) / 252
            held += held * f.r
        if f.volume <= 0 or (t < end and (pd.isna(f.mid) or not np.any(np.isfinite(z.p.mid[z.start + t])))):
            continue
        goal = sum((plans[ids, 0, t] - plans[ids, FUND_STOCK.index(stock) + 1, t]) * betas) * N
        if t == end or (step == 0 and not z.p.week[z.start + t]):
            goal = 0.0
        gap = goal - shares * ref
        if t < end and ((step > 1 and t % step != 0) or abs(gap) <= threshold * len(ids) * N):
            continue
        order = (
            -held if goal == 0 else math.copysign(math.floor(abs(gap) / ref / 100 + 0.5) * 100, gap) * f.raw
        )
        amount = abs(order)
        lin = amount * (0.0002 if order > 0 else 0.0007)
        root = math.sqrt(amount / f.adv + 1e-10)
        paid = lin + amount * 0.2 * f.vol * root * min(1.0, root / math.sqrt(0.001))
        held += order
        profit -= paid
        cost += paid
        tax += lin
    assert abs(held) < 1e-6
    return expected + np.array([profit, cost, tax])


def inputs():
    p = load()
    eligible = set()
    sampled = set()
    cases = 0
    for m in p.starts:
        if m == 201601:
            continue
        z = prepare(p, m)
        eligible.update(z.valid.tolist())
        for ids in z.books.values():
            assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
            sampled.update(z.valid[np.unique(ids)].tolist())
        if m not in (201301, 201506, 201912, 202511):
            continue
        with (
            np.load(CACHE / "etf_verified" / f"{m}.npz") as f,
            np.load(CACHE / "paths_final" / f"{m}.npz") as s,
        ):
            stock, plans, names = s["cash"], s["plans"], s["names"].tolist()
            etfs = f["names"].tolist()
            for g, b in (("small", 123), ("C08", 289)):
                row = f[g][b]
                for code in CODES:
                    for spec in [
                        ("every10", "weekend", 0, 0.0),
                        ("no_stock", "daily", 1, 0.0),
                        ("every7", "gap02", 1, 0.02),
                    ]:
                        key = f"ETF{code}_{spec[0]}_{spec[1]}"
                        np.testing.assert_allclose(
                            etf_scalar(z, z.books[g][b], code, *spec, plans, stock, names),
                            row[etfs.index(key)],
                            rtol=1e-10,
                            atol=0.025,
                        )
                        cases += 1
    used = set(p.codes[list(sampled)])
    unused = ROSTER[~ROSTER.code.str[:6].isin(used)][["code", "name", "ipo"]]
    unused.to_csv(HERE / "unused_stocks.csv", index=False, lineterminator="\n")
    reports = {
        "roster": len(p.codes),
        "ever_eligible": len(eligible),
        "ever_sampled": len(sampled),
        "sampled_months": len(p.starts) - 1,
        "books_per_group": 77000,
        "independent_etf_cash_cases": cases,
        "independent_daily_and_WW_stock_paths": 2 * int(pd.read_csv(HERE / "sample.csv").eligible.sum()),
    }
    (HERE / "checks.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(reports)


def results():
    a = pd.read_csv(HERE / "annual.csv")
    s = pd.read_csv(HERE / "all_rules.csv")
    rows = pd.read_csv(HERE / "decisions.csv").set_index("group")
    assert len(a) == 13 * len(s) == 13 * 545 * 10
    for g in GROUPS:
        v = a[a.group.eq(g)].copy()
        ok = v.groupby("rule").apply(
            lambda x: bool(((x.mean_cny >= x.mean_cny_daily) & (x.tail_cny > x.tail_cny_daily)).all()),
            include_groups=False,
        )
        allowed = set(ok[ok].index)
        assert allowed == set(s[s.group.eq(g) & s.eligible].rule)
        if not allowed:
            assert rows.loc[g, "rule"] == "daily"
        else:
            r = rows.loc[g, "rule"]
            assert r in allowed
            money = s[(s.group == g) & s.rule.isin(allowed)].gain_cny
            assert abs(money.max() - rows.loc[g, "gain_cny"]) < 0.001
        for year in (2013, 2016, 2025):
            r = rows.loc[g, "rule"]
            for compare in set([r, "daily"]):
                ledgers = None
                for store in STORES:
                    with np.load(CACHE / store / f"{months(year)[0]}.npz") as f:
                        labels = f["names"].tolist()
                    if compare not in labels:
                        continue
                    ledgers = []
                    for m in months(year):
                        with np.load(CACHE / store / f"{m}.npz") as f:
                            ledgers.extend(f[g][:, labels.index(compare), 0])
                    break
                assert ledgers
                count = len(ledgers) // 20
                ref = v[(v.year == year) & v.rule.eq(compare)].iloc[0]
                assert abs(sum(sorted(ledgers)[:count]) / count - ref.tail_cny) < 0.001
                assert abs(sum(ledgers) / len(ledgers) - ref.mean_cny) < 0.001
    print("Reconciled all eligibility decisions, daily cash and sorted annual tails for 3 years per group.")


if __name__ == "__main__":
    import sys

    if "--inputs" in sys.argv:
        inputs()
    else:
        results()
