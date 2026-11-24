"""Independent cash-flow, ranking and portfolio-size checks on new switching rules."""

import numpy as np
import pandas as pd
from scipy.special import ndtri

from compare import CACHE, CASES, EXTRA, HERE, METHODS, MONTHS, SIZE
from sources import market_inputs, memberships
from simulator import NOTIONAL, contract_terms


def book_cash(z, ids, market):
    """Replay five band combinations and the daily priority queue in a single book."""
    dates = z["dm"][ids]
    S, sd, adv = (z[k][ids].astype(float) for k in ("S", "sd", "adv"))
    delta, width, fix, option = contract_terms(dates, S, sd, "anniversary")
    n = len(ids)
    days = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    start = days.searchsorted(dates[0, 0])
    assert np.all(dates[:, 0] == days[start])
    due = pd.Timestamp(str(dates[0, 0])) + pd.DateOffset(years=1)
    r = z["history"][ids]
    peers = r.sum(axis=0) - r
    corr = np.zeros(n)
    for i in range(n):
        if r[i].std() > 0 and peers[i].std() > 0:
            corr[i] = abs(np.corrcoef(r[i], peers[i])[0, 1])
    high = np.zeros(n, bool)
    high[np.argsort(-corr, kind="stable")[: n // 2]] = True
    rules = EXTRA + ["risk_rank"]
    q = np.zeros((n, len(rules)))
    opened = np.zeros(q.shape, bool)
    closed = np.zeros_like(opened)
    cash = np.broadcast_to(option[:, None], q.shape).copy()
    trades = np.zeros_like(q)
    prev = np.zeros(n, int)
    idx = np.arange(n)
    for d in range(start + 1, len(days)):
        date = days[d]
        curr = prev + 1
        quoted = (curr < dates.shape[1]) & (
            dates[idx, np.minimum(curr, dates.shape[1] - 1)] == date
        )
        i = idx[quoted]
        overdue = market.index[d] >= due
        prior_target = delta[idx, prev]
        priority = (
            abs(prior_target - q[:, -1])
            * S[idx, prev]
            * sd[idx, prev]
            * np.where(high, 1.5, 1.0)
        )
        priority[~opened[:, -1] | closed[:, -1] | overdue] = -1.0
        select = np.zeros(n, bool)
        select[np.argsort(-priority, kind="stable")[: (n + 3) // 4]] = True
        if not len(i):
            continue
        p, t = prev[i], curr[i]
        ref = S[i, p, None]
        px = S[i, t, None]
        target = np.where(overdue, 0.0, prior_target[i])[:, None]
        old = q[i].copy()
        gap = target - old
        stress, easing = market.iloc[d - 1][["stress", "easing"]]
        tau = (
            due - pd.to_datetime(dates[i, p].astype(str), format="%Y%m%d")
        ).days.to_numpy() / 365
        gamma_move = np.exp(-(ndtri(prior_target[i]) ** 2) / 2) / np.sqrt(
            2 * np.pi * 252 * np.maximum(tau, 1e-12)
        )
        hot = (gamma_move > 0.025) & (sd[i, p] > 0)
        use_ww = np.column_stack(
            [
                np.full(len(i), stress),
                np.full(len(i), easing),
                high[i],
                hot,
                easing | (stress & (high[i] | hot)),
            ]
        )
        band_order = np.sign(gap[:, :-1]) * np.maximum(
            abs(gap[:, :-1]) - width[i, p, None], 0.0
        )
        order = np.empty_like(gap)
        order[:, :-1] = np.where(
            use_ww, band_order, np.where(abs(gap[:, :-1]) > 0.05, gap[:, :-1], 0)
        )
        order[:, :-1] *= z["mk"][ids[i], t, None]
        order[:, -1] = np.where(select[i] | (abs(gap[:, -1]) > 0.05), gap[:, -1], 0.0)
        order = np.where(~opened[i] | overdue, gap, order)
        order = np.where(
            (z["lim"][ids[i], t, None] * order > 0) | closed[i], 0.0, order
        )
        size = abs(order) * px
        root = np.sqrt(size * NOTIONAL / adv[i, t, None] + 1e-10)
        fee = size * (
            np.where(order > 0, 0.0002, 0.0007)
            + 0.2 * sd[i, t, None] * root * np.minimum(1, root / np.sqrt(0.001))
        )
        cash[i] -= order * px + fee + old * ref * 0.02 / 252
        trades[i] += order != 0
        q[i] += order
        opened[i] |= order != 0
        closed[i] |= overdue & (q[i] == 0)
        prev[i] = t
        if closed.all():
            break
    assert closed.all()
    return cash.sum(axis=0) * NOTIONAL


def verify_books():
    market = market_inputs()
    n = 0
    checked = EXTRA + ["risk_rank"]
    for month in (201503, 201707, 201908, 202003, 202204, 202401):
        with np.load(MONTHS / f"{month // 100}-{month % 100:02d}.npz") as z:
            data = dict(z)
        with np.load(CACHE / f"{month}.npz") as reference:
            for g, roster in memberships(data, month):
                if g not in CASES:
                    continue
                expected = reference[g]
                for b in (17, 386):
                    result = book_cash(data, roster[b], market)
                    np.testing.assert_allclose(
                        result,
                        expected[b, [METHODS.index(m) for m in checked], 0],
                        atol=0.001,
                        rtol=0,
                        err_msg=f"{month} {g} {b}",
                    )
                    n += len(checked)
    return n


def verify_picks():
    raw = pd.concat(
        [pd.read_csv(HERE / f) for f in ["development.csv", "later.csv"]],
        ignore_index=True,
    )
    recs = pd.read_csv(HERE / "recommendations.csv")
    recent = pd.read_csv(HERE / "interim2025.csv", dtype={"period": str})
    for r in recs.itertuples():
        g = raw[raw.group == r.group]
        tail = g.pivot(index="period", columns="rule", values="tail_cny")
        averages = g.groupby("rule").mean_cny.mean()
        eligible = averages[(tail.subtract(tail.daily, axis=0) > 0).all()]
        assert r.recommended == (eligible.idxmax() if len(eligible) else "daily")
        assert r.years == len(tail) and r.names == SIZE[r.group]
        for period in [*tail.index, 2025]:
            year = int(period)
            pieces = []
            for m in range(1, 12 if year == 2025 else 13):
                with np.load(CACHE / f"{year * 100 + m}.npz") as z:
                    pieces.append(z[r.group][:, [0, METHODS.index(r.recommended)], 0])
            pnl = np.concatenate(pieces)
            tail_n = len(pnl) // 20
            tail0, tail1 = [pd.Series(x).nsmallest(tail_n).mean() for x in pnl.T]
            frame = (
                recent[recent.period == "2025_settled"]
                if year == 2025
                else g[g.period == year]
            )
            row = frame[(frame.group == r.group) & (frame.rule == r.recommended)].iloc[
                0
            ]
            np.testing.assert_allclose(
                [row.daily_tail_cny, row.tail_cny, row.mean_cny],
                [tail0, tail1, pnl[:, 1].mean()],
                rtol=0,
                atol=1e-6,
            )
            assert (row.books, row.tail_books) == (len(pnl), tail_n)


if __name__ == "__main__":
    n = verify_books()
    verify_picks()
    print(
        f"Verified {n} independent book cash ledgers, all winners, final tails and 2025 interim."
    )
