"""Separate the weekend ETF price, financing and execution cash flows of the frozen rules."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import set_num_threads
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261125_cn_portfolio_picks"))
from check_picks import ETF, FIXED, LOCAL as LEDGERS, RULE, PICKS, cohorts, old
from verify_frontier import subset

OUT = ROOT / "outputs" / HERE.name / "etf"
COLUMNS = ("gross_cny", "funding_cny", "fee_cny", "linear_fee_cny")
CODE = "159915"


def corrected_panel():
    previous = cohorts.CACHE
    try:
        cohorts.CACHE = FIXED
        return cohorts.load()
    finally:
        cohorts.CACHE = previous


def etf_path(goals, tape, dates, details=False):
    """Replay the round-22 ETF orders; details take one ledger, goals are in yuan."""
    n, days = goals.shape
    balance = np.zeros(n)
    totals = np.zeros((n, len(COLUMNS)))
    rows = []
    for t, (ret, close, mid, prev, sd, adv, volume, weekend, can) in enumerate(tape):
        start = balance.copy()
        shares = start / prev
        move = start * ret if t else np.zeros(n)
        funding = -abs(start) * np.where(start < 0, 0.08, 0.02) / 252 if t else np.zeros(n)
        balance += move
        order = np.zeros(n)
        last = t == days - 1
        target = goals[:, t] if weekend and not last else np.zeros(n)
        if volume > 0 and (last or (np.isfinite(mid) and can)):
            rebalance = target != 0
            order[~rebalance] = -balance[~rebalance]
            if rebalance.any():
                gap = target[rebalance] - shares[rebalance] * mid
                order[rebalance] = np.sign(gap) * np.floor(abs(gap) / (100 * mid) + 0.5) * 100 * close
        linear = abs(order) * np.where(order > 0, 0.0002, 0.0007)
        root = np.sqrt(abs(order) / adv + 1e-10)
        cost = linear + abs(order) * 0.2 * sd * root * np.minimum(1.0, root / np.sqrt(0.001))
        balance += order
        totals += np.column_stack((move, funding, cost, linear))
        if details:
            assert n == 1
            rows.append(dict(date=dates[t], code=CODE, adj_return=ret, weekend=bool(weekend),
                             prev_ref=prev, px_1430=mid, close=close, shares_pre=shares[0],
                             target_cny=target[0], order_shares=order[0] / close, order_cny=order[0],
                             shares_post=balance[0] / close, value_post_cny=balance[0],
                             gross_cny=move[0], funding_cny=funding[0], fee_cny=cost[0],
                             linear_fee_cny=linear[0]))
    np.testing.assert_allclose(balance, 0.0, atol=1e-6, rtol=0)
    if details:
        frame = pd.DataFrame(rows)
        frame["next_date"] = frame.date.shift(-1)
        frame["next_adj_return"] = frame.adj_return.shift(-1)
        frame["next_gross_cny"] = frame.gross_cny.shift(-1)
        return frame
    return totals


def components(z, groups, fund_df, book0=None):
    specs = [(2, 1, 0), (0, 15, 2), (0, 3, 2)]
    cash, plan, _ = old.stock_run(z, specs)
    beta, tape = old.fund_inputs(z, fund_df)
    T = len(tape)
    dates = z.p.dates[z.ii[:T]]
    results = {}
    with np.load(LEDGERS / f"{z.m}.npz") as ledger:
        for g in groups:
            selection, period, guard, overlay = RULE[PICKS[g]].split("-")
            assert guard == "base" and overlay in ("159915_long", "159915_full")
            slow = {15: 1, 3: 2}[int(period)]
            ids = z.books[g]
            if book0 is not None:
                ids = ids[[book0]]
            keep = subset(z, ids, selection)
            matrix = csr_matrix((np.ones(keep.size), (np.repeat(np.arange(len(keep)), keep.shape[1]),
                                                       keep.ravel())), shape=(len(keep), len(z.valid)))
            gap = (plan[:, 0, :T] - plan[:, slow, :T]) * (beta * old.N)[:, None]
            goal = matrix @ gap
            if overlay.endswith("_long"):
                np.maximum(goal, 0, out=goal)
            expected = ledger[g] if book0 is None else ledger[g][[book0]]
            base = cash[:, 0][ids].sum(axis=1)
            stock_only = base + matrix @ (cash[:, slow] - cash[:, 0])
            values = etf_path(goal, tape, dates, details=book0 is not None)
            tot = values if book0 is None else values[list(COLUMNS)].sum().to_numpy()[None, :]
            gross, funding, fees, linear = tot.T
            candidate = stock_only + np.column_stack((gross + funding - fees, fees, linear))
            np.testing.assert_allclose(base, expected[:, 0], atol=0.002, rtol=0)
            np.testing.assert_allclose(candidate, expected[:, 1], atol=0.002, rtol=0)
            results[g] = values
    return results


def trace(z, group, book0, fund_df=None):
    """ETF event tape for a single zero-based book. Gross on a row accrues before its order."""
    if group not in ETF:
        raise ValueError(f"{group} has no ETF position")
    return components(z, (group,), old.fund(CODE) if fund_df is None else fund_df, book0)[group]


def main():
    set_num_threads(2)
    funds = old.fund(CODE)
    panel = corrected_panel()
    OUT.mkdir(exist_ok=True, parents=True)
    for m in panel.starts:
        dest = OUT / f"{m}.npz"
        if m == 201601 or dest.exists():
            continue
        values = components(cohorts.prepare(panel, m), ETF, funds)
        temp = dest.with_suffix(".partial.npz")
        np.savez(temp, columns=np.array(COLUMNS), **values)
        temp.replace(dest)
        if m % 100 == 11:
            print(m, flush=True)


if __name__ == "__main__":
    main()
