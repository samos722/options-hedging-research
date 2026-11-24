"""Conditional empirical risk/return feasibility across US commission schedules, with exact funding."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_joint_hedge import ANNUAL_FUNDING, BP, EQUITY_SLIPPAGE, commission
from us_joint_run import Account
from us_market_data.us_reentry import GROUP, KEY
from us_market_data.us_reentry_summary import calendar

MECHANICAL = ("daily", "alternate", "band02", "band05", "band10")
MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0)


def crossings(x, y):
    # Only strictly interior zeros add segments; endpoints already belong to the partition.
    flip = ((y[1:] > 0) & (y[:-1] < 0)) | ((y[1:] < 0) & (y[:-1] > 0))
    return x[:-1][flip] + (x[1:] - x[:-1])[flip] * (
        -y[:-1][flip] / (y[1:] - y[:-1])[flip]
    )


def accrue(knots, cash, rate):
    roots = crossings(knots, cash)
    if len(roots):
        expanded = np.unique(np.r_[knots, roots])
        cash = np.interp(expanded, knots, cash)
        knots = expanded
    return knots, cash - rate * np.maximum(0.0, -cash)


def commission_paths(m, trace, w):
    """Track cash across fees; a sign change creates one exact interest kink."""
    base = Account(m)
    tickets = {(k, rule): q for k, rule, q in trace}
    out = []
    for name in MECHANICAL:
        knots = np.array([0.0, 4.0])
        cash = np.full(2, base.cash)
        held = base.held.copy()
        receivable = 0.0
        payments = defaultdict(float)
        for k in range(1, len(m.dates)):
            date = m.dates[k]
            held *= m.splits[k]
            for day in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), date):
                knots, cash = accrue(knots, cash, ANNUAL_FUNDING / 365.0)
                if day == date:
                    for j, pay, rate in m.events.get(day, []):
                        earned = held[j] * rate
                        payments[pay] += earned
                        receivable += earned
                amount = payments.pop(day, 0.0)
                cash += amount
                receivable -= amount
            q = tickets[k, name] * m.tradeable[k]
            paid = q @ m.mid[k] + abs(q) @ (
                (m.ask[k] - m.bid[k]) / 2 + m.mid[k] * EQUITY_SLIPPAGE
            )
            cash -= paid + knots * commission(q)
            held += q
        wealth = (
            cash
            + receivable
            + held @ m.mid[-1]
            - 100 * (m.contracts[-1] @ m.option_mid[-1])
            - base.origin
        )
        pnl = wealth * BP / m.net_notional
        np.testing.assert_allclose(
            np.interp(1.0, knots, pnl),
            w.set_index("method").at[name, "alt_pnl_bp"],
            atol=3e-7,
            rtol=0,
        )
        assert np.max(np.diff(pnl)) < 1e-8
        out.extend(
            dict(method=name, multiplier=x, pnl_bp=y) for x, y in zip(knots, pnl)
        )
    return pd.DataFrame(out)


def values(curves, x):
    return np.array([np.interp(x, knots, wealth) for knots, wealth in curves])


def elementary(curves, knots):
    """Split linear pieces wherever two same-book window losses exchange rank."""
    marks = np.stack([values(curves, x) for x in knots], axis=1)
    roots = []
    for j in range(len(curves)):
        for i in range(j):
            roots.extend(crossings(knots, marks[i] - marks[j]))
    return roots


def outcomes(a, b, x):
    pnl_a, pnl_b = values(a, x), values(b, x)
    return (pnl_a - pnl_b).mean(), top_mean(-pnl_a)[0] - top_mean(-pnl_b)[0]


def feasible_intervals(a, b):
    """Return connected pieces of mean(G)>0 and ES(A)<=ES(D), including boundary inclusion."""
    knots = np.unique(np.concatenate([parts[0] for parts in (*a, *b)]))
    partition = np.unique(np.r_[knots, elementary(a, knots), elementary(b, knots)])
    score = np.array([outcomes(a, b, x) for x in partition])
    grid = np.unique(
        np.r_[
            partition,
            crossings(partition, score[:, 0]),
            crossings(partition, score[:, 1]),
        ]
    )

    def good(x):
        gain, risk = outcomes(a, b, x)
        return gain > 1e-8 and risk <= 1e-8

    pieces = []
    for i, x in enumerate(grid):
        if good(x):
            pieces.append([x, x, True, True])
        if i + 1 < len(grid) and good((x + grid[i + 1]) / 2):
            pieces.append([x, grid[i + 1], False, False])
    merged = []
    for left, right, left_in, right_in in pieces:
        if merged and left == merged[-1][1] and (left_in or merged[-1][3]):
            merged[-1][1] = right
            merged[-1][3] = right_in
        else:
            merged.append([left, right, left_in, right_in])
    return merged


def summarize(year):
    w = pd.read_csv(DATA / f"us_band_{year}_fee_paths.csv.gz")
    days = (
        calendar(year)
        if year != 2021
        else sorted(
            pd.read_csv(HERE / "us_long_2021_capacity.csv")
            .query("horizon_within_source")
            .start.unique()
        )
    )
    intervals, tests = [], []
    for keys, g in w.groupby(KEY):
        old = {}
        for (name, start), p in g.groupby(["method", "start"]):
            p = p.sort_values("multiplier")
            assert (
                p.multiplier.iloc[0] == 0
                and p.multiplier.iloc[-1] == 4
                and p.multiplier.is_unique
            )
            old[name, start] = (p.multiplier.to_numpy(), p.pnl_bp.to_numpy())
        starts = sorted(g.start.unique())
        base = [old["daily", s] for s in starts]
        for name in MECHANICAL[1:]:
            pair = dict(zip(KEY, keys)) | dict(method=name)
            alternative = [old[name, s] for s in starts]
            intervals_found = feasible_intervals(alternative, base)
            for i, item in enumerate(
                intervals_found or [(np.nan, np.nan, False, False)]
            ):
                intervals.append(
                    pair
                    | dict(
                        windows=len(starts),
                        intervals=len(intervals_found),
                        piece=i + 1 if intervals_found else 0,
                        lower=item[0],
                        upper=item[1],
                        lower_included=item[2],
                        upper_included=item[3],
                    )
                )
            for x in MULTIPLIERS:
                a = values(alternative, x)
                b = values(base, x)
                tests.append(
                    pd.DataFrame(
                        dict(
                            signal=starts,
                            net_gain_bp=a - b,
                            daily_loss_bp=-b,
                            alt_loss_bp=-a,
                            multiplier=x,
                            **pair,
                        )
                    )
                )
    sample = pd.concat(tests, ignore_index=True)
    b = pd.concat(
        [
            simultaneous(
                sample,
                pd.DataFrame({"signal": days}),
                block,
                [*GROUP, "multiplier"],
                require_joint_coverage=True,
            )
            for block in (3, 6)
        ],
        ignore_index=True,
    )
    b.to_csv(DATA / f"us_band_{year}_fee_bounds.csv", index=False)
    pd.DataFrame(intervals).to_csv(
        DATA / f"us_band_{year}_fee_intervals.csv", index=False
    )
    print(
        year,
        b.query("block==6")
        .groupby("multiplier")[["point_pass", "joint_pass"]]
        .sum()
        .to_string(),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("years", type=int, nargs="+")
    for y in p.parse_args().years:
        summarize(y)
