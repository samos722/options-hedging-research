"""Independent scalar cash ledgers, causal input checks and published reentry outcomes."""

from argparse import ArgumentParser
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd

from split_policy import HERE
from us_joint_hedge import full_order
from us_joint_run import Account, match_daily_inventory
from us_market_data.us_reentry import COST_RULES, RULES, RecoveryMarket, entry_order, panels, projected


def check_cash():
    # Independent, per-fill self-financing trades. Includes minimum tickets, borrowing and limited repair.
    p1 = np.array([20.0, 42.0, 14.0])
    p2 = np.array([[25.0, 40.0, 13.0], [15.0, 44.0, 16.0], [23.0, 46.0, 14.0]])
    half = np.array([0.0002, 0.0003, 0.0004])
    limits = np.array([[4, 10, 7], [10, 1, 5], [4, 3, 2]])
    targets = np.array([[11, 3, 0], [8, 4, 1], [6, 9, 0]])
    scene = SimpleNamespace(
        p1=np.broadcast_to(p1, p2.shape),
        p2=p2,
        half=half,
        first_rate=0.002,
        second_rate=0.006,
        liability=np.array([55.0, 26.0, 42.0]),
        recourse=SimpleNamespace(limit=limits),
    )
    orders = np.array([[1, 0, -1], [-2, 3, 0], [4, -1, 1]])

    def fee(shares, price, spread):
        return (max(0.35, 0.005 * abs(shares)) if shares else 0.0) + abs(shares) * price * (spread + 0.0001)

    for starting_cash in (-190.0, 30.0, 400.0):
        book = SimpleNamespace(
            held=np.array([6.0, 4.0, 2.0]), cash=starting_cash, receivable=10.0, origin=31.0
        )
        got, reachable, spend = projected(orders, book, scene, targets)
        for i, first in enumerate(orders):
            outlays = []
            for j, spot in enumerate(p2):
                cash = starting_cash * (1 + scene.first_rate) if starting_cash < 0 else starting_cash
                outlay = starting_cash - cash
                held = book.held.copy()
                for a, qty in enumerate(first):
                    outlay += fee(qty, p1[a], half[a])
                    cash -= qty * p1[a] + fee(qty, p1[a], half[a])
                    held[a] += qty
                outlay += max(0.0, -cash) * scene.second_rate
                cash -= max(0.0, -cash) * scene.second_rate
                for a in range(len(held)):
                    qty = max(-limits[j, a], min(limits[j, a], targets[j, a] - held[a]))
                    outlay += fee(qty, spot[a], half[a])
                    cash -= qty * spot[a] + fee(qty, spot[a], half[a])
                    held[a] += qty
                outlays.append(outlay)
                wealth = cash + sum(held * spot) + 10.0 - 31.0 - scene.liability[j]
                np.testing.assert_allclose(wealth, got[i, j], atol=2e-12, rtol=0)
                assert reachable[i, j] == np.array_equal(held, targets[j])
            np.testing.assert_allclose(spend[i], np.mean(outlays), atol=1e-12)


def check_clock():
    start, n, z, counts = next(
        (m["start"], m["names"], z, c) for m, z, c in panels(2025) if z.history_complete
    )
    m = RecoveryMarket(z, counts)

    def orders(m):
        ref = Account(m)
        info = m.context(1, "preclose")
        daily = full_order(ref, info)
        scene = m.scenario(1, info)
        budget = scene.score(daily[None, :], ref)[0][0]
        out = {}
        for name, (ext, shock, all_paths) in RULES.items():
            q, log = entry_order(
                m,
                Account(m),
                info,
                scene,
                budget,
                ref,
                daily,
                extended=ext,
                common_shock=shock,
                require_all=all_paths,
                fee_objective=name in COST_RULES,
            )
            out[name] = (q, np.array([log["mean_forecast_surplus_bp"], log["worst_forecast_surplus_bp"]]))
        return out

    before = orders(m)
    after = deepcopy(m)
    for key in ("mid", "bid", "ask", "stock_close", "option_mid", "iv", "gamma", "adv", "half"):
        getattr(after, key)[1:] *= 1.57
    after.signals["preclose"][2:] = 0.01
    after.tradeable[1:] = False
    after.preclose[2:] = np.nan
    got = orders(after)
    for name in RULES:
        for a, b in zip(before[name], got[name]):
            np.testing.assert_array_equal(a, b)
    # A constrained reference may itself fall short of the raw delta target.
    reference = SimpleNamespace(held=np.array([100.0, 5.0]))
    other = SimpleNamespace(held=np.array([108.0, 7.0]))
    np.testing.assert_equal(
        match_daily_inventory(other, reference, np.array([2.0, -1.0]), np.array([3.0, 2.0])), [-3.0, -2.0]
    )
    print(f"All eight first orders and forecasts survived later-data perturbations on {start}, N={n}.")


def published():
    summary = pd.read_csv(HERE / "us_reentry_summary.csv")
    bounds = pd.read_csv(HERE / "us_reentry_calendar_bounds.csv")
    group = ["year", "adv_band", "cap_band", "names", "size_rule", "method"]
    for year in summary.year.unique():
        w = pd.read_csv(HERE / f"us_reentry_{year}_windows.csv.gz")
        j = pd.read_csv(HERE / f"us_reentry_{year}_orders.csv.gz")
        assert "shadow_order" not in j
        assert not w.duplicated(group + ["start"]).any()
        assert len(j) == 10 * len(w)
        right = summary.query("year==@year").set_index(group)
        for key, g in w.groupby(group):
            row = right.loc[key]
            net = g.alt_pnl_bp - g.daily_pnl_bp
            np.testing.assert_allclose(net, g.net_gain_bp, atol=2e-8)
            np.testing.assert_allclose(net, g.cost_saved_bp + g.gross_holding_gain_bp, atol=2e-8)

            def tail(values):
                ranked = np.sort(-values)[::-1]
                mass = len(ranked) / 20
                return sum(ranked * np.clip(mass - np.arange(len(ranked)), 0, 1)) / mass

            change = tail(g.alt_pnl_bp) - tail(g.daily_pnl_bp)
            np.testing.assert_allclose(
                [len(g), net.mean(), change, g.opened.sum()],
                [row.windows, row.net_gain_bp, row.es_change_bp, row.opened],
                atol=2e-8,
            )
        assert (w.opened - w.matched == w.end_divergent).all()
    assert len(bounds) == 2 * sum(~summary.method.eq("daily"))
    assert (bounds.bootstrap_retained <= bounds.bootstrap_requested).all()


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--tape", action="store_true")
    args = cli.parse_args()
    check_cash()
    if args.tape:
        check_clock()
    published()
    print("Scalar funding and fee paths, inventory recovery, mean gains and seller-book ES reconciled.")
