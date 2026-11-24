"""Independent cash-path, integer bound, causality, fee schedule, and fallback checks."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np

from conditional_tail_policy import top_mean
from us_joint_hedge import BP, DEFAULT_COSTS, full_order
from us_joint_run import Account
from us_market_data.us_long_validation import load, sized
from us_tail_fee import (
    Projected,
    TicketMarket,
    alternatives,
    project,
    relaxation,
    solve,
    ticket_order,
)


def direct_trade(q, p, half, sigma, adv):
    shares = abs(q)
    ticket = np.where(shares > 0, np.maximum(0.35, 0.005 * shares), 0.0)
    value = shares * p
    return (
        ticket + value * (half + 0.0001) + 0.2 * value * sigma * np.sqrt(value / adv)
    ).sum(axis=-1)


def cash_check():
    rng = np.random.default_rng(121)
    n, a, m = 6, 8, 120
    p = np.linspace(15, 125, a)
    gross = np.exp(rng.normal(0, 0.025, (m, a)))
    p2 = p * gross / gross.mean(axis=0)
    sigma, adv, half = (
        np.linspace(0.008, 0.035, a),
        np.linspace(1e6, 8e6, a),
        np.linspace(0.0001, 0.002, a),
    )
    q = np.array([-13, 21, -48, 90, 25, 60, 0, 0])
    h = np.arange(95, 95 + a)
    end = h + q
    target = np.maximum(end + rng.integers(-15, 16, (m, a)), 0)
    limit = np.full((m, a), 500.0)
    limit[:, 4] = 5.0
    gamma = np.array([0.01, 0.02, 0.03, 0.04, 0.05, np.nan])
    model = SimpleNamespace(
        n=n,
        gamma=gamma[None, :],
        sigma=np.tile(sigma, (2, 1)),
        adv=adv[None, :],
        costs=DEFAULT_COSTS,
        eta=0.2,
        net_notional=2.73e5,
    )
    scene = SimpleNamespace(
        p1=np.tile(p, (m, 1)),
        p2=p2,
        half=half,
        liability=(p2 @ h) * 0.68,
        recourse=SimpleNamespace(target=target, limit=limit),
        first_rate=0.0005,
        second_rate=0.0008,
    )
    fees1 = direct_trade(q, p, half, sigma, adv)
    for opening in (q @ p + fees1 + 20.0, -300.0, 50000.0):
        book = SimpleNamespace(cash=opening, receivable=9.0, origin=1123.0, held=h)
        ref = SimpleNamespace(**(vars(book) | {"cash": opening + 3.0}))
        proj = project(model, 1, book, ref, q, scene)
        np.testing.assert_array_equal(proj.index, [0, 1, 2])
        masks = np.array(list(product([0, 1], repeat=3)))
        direct = []
        terminal = end + np.clip(target - end, -limit, limit)
        for x in masks:
            trade = q.copy()
            trade[proj.index[x.astype(bool)]] = 0
            first = (
                book.cash
                - scene.first_rate * max(-book.cash, 0)
                - trade @ p
                - direct_trade(trade, p, half, sigma, adv)
            )
            h1 = h + trade
            second = terminal - h1
            assert np.all(abs(second) <= limit)
            # Execute and then mark the final stock inventory. Cash includes the second signed principal.
            cash = (
                first
                - max(-first, 0) * scene.second_rate
                - (second * p2).sum(axis=1)
                - direct_trade(second, p2, half, sigma, adv)
            )
            direct.append(
                (
                    cash
                    + (terminal * p2).sum(axis=1)
                    - scene.liability
                    + book.receivable
                    - book.origin
                )
                * BP
                / model.net_notional
            )
        np.testing.assert_allclose(proj.wealths(masks), direct, atol=1e-9)
        for b in (0.0, 0.1, 5.0):
            chosen, log = solve(proj, b)
            ok = top_mean(-np.array(direct)) <= proj.reference_es + b + 1e-7
            if ok.any():
                lp = relaxation(proj, proj.reference_es + b)
                assert lp.success
                best = np.array(direct)[ok].mean(axis=1).max()
                assert proj.wealth.mean() - lp.fun >= best - 1e-7
                assert proj.wealths(chosen[None, :]).mean() <= best + 1e-7
                if not log["infeasible"]:
                    assert (
                        top_mean(-proj.wealths(chosen[None, :]))[0]
                        <= proj.reference_es + b + 1e-7
                    )
    # Each solution facing a slack risk budget is exactly the profitable subset here.
    gain = np.tile([1.0, -0.3, 0.6, -2.0], (120, 1))
    toy = Projected(
        np.linspace(-0.1, 0.1, 120), gain, 100.0, np.zeros(4), 0.001, 50.0, np.arange(4)
    )
    pick, stats = solve(toy, 0)
    np.testing.assert_equal(pick, [True, False, True, False])
    assert stats["upper_gap_bp"] < 1e-7
    tight = replace(toy, reference_es=-1e3)
    assert solve(tight, 0)[1]["lp_infeasible"]
    assert len(alternatives(np.array([0.1, 0.4, 0.9]))) == 8


def actual():
    z, listing = load("2021-01-04", 50, "preclose")
    lots = next(x for name, x, _ in sized(z, listing) if name == "oi_10pct")
    z.block_unknown_capacity = True
    m = TicketMarket(z, lots)
    k = 1
    a = Account(m)
    ref = Account(m)
    info = m.context(k, "preclose")
    assert m.has_history and m.regular[k + 1]
    np.testing.assert_allclose(m.history.mean(axis=0), 0, atol=3e-15)
    q = full_order(ref, info)
    scene = m.scenario(k, info)
    order, log = ticket_order(m, k, a, info, scene, None, ref, q, allowance=0)
    m2 = deepcopy(m)
    m2.mid[k:] *= 1.3
    m2.gamma[k:] = np.nan
    m2.adv[k:] *= 2
    m2.option_mid[k:] *= 1.5
    m2.preclose[k + 1 :] = np.nan
    m2.iv[k:] *= 1.7
    m2.sigma[k + 1 :] = np.nan
    m2.stock_close[k:] *= 1.7
    info2 = m2.context(k, "preclose")
    order2, log2 = ticket_order(
        m2, k, a, info2, m2.scenario(k, info2), None, ref, q, allowance=0
    )
    np.testing.assert_array_equal(order, order2)
    for key in (
        "selected_es_bp",
        "reference_es_bp",
        "projected_gain_bp",
        "upper_gap_bp",
    ):
        np.testing.assert_allclose(log[key], log2[key], atol=1e-11)
    m2.costs = replace(DEFAULT_COSTS, minimum=0.0)
    order2, log2 = ticket_order(
        m2, k, a, info2, m2.scenario(k, info2), None, ref, q, allowance=0
    )
    assert log2["eligible"] == 0
    np.testing.assert_array_equal(order2, q)
    m2.sigma[k, 0] = np.nan
    assert m2.context(k, "preclose")[2][0] == 0
    a.held[2] += 2
    repair, meta = ticket_order(m, k, a, info, scene, None, ref, q, allowance=0)
    assert meta["stock"] == "recovery"
    np.testing.assert_array_equal(
        repair, np.clip(ref.held + q - a.held, -info[2], info[2])
    )


if __name__ == "__main__":
    import sys

    cash_check()
    if "--licensed" in sys.argv:
        actual()
    print("Whole-ticket direct-cash, ES, financing and integer checks passed.")
