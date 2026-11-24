"""Independent reconciliation of nested identities, actual orders, interval cash, and the parent GE case."""

from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from split_policy import HERE
from us_band import decide
from us_bands.us_band_contract_2021_checks import ge_interval, ledger
from us_bands.us_band_traits import subpanel
from us_joint_hedge import Market
from us_joint_run import replay
from us_market_data.us_long_validation import sized
from us_portfolios.us_nested_study import METHODS, SIZES, accepted_parent, ranking, signature


def direct_es(loss):
    ranked = np.sort(np.asarray(loss))[::-1]
    mass = 0.05 * len(ranked)
    weights = np.clip(mass - np.arange(len(ranked)), 0, 1)
    return float(weights @ ranked / weights.sum())


def hand_check(z, m, trace, journal):
    first, day = z.dates[:2]
    exposure = 100 * m.contracts[0]
    start_shares = np.r_[np.floor(exposure * z.delta.iloc[0].to_numpy() + 0.5), 0.0, 0.0]
    start_cash = (
        100 * m.contracts[0] @ m.option_bid[0] - start_shares @ m.mid[0] - 1.65 * m.contracts[0].sum()
    )
    opening = start_cash + start_shares @ m.mid[0] - 100 * m.contracts[0] @ m.option_mid[0]
    spot = np.column_stack((z.stock_preclose_mid, z.etf_preclose_mid))[1]
    spot = np.where(np.isfinite(spot), spot, m.mid[0])
    # The first chronological comparison has no split or early close here.
    assert np.all(m.splits[1] == 1) and z.regular_session.iloc[1]
    eligible = z.preclose_used.iloc[1].to_numpy()
    delta = z.delta.iloc[0].to_numpy()
    direct = delta.copy()
    direct[eligible] = np.clip(
        delta[eligible]
        + z.gamma.iloc[0].to_numpy()[eligible]
        * (spot[: m.n][eligible] - z.stock_close.iloc[0].to_numpy()[eligible]),
        0.0,
        1.0,
    )
    np.testing.assert_allclose(direct, z.signal_preclose.iloc[1], rtol=0, atol=1e-12)
    limit = np.floor(0.01 * z.history_dollar_volume.iloc[-20:].mean().to_numpy() / spot)
    reachable = np.clip(np.r_[np.floor(exposure * direct + 0.5), 0.0, 0.0] - start_shares, -limit, limit)
    combined = {}
    for method in METHODS:
        shares = start_shares.copy()
        q = reachable.copy()
        if method == "band02":
            center = shares[: m.n] / exposure
            q[: m.n] *= (direct < center - 0.02) | (direct > center + 0.02)
        placed = next(order for k, policy, order in trace if k == 1 and policy == method)
        np.testing.assert_equal(placed, q)
        q = np.where(m.tradeable[1], q, 0.0)
        cash = start_cash
        for _ in range((day - first).days):
            cash -= max(0.0, -cash) * 0.05 / 365
        dividends = z.distributions.loc[z.distributions.ex_date.eq(day)]
        pending = 0.0
        for event in dividends.itertuples():
            entitlement = shares[m.assets.index(event.asset)] * event.amount
            if event.pay_date == day:
                cash += entitlement
            else:
                pending += entitlement
        cash -= q @ m.mid[1] + np.sum(np.abs(q) * (m.ask[1] - m.bid[1]) / 2)
        cash -= 0.0001 * np.abs(q) @ m.mid[1] + np.maximum(0.005 * np.abs(q), 0.35 * (q != 0)).sum()
        wealth = cash + pending + (shares + q) @ m.mid[1] - 100 * m.contracts[1] @ m.option_mid[1] - opening
        reported = journal[(journal.k == 1) & (journal.method == method)].iloc[0]
        np.testing.assert_allclose(wealth * 1e4 / m.net_notional, reported.wealth_bp, atol=2e-8, rtol=0)
        np.testing.assert_allclose(cash, reported.cash_pct * m.net_notional / 100, atol=1e-7, rtol=0)
        combined[method] = (int(np.count_nonzero(q)), float(wealth * 1e4 / m.net_notional))
    return combined


def run():
    cov = pd.read_csv(DATA / "us_nested_coverage.csv")
    w = pd.read_csv(DATA / "us_nested_windows.csv.gz")
    orig = pd.read_csv(HERE / "us_long_2021_preclose_coverage.csv").query("names==100").sort_values("start")
    checks = []
    for rec in orig.itertuples():
        z, b, unresolved = accepted_parent(rec.start, rec.status)
        pref = ranking(z.names)

        def nested_names(n):
            return {z.names[i] for i in pref[:n]}

        assert nested_names(50) < nested_names(75) < nested_names(100)
        for size in SIZES:
            rows = cov[(cov.start == rec.start) & (cov.names == size)]
            assert rows.membership_sha256.eq(signature(z.names[i] for i in pref[:size])).all()
        parent = next(v for key, v, _ in sized(z, b) if key == "oi_10pct")
        if unresolved:
            assert all(12060 in nested_names(size) for size in SIZES)
            z.block_unknown_capacity = not z.history_complete
            primary, cd, _ = ledger(z, parent, "daily")
            alt, ca, _ = ledger(z, parent, "band02")
            bounds = ge_interval(
                {"daily": cd, "band02": ca},
                "daily",
                "band02",
                alt["usd_per_bp"],
                alt["alt_pnl_bp"] - primary["alt_pnl_bp"],
            )
            assert primary["ge_old_shares"] == alt["ge_old_shares"] == 2542
            p = w[(w.names == 100) & (w.rule == "parent_lots")]
            de = direct_es(np.r_[p.daily_loss_bp, -primary["alt_pnl_bp"]])
            ae = direct_es(np.r_[p.alt_loss_bp, -alt["alt_pnl_bp"]])
            assert (
                np.sum(p.daily_loss_bp > -primary["alt_pnl_bp"]) >= 2
                and np.sum(p.alt_loss_bp > -alt["alt_pnl_bp"]) >= 2
            )
            low = (p.net_gain_bp.sum() + bounds["paired_all_credit_low_bp"]) / 25
            high = (p.net_gain_bp.sum() + bounds["paired_all_credit_high_bp"]) / 25
            published = pd.read_csv(DATA / "us_band_recovery_2021_full_calendar.csv").query(
                "names==100 and method=='band02'"
            )
            for row in published.itertuples():
                np.testing.assert_allclose(
                    [de, ae, low, high],
                    [row.daily_es95_bp, row.alt_es95_bp, row.net_gain_floor_bp, row.net_gain_ceiling_bp],
                    atol=3e-8,
                    rtol=0,
                )
            checks.append(
                dict(
                    start=rec.start,
                    test="parent_full_calendar_GE",
                    names=100,
                    dates=25,
                    unresolved_GE_hash_rank=pref.index(z.names.index(12060)) + 1,
                    daily_es95_bp=de,
                    alt_es95_bp=ae,
                    net_gain_floor_bp=low,
                    net_gain_ceiling_bp=high,
                )
            )
            continue
        orders = {}
        for size in (100, 75, 50):
            idx = np.sort(pref[:size])
            child = subpanel(z, idx)
            child.block_unknown_capacity = not np.isfinite(child.history_returns).all().all()
            m = Market(child, parent[idx], existing_mark=True)
            _, journal, trace = replay(
                m,
                "preclose",
                debug=True,
                fallback=True,
                method_budgets=dict.fromkeys(METHODS, 0),
                session_rules={"band02": partial(decide, width=0.02)},
            )
            tape = np.stack([order[:size] for _, _, order in trace])
            assert tape.shape == (20, size)
            if size == 100:
                orders = tape
            else:
                np.testing.assert_equal(tape, orders[:, idx])
                checks.append(
                    dict(
                        start=rec.start,
                        test="inherited_stock_orders_equal_parent_columns",
                        names=size,
                        policy_name_days=tape.size,
                        orders_equal=int((tape == orders[:, idx]).sum()),
                    )
                )
            if rec.start == orig.start.iloc[0] and size == 50:
                first = hand_check(child, m, trace, journal)
                for method, (tickets, wealth) in first.items():
                    checks.append(
                        dict(
                            start=rec.start,
                            test="first_day_cash_" + method,
                            names=size,
                            date=str(child.dates[1].date()),
                            tickets=tickets,
                            wealth_bp=wealth,
                        )
                    )
    pd.DataFrame(checks).to_csv(DATA / "us_nested_checks.csv", index=False)
    print(pd.DataFrame(checks).groupby("test").size().to_string())


if __name__ == "__main__":
    with patch("us_option_pilot.connect", side_effect=RuntimeError("No cached copy for this request")):
        run()
