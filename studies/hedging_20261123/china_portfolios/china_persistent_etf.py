"""Replay Shenzhen fixed-stock accounts with a persistent, nonnegative CSI 500 ETF hedge."""

from argparse import ArgumentParser
from copy import copy
from functools import partial

import numpy as np
import pandas as pd

from china_forward_replay import DistributionAccount, event_schedule
from china_locked_actions import CalendarLots, ShareAccount
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_split_terms import check_contract
from china_risk.china_stock_cost_deliveries import terms
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.persistent_etf import choose_inventory
from size_execution import BP, FUNDS, account, compare, matched_groups, prepared_books
from split_policy import HERE

FUND = "510500"
METHODS = ("daily", "symmetric", "asymmetric")
COSTS = ("commission", "spread", "impact", "stamp_tax", "funding")
assert FUNDS == [FUND, "159915"]


def asymmetric_order(k, T, delta, held, method):
    qty = delta - held[:-2]
    if k < T and method != "daily":
        w = np.full(len(delta), 1 / len(delta))
        buy = 0.04 if method == "asymmetric" else 0.02
        qty = np.where(
            (delta > w * (held[:-2] / w + buy)) | (delta < w * (held[:-2] / w - 0.02)),
            qty,
            0.0,
        )
    return np.r_[qty, -held[-2:]]


def centered_sample(history, day):
    r = history.loc[history.index < day].tail(120)
    if len(r) != 120 or not np.isfinite(r).all().all():
        return None, r
    return (r - r.mean()).to_numpy(), r


def independent_choice(residual, fund, held, lo, hi, cost):
    """Exhaust the complete feasible integer interval in bounded-memory chunks."""

    def fee(q):
        q = np.abs(q)
        return np.where(
            q > 0,
            np.maximum(cost["minimum"], cost["per_lot"] * q)
            + cost["linear"] * q
            + cost["impact"] * q**1.5,
            0.0,
        )

    best = (np.inf, np.inf, np.inf)
    for a in range(lo, hi + 1, 1024):
        lots = np.arange(a, min(a + 1024, hi + 1))
        loss = np.abs(residual - lots[:, None] * fund)
        risk = np.sort(loss, axis=1)[:, -6:].mean(axis=1)
        value = (
            0.25 * risk
            + fee(lots - held)
            + fee(lots)
            - fee(held)
            + lots * cost["carry"]
        )
        j = np.lexsort((lots, abs(lots - held), value))[0]
        best = min(best, (value[j], abs(lots[j] - held), lots[j]))
    return best[2]


class FundDecision:
    def __init__(self, method, overlay, history, path, execution, check=False):
        self.method, self.overlay, self.history = method, overlay, history
        self.dates, self.sigma = path.dates, path.sigma[-2]
        self.execution = execution
        self.check = check
        self.rows = []

    def __call__(self, k, T, spot, held, delta, capacity, adv, cash):
        desired = asymmetric_order(k, T, delta, held, self.method)
        if not self.overlay:
            return desired
        ex = (
            self.execution.lots[k]
            if isinstance(self.execution, CalendarLots)
            else self.execution
        )
        unit = ex.units[-2]
        old = int(round(held[-2] / unit))
        assert old >= 0 and abs(held[-2] / unit - old) < 1e-6
        max_trade = int(np.floor(capacity[-2] / unit))
        lo, hi = max(0, old - max_trade), old + max_trade
        selected = lo
        short = full = after = estimate = np.nan
        valid = brute = 0
        prior = self.dates[k - 1]
        status = "terminal" if k == T else "missing_history"
        if k < T:
            scenario, hist = centered_sample(self.history, self.dates[k])
            valid = len(hist.dropna())
            assert hist.index[-1] == prior
            if scenario is not None and np.isfinite(adv[-2]) and adv[-2] > 0:
                # Use submitted board lots, before seeing closing direction or fills.
                planned = ex.round_order(
                    np.clip(desired, -capacity, capacity), held, capacity
                )
                gap = (delta - held[:-2] - planned[:-2]) * spot[:-2] * CAPITAL
                lot = unit * spot[-2] * CAPITAL
                R = scenario[:, :-2] @ gap
                F = scenario[:, -2] * lot
                costs = dict(
                    minimum=5.0,
                    per_lot=lot * ex.rate[-2],
                    linear=lot * 0.00005,
                    impact=0.2 * self.sigma * lot * np.sqrt(lot / adv[-2]),
                    carry=0.03 * lot / 365,
                )
                selected = choose_inventory(R, F, old, lo, hi, **costs)
                full, short, after = (
                    top_mean(np.abs(np.array([R, R - old * F, R - selected * F])))
                    / CAPITAL
                    * BP
                )
                if self.check and k == 1:
                    assert selected == independent_choice(R, F, old, lo, hi, costs)
                    brute = hi - lo + 1
                status = "optimized" if max_trade > 0 else "unavailable"
                estimate = float(gap.sum() / CAPITAL * BP)
        desired[-2] = (selected - old) * unit
        self.rows.append(
            dict(
                k=k,
                day=str(self.dates[k].date()),
                last_history=str(prior.date()),
                history_rows=valid,
                status=status,
                held_lots=old,
                selected_lots=selected,
                order_lots=selected - old,
                lower_lots=lo,
                upper_lots=hi,
                post_order_stock_gap_bp=estimate,
                tracking_es_without_bp=full,
                tracking_es_hold_bp=short,
                tracking_es_choice_bp=after,
                brute_candidates=brute,
            )
        )
        return desired


def simulate(
    p, taxes, scale, delivery, execution, src, history, method, overlay, check=False
):
    ex = CalendarLots(p, scale) if delivery else execution
    schedule = None if src is None else event_schedule(p, src["events"])
    if delivery:
        dist = ShareAccount(p, schedule, scale, "exact", False, [])
    else:
        dist = DistributionAccount(p.dates, schedule) if schedule is not None else None
    selector = FundDecision(method, overlay, history, p, ex, check)
    tape, states = [], []
    ledger = account(
        p,
        CAPITAL,
        1,
        np.zeros((2, len(p.members))),
        "lag_limits_long",
        execution=ex,
        joint_policy=selector,
        sell_tax=taxes,
        distribution_account=dist,
        audit=tape,
        state_history=states,
    )
    return ledger, tape, states, selector.rows


def fund_journal(p, states, orders, logs, src):
    """Direct CNY attribution from physical ETF lots, ex-date rights and auction marks."""
    costs = dict(commission=0.0, spread=0.0, impact=0.0)
    gain = cash = eligible_div = 0.0
    outstanding = {}
    previous = 0
    for k, ((want, fill), row) in enumerate(zip(orders, logs), 1):
        day = p.dates[k]
        unit = 100 * p.raw_prices[0, -2] / CAPITAL
        desired, filled = np.rint([want[-2] / unit, fill[-2] / unit]).astype(int)
        assert (
            not want[-1]
            and not fill[-1]
            and previous == row["held_lots"]
            and desired == row["order_lots"]
        )
        expected = (
            0
            if (
                (desired > 0 and not p.buy[k, -2])
                or (desired < 0 and not p.sell[k, -2])
            )
            else desired
        )
        assert expected == filled and filled >= -previous
        position = previous + filled
        np.testing.assert_allclose(states[k][0][-2:] / unit, [position, 0], atol=1e-8)
        dist = previous * 100 * p.cash_dividends[k, -2] * p.raw_prices[0, -2]
        if dist:
            assert src is not None
            dates = src["events"].query("symbol==@FUND and ex==@day").pay
            assert len(dates) == 1
            pay = dates.item()
            outstanding[pay] = outstanding.get(pay, 0.0) + dist
            eligible_div += 1
        paid = sum(outstanding.pop(d) for d in sorted(list(outstanding)) if d <= day)
        pnl = previous * 100 * (p.raw_prices[k, -2] - p.raw_prices[k - 1, -2]) + dist
        gain += pnl
        trade = filled * 100 * p.raw_prices[k, -2]
        size = abs(trade)
        full, tail = divmod(abs(filled), 10000)
        lot = p.raw_prices[k, -2] * 100
        fees = dict(
            commission=full * max(5.0, 10000 * lot * 0.00005)
            + (max(5.0, tail * lot * 0.00005) if tail else 0.0),
            spread=size * 0.00005,
            impact=size * 0.2 * p.sigma[-2] * np.sqrt(size / p.adv[k - 1, -2]),
        )
        for key, value in fees.items():
            costs[key] += value
        cash += paid - trade - sum(fees.values())
        row.update(
            filled_lots=filled,
            post_lots=position,
            post_inventory_bp=position * lot / CAPITAL * BP,
            fill_tickets=(int(full) + int(tail > 0)),
            blocked=int(filled != desired),
            gross_holding_bp=pnl / CAPITAL * BP,
            dividend_earned_bp=dist / CAPITAL * BP,
            dividend_paid_bp=paid / CAPITAL * BP,
            unpaid_bp=sum(outstanding.values()) / CAPITAL * BP,
            commission_bp=fees["commission"] / CAPITAL * BP,
            spread_bp=fees["spread"] / CAPITAL * BP,
            impact_bp=fees["impact"] / CAPITAL * BP,
            cumulative_unfunded_etf_cash=cash,
        )
        previous = position
    final = logs[-1]
    return dict(gross=gain, **costs), dict(
        etf_tickets=sum(r["fill_tickets"] for r in logs),
        etf_active_days=sum(r["post_lots"] > 0 for r in logs),
        etf_unchanged_positive_days=sum(
            r["held_lots"] > 0 and r["filled_lots"] == 0 and r["post_lots"] > 0
            for r in logs
        ),
        etf_blocked=sum(r["blocked"] for r in logs),
        terminal_lots=previous,
        mean_etf_inventory_bp=np.mean([r["post_inventory_bp"] for r in logs]),
        peak_etf_inventory_bp=max(r["post_inventory_bp"] for r in logs),
        dividends_earned_bp=sum(r["dividend_earned_bp"] for r in logs),
        dividends_paid_bp=sum(r["dividend_paid_bp"] for r in logs),
        eligible_dividend_days=eligible_div,
        etf_unpaid_terminal_bp=final["unpaid_bp"],
        tracking_checks=sum(r["status"] == "optimized" for r in logs),
        brute_candidates=sum(r["brute_candidates"] for r in logs),
    )


def evaluate(
    e,
    c,
    p,
    scenes,
    ratio,
    execution,
    taxes,
    *,
    history,
    scale,
    delivery,
    src,
    check=False,
):
    if delivery:
        p.preclose_prices *= scale
        p.prices = p.raw_prices * scale / p.raw_prices[0]
        check_contract(p, scale)
    results, days = {}, []
    for m in METHODS:
        base = simulate(p, taxes, scale, delivery, execution, src, history, m, False)
        # Selling on the ex-date must work even when newly credited stock is
        # unavailable until the following session. There is one net order per day.
        for k, (_, settled) in enumerate(base[1], 1):
            old_shares = (
                base[2][k - 1][0][:-2]
                * scale[k - 1, :-2]
                * CAPITAL
                / p.raw_prices[0, :-2]
            )
            fill_shares = settled[:-2] * scale[k, :-2] * CAPITAL / p.raw_prices[0, :-2]
            np.testing.assert_allclose(
                fill_shares / 100, np.rint(fill_shares / 100), atol=1e-8, rtol=0
            )
            assert np.all(np.maximum(-np.rint(fill_shares), 0) <= np.rint(old_shares))
        results[(m, False)] = base[0], {}
        if m == "daily":
            continue
        with_fund = simulate(
            p, taxes, scale, delivery, execution, src, history, m, True, check=check
        )
        w, tape, states, logs = with_fund
        for (old_order, old_fill), (new_order, new_fill) in zip(base[1], tape):
            np.testing.assert_array_equal(old_order[:-2], new_order[:-2])
            np.testing.assert_array_equal(old_fill[:-2], new_fill[:-2])
        for (old, _), (new, _) in zip(base[2], states):
            np.testing.assert_array_equal(old[:-2], new[:-2])
        direct, meta = fund_journal(p, states, tape, logs, src)
        for key, value in direct.items():
            np.testing.assert_allclose(
                (w[key] - base[0][key]) * CAPITAL, value, atol=2e-6, rtol=1e-9
            )
        assert w["stamp_tax"] == base[0]["stamp_tax"]
        assert w["fills"] - base[0]["fills"] == meta["etf_tickets"]
        assert w["rejected"] - base[0]["rejected"] == meta["etf_blocked"]
        financing = 0.0
        for k, r in enumerate(logs, 1):
            # Rights are reported independently on ex-date; actual funding uses each
            # account's cash, split at any intervening payment date.
            old_day = p.dates[k - 1]
            new_day = p.dates[k]
            if src is None:
                stops = [new_day]
                paid_at = {}
            else:
                stops = sorted(
                    set(
                        src["events"].pay.loc[
                            (src["events"].pay > old_day)
                            & (src["events"].pay <= new_day)
                        ]
                    )
                    | {new_day}
                )
                paid_at = {}
                for ev in src["events"].itertuples():
                    if ev.pay in stops and ev.ex <= new_day and ev.ex > p.dates[0]:
                        j = (p.members + FUNDS).index(ev.symbol)
                        exday = p.dates.get_loc(ev.ex)
                        normalized = ev.cash / p.raw_prices[0, j]
                        pair = (
                            np.array(
                                [base[2][exday - 1][0][j], states[exday - 1][0][j]]
                            )
                            * CAPITAL
                            * normalized
                        )
                        paid_at[ev.pay] = paid_at.get(ev.pay, 0) + pair
            pair = np.array([base[2][k - 1][1], states[k - 1][1]]) * CAPITAL
            for stop in stops:
                charges = np.maximum(-pair, 0) * 0.03 * (stop - old_day).days / 365
                financing += charges[1] - charges[0]
                pair += paid_at.get(stop, 0) - charges
                old_day = stop
            np.testing.assert_allclose(
                (states[k][1] - base[2][k][1]) * CAPITAL,
                r.pop("cumulative_unfunded_etf_cash") - financing,
                atol=2e-6,
                rtol=1e-10,
            )
            r.update(method=m, incremental_funding_to_date_bp=financing / CAPITAL * BP)
        np.testing.assert_allclose(
            financing,
            (w["funding"] - base[0]["funding"]) * CAPITAL,
            atol=2e-6,
            rtol=1e-10,
        )
        if check:
            # Reprice this and later auctions; replace their direction and future return rows.
            # Verify today's full original stock/fund requests before these modified fills.
            stamp = p.dates[1]
            shock = copy(p)
            shock.prices = p.prices.copy()
            shock.prices[1:] *= 1.015
            shock.buy = p.buy.copy()
            shock.sell = p.sell.copy()
            shock.buy[1:] = False
            shock.sell[1:] = False
            shocked_history = history.copy()
            shocked_history.loc[stamp:] *= -2
            changed = simulate(
                shock, taxes, scale, delivery, execution, src, shocked_history, m, True
            )
            np.testing.assert_array_equal(changed[1][0][0], tape[0][0])
            np.testing.assert_allclose(
                [
                    changed[3][0][col]
                    for col in ("tracking_es_without_bp", "tracking_es_choice_bp")
                ],
                [
                    logs[0][col]
                    for col in ("tracking_es_without_bp", "tracking_es_choice_bp")
                ],
            )
        results[(m, True)] = w, meta
        days.extend(logs)
    rows = []
    for (m, overlay), (w, meta) in results.items():
        a = compare(results["daily", False][0], w)
        direct = compare(results[m, False][0], w)
        rows.append(
            dict(
                method=m,
                overlay=overlay,
                loss_bp=a["alt_loss_bp"],
                daily_loss_bp=a["daily_loss_bp"],
                net_vs_daily_bp=a["net_gain_bp"],
                saved_vs_daily_bp=a["cost_saved_bp"],
                gross_vs_daily_bp=-a["D_bp"],
                net_etf_bp=direct["net_gain_bp"],
                etf_cost_bp=-direct["cost_saved_bp"],
                etf_gross_bp=-direct["D_bp"],
                tickets=w["fills"],
                blocked=w["rejected"],
                **{
                    key + "_added_bp": -direct.get(key + "_saved_bp", 0.0)
                    for key in COSTS
                },
                **meta,
            )
        )
    return rows, days


def histories(p, src, scale, year):
    assets = p.members + FUNDS
    if year in (2024, 2025):
        h = (
            src["panels"][0]
            .loc[: p.dates[-1], assets]
            .tail(131)
            .pct_change(fill_method=None)
            .iloc[1:]
        )
    else:
        old = src["history_returns"].loc[:, assets]
        raw = p.raw_prices
        # All news entering this panel is dated by ex-session. An observed row
        # can first be used at the following session's decision.
        ret = (
            (scale[1:] / scale[:-1]) * raw[1:] + p.cash_dividends[1:] * raw[0]
        ) / raw[:-1] - 1
        h = pd.concat([old, pd.DataFrame(ret, index=p.dates[1:], columns=assets)])
    assert h.index.is_unique and h.index.is_monotonic_increasing
    np.testing.assert_allclose(
        h.loc[: p.dates[0]].tail(120), p.history_returns, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_array_equal(h.index[-11:], p.dates)
    return h


def save(part, rows, daily, coverage):
    for tag, frame in (("windows", rows), ("daily", daily), ("coverage", coverage)):
        pd.DataFrame(frame).to_csv(
            DATA / f"china_persistent_etf_{tag}_{part}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


def run(year):
    ref = (
        pd.read_csv(DATA / f"china_renewal_windows_{year}.csv.gz")
        .query(
            "names==50 and adv_band=='high' and cap_band=='large' and method=='band02' and reference=='daily'"
        )
        .set_index("signal")
    )
    rows, days, cov = [], [], []

    def window(e, c, p, src, delivery, scale):
        start = e["signal"]
        scope = (
            "historical"
            if year != 2026
            else ("november" if start == "2026-11-02" else "fixed_2026")
        )
        hist = histories(p, src, scale, year)
        ledger, tape = intraday_window(
            e,
            c,
            p,
            src,
            True,
            partial(
                evaluate,
                history=hist,
                scale=scale,
                delivery=delivery,
                src=src if year == 2026 else None,
                check=start == "2026-02-03",
            ),
        )
        meta = dict(
            year=year,
            signal=start,
            terminal=str(p.dates[-1].date()),
            scope=scope,
            names=50,
            adv_band="high",
            cap_band="large",
            delivery=delivery,
        )
        sym = next(r for r in ledger if r["method"] == "symmetric" and not r["overlay"])
        daily = next(r for r in ledger if r["method"] == "daily")
        old = ref.loc[start]
        np.testing.assert_allclose(
            [
                sym["loss_bp"],
                daily["loss_bp"],
                sym["net_vs_daily_bp"],
                sym["saved_vs_daily_bp"],
            ],
            [old.alt_loss_bp, old.daily_loss_bp, old.net_gain_bp, old.cost_saved_bp],
            atol=5e-8,
            rtol=0,
        )
        assert [sym["tickets"], daily["tickets"], sym["blocked"], daily["blocked"]] == [
            old.alt_fills,
            old.daily_fills,
            old.alt_rejected,
            old.daily_rejected,
        ]
        rows.extend(meta | r for r in ledger)
        days.extend(meta | r for r in tape)
        cov.append(
            meta
            | dict(
                status="complete",
                history_days_min=min(r["history_rows"] for r in tape if r["k"] < 10),
            )
        )
        print(year, start, len(ledger), flush=True)

    if year == 2026:
        from china_market_data.china_independent_source import CALENDAR, load
        from china_market_data.china_independent_source_nov import load as november

        for start in [*CALENDAR[:-1], pd.Timestamp("2026-11-02")]:
            e, c, p, src = (
                november()
                if start.month == 11
                else load(start, share_delivery_ledger=True)
            )
            delivery = e["status"] == "share_delivery_ledger_required"
            scale = terms(p, src)[1] if delivery else np.ones_like(p.raw_prices)
            window(e, c, p, src, delivery, scale)
    else:
        from china_historical import inputs
        from china_cash_distributions import CashDistributions
        from china_reentry_run import minute

        registered = pd.read_csv(HERE / "china_reentry_coverage.csv.gz").query(
            "year==@year and names==50 and adv_band=='high' and cap_band=='large'"
        )
        assert len(registered) == 24 and len(ref) == 20
        cov.extend(
            registered.loc[
                registered.status.ne("complete"),
                ["year", "signal", "names", "adv_band", "cap_band", "status"],
            ]
            .assign(scope="historical")
            .to_dict("records")
        )
        source = inputs(year)
        distributions = CashDistributions.load()

        def high_large(adv, cap, day):
            return (
                v
                for v in matched_groups(adv, cap, day)
                if v[:3] == ("high", "large", 50)
            )

        for e, c, p in prepared_books(
            fixed_signals=sorted(ref.index),
            cash_inputs=True,
            group_builder=high_large,
            **source,
        ):
            assert distributions.reconcile(p)[0] == "complete"
            window(
                e,
                c,
                p,
                source | dict(minute_reader=minute),
                False,
                np.ones_like(p.raw_prices),
            )
    assert len(rows) == 5 * len(ref) and {r["signal"] for r in rows} == set(ref.index)
    save(year, rows, days, cov)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("year", type=int, choices=[2024, 2025, 2026])
    run(ap.parse_args().year)
