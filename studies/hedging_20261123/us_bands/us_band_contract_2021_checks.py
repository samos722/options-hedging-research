"""Independent whole-stock cash recursion and GE's partially identified fractional-share claim."""

from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from conditional_tail_policy import top_mean
from delta_bands import DATA
from us_band import COMPLEX, GUARDS, WIDTHS, decide
from us_bands.us_band_close_2021 import repair_quotes
from us_bands.us_band_contract_2021 import ACTIONS, BOOKS, evidence, repair_contract
from us_portfolios.us_industry_impact import ETAS, past_volatility
from us_joint_hedge import Market
from us_joint_run import replay
from us_market_data.us_long_validation import load, sized
from us_market_data.us_reentry import RecoveryMarket, entry_order

MECHANICAL = ("daily", "alternate", *WIDTHS)
RATE = 0.05 / 365
GE_DATE = pd.Timestamp("2021-08-02")


def lot_counts(z, listing):
    return next(lots for key, lots, state in sized(z, listing) if key == "oi_10pct")


def ledger(z, lots, method, eta=0.0):
    """Recompute orders, interest, cash, receivables, and actual marked option liability.

    The separate GE path uses zero starting value for the common fractional-stock claim;
    no proceeds are used in an order. Conditional payments are valued after this recursion.
    """
    m = Market(z, lots, existing_mark=True)
    action_book = z.start in ACTIONS and ACTIONS[z.start].permno in z.names
    ge = action_book and z.start == "2021-07-26"
    j = z.names.index(ACTIONS[z.start].permno) if action_book else 0
    vol = past_volatility(z) if eta else None
    total_impact = 0.0
    price = m.mid
    idx = list(z.names) + list(z.funds)
    permitted = m.tradeable
    live_mid = np.column_stack([z.stock_preclose_mid, z.etf_preclose_mid])
    effective = m.dates.get_loc(GE_DATE) if ge else -1
    available = defaultdict(float)
    held = np.r_[np.floor(100 * lots * z.delta.iloc[0].to_numpy() + 0.5), 0.0, 0.0]

    def short_value(k):
        return float(100 * m.contracts[k] @ m.option_mid[k])

    cash = float(100 * lots @ m.option_bid[0] - held @ price[0] - 1.65 * sum(lots))
    origin = cash + held @ price[0] - short_value(0)
    norm = 100 * lots @ price[0, : m.n] / 10000
    earned = commission = spread = slippage = financing = 0.0
    before_split = fractional = earned_special = 0.0
    tickets = rejected = 0
    closing_cash = {m.dates[0]: cash}
    trace = []
    for k, day in enumerate(m.dates[1:], 1):
        factor = m.splits[k].copy()
        exposure = 100 * m.contracts[k].copy()
        signal = (
            (z.signal_preclose if m.regular[k] else z.signal_lag)
            .iloc[k]
            .to_numpy()
            .copy()
        )
        if ge and k >= effective:
            exposure[j] *= 0.125
            if k == effective:
                before_split = held[j]
                factor[j] = 0.125
                if z.preclose_used.iloc[k, j]:
                    signal[j] = np.clip(
                        z.delta.iloc[k - 1, j]
                        + z.gamma.iloc[k - 1, j]
                        * (0.125 * live_mid[k, j] - z.stock_close.iloc[k - 1, j]),
                        0.0,
                        1.0,
                    )
                else:
                    assert signal[j] == z.delta.iloc[k - 1, j]
            else:
                assert (
                    not z.preclose_used.iloc[k, j]
                    and signal[j] == z.delta.iloc[effective - 1, j]
                )
        held *= factor
        if ge and k == effective:
            fractional, held[j] = np.modf(held[j])
        spot = np.where(
            np.isfinite(live_mid[k]) & m.regular[k], live_mid[k], price[k - 1] / factor
        )
        target = np.r_[np.floor(exposure * signal + 0.5), 0.0, 0.0]
        limit = np.floor(0.01 * m.adv[k - 1] / spot)
        q = np.clip(target - held, -limit, limit)
        if k < len(m.dates) - 1:
            if method == "alternate" and k % 2:
                q[:] = 0.0
            elif method in WIDTHS:
                center = held[: m.n] / exposure
                q[: m.n] *= (signal > center + WIDTHS[method]) | (
                    signal < center - WIDTHS[method]
                )
        rejected += np.count_nonzero(q[~permitted[k]])
        q = np.where(permitted[k], q, 0.0)
        for date in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), day):
            fee = max(0.0, -cash) * RATE
            financing += fee
            cash -= fee
            if date == day:
                for e in z.distributions.loc[
                    z.distributions.ex_date.eq(date)
                ].itertuples():
                    entitlement = held[idx.index(e.asset)] * e.amount
                    earned += entitlement
                    available[e.pay_date] += entitlement
                    if z.start == "2021-09-07" and e.asset == 59396:
                        earned_special += entitlement
            paid = available.pop(date, 0.0)
            cash += paid
            earned -= paid
            closing_cash[date] = cash
        active = q != 0
        tickets += active.sum()
        first = np.maximum(0.35 * active, 0.005 * abs(q)).sum()
        second = np.sum(abs(q) * (m.ask[k] - m.bid[k]) / 2)
        third = 0.0001 * abs(q) @ price[k]
        commission += first
        spread += second
        slippage += third
        impact = 0.0
        if eta:
            value = abs(q[active]) * price[k, active]
            sigma, adv = vol[k, active], m.adv[k - 1, active]
            assert np.isfinite(sigma).all() and np.all(adv > 0)
            impact = eta * np.sum(value * sigma * np.sqrt(value / adv))
        total_impact += impact
        cash -= q @ price[k] + first + second + third + impact
        held += q
        closing_cash[day] = cash
        wealth = cash + earned + held @ price[k] - short_value(k) - origin
        trace.append(
            dict(
                date=day.date().isoformat(),
                method=method,
                pnl_bp=wealth / norm,
                cash_usd=cash,
                receivable_usd=earned,
                action_name_held=int(held[j]) if action_book else np.nan,
                action_name_requested_target=int(target[j]) if action_book else np.nan,
                action_name_fill=int(q[j]) if action_book else np.nan,
            )
        )
    return (
        dict(
            method=method,
            alt_pnl_bp=wealth / norm,
            nominal_usd=norm * 10000,
            usd_per_bp=norm,
            impact_bp=total_impact / norm,
            commission_bp=commission / norm,
            equity_spread_bp=spread / norm,
            slippage_bp=slippage / norm,
            funding_bp=financing / norm,
            tickets=int(tickets),
            rejected=int(rejected),
            option_pnl_bp=(short_value(0) - short_value(-1)) / norm,
            option_half_open_bp=50
            * (m.contracts[0] @ (m.option_ask[0] - m.option_bid[0]))
            / norm,
            option_half_end_bp=50
            * (m.contracts[-1] @ (m.option_ask[-1] - m.option_bid[-1]))
            / norm,
            special_div_receivable_usd=earned_special,
            closing_cash_usd=cash,
            ge_old_shares=before_split,
            ge_nontradeable_fraction=fractional,
        ),
        pd.Series(closing_cash),
        trace,
    )


def cash_gain(fraction_cash, start, after):
    """Increase in spendable cash at each calendar close after common deposit."""
    diff = fraction_cash
    gains = [diff]
    for base in after.loc[start:].iloc[:-1]:
        diff += RATE * (min(0.0, base + diff) - min(0.0, base))
        gains.append(diff)
    return np.asarray(gains)


def breakpoints(start, base):
    # As the common cash deposit rises, a kink occurs exactly when an overnight balance crosses zero.
    path = base.loc[start:].to_numpy()
    assert (path < 0).all()
    roots = []
    for i, balance in enumerate(path[:-1]):

        def objective(amount):
            return balance + cash_gain(amount, start, base)[i]

        roots.append(brentq(objective, 0.0, -balance * 1.01))
    return roots


def ge_interval(cash, base, alt, norm, zero):
    """Exact paired ranges for a nonnegative common credit on any eligible calendar day (or unpaid)."""
    c0, c1 = cash[base], cash[alt]
    lower = upper = zero
    normal = [zero]
    thresholds = []
    for day in c1.loc[GE_DATE:].index:
        knots = [0.0, *breakpoints(day, c0), *breakpoints(day, c1)]
        # Above the final breakpoint both accounts cease borrowing; the paired slope is zero.
        threshold = max(knots)
        if threshold:
            thresholds.extend(x for x in knots if x > 0)

        def score(amount):
            d1 = cash_gain(amount, day, c1)[-1]
            d0 = cash_gain(amount, day, c0)[-1]
            return zero + (d1 - d0) / norm

        outcomes = [score(x) for x in knots]
        np.testing.assert_allclose(score(threshold + 1e6), score(threshold), atol=2e-8)
        lower, upper = min(lower, min(outcomes)), max(upper, max(outcomes))
        normal.extend(score(x) for x in [50.0, 78.33, 100.0])
    assert min(thresholds) > 100
    return dict(
        paired_all_credit_low_bp=lower,
        paired_all_credit_high_bp=upper,
        paired_credit_0_to_100_low_bp=min(normal),
        paired_credit_0_to_100_high_bp=max(normal),
        first_zero_overnight_debt_credit_usd=min(thresholds),
    )


def all_dates_tail(controls, intervals):
    previous = pd.read_csv(DATA / "us_band_recovery_2021_windows.csv.gz")
    previous = previous.loc[previous.source_stage.isin(["original", "close"])]
    previous = previous.loc[previous.names.eq(100), ["start", "method", "alt_pnl_bp"]]
    extra = pd.DataFrame(controls)
    extra = extra.loc[
        extra.names.eq(100) & extra.role.eq("contract_recovery"),
        ["start", "method", "pnl_bp"],
    ]
    joined = pd.concat([previous, extra.rename(columns={"pnl_bp": "alt_pnl_bp"})])
    result = []
    for bound in intervals:
        method = bound["method"]
        observed = joined.loc[joined.method.eq(method)].set_index("start")
        assert (
            len(observed) == 24
            and observed.index.is_unique
            and "2021-07-26" not in observed.index
        )
        losses = -observed.alt_pnl_bp
        worst = losses.nlargest(2)
        ceiling = bound["zero_cil_loss_upper_bp"]
        assert ceiling < worst.iloc[1]
        es = float(top_mean(np.r_[losses, ceiling])[0])
        np.testing.assert_allclose(es, (worst.iloc[0] + 0.25 * worst.iloc[1]) / 1.25)
        result.append(
            dict(
                method=method,
                names=100,
                scheduled_windows=25,
                complete_absolute_windows=24,
                ge_loss_upper_bp=ceiling,
                worst_start=worst.index[0],
                worst_loss_bp=worst.iloc[0],
                next_start=worst.index[1],
                next_loss_bp=worst.iloc[1],
                identified_es95_bp=es,
            )
        )
    return result


def run():
    audits, independent, intervals, daily, controls, sensitivity = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    impact_rows = []
    for start, n in BOOKS + [("2021-06-25", 50)]:
        z, listing = load(start, n, "preclose")
        z.block_unknown_capacity = not z.history_complete
        lots = lot_counts(z, listing)
        event = (start, n) in BOOKS
        ge = start == "2021-07-26"
        if event:
            a, o, e, _ = evidence(z, listing)
            day = pd.Timestamp(a.effective)
            raw = z.signal_preclose.at[day, a.permno]
            rows = len(o)
            k = z.dates.get_loc(day)
            repair_contract(z, listing)
            audits.append(
                dict(
                    start=start,
                    names=n,
                    ticker=a.ticker,
                    optionid=a.optionid,
                    exdate=a.effective,
                    expiry=a.expiry,
                    options_seen=n * len(z.dates),
                    issuer_days=rows,
                    issue_days_since_ex=rows - k,
                    same_id_days=rows,
                    greek_complete_since_ex=int(
                        o.iloc[k:][["delta", "gamma", "impl_volatility"]]
                        .notna()
                        .all(axis=1)
                        .sum()
                    ),
                    price_match_max_cent=float(
                        (z.stock_close - z.om_stock_close).abs().max().max() * 100
                    ),
                    corrected_minus_raw_delta=z.signal_preclose.at[day, a.permno] - raw
                    if not ge
                    else np.nan,
                    issue=z.contract_recovery,
                    other_source_flags=z.market_status,
                    history_complete=z.history_complete,
                )
            )
        if z.issue_counts["stock_quote_activity"]:
            proof = repair_quotes(z, listing)
            assert proof and all(p["use"] != "unresolved" for p in proof)
        balances = {}
        results = {}
        for method in MECHANICAL:
            row, balances[method], trace = ledger(z, lots, method)
            results[method] = row
            independent.append(
                dict(
                    start=start,
                    names=n,
                    scope="GE_zero_equity_claim" if ge else "verified",
                    **row,
                )
            )
            daily.extend(dict(start=start, names=n, **r) for r in trace)
        if ge:
            for method, row in results.items():
                delta = row["alt_pnl_bp"] - results["daily"]["alt_pnl_bp"]
                assert (
                    row["ge_old_shares"] == 2542.0
                    and row["ge_nontradeable_fraction"] == 0.75
                )
                intervals.append(
                    dict(
                        start=start,
                        names=n,
                        method=method,
                        zero_cil_pnl_bp=row["alt_pnl_bp"],
                        zero_cil_loss_upper_bp=-row["alt_pnl_bp"],
                        zero_cil_net_bp=delta,
                        usd_per_bp=row["usd_per_bp"],
                        half_open_bp=row["option_half_open_bp"],
                        half_end_bp=row["option_half_end_bp"],
                        **ge_interval(
                            balances, "daily", method, row["usd_per_bp"], delta
                        ),
                    )
                )
            for eta in ETAS:
                costs, cash_paths = {}, {}
                for method in MECHANICAL:
                    if eta:
                        costs[method], cash_paths[method], trace = ledger(
                            z, lots, method, eta=eta
                        )
                        assert costs[method]["tickets"] == results[method]["tickets"]
                        assert costs[method]["ge_nontradeable_fraction"] == 0.75
                    else:
                        costs[method], cash_paths[method] = (
                            results[method],
                            balances[method],
                        )
                base = costs["daily"]
                for method, paid in costs.items():
                    gain = paid["alt_pnl_bp"] - base["alt_pnl_bp"]
                    saved = base["impact_bp"] - paid["impact_bp"]
                    finance = (base["funding_bp"] - paid["funding_bp"]) - (
                        results["daily"]["funding_bp"] - results[method]["funding_bp"]
                    )
                    np.testing.assert_allclose(
                        gain,
                        results[method]["alt_pnl_bp"]
                        - results["daily"]["alt_pnl_bp"]
                        + saved
                        + finance,
                        atol=1e-8,
                        rtol=0,
                    )
                    impact_rows.append(
                        dict(
                            method=method,
                            eta=eta,
                            impact_saved_bp=saved,
                            zero_cil_loss_upper_bp=-paid["alt_pnl_bp"],
                            **ge_interval(
                                cash_paths, "daily", method, paid["usd_per_bp"], gain
                            ),
                        )
                    )
            continue
        m = RecoveryMarket(z, lots)
        policies = {nm: partial(decide, width=width) for nm, width in WIDTHS.items()}
        policies.update(
            {
                nm: partial(decide, width=0.05, guard=True, etfs=(nm == GUARDS[1]))
                for nm in GUARDS
            }
        )
        programs = {
            nm: partial(
                entry_order,
                extended=True,
                common_shock=True,
                require_all=False,
                fee_objective=(nm == "expanded_cost"),
            )
            for nm in COMPLEX
        }
        w, journal, _ = replay(
            m,
            "preclose",
            debug=True,
            fallback=not m.has_history,
            additional=programs,
            method_budgets=dict.fromkeys((*MECHANICAL, *GUARDS, *COMPLEX), 0),
            rejoin_methods=(*GUARDS, *COMPLEX),
            session_rules=policies,
        )
        original = (
            pd.read_csv(DATA / "us_band_2021_windows.csv.gz") if not event else None
        )
        for r in w.itertuples():
            if r.method in MECHANICAL:
                reference = results[r.method]
                for col in [
                    "alt_pnl_bp",
                    "commission_bp",
                    "funding_bp",
                    "equity_spread_bp",
                    "slippage_bp",
                    "tickets",
                    "rejected",
                ]:
                    np.testing.assert_allclose(
                        getattr(r, col), reference[col], rtol=0, atol=3e-8
                    )
            if original is not None:
                check = original.query(
                    "start==@start and names==@n and method==@r.method"
                )
                assert len(check) == 1
                np.testing.assert_allclose(
                    r.alt_pnl_bp, check.alt_pnl_bp.iloc[0], atol=3e-8, rtol=0
                )
            controls.append(
                dict(
                    start=start,
                    names=n,
                    method=r.method,
                    pnl_bp=r.alt_pnl_bp,
                    net_gain_bp=r.net_gain_bp,
                    cost_saved_bp=r.cost_saved_bp,
                    daily_pnl_bp=r.daily_pnl_bp,
                    tickets=r.tickets,
                    rejected=r.rejected,
                    fallback=not m.has_history,
                    role="contract_recovery" if event else "published_control",
                )
            )
        if event and a.cash:
            z.signal_preclose.at[day, a.permno] = raw
            for method in MECHANICAL:
                other, _, _ = ledger(z, lots, method)
                sensitivity.append(
                    dict(
                        start=start,
                        names=n,
                        method=method,
                        economic_minus_raw_pnl_bp=results[method]["alt_pnl_bp"]
                        - other["alt_pnl_bp"],
                        raw_pnl_bp=other["alt_pnl_bp"],
                    )
                )
    sens = pd.DataFrame(sensitivity)
    sens["economic_minus_raw_paired_gain_bp"] = (
        sens.economic_minus_raw_pnl_bp
        - sens.groupby("names").economic_minus_raw_pnl_bp.transform("first")
    )
    for name, rows in [
        ("audit", audits),
        ("ledger", independent),
        ("ge_bounds", intervals),
        ("ge_impact", impact_rows),
        ("checks", controls),
        ("ori_sensitivity", sens),
        ("daily", daily),
        ("ge_tail", all_dates_tail(controls, intervals)),
    ]:
        frame = pd.DataFrame(rows)
        ext = ".csv.gz" if name == "daily" else ".csv"
        compression = {"method": "gzip", "mtime": 0} if name == "daily" else None
        frame.to_csv(
            DATA / ("us_band_contract_2021_" + name + ext),
            index=False,
            compression=compression,
        )
    print(pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    run()
