"""Partially identified cash and risk for the preregistered missing nested-book date."""

from itertools import combinations
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from split_policy import HERE
from us_bands.us_band_contract_2021_checks import GE_DATE, RATE, breakpoints, cash_gain, ge_interval, ledger
from us_portfolios.us_nested_checks import direct_es
from us_portfolios.us_nested_study import (
    METHODS,
    RULES,
    SIZES,
    accepted_parent,
    lots_for,
    ranking,
    signature,
    sized,
    subpanel,
)

START = "2021-07-26"
GE = 12060


def nonnegative_price_bounds(accounts):
    """Extrema of a linear combination of credited wealth over shared whole-share price and pay day.

    Each account is (weight per dollar, fractional new shares, no-credit calendar closing cash).
    Once P passes all zero-debt knots, the slope equals the signed sum of share weights.
    Unpaid value is the same face amount with no financing effect.
    """
    slope = sum(weight * fraction for weight, fraction, cash in accounts)
    lower = upper = 0.0
    for day in accounts[0][2].loc[GE_DATE:].index:
        knots = {0.0}
        for _, fraction, cash in accounts:
            if fraction:
                knots.update(x / fraction for x in breakpoints(day, cash))
        for price in knots:
            # Subtract the principal before summation to avoid losing precision on large payments.
            finance = sum(
                weight * (cash_gain(price * fraction, day, base)[-1] - price * fraction)
                for weight, fraction, base in accounts
            )
            delta = price * slope + finance
            lower, upper = min(lower, delta), max(upper, delta)
    if slope > 0:
        upper = np.inf
    if slope < 0:
        lower = -np.inf
    return lower, upper


def account_data(child, lots, method):
    record, cash, tape = ledger(child, lots, method)
    tape = pd.DataFrame(tape).set_index("date")
    j = child.names.index(GE)
    old = int(record["ge_old_shares"])
    whole, remainder = divmod(old, 8)
    fraction = remainder / 8
    before = int(tape.at["2021-07-30", "action_name_held"])
    after = int(tape.at["2021-08-02", "action_name_held"] - tape.at["2021-08-02", "action_name_fill"])
    assert (before, after, fraction) == (old, whole, record["ge_nontradeable_fraction"])
    day = pd.Timestamp("2021-08-02")
    prev = pd.Timestamp("2021-07-30")
    assert child.preclose_used.at[day, GE]
    change = 0.125 * child.stock_preclose_mid.at[day, GE] - child.stock_close.at[prev, GE]
    delta = np.clip(child.delta.at[prev, GE] + child.gamma.at[prev, GE] * change, 0.0, 1.0)
    exposure = 12.5 * lots[j]
    desired = int(np.floor(exposure * delta + 0.5))
    assert int(tape.at["2021-08-02", "action_name_requested_target"]) == desired
    meets_band = delta < whole / exposure - 0.02 or delta > whole / exposure + 0.02
    # The previous completed market session is the last day in the execution capacity forecast.
    volumes = pd.concat([child.history_dollar_volume[GE], child.stock_dollar_volume[GE].iloc[1:]])
    previous_k = child.dates.get_loc(prev)
    end = len(child.history_dollar_volume) + previous_k
    capacity = np.floor(0.01 * volumes.iloc[end - 20 : end].mean() / child.stock_preclose_mid.at[day, GE])
    fill = int(np.clip(desired - whole, -capacity, capacity)) if method == "daily" or meets_band else 0
    assert fill == tape.at["2021-08-02", "action_name_fill"]
    norm = record["usd_per_bp"]
    assert cash.index.equals(pd.date_range(child.dates[0], child.dates[-1]))
    # On the zero-credit path the exact daily financing is assessed against prior closing cash.
    debit = (-cash.iloc[:-1]).clip(lower=0) * RATE
    np.testing.assert_allclose(debit.sum(), record["funding_bp"] * norm, atol=1e-8, rtol=0)
    # Earliest allowed deposit is after the Aug 2 accrual; an unrestricted positive claim
    # can eliminate all later borrowing. With a zero fraction there is no credit.
    min_funding = debit.loc[debit.index < GE_DATE].sum() if fraction else debit.sum()
    pnl = pd.concat([pd.Series({START: 0.0}), tape.pnl_bp])
    pre_action_min = pnl.loc[pnl.index < GE_DATE.date().isoformat()].min()
    min_upper = pre_action_min if fraction else pnl.min()
    # Simulate separate spendable cash directly; this checks the incremental balance recurrence and funding limits.
    for pay in cash.loc[GE_DATE:].index:
        for amount in (0.0, 1e2, 1e8):
            spendable = float(cash[pay]) + amount
            total = debit.loc[debit.index < pay].sum()
            for previous, reported in zip(cash.loc[pay:].iloc[:-1], cash.loc[pay:].iloc[1:]):
                ordinary_flows = reported - (previous - RATE * max(-previous, 0.0))
                charged = RATE * max(-spendable, 0.0)
                spendable += ordinary_flows - charged
                total += charged
            np.testing.assert_allclose(
                spendable - cash.iloc[-1], cash_gain(amount, pay, cash)[-1], atol=2e-7, rtol=0
            )
            assert min_funding - 1e-7 <= total <= debit.sum() + 1e-7
    return (
        dict(
            lots=int(lots[j]),
            ge_old_shares=old,
            ge_new_whole=whole,
            ge_fraction=fraction,
            aug2_order_filled=int(tape.at["2021-08-02", "action_name_fill"]),
            aug2_end_shares=int(tape.at["2021-08-02", "action_name_held"]),
            nominal_usd=record["nominal_usd"],
            usd_per_bp=norm,
            terminal_pnl_lower_bp=record["alt_pnl_bp"],
            terminal_pnl_lower_usd=record["alt_pnl_bp"] * norm,
            terminal_pnl_upper_bp=np.inf if fraction else record["alt_pnl_bp"],
            min_path_pnl_lower_bp=pnl.min(),
            min_path_pnl_lower_usd=pnl.min() * norm,
            min_path_pnl_upper_bp=min_upper,
            min_path_pnl_upper_usd=min_upper * norm,
            min_path_date_at_zero=pnl.idxmin(),
            zero_claim_closing_cash_usd=cash.iloc[-1],
            zero_claim_lowest_calendar_cash_usd=cash.min(),
            funding_lower_usd=min_funding,
            funding_upper_usd=debit.sum(),
            funding_lower_bp=min_funding / norm,
            funding_upper_bp=debit.sum() / norm,
            stock_tickets=record["tickets"],
            sum_other_cost_bp=record["commission_bp"] + record["equity_spread_bp"] + record["slippage_bp"],
        ),
        cash,
        tape,
    )


def annual_tail(loss, ceiling, positive_right):
    worst = loss.nlargest(2)
    lower = direct_es(np.r_[loss, min(loss) - 1.0]) if positive_right else direct_es(np.r_[loss, ceiling])
    upper = direct_es(np.r_[loss, ceiling])
    # A nonnegative claim maximizes loss at zero; unbounded appreciation can put the book below any tail.
    exact = ceiling <= worst.iloc[-1] or not positive_right
    if exact:
        np.testing.assert_allclose(lower, upper, atol=1e-10)
    return dict(
        worst_other_start=worst.index[0],
        worst_other_loss_bp=worst.iloc[0],
        second_other_start=worst.index[1],
        second_other_loss_bp=worst.iloc[1],
        ge_loss_upper_bp=ceiling,
        other_strictly_worse_even_at_zero=int((loss > ceiling).sum()),
        es95_lower_bp=lower,
        es95_upper_bp=upper,
        es95_exact=exact,
    )


def main():
    parent_status = (
        pd.read_csv(HERE / "us_long_2021_preclose_coverage.csv")
        .query("start==@START and names==100")
        .status.item()
    )
    z, b, missing = accepted_parent(START, parent_status)
    assert missing == {GE} and z.optionid[GE] == 141197694
    orders = ranking(z.names)
    weights = next(lots for key, lots, _ in sized(z, b) if key == "oi_10pct")
    orig = pd.read_csv(DATA / "us_nested_windows.csv.gz")
    roster = pd.read_csv(DATA / "us_nested_coverage.csv").query("start==@START")
    cells, absolute, annual, detail, pop, exposure = [], [], [], [], {}, {}
    for n in SIZES:
        idx = np.sort(orders[:n])
        child = subpanel(z, idx)
        assert GE in child.names
        child.block_unknown_capacity = not child.history_returns.notna().all().all()
        unit = 100 * child.stock_mid.iloc[0].to_numpy()
        for rule in RULES:
            group = dict(names=n, rule=rule)
            base = orig[(orig.names == n) & (orig.rule == rule)].set_index("start")
            assert len(base) == 24 and START not in base.index
            chosen = roster[(roster.names == n) & (roster.rule == rule)].iloc[0]
            size = weights[idx] if rule == "parent_lots" else lots_for(unit, b.prior_oi.iloc[idx], 0.1)[0]
            assert chosen.contract_sha256 == signature(size)
            assert chosen.membership_sha256 == signature([z.names[j] for j in orders[:n]])
            stats, balances, results = {}, {}, {}
            for method in METHODS:
                rec, cash, tape = account_data(child, size, method)
                stats[method], balances[method] = rec, cash
                absolute.append(group | dict(method=method) | rec)
                detail.extend(
                    (group | dict(method=method, date=day, **record))
                    for day, record in tape.drop(columns="method").to_dict("index").items()
                )
                loss = base.daily_loss_bp if method == "daily" else base.alt_loss_bp
                bounds = annual_tail(loss, -rec["terminal_pnl_lower_bp"], bool(rec["ge_fraction"]))
                mean_lower = (-loss.sum() + rec["terminal_pnl_lower_bp"]) / 25
                results[method] = bounds
                annual.append(
                    group
                    | dict(
                        method=method,
                        mean_pnl_lower_bp=mean_lower,
                        mean_pnl_upper_bp=np.inf if rec["ge_fraction"] else mean_lower,
                    )
                    | bounds
                )
            benchmark, alternative = stats["daily"], stats["band02"]
            normal = benchmark["usd_per_bp"]
            zero = alternative["terminal_pnl_lower_bp"] - benchmark["terminal_pnl_lower_bp"]
            terms = [
                (-1 / normal, benchmark["ge_fraction"], balances["daily"]),
                (1 / normal, alternative["ge_fraction"], balances["band02"]),
            ]
            low, high = nonnegative_price_bounds(terms)
            low, high = low + zero, high + zero
            equal = alternative["ge_fraction"] == benchmark["ge_fraction"]
            extra = {}
            if equal and alternative["ge_fraction"] > 0:
                expected = ge_interval(balances, "daily", "band02", normal, zero)
                np.testing.assert_allclose(
                    [low, high],
                    [expected["paired_all_credit_low_bp"], expected["paired_all_credit_high_bp"]],
                    atol=2e-8,
                    rtol=0,
                )
                limit = expected["first_zero_overnight_debt_credit_usd"]
                extra = dict(
                    first_zero_debt_total_payment_usd=limit,
                    first_zero_debt_per_full_share_usd=limit / alternative["ge_fraction"],
                )
            annual_low = (base.net_gain_bp.sum() + low) / 25
            annual_high = (base.net_gain_bp.sum() + high) / 25
            cell = (
                group
                | dict(
                    full_absolute_dates=24,
                    scheduled_dates=25,
                    both_fractions_equal=equal,
                    zero_claim_gain_bp=zero,
                    ge_paired_lower_bp=low,
                    ge_paired_upper_bp=high,
                    annual_paired_lower_bp=annual_low,
                    annual_paired_upper_bp=annual_high,
                    annual_delta_es_floor_bp=results["band02"]["es95_lower_bp"]
                    - results["daily"]["es95_upper_bp"],
                    annual_delta_es_ceiling_bp=results["band02"]["es95_upper_bp"]
                    - results["daily"]["es95_lower_bp"],
                    all_date_daily_tickets=(base.daily_tickets.sum() + benchmark["stock_tickets"]) / 25,
                    all_date_band_tickets=(base.band_tickets.sum() + alternative["stock_tickets"]) / 25,
                )
                | extra
            )
            cells.append(cell)
            pop[rule, n] = (base.net_gain_bp.sum() + zero) / 25
            exposure[rule, n] = terms
    out = pd.DataFrame(cells)
    contrasts = []
    for rule in RULES:
        for small, large in combinations(SIZES, 2):
            zero = pop[rule, large] - pop[rule, small]
            joint = exposure[rule, large] + [
                (-weight, f, balance) for weight, f, balance in exposure[rule, small]
            ]
            a, bound = nonnegative_price_bounds(joint)
            contrasts.append(
                dict(
                    rule=rule,
                    larger=large,
                    smaller=small,
                    dates=25,
                    paired_mean_difference_floor_bp=zero + a / 25,
                    paired_mean_difference_ceiling_bp=zero + bound / 25,
                )
            )
    p = out.query("names==100")
    published = (
        pd.read_csv(DATA / "us_band_recovery_2021_full_calendar.csv")
        .query("names==100 and method=='band02'")
        .iloc[0]
    )
    for row in p.itertuples():
        np.testing.assert_allclose(
            [row.annual_paired_lower_bp, row.annual_paired_upper_bp, row.annual_delta_es_floor_bp],
            [published.net_gain_floor_bp, published.net_gain_ceiling_bp, published.es_change_bp],
            atol=2e-8,
            rtol=0,
        )
    for tag, frame in (
        ("accounts", absolute),
        ("paired", out),
        ("annual", annual),
        ("contrasts", contrasts),
        ("tape", detail),
    ):
        df = pd.DataFrame(frame)
        if tag == "tape":
            df.to_csv(
                DATA / "us_nested_ge_tape.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
            )
        else:
            df.to_csv(DATA / f"us_nested_ge_{tag}.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    with patch("us_option_pilot.connect", side_effect=RuntimeError("No cached copy for this request")):
        main()
