"""Restore six whole-share entitlements; reconcile the original and physical ledgers."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import re

import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_forward_replay import event_schedule
from china_locked_actions import CalendarLots, ShareAccount
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_split_terms import check_contract
from china_stock_cost_forward import METHODS, history, select
from china_stock_subset import policy
from conditional_tail_policy import top_mean
from delta_bands import DATA
from horizon_band_china import bars_for_year
from size_execution import BP, FUNDS, account, compare


def terms(p, src):
    from china_independent_source import raw
    from china_independent_source_docs import prose

    rules = src["actions"].query("bonus>0")
    assert len(rules) and rules.symbol.is_unique
    scale = np.ones_like(p.raw_prices)
    for r in rules.itertuples():
        k = p.dates.get_loc(r.ex)
        assert r.record == p.dates[k - 1] and r.announcement < r.record
        assert r.bonus in (0.1, 0.2, 0.4)
        listing = raw("actions")
        listed = listing[
            listing.ts_code.eq(r.symbol + ".SZ")
            & listing.ex_date.eq(r.ex.strftime("%Y%m%d"))
        ]
        assert len(listed) == 1 and listed.iloc[0].div_listdate == r.ex.strftime(
            "%Y%m%d"
        )
        assert listed.iloc[0].imp_ann_date == r.announcement.strftime("%Y%m%d")
        text = prose(r.url)
        date = f"{r.ex.year}年{r.ex.month}月{r.ex.day}日"
        assert re.search(r"每10股转增" + str(round(10 * r.bonus)) + r"股", text)
        if r.symbol != "001301":
            assert re.search(date + r"直接[记计]入股东证券账户", text)
            assert re.search(
                r"(新增可流通股份上市日.{0,12}|起始交易日为.{0,3})" + date, text
            )
        else:
            followup = prose(
                "https://static.cninfo.com.cn/finalpage/2026-08-25/1225499871.PDF"
            )
            assert date + "除权除息日实施完毕" in followup
        scale[k:, p.members.index(r.symbol)] *= 1 + r.bonus
    return rules, scale


def physical_audit(p, src, taxes, scale, states, ledger, lots, dist, mask):
    dates = p.dates
    rules = src["actions"]
    n = len(p.members)
    unit = p.raw_prices[0] / CAPITAL
    symbols = p.members + FUNDS
    physical = np.rint(states[0][0] / unit).astype(int)
    cash = states[0][1]
    outstanding = defaultdict(float)
    locked = np.zeros_like(physical)
    checks = []
    accounting = []
    costs = dict(commission=0.0, spread=0.0, impact=0.0, stamp_tax=0.0, funding=0.0)
    gain_ledger = 0.0
    for k, day in enumerate(dates[1:], 1):
        prior = physical.copy()
        current = rules[rules.ex == day]
        cash_earned = 0.0
        for r in current.itertuples():
            j = symbols.index(r.symbol)
            earned = prior[j] * r.cash / CAPITAL
            outstanding[r.pay] += earned
            cash_earned += earned
            if r.bonus:
                numerator = prior[j] * round(r.bonus * 10)
                assert prior[j] % 100 == 0 and numerator % 10 == 0
                extra = numerator // 10
                physical[j] += extra
                locked[j] += extra
                checks.append(
                    dict(
                        asset=r.symbol,
                        ex=str(day.date()),
                        record_shares=prior[j],
                        extra=extra,
                    )
                )
        last = dates[k - 1]
        funding = 0.0
        for pay in sorted({d for d in outstanding if d <= day} | {day}):
            charge = max(-cash, 0.0) * 0.03 * (pay - last).days / 365
            cash += outstanding.pop(pay, 0.0) - charge
            funding += charge
            last = pay
        # Recover physical target shares from the adjusted strike and contract count.
        ratio = scale[k, :n]
        raw_pre = p.preclose_prices[k, :n] * p.raw_prices[0, :n] / ratio
        sig = p.sigma[:n] * np.sqrt(p.expiry_days - (k - 30 / 240))
        delta = ndtr(np.log(raw_pre / (p.raw_prices[0, :n] / ratio)) / sig + 0.5 * sig)
        contracts = CAPITAL / (n * p.raw_prices[0, :n]) * ratio
        want = contracts * delta - physical[:n]
        if mask is not None and k != 10:
            want = np.where(mask & (abs(want) <= 0.02 * contracts), 0.0, want)
        cap = 0.01 * p.adv[k - 1, :n] / raw_pre
        cap = np.where(p.preclose_tradable[k, :n], cap, 0.0)
        req = np.sign(want) * np.floor(np.minimum(abs(want), cap) / 100 + 0.5)
        limit = np.floor(cap / 100)
        submitted = (
            np.clip(req, -np.minimum(physical[:n] // 100, limit), limit) * 100
        ).astype(int)
        np.testing.assert_array_equal(submitted, lots.submitted[-1][k - 1][:n])
        constrained = physical[:n] - locked[:n] + np.minimum(submitted, 0)
        # Stress the availability of all six newly received positions.
        free = constrained[locked[:n] > 0]
        # The verified listing date controls availability when the hypothetical
        # lock to the end of the book would constrain a submitted order.
        q = np.where(
            ((submitted > 0) & ~p.buy[k, :n]) | ((submitted < 0) & ~p.sell[k, :n]),
            0,
            submitted,
        )
        trades = np.r_[q, 0, 0]
        np.testing.assert_array_equal(trades, lots.history[-1][k - 1])
        assert not (physical + trades < 0).any()
        signed = trades * p.raw_prices[k] / CAPITAL
        value = abs(signed)
        ticket_lots = lots.lots[k].ticket_lots[k]
        full, rest = np.divmod(abs(trades) // 100, ticket_lots)
        std = 100 * p.raw_prices[k] / CAPITAL * lots.lots[k].rate
        commission = (
            full * np.maximum(5 / CAPITAL, ticket_lots * std)
            + (rest > 0) * np.maximum(5 / CAPITAL, rest * std)
        ).sum()
        fees = dict(
            commission=commission,
            spread=value @ np.r_[np.full(n, 0.0004), 0.00005, 0.00005],
            stamp_tax=taxes[k] * np.maximum(-signed[:n], 0).sum(),
            impact=(
                value * 0.2 * p.sigma * np.sqrt(value * CAPITAL / p.adv[k - 1])
            ).sum(),
            funding=funding,
        )
        cash -= signed.sum() + sum(fees.values()) - funding
        for field, amount in fees.items():
            costs[field] += amount
        gain_ledger += (
            physical @ p.raw_prices[k] - prior @ p.raw_prices[k - 1]
        ) / CAPITAL + cash_earned
        gain_ledger += (
            p.option_value(p.prices[k - 1, :n], k - 1)
            - p.option_value(p.prices[k, :n], k)
            - sum(fees.values())
        )
        physical += trades
        held, book_cash = states[k]
        np.testing.assert_allclose(held, physical * unit / scale[k], rtol=0, atol=2e-13)
        np.testing.assert_allclose(cash, book_cash, rtol=0, atol=2e-13)
        wealth = (
            cash
            + sum(outstanding.values())
            + physical @ p.raw_prices[k] / CAPITAL
            - p.option_value(p.prices[k, :n], k)
        )
        np.testing.assert_allclose(wealth, gain_ledger, rtol=0, atol=2e-13)
        accounting.append(
            dict(
                k=k,
                day=str(day.date()),
                physical_wealth_bp=wealth * BP,
                min_free_shares_after_submitted_sell=free.min() if len(free) else None,
                any_new_award_needed=bool((free < 0).any()),
                receivable_bp=sum(outstanding.values()) * BP,
            )
        )
    np.testing.assert_allclose(wealth, ledger["net"], rtol=0, atol=2e-13)
    np.testing.assert_allclose(
        list(costs.values()), [ledger[k] for k in costs], rtol=0, atol=2e-13
    )
    assert [(r["record_shares"], r["credited"]) for r in dist.registry] == [
        (r["record_shares"], r["extra"])
        for r in sorted(checks, key=lambda x: (x["ex"], symbols.index(x["asset"])))
    ]
    return checks, accounting


def score():
    from china_independent_source import CALENDAR, load

    source_coverage = pd.read_csv(
        DATA / "china_stock_cost_forward_coverage.csv"
    ).set_index("signal")
    bars = bars_for_year(2026)
    windows, actions, days = [], [], []
    for start in CALENDAR[:-1]:
        if source_coverage.loc[str(start.date()), "status"] == "verified":
            continue
        e, c, p, src = load(start, share_delivery_ledger=True)
        assert e["status"] == "share_delivery_ledger_required"
        _, scale = terms(p, src)
        diag, masks, _ = select(p, src, history(p, src, bars))

        def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
            path.preclose_prices = path.preclose_prices * scale
            path.prices = path.raw_prices * scale / path.raw_prices[0]
            check_contract(path, scale)
            schedule = event_schedule(path, src["events"])
            setup = (
                path,
                CAPITAL,
                1,
                np.zeros((2, len(path.members))),
                "lag_limits_long",
            )
            base = None
            for method in ("daily", *METHODS):
                lots = CalendarLots(path, scale)
                dist = ShareAccount(path, schedule, scale, "exact", False, [])
                mask = masks.get(method)
                choose = (
                    None
                    if mask is None
                    else policy(mask, np.full(len(mask), 1 / len(mask)))
                )
                states = []
                ledger = account(
                    *setup,
                    execution=lots,
                    distribution_account=dist,
                    sell_tax=taxes,
                    joint_policy=choose,
                    state_history=states,
                )
                cash, tape = physical_audit(
                    path, src, taxes, scale, states, ledger, lots, dist, mask
                )
                meta = dict(signal=e["signal"], terminal=e["terminal"], method=method)
                actions.extend(meta | row for row in cash)
                days.extend(meta | row for row in tape)
                if base is None:
                    base = ledger
                windows.append(
                    meta
                    | compare(base, ledger)
                    | dict(
                        reason=diag["reason"],
                        paths=diag["paths"],
                        selected_names=0 if mask is None else mask.sum(),
                        mask_fingerprint=sha256(
                            (
                                np.zeros(len(path.members), bool)
                                if mask is None
                                else mask
                            ).tobytes()
                        ).hexdigest()[:16],
                        shares_distributions=len(cash),
                    )
                )

        intraday_window(e, c, p, src, last_trade=True, evaluator=evaluate)
    assert len(windows) == 20 and len(days) == 200 and len(actions) == 30
    for name, data in (("windows", windows), ("credits", actions), ("days", days)):
        pd.DataFrame(data).to_csv(
            DATA / f"china_stock_cost_deliveries_{name}.csv",
            index=False,
            float_format="%.12g",
        )


def results():
    older = pd.read_csv(DATA / "china_stock_cost_forward_windows.csv").assign(
        scope="ordinary"
    )
    new = pd.read_csv(DATA / "china_stock_cost_deliveries_windows.csv").assign(
        scope="share_delivery"
    )
    w = pd.concat([older, new], ignore_index=True)
    assert len(w) == 60 and not w.duplicated(["signal", "method"]).any()
    rows = []
    for label, g in (("complete", w), ("share_delivery", new), ("ordinary", older)):
        for name, a in g.groupby("method"):
            daily, alt = top_mean(a[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            rows.append(
                dict(
                    scope=label,
                    method=name,
                    windows=len(a),
                    scheduled=12,
                    forecast_books=a.reason.eq("forecast").sum(),
                    net_gain_bp=a.net_gain_bp.mean(),
                    cost_saved_bp=a.cost_saved_bp.mean(),
                    holding_gain_bp=-a.D_bp.mean(),
                    fills_saved=(a.daily_fills - a.alt_fills).mean(),
                    daily_es_bp=daily,
                    candidate_es_bp=alt,
                    es_change_bp=alt - daily,
                    daily_worst_date=a.loc[a.daily_loss_bp.idxmax(), "signal"],
                    candidate_worst_date=a.loc[a.alt_loss_bp.idxmax(), "signal"],
                )
            )
    pd.DataFrame(rows).to_csv(
        DATA / "china_stock_cost_deliveries_summary.csv",
        index=False,
        float_format="%.12g",
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["score", "summary"])
    if parser.parse_args().action == "score":
        score()
    results()
