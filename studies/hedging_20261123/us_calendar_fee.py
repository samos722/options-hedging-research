"""Reprice stock hedges at any nonnegative per-share fee and ticket minimum, including daily interest."""

from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_band import decide
from us_fixed_book import endpoint_valuations, read_bundle
from us_joint_hedge import BP
from us_joint_run import Account, replay
from us_risk.us_renewal import YEARS, source
from us_tail_fee import StockExecutionMarket

METHODS = ("daily", "band02")
GRID = [(0.0, 0.0)] + [(0.005, k / 200) for k in range(71)]


def replay_two(m):
    return replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(METHODS, 0),
        session_rules={"band02": partial(decide, width=0.02)},
    )


def fee_curve(m, schedules):
    params = np.asarray(schedules, dtype=float)
    if (
        params.ndim != 2
        or params.shape[1] != 2
        or not len(params)
        or not np.isfinite(params).all()
        or (params < 0).any()
    ):
        raise ValueError("supply finite nonnegative (per-share, minimum) pairs")
    unit, floor = params.T
    # The two stock rules depend on inventory and quotes only. All prices and fills are shared across fee schedules.
    zero = copy(m)
    zero.costs = replace(m.costs, per_share=0.0, minimum=0.0)
    w, _, trace = replay_two(zero)
    lookup = {(k, method): order for k, method, order in trace}
    shift = endpoint_valuations(zero, w).query("convention=='both_ask'").common_shift_bp
    assert shift.nunique() == 1
    result = pd.DataFrame(dict(per_share=unit, minimum=floor, shift_bp=shift.iloc[0]))
    rate = m.costs.annual_funding / 365
    for method in METHODS:
        account = Account(zero)
        extra_funding = np.zeros(len(params))
        extra_commission = np.zeros(len(params))
        min_debt = np.inf
        for k, day in enumerate(m.dates[1:], 1):
            account.held *= m.splits[k]
            cash0 = account.cash
            for d in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), day):
                min_debt = min(min_debt, -cash0)
                loss = extra_commission + extra_funding
                # Interest is charged before payments each day. Equal dividends cancel in the difference.
                # When cash0<=0 all schedules borrow and the difference has a simpler exact form.
                debt_diff = loss if cash0 <= 0 else np.maximum(loss - cash0, 0.0)
                extra_funding += rate * debt_diff
                cash0 -= rate * max(-cash0, 0.0)
                cash0 += account.payments.get(d, 0.0)
            order = lookup[k, method]
            qty = np.abs(order[m.tradeable[k] & (order != 0)])
            extra_commission += np.maximum(unit[:, None] * qty, floor[:, None]).sum(
                axis=1
            )
            account.record(zero, k, order)
        scale = BP / m.net_notional
        score = w.loc[w.method.eq(method)].iloc[0]
        np.testing.assert_allclose(
            account.pnl * scale, score.alt_pnl_bp, rtol=0, atol=1e-8
        )
        label = "daily" if method == "daily" else "alt"
        result[f"{label}_loss_bp"] = (
            -score.alt_pnl_bp + (extra_commission + extra_funding) * scale
        )
        result[f"{label}_commission_bp"] = (
            score.commission_bp + extra_commission * scale
        )
        result[f"{label}_funding_bp"] = score.funding_bp + extra_funding * scale
        result[f"{label}_min_zero_fee_debt_pct"] = 100 * min_debt / m.net_notional
        if method == "band02":
            result["holding_bp"] = score.gross_holding_gain_bp
            result["tickets_saved"] = score.daily_tickets - score.tickets
            for key in ("equity_spread", "impact", "slippage", "option_spread"):
                result[f"{key}_saved_bp"] = score[f"{key}_saved_bp"]
    for key in ("commission", "funding"):
        result[f"{key}_saved_bp"] = result[f"daily_{key}_bp"] - result[f"alt_{key}_bp"]
    result["cost_saved_bp"] = result.filter(regex="_saved_bp$").sum(axis=1)
    result["net_gain_bp"] = result.daily_loss_bp - result.alt_loss_bp
    np.testing.assert_allclose(
        result.net_gain_bp, result.holding_bp + result.cost_saved_bp, atol=2e-7, rtol=0
    )
    return result


def endpoint_fee_curve(m, schedules):
    """Keep stock/cash and the fixed option liability as distinct components of wealth."""
    if not m.existing_mark:
        raise ValueError("endpoint separation requires a fixed existing book")
    b, a = m.option_bid[[0, -1]], m.option_ask[[0, -1]]
    if not (
        np.isfinite(b).all()
        and np.isfinite(a).all()
        and (b >= 0).all()
        and (a >= b).all()
    ):
        raise ValueError(
            "opening and terminal stock-option liabilities require valid two-sided prices"
        )
    # Strip the option position from the ledger used only to value the hedge; keep actual initial cash and holdings.
    initial = Account(m)
    hedge = copy(m)
    hedge.opening = SimpleNamespace(
        shares=initial.held, cash=initial.cash, payments=list(initial.payments.items())
    )
    hedge.option_bid = np.zeros_like(m.option_bid)
    hedge.option_ask = np.zeros_like(m.option_ask)
    hedge.option_mid = np.zeros_like(m.option_mid)
    f = fee_curve(hedge, schedules)
    scale = 100 * BP / m.net_notional
    contracts = m.contracts[[0, -1]]
    mid_liability = scale * (contracts * (a + b) / 2).sum(axis=1)
    crossing_spread = scale * (contracts * (a - b) / 2).sum(axis=1)
    for key in ["daily_loss_bp", "alt_loss_bp"]:
        f[key] += mid_liability[1] - mid_liability[0]
    f["shift_bp"] = crossing_spread[1] - crossing_spread[0]
    return f


def check_direct(m, frame, unit, floor):
    altered = copy(m)
    altered.costs = replace(m.costs, per_share=unit, minimum=floor)
    a = replay_two(altered)[0].query("method=='band02'").iloc[0]
    r = frame[frame.per_share.eq(unit) & frame.minimum.eq(floor)].iloc[0]
    np.testing.assert_allclose(
        [
            r.daily_loss_bp,
            r.alt_loss_bp,
            r.commission_saved_bp,
            r.funding_saved_bp,
            r.tickets_saved,
        ],
        [
            -a.daily_pnl_bp,
            -a.alt_pnl_bp,
            a.commission_saved_bp,
            a.funding_saved_bp,
            a.daily_tickets - a.tickets,
        ],
        atol=2e-7,
        rtol=0,
    )


def save(frame, name):
    path = DATA / f"us_calendar_fee_{name}.csv.gz"
    frame.to_csv(
        path,
        index=False,
        float_format="%.13g",
        compression={"method": "gzip", "mtime": 0},
    )
    return path


def run_year(year):
    signed = (
        pd.read_csv(DATA / f"us_paired_tv_{year}_windows.csv")
        .query("method=='band02'")
        .set_index(["start", "names"])
    )
    rows = []
    checked = set()
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("signed local data required"),
    ):
        for meta, z, lots in source(year):
            if meta["status"] != "complete":
                continue
            z.block_unknown_capacity = True
            m = StockExecutionMarket(z, lots)
            f = fee_curve(m, GRID)
            book = signed.loc[(str(meta["start"]), meta["names"])]
            v = f.iloc[-1]
            np.testing.assert_allclose(
                [
                    v.daily_loss_bp,
                    v.alt_loss_bp,
                    v.net_gain_bp,
                    v.cost_saved_bp,
                    v.shift_bp,
                ],
                [
                    -book.daily_pnl_bp,
                    -book.alt_pnl_bp,
                    book.net_gain_bp,
                    book.cost_saved_bp,
                    book.both_ask_shift_bp,
                ],
                atol=2e-7,
                rtol=0,
            )
            if meta["names"] not in checked:
                for fee in ((0.005, 0.135), (0.005, 0.25), (0.0, 0.0)):
                    check_direct(m, f, *fee)
                checked.add(meta["names"])
            rows.append(
                f.assign(year=year, signal=str(meta["start"]), names=meta["names"])
            )
    result = pd.concat(rows, ignore_index=True)
    assert len(result) == len(GRID) * len(signed)
    save(result, str(year))
    print(
        f"{year}: {len(signed)} books, {len(result)} fee accounts compared with daily."
    )


def recovered():
    from us_calendar.us_calendar_source_recovery import DATES, source_book

    rows = []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("signed local recoveries only"),
    ):
        for start, sizes in DATES.items():
            for n in sizes:
                z, lots, meta, _ = source_book(start, n)
                assert meta["status"] == "complete"
                z.block_unknown_capacity = True
                m = StockExecutionMarket(z, lots)
                frame = fee_curve(m, GRID)
                check_direct(m, frame, 0.005, 0.35)
                rows.append(frame.assign(year=2025, signal=start, names=n))
    save(pd.concat(rows, ignore_index=True), "recovered")


def identified():
    from us_calendar.us_calendar_source_terms import TERMS, ENDPOINT, load_special, load_endpoint
    from us_calendar.us_calendar_source_endpoint import endpoint_book

    frames = []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("certified local inputs only"),
    ):
        for start, sizes in (TERMS | ENDPOINT).items():
            for n in sizes:
                loader = load_special if start in TERMS else load_endpoint
                z, lots, meta, _ = loader(start, n)
                assert meta["status"] in ("complete", "identified_terminal")
                z.block_unknown_capacity = True
                m = StockExecutionMarket(z, lots)
                f = endpoint_fee_curve(m, GRID)
                # This second implementation computes dollar cash and both endpoint option liabilities without any intermediate option mark.
                for unit, floor in [(0.0, 0.0), (0.005, 0.135), (0.005, 0.35)]:
                    v = f[f.per_share.eq(unit) & f.minimum.eq(floor)].iloc[0]
                    direct = endpoint_book(
                        z, lots, costs=replace(m.costs, per_share=unit, minimum=floor)
                    )
                    real = direct[direct.method.eq("band02")].iloc[0]
                    np.testing.assert_allclose(
                        [
                            v.daily_loss_bp,
                            v.alt_loss_bp,
                            v.net_gain_bp,
                            v.cost_saved_bp,
                            v.holding_bp,
                            v.shift_bp,
                        ],
                        [
                            -real.daily_pnl_bp,
                            -real.alt_pnl_bp,
                            real.net_gain_bp,
                            real.cost_saved_bp,
                            real.gross_holding_gain_bp,
                            real.both_ask_shift_bp,
                        ],
                        atol=2e-7,
                        rtol=0,
                    )
                frames.append(f.assign(year=int(start[:4]), signal=start, names=n))
        from us_calendar_source_nyse import check, START

        z, lots, receipts = check()
        assert receipts.accepted.all() and lots is not None
        z.block_unknown_capacity = True
        m = StockExecutionMarket(z, lots)
        f = fee_curve(m, GRID)
        check_direct(m, f, 0.005, 0.35)
        fr = replay_two(m)[0].query("method=='band02'").copy()
        fr["both_ask_shift_bp"] = (
            endpoint_valuations(m, fr)
            .query("convention=='both_ask'")
            .common_shift_bp.item()
        )
        fr.assign(start=START, names=100).to_csv(
            DATA.parent / "us_calendar_source_nyse_window.csv",
            index=False,
            float_format="%.12g",
        )
        frames.append(f.assign(year=2019, signal=START, names=100))
    save(pd.concat(frames, ignore_index=True), "identified")


def customer(folder, unit, floor):
    raw, z, _, config, _ = read_bundle(folder, center_band=True)
    m = StockExecutionMarket(
        z,
        raw.contracts[0],
        eta=float(config.get("impact_coefficient", 0.2)),
        costs=raw.costs,
        opening=raw.opening,
        max_adv_fraction=raw.max_adv_fraction,
    )
    f = fee_curve(m, [(unit, floor)])
    check_direct(m, f, unit, floor)
    return f


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("recovered")
    sub.add_parser("identified")
    sc = sub.add_parser("replay")
    sc.add_argument("year", type=int, choices=YEARS)
    ck = sub.add_parser("book")
    ck.add_argument("folder", type=Path)
    ck.add_argument("--per-share", type=float, required=True)
    ck.add_argument("--minimum", type=float, required=True)
    args = ap.parse_args()
    if args.action == "identified":
        identified()
    elif args.action == "recovered":
        recovered()
    elif args.action == "replay":
        run_year(args.year)
    else:
        print(customer(args.folder, args.per_share, args.minimum).to_csv(index=False))
