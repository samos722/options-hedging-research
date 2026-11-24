"""Reprice the fixed historical stock hedge fills at quotes and daily closing-price proxies."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_band import decide
from us_bands.us_band_confirm import METHODS, YEARS
from us_joint_hedge import commission
from us_joint_run import Account, replay
from us_tail_fee import TicketMarket, impact

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
PRICES = ("Q", "P", "C")
CASES = [(p, v, False) for p in PRICES for v in LEVELS] + [
    (p, 1.0, True) for p in PRICES
]
PARTS = ("commission", "spread", "slippage", "impact", "funding")


def reprice(m, trace):
    ref = Account(m)
    n = m.n
    assert m.existing_mark and not ref.held[n:].any()
    shares = np.tile(ref.held[:n], (2, 1))
    close = m.stock_close
    mid = m.mid[:, :n]
    assert np.isfinite(close).all() and (close > 0).all()
    quoted = np.array([p == "Q" for p, _, _ in CASES])
    revalue = np.array([p == "C" for p, _, _ in CASES])
    levels = np.array([v for _, v, _ in CASES])
    no_min = np.array([free for _, _, free in CASES])
    held_cash = np.full((2, len(CASES)), ref.cash)
    fees = {c: np.zeros_like(held_cash) for c in PARTS}
    basis = np.zeros_like(held_cash)
    pre_interest = []
    gain = np.zeros(2)
    pending = dict(ref.payments)
    recv = np.full(2, ref.receivable)
    orders = {(k, name): q for k, name, q in trace}
    a = 100 * m.contracts[0] @ m.option_mid[0]
    distinct = np.zeros(2, int)
    value = np.zeros(2)
    outside = 0
    for k, day in enumerate(m.dates[1:], 1):
        split = m.splits[k, :n]
        shares *= split
        gain += shares @ (mid[k] - mid[k - 1] / split)
        for d in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), day):
            pre_interest.append(held_cash.copy())
            interest = np.maximum(-held_cash, 0) * m.costs.annual_funding / 365
            fees["funding"] += interest
            held_cash -= interest
            if d == day:
                for j, pay, amount in m.events.get(d, []):
                    if j < n:
                        earned = shares[:, j] * amount
                        gain += earned
                        recv += earned
                        pending[pay] = pending.get(pay, 0.0) + earned
            payment = np.broadcast_to(pending.pop(d, 0.0), (2,))
            recv -= payment
            held_cash += payment[:, None]
        requested = np.stack([orders[k, name] for name in METHODS])
        assert not requested[:, n:].any()
        q = requested[:, :n] * m.tradeable[k, :n]
        mkt = np.where(quoted[:, None], mid[k], close[k])
        price_effect = (q @ (close[k] - mid[k]))[:, None] * (~quoted)
        basis -= price_effect
        trx = q @ mkt.T
        full_comm = commission(q, m.costs)
        raw_fees = dict(
            commission=np.where(
                no_min, m.costs.per_share * abs(q).sum(1)[:, None], full_comm[:, None]
            ),
            spread=(abs(q) @ ((m.ask[k, :n] - m.bid[k, :n]) / 2))[:, None] * quoted,
            slippage=abs(q) @ mkt.T * m.costs.slippage_rate,
            impact=impact(
                q[:, None, :], mkt, m.sigma[k, :n], m.adv[k - 1, :n], m.eta
            ).sum(axis=-1),
        )
        for key, amount in raw_fees.items():
            charged = amount * levels
            fees[key] += charged
            held_cash -= charged
        held_cash -= trx
        shares += q
        distinct += np.count_nonzero(q, axis=1)
        value += abs(q) @ mid[k]
        outside += (
            (close[k] < m.bid[k, :n] - 1e-8) | (close[k] > m.ask[k, :n] + 1e-8)
        )[m.tradeable[k, :n]].sum()
    price_benchmark = (
        shares @ (close[-1] - mid[-1]) - ref.held[:n] @ (close[0] - mid[0])
    )[:, None] * revalue
    total_fee = sum(fees.values())
    liability = 100 * m.contracts[-1] @ m.option_mid[-1]
    pnl = (
        held_cash
        + (recv + shares @ mid[-1] - liability - ref.origin)[:, None]
        + price_benchmark
    )
    np.testing.assert_allclose(
        pnl,
        (gain + a - liability)[:, None] + basis + price_benchmark - total_fee,
        rtol=0,
        atol=1e-7,
    )
    cross = {}
    balances = np.stack(pre_interest)
    for p in PRICES:
        lo, hi = [CASES.index((p, level, False)) for level in (0.0, 1.0)]
        cross[p] = int(
            ((balances[:, :, lo] > 0) & (balances[:, :, hi] < 0)).sum()
            + ((balances[:, :, lo] < 0) & (balances[:, :, hi] > 0)).sum()
        )
        if not cross[p]:
            for level in LEVELS:
                np.testing.assert_allclose(
                    pnl[:, CASES.index((p, level, False))],
                    (1 - level) * pnl[:, lo] + level * pnl[:, hi],
                    atol=1e-7,
                    rtol=0,
                )
    bp = 10000 / m.net_notional
    rows = []
    for j, (p, level, free) in enumerate(CASES):
        row = dict(
            price=p,
            scale=level,
            no_floor=free,
            daily_pnl_bp=pnl[0, j] * bp,
            alt_pnl_bp=pnl[1, j] * bp,
            net_gain_bp=(pnl[1, j] - pnl[0, j]) * bp,
            cost_saved_bp=(total_fee[0, j] - total_fee[1, j]) * bp,
            close_fill_difference_bp=(basis[1, j] - basis[0, j]) * bp,
            mark_difference_bp=(price_benchmark[1, j] - price_benchmark[0, j]) * bp,
            holding_gain_bp=(gain[1] - gain[0]) * bp,
            daily_fills=distinct[0],
            alt_fills=distinct[1],
            nominal_usd=m.net_notional,
            daily_turnover_bp=value[0] * bp,
            band_turnover_bp=value[1] * bp,
            financing_segment_crossings=cross[p],
            outside_close_cells=outside,
            tradeable_stock_days=int(m.tradeable[1:, :n].sum()),
        )
        row.update({c + "_saved_bp": (v[0, j] - v[1, j]) * bp for c, v in fees.items()})
        np.testing.assert_allclose(
            row["net_gain_bp"],
            sum(
                row[k]
                for k in [
                    "cost_saved_bp",
                    "close_fill_difference_bp",
                    "mark_difference_bp",
                    "holding_gain_bp",
                ]
            ),
            atol=5e-8,
            rtol=0,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    from us_market_data.us_earlier_source import stream

    all_rows = []
    for year in YEARS:
        primary = (
            pd.read_csv(DATA / f"us_band_confirm_{year}_windows.csv")
            .query("method == 'band02'")
            .set_index("start")
        )
        prices = pd.read_csv(DATA / f"us_band_confirm_{year}_repriced.csv")
        prices = prices[
            prices.method.eq("band02")
            & np.isclose(prices.eta, 0.2)
            & prices.minimum.eq(0)
        ].set_index("start")
        with patch(
            "us_option_pilot.connect",
            side_effect=AssertionError("cache-only execution study"),
        ):
            for start, _, z, lots, meta in stream(year):
                if meta["status"] != "complete":
                    continue
                z.block_unknown_capacity = True
                m = TicketMarket(z, lots)
                _, _, trace = replay(
                    m,
                    "preclose",
                    debug=True,
                    fallback=True,
                    method_budgets=dict.fromkeys(METHODS, 0),
                    session_rules={"band02": partial(decide, width=0.02)},
                )
                out = reprice(m, trace)
                fields = ["daily_pnl_bp", "alt_pnl_bp", "net_gain_bp", "cost_saved_bp"]
                for free, ref in [(False, primary), (True, prices)]:
                    row = out[
                        out.price.eq("Q") & out.scale.eq(1) & out.no_floor.eq(free)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        row[fields].to_numpy(float),
                        ref.loc[start, fields].to_numpy(float),
                        rtol=0,
                        atol=5e-8,
                    )
                np.testing.assert_allclose(
                    z.om_stock_close.to_numpy(),
                    z.stock_close.to_numpy(),
                    rtol=0,
                    atol=0.010001,
                )
                all_rows.append(out.assign(signal=start, year=year))
    full = pd.concat(all_rows, ignore_index=True)
    if (
        len(full) != 69 * len(CASES)
        or full.duplicated(["signal", "price", "scale", "no_floor"]).any()
    ):
        raise ValueError("expected all frozen 69 books for each execution assumption")
    full.to_csv(
        DATA / "us_center_execution_windows.csv.gz",
        index=False,
        float_format="%.14g",
        compression={"method": "gzip", "mtime": 0},
    )
    print("Reconciled 69 fixed books and their baseline and zero-minimum cash ledgers.")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=["score", "summary"])
    if p.parse_args().action == "score":
        run()
    else:
        from us_bands.us_center_execution_bounds import summarize

        summarize()
