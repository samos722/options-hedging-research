"""Replay a declared KMR stock entitlement separately from inventory, debt and cash."""

from collections import defaultdict
from unittest.mock import patch

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_band import band_trade
from us_bands.us_band_confirm import METHODS, YEARS
from us_joint_run import Account
from us_tail_fee import TicketMarket


def score():
    from us_bands.us_complex_delivery_source import load_kmr

    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("KMR requires audited local sources"),
    ):
        z, lots, r = load_kmr()
    if (
        r["other_issue_counts"]
        or not r["original_series_unchanged"]
        or not r["stock_mark_ok"].all()
        or not r["option_mark_ok"].all()
    ):
        raise ValueError("unresolved KMR account terms")
    z.block_unknown_capacity = True
    m = TicketMarket(z, lots)
    pos = r["column"]
    assert m.dates[0] < r["ex"] <= m.dates[-1] < r["pay"]
    assert all(j != pos for j, _, _ in m.events.get(r["ex"], []))
    rows, journal = [], []
    for convention in ("economic_delta", "tradable_inventory"):
        ledgers = {}
        for method in METHODS:
            b = Account(m)
            outstanding = 0.0
            cash = b.cash
            claims = defaultdict(float, b.payments)
            initial_liability = 100 * m.contracts[0] @ m.option_mid[0]
            equity_gain = 0.0
            kmr_gain = 0.0
            for k, date in enumerate(m.dates[1:], 1):
                b.held *= m.splits[k]
                previous = outstanding
                if date == r["ex"]:
                    assert b.held[pos] == (576 if method == "daily" else 584)
                    outstanding = float(r["entitlement"](int(b.held[pos])))
                exposure = outstanding if convention == "economic_delta" else 0.0
                _, target, cap, _, live = m.context(k, "preclose")
                sig = m.signals["preclose" if live else "prior"][k]
                shares = 100 * m.contracts[k]
                target[pos] = np.floor(shares[pos] * sig[pos] - exposure + 0.5)
                order = np.clip(
                    np.r_[target, 0.0, 0.0] - b.held, -np.minimum(cap, b.held), cap
                )
                if method == "band02" and k < len(m.dates) - 1:
                    economic = b.held[: m.n].copy()
                    economic[pos] += exposure
                    order[: m.n] = band_trade(sig, shares, economic, order[: m.n], 0.02)
                held_before = b.held.copy()
                filled = order * m.tradeable[k]
                for d in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), date):
                    cash -= max(-cash, 0) * m.costs.annual_funding / 365
                    if d == date:
                        for i, pay, rate in m.events.get(d, []):
                            claims[pay] += held_before[i] * rate
                            equity_gain += held_before[i] * rate
                    cash += claims.pop(d, 0.0)
                fees = np.maximum(
                    m.costs.minimum * (filled != 0), m.costs.per_share * abs(filled)
                ).sum()
                cash -= (
                    filled @ np.where(filled > 0, m.ask[k], m.bid[k])
                    + fees
                    + abs(filled) @ m.mid[k] * m.costs.slippage_rate
                    + m.fill_impact(k, filled)
                )
                equity_gain += held_before @ (m.mid[k] - m.mid[k - 1] / m.splits[k])
                kmr_gain += (
                    previous * (m.mid[k, pos] - m.mid[k - 1, pos])
                    + (outstanding - previous) * m.mid[k, pos]
                )
                b.record(m, k, order)
                receipt = outstanding * m.mid[k, pos]
                wealth = b.pnl + receipt
                independent = (
                    cash
                    + sum(claims.values())
                    + (held_before + filled) @ m.mid[k]
                    + receipt
                    - 100 * m.contracts[k] @ m.option_mid[k]
                    - b.origin
                )
                by_gains = (
                    equity_gain
                    + initial_liability
                    - 100 * m.contracts[k] @ m.option_mid[k]
                    + kmr_gain
                    - sum(b.cost.values())
                )
                np.testing.assert_allclose(
                    [independent, by_gains, cash, kmr_gain],
                    [wealth, wealth, b.cash, receipt],
                    atol=2e-7,
                    rtol=0,
                )
                journal.append(
                    dict(
                        convention=convention,
                        method=method,
                        date=date.date(),
                        cash_usd=cash,
                        share_receivable_units=outstanding,
                        stock_shares_before=held_before[pos],
                        stock_shares_after=b.held[pos],
                        kmr_order=order[pos],
                        kmr_filled=filled[pos],
                        wealth_bp=wealth * 10000 / m.net_notional,
                    )
                )
            ledgers[method] = (b, receipt)
        base, r0 = ledgers["daily"]
        alt, r1 = ledgers["band02"]
        mult = 10000 / m.net_notional
        for haircut in (0.0, 0.01):
            bl = -(base.pnl + (1 - haircut) * r0) * mult
            al = -(alt.pnl + (1 - haircut) * r1) * mult
            saved = sum(base.cost[c] - alt.cost[c] for c in base.cost) * mult
            holding = (alt.gross - base.gross + (r1 - r0) * (1 - haircut)) * mult
            np.testing.assert_allclose(bl - al, saved + holding, atol=1e-8)
            rows.append(
                dict(
                    signal=r["start"],
                    year=2013,
                    convention=convention,
                    haircut=haircut,
                    daily_loss_bp=bl,
                    alt_loss_bp=al,
                    net_gain_bp=bl - al,
                    cost_saved_bp=saved,
                    holding_gain_bp=holding,
                    daily_fills=base.tickets,
                    alt_fills=alt.tickets,
                    source_sha256=r["source_sha256"],
                )
            )
    pd.DataFrame(rows).to_csv(
        DATA / "us_kmr_recovery_window.csv", index=False, float_format="%.14g"
    )
    pd.DataFrame(journal).to_csv(
        DATA / "us_kmr_recovery_sessions.csv", index=False, float_format="%.14g"
    )


def summarize():
    c = pd.concat(
        [pd.read_csv(DATA / f"us_band_confirm_{y}_coverage.csv") for y in YEARS]
    ).rename(columns={"start": "signal"})
    w = (
        pd.concat(
            [pd.read_csv(DATA / f"us_band_confirm_{y}_windows.csv") for y in YEARS]
        )
        .query("method=='band02'")
        .rename(columns={"start": "signal"})
    )
    w = w.assign(
        daily_loss_bp=-w.daily_pnl_bp,
        alt_loss_bp=-w.alt_pnl_bp,
        holding_gain_bp=w.gross_holding_gain_bp,
    )
    fields = [
        "year",
        "signal",
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "holding_gain_bp",
    ]
    added = pd.read_csv(DATA / "us_kmr_recovery_window.csv")
    out, bounds = [], []
    for (cvt, cut), g in added.groupby(["convention", "haircut"]):
        merged = pd.concat([w[fields], g[fields]], ignore_index=True)
        assert len(merged) == 70 and merged.signal.is_unique
        merged["method"] = "band02"
        merged["names"] = 50
        for tag, used in [("all", merged), ("2013", merged[merged.year.eq(2013)])]:
            cal = c if tag == "all" else c[c.year.eq(2013)]
            b, a = top_mean(used[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            out.append(
                dict(
                    convention=cvt,
                    haircut=cut,
                    period=tag,
                    windows=len(used),
                    net_gain_bp=used.net_gain_bp.mean(),
                    cost_saved_bp=used.cost_saved_bp.mean(),
                    holding_gain_bp=used.holding_gain_bp.mean(),
                    daily_es_bp=b,
                    alt_es_bp=a,
                    es_change_bp=a - b,
                )
            )
            for block in (3, 6):
                bounds.append(
                    simultaneous(
                        used,
                        cal,
                        block,
                        group_columns=["names", "method"],
                        require_joint_coverage=True,
                        strata_column="year",
                    ).assign(convention=cvt, haircut=cut, period=tag)
                )
    for tag, frame in (("summary", pd.DataFrame(out)), ("bounds", pd.concat(bounds))):
        frame.to_csv(
            DATA / f"us_kmr_recovery_{tag}.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["score", "summary"])
    if p.parse_args().action == "score":
        score()
    else:
        summarize()
