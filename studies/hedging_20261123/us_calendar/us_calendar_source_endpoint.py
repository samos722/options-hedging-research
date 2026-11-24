"""Mechanical delta accounts that never consult an interior option mark or interim seller wealth."""

from copy import deepcopy
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import pandas as pd
from split_policy import HERE
from us_calendar.us_calendar_source_recovery import accounts, source_book
from us_calendar.us_calendar_source_terms import ENDPOINT, TERMS, load_endpoint, load_special
from us_joint_hedge import DEFAULT_COSTS, BP
from us_tail_fee import StockExecutionMarket


def endpoint_book(z, lots, *, costs=DEFAULT_COSTS, eta=0.2, trace=False):
    """Return daily/band02 exact endpoint, fee components and optional private order/fill/cash tapes."""
    m = StockExecutionMarket(z, lots, eta=eta, costs=costs)
    assert np.all(m.splits == 1)
    i0 = np.floor(100 * lots * m.signals["prior"][0] + 0.5)
    h0 = np.r_[i0, [0.0, 0.0]]
    op_bid = z.option_bid.iloc[[0, -1]].to_numpy()
    op_ask = z.option_ask.iloc[[0, -1]].to_numpy()
    assert (
        np.isfinite(op_bid).all()
        and (op_bid >= 0).all()
        and (op_ask > 0).all()
        and (op_ask >= op_bid).all()
    )
    op_value = (op_bid + op_ask) @ (50 * lots)
    opt_move = op_value[0] - op_value[1]
    both_ask_shift = (
        np.diff((op_ask - op_bid) @ (50 * lots)).item() * BP / m.net_notional
    )
    # Existing inventory uses the same original common entry cash and origin valuation.
    initial_cash = 100 * lots @ op_bid[0] - h0 @ m.mid[0] - 1.65 * lots.sum()
    origin = initial_cash + h0 @ m.mid[0] - op_value[0]
    rows = {}
    paths = {}
    for label in ("daily", "band02"):
        h = h0.copy()
        cash = initial_cash
        due = defaultdict(float)
        gross = 0.0
        total = defaultdict(float)
        tickets = rejected = 0
        record = []
        for k in range(1, len(m.dates)):
            _, target, cap, _, live = m.context(k, "preclose")
            req = np.r_[np.clip(target - h[: m.n], -cap[: m.n], cap[: m.n]), [0.0, 0.0]]
            if label == "band02" and k != len(m.dates) - 1:
                sig = m.signals["preclose" if live else "prior"][k]
                hit = (sig > h[: m.n] / (100 * lots) + 0.02) | (
                    sig < h[: m.n] / (100 * lots) - 0.02
                )
                req[: m.n] = np.where(hit, req[: m.n], 0.0)
            paid = earned = 0.0
            for date in pd.date_range(
                m.dates[k - 1] + pd.Timedelta(days=1), m.dates[k]
            ):
                interest = max(0.0, -cash) * m.costs.annual_funding / 365
                cash -= interest
                total["funding"] += interest
                if date == m.dates[k]:
                    for j, pay, amount in m.events.get(date, []):
                        dist = h[j] * amount
                        earned += dist
                        due[pay] += dist
                payment = due.pop(date, 0.0)
                cash += payment
                paid += payment
            gross += h @ (m.mid[k] - m.mid[k - 1]) + earned
            fills = np.where(m.tradeable[k], req, 0)
            q = abs(fills)
            fees = dict(
                commission=np.maximum(
                    q * m.costs.per_share, (q > 0) * m.costs.minimum
                ).sum(),
                equity_spread=q @ ((m.ask[k] - m.bid[k]) / 2),
                slippage=q @ m.mid[k] * m.costs.slippage_rate,
                impact=m.fill_impact(k, fills),
            )
            for name, v in fees.items():
                total[name] += v
            cash -= fills @ m.mid[k] + sum(fees.values())
            h += fills
            rejected += np.count_nonzero(req != fills)
            tickets += np.count_nonzero(fills)
            assert np.equal(h, np.rint(h)).all() and (h >= 0).all()
            record.append(
                dict(
                    date=m.dates[k],
                    request=req.copy(),
                    fill=fills,
                    held=h.copy(),
                    cash=cash,
                    receivable=sum(due.values()),
                    paid=paid,
                    earned=earned,
                )
            )
        net = cash + sum(due.values()) + h @ m.mid[-1] - op_value[-1] - origin
        np.testing.assert_allclose(
            net, opt_move + gross - sum(total.values()), atol=4e-8, rtol=1e-12
        )
        bp = BP / m.net_notional
        rows[label] = dict(
            method=label,
            nominal_usd=m.net_notional,
            alt_pnl_bp=net * bp,
            holding_bp=gross * bp,
            both_ask_shift_bp=both_ask_shift,
            tickets=tickets,
            rejected=rejected,
            costs_bp=sum(total.values()) * bp,
            **{k + "_bp": v * bp for k, v in total.items()},
        )
        paths[label] = record
    ref = rows["daily"]
    for r in rows.values():
        r.update(
            daily_pnl_bp=ref["alt_pnl_bp"],
            net_gain_bp=r["alt_pnl_bp"] - ref["alt_pnl_bp"],
            cost_saved_bp=ref["costs_bp"] - r["costs_bp"],
            gross_holding_gain_bp=r["holding_bp"] - ref["holding_bp"],
        )
        np.testing.assert_allclose(
            r["net_gain_bp"], r["cost_saved_bp"] + r["gross_holding_gain_bp"], atol=1e-8
        )
    frame = pd.DataFrame(rows.values())
    return (frame, paths) if trace else frame


def main():
    windows = []
    proofs = []
    with patch("us_option_pilot.connect", side_effect=AssertionError("offline only")):
        # A source-certified book where every option mark is available in the reference engine.
        z, lots, meta, _ = source_book("2025-02-18", 100)
        masked = deepcopy(z)
        masked.option_bid.iloc[1:-1, :] = np.nan
        masked.option_ask.iloc[1:-1, :] = np.nan
        original, _, reference, _ = accounts(z, lots)
        lost, tape = endpoint_book(masked, lots, trace=True)
        keys = [
            "alt_pnl_bp",
            "daily_pnl_bp",
            "net_gain_bp",
            "tickets",
            "rejected",
            "cost_saved_bp",
            "commission_bp",
            "equity_spread_bp",
            "slippage_bp",
            "funding_bp",
            "impact_bp",
            "both_ask_shift_bp",
        ]
        np.testing.assert_allclose(lost[keys], original[keys], atol=1e-8, rtol=0)
        for m, days in tape.items():
            for k, day in enumerate(days, 1):
                np.testing.assert_array_equal(reference[k, m], day["request"])
        for s, ns in {**TERMS, **ENDPOINT}.items():
            for n in ns:
                z, qty, meta, checks = (load_special if s in TERMS else load_endpoint)(
                    s, n
                )
                w, path = endpoint_book(z, qty, trace=True)
                if s in TERMS:
                    old, _, orders, _ = accounts(z, qty)
                    np.testing.assert_allclose(w[keys], old[keys], atol=1e-8, rtol=0)
                    for m, tr in path.items():
                        for k, day in enumerate(tr, 1):
                            np.testing.assert_array_equal(orders[k, m], day["request"])
                windows.extend(meta | r for r in w.to_dict("records"))
                if isinstance(checks, list):
                    proofs.extend(
                        {
                            key: v
                            for key, v in x.items()
                            if key not in ("bid", "ask", "permno")
                        }
                        for x in checks
                    )
                elif s in TERMS:
                    proofs.append(
                        dict(
                            start=s,
                            names=n,
                            use="verified_standard_cash_strike",
                            **checks["WRB"],
                        )
                    )
    pd.DataFrame(windows).to_csv(
        HERE / "us_calendar_source_terms_windows.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(proofs).to_csv(
        HERE / "us_calendar_source_terms_checks.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
