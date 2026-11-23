"""Pathwise ceiling on the extra relative P&L attributable to a minimum commission."""

import argparse
from copy import copy

import numpy as np
import pandas as pd

from china_band import Policy
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import intraday_window
from china_reentry_run import KEY, minute
from delta_bands import DATA
from size_execution import BP, CAPITALS, account, prepared_books
from split_policy import HERE

CAPITAL = CAPITALS["fixed_total"]


def child_tickets(q, price, execution, k):
    # Expand only ticket types; full-size child tickets can occur more than once.
    lots = np.rint(abs(q) / execution.units).astype(int)
    cap = execution.ticket_lots[k]
    full, remaining = np.divmod(lots, cap)
    fee = price * execution.units * execution.rate
    positive = equal = 0
    topup = 0.0
    for count, size in [(full, cap), ((remaining > 0).astype(int), remaining)]:
        scaled = size * fee * CAPITAL
        gap = 5 - scaled
        positive += int(count @ (gap > 1e-10))
        equal += int(count @ (abs(gap) <= 1e-10))
        topup += count @ np.maximum(gap, 0.0)
    count = (full + (remaining > 0)).sum()
    assert count == execution.tickets(q, k)
    return np.array([count, positive, equal, topup])


def cn_pair(entry, cov, path, scenes, ratio, ex, taxes):
    n = len(path.members)
    setup = (path, CAPITAL, 1, np.zeros((2, n)), "lag_limits_long")
    zero = copy(ex)
    zero.floor = 0.0
    out = []
    for method in ("daily", "band02"):
        data = []
        for schedule in (ex, zero):
            orders = []
            policy = (
                None
                if method == "daily"
                else Policy(method, None, None, schedule, np.full(n, 1.0 / n))
            )
            b = account(
                *setup,
                joint_policy=policy,
                sell_tax=taxes,
                execution=schedule,
                audit=orders,
            )
            data.append((b, orders))
        (full, orders), (low, orders0) = data
        counts = np.zeros(4)
        for k, ((wanted, q), (want0, q0)) in enumerate(zip(orders, orders0), 1):
            np.testing.assert_array_equal(q, q0)
            np.testing.assert_array_equal(wanted, want0)
            assert not q[-2:].any()
            counts += child_tickets(q, path.prices[k], ex, k)
        direct = (full["commission"] - low["commission"]) * BP
        funding = (full["funding"] - low["funding"]) * BP
        premium = (low["net"] - full["net"]) * BP
        assert min(funding, direct, premium) > -1e-8
        np.testing.assert_allclose(
            [counts[3] * BP / CAPITAL, premium],
            [direct, direct + funding],
            rtol=0,
            atol=5e-8,
        )
        assert full["fills"] == int(counts[0])
        out.append(
            dict(
                method=method,
                min_funded_bp=premium,
                direct_floor_bp=direct,
                financing_floor_bp=funding,
                floor_tickets=int(counts[1]),
                at_floor_tickets=int(counts[2]),
                fills=full["fills"],
                rejected=full["rejected"],
                pnl_bp=full["net"] * BP,
                no_minimum_pnl_bp=low["net"] * BP,
            )
        )
    return out


def compute_china(year):
    source = inputs(year)
    cache = source | dict(minute_reader=minute)
    cash = CashDistributions.load()
    coverage = (
        pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
        .query("year==@year")
        .set_index(KEY)
    )
    ref = (
        pd.read_csv(DATA / f"china_band_windows_{year}.csv.gz")
        .query("method=='band02'")
        .set_index(KEY)
    )
    keys = set(coverage.index[coverage.status.eq("complete")])
    assert keys == set(ref.index)
    rows = []
    for entry, cov, p in prepared_books(
        cash_inputs=True, fixed_signals=sorted({v[0] for v in keys}), **source
    ):
        key = tuple(entry[k] for k in KEY)
        if key not in keys:
            continue
        assert cash.reconcile(p)[0] == "complete"
        pair = intraday_window(entry, cov, p, cache, True, cn_pair)
        a, b = pair
        prev = ref.loc[key]
        np.testing.assert_allclose(
            [
                -a["pnl_bp"],
                -b["pnl_bp"],
                a["fills"],
                b["fills"],
                a["rejected"],
                b["rejected"],
            ],
            [
                prev.daily_loss_bp,
                prev.alt_loss_bp,
                prev.daily_fills,
                prev.alt_fills,
                prev.daily_rejected,
                prev.alt_rejected,
            ],
            rtol=0,
            atol=3e-8,
        )
        rows.extend(
            row
            | dict(zip(KEY, key))
            | dict(year=year, terminal=str(p.dates[-1].date()))
            for row in pair
        )
    frame = pd.DataFrame(rows).sort_values(KEY + ["method"])
    assert len(frame) == 2 * len(keys)
    frame.to_csv(
        DATA / f"china_ticket_floor_{year}.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    return frame


def united_states(year):
    if year == 2019:
        # Source-verified supplemental rows are kept distinct from the strict view.
        scope = ["strict", "verified"]
    else:
        scope = ["verified"]
    s = pd.read_csv(DATA / f"us_tail_fee_{year}_repriced.csv.gz")
    s = s[np.isclose(s.eta, 0.2) & s.method.isin(["daily", "band02", "ticket_es"])]
    rows = []
    for scope_name in scope:
        a = s[s.original_status.eq("complete")] if scope_name == "strict" else s
        key = ["start", "names", "method"]
        both = a.set_index(key + ["minimum"]).sort_index()
        full = both.xs(0.35, level="minimum").sort_index()
        zero = both.xs(0.0, level="minimum").sort_index()
        assert full.index.equals(zero.index)
        out = pd.DataFrame(
            dict(
                min_funded_bp=zero.alt_pnl_bp - full.alt_pnl_bp,
                direct_floor_bp=full.commission_bp - zero.commission_bp,
                financing_floor_bp=full.funding_bp - zero.funding_bp,
                pnl_bp=full.alt_pnl_bp,
                no_minimum_pnl_bp=zero.alt_pnl_bp,
            )
        )
        np.testing.assert_allclose(
            out.min_funded_bp, out.direct_floor_bp + out.financing_floor_bp, atol=6e-8
        )
        rows.append(
            out.reset_index()
            .rename(columns={"start": "signal"})
            .assign(
                market="US",
                year=year,
                scope=scope_name,
                adv_band="high",
                cap_band="large",
            )
        )
    return pd.concat(rows)


def summarize(market, year):
    if market == "US":
        x = united_states(year)
    else:
        x = pd.read_csv(DATA / f"china_ticket_floor_{year}.csv.gz").assign(
            market="SZ", scope="verified"
        )
    groups = ["market", "year", "scope", "names", "adv_band", "cap_band"]
    rows = []
    for key, g in x.groupby(groups):
        b = g[g.method.eq("daily")].set_index("signal")
        for method, a in g.groupby("method"):
            a = a.set_index("signal").loc[b.index]
            assert min(a.min_funded_bp.min(), b.min_funded_bp.min()) >= -1e-7
            premium = b.min_funded_bp - a.min_funded_bp
            difference = (a.pnl_bp - b.pnl_bp) - (
                a.no_minimum_pnl_bp - b.no_minimum_pnl_bp
            )
            np.testing.assert_allclose(premium, difference, rtol=0, atol=5e-8)
            assert (premium <= b.min_funded_bp + 1e-7).all()
            row = dict(zip(groups, key)) | dict(
                method=method,
                windows=len(a),
                daily_min_ceiling_bp=b.min_funded_bp.mean(),
                daily_min_ceiling_min_bp=b.min_funded_bp.min(),
                daily_min_ceiling_max_bp=b.min_funded_bp.max(),
                own_floor_bp=a.min_funded_bp.mean(),
                direct_floor_bp=a.direct_floor_bp.mean(),
                funding_floor_bp=a.financing_floor_bp.mean(),
                floor_contribution_bp=premium.mean(),
                net_bp=(a.pnl_bp - b.pnl_bp).mean(),
                net_zero_min_bp=(a.no_minimum_pnl_bp - b.no_minimum_pnl_bp).mean(),
            )
            if market == "SZ":
                row.update(
                    floor_ticket_pct=100 * a.floor_tickets.sum() / a.fills.sum(),
                    at_floor_tickets=int(a.at_floor_tickets.sum()),
                    tickets=a.fills.sum(),
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        DATA / f"{market.lower()}_ticket_floor_summary_{year}.csv",
        index=False,
        float_format="%.12g",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", choices=["US", "SZ"])
    parser.add_argument("year", type=int)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.market == "SZ" and not args.summary_only:
        compute_china(args.year)
    summarize(args.market, args.year)
