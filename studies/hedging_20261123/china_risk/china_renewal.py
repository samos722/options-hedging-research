"""Physical-share renewal widths on the registered Shenzhen 14:30 books."""

from argparse import ArgumentParser
from functools import partial
import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_band import outside
from china_forward_replay import DistributionAccount, event_schedule
from china_locked_actions import CalendarLots, ShareAccount
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_reentry_run import KEY
from china_split_terms import check_contract
from china_risk.china_stock_cost_deliveries import terms
from china_risk.china_stock_subset import policy
from delta_bands import DATA
from portfolio_methods.renewal_band import band_widths
from size_execution import BP, account, compare
from split_policy import HERE

COSTS = ("commission", "spread", "impact", "stamp_tax", "funding")
METHODS = ("daily", "band02", "renewal")
CHECKS = (
    "daily_loss_bp",
    "alt_loss_bp",
    "net_gain_bp",
    "cost_saved_bp",
    "D_bp",
    "daily_fills",
    "alt_fills",
    "daily_rejected",
    "alt_rejected",
)


def physical_terms(opening, factor, normalized, sigma, remaining, weights):
    strike = opening / factor
    spot = normalized * strike
    units = CAPITAL * weights / strike
    scale = sigma * np.sqrt(remaining)
    with np.errstate(invalid="ignore", divide="ignore", under="ignore"):
        d1 = np.log(spot / strike) / scale + scale / 2
        gamma = np.exp(-0.5 * d1 * d1) / (np.sqrt(2 * np.pi) * spot * scale)
    return spot, units, gamma, ndtr(d1)


class Renewal:
    """The selector receives today's signal and prior liquidity. No auction fields."""

    def __init__(self, opening, sigma, expiry, scale, taxes, rate):
        self.opening, self.sigma, self.expiry = opening, sigma, expiry
        self.scale, self.taxes, self.rate = scale, taxes, rate
        self.weights = np.full(len(sigma), 1 / len(sigma))
        self.rows = []
        self.widths = []

    def __call__(self, k, T, signal, held, delta, capacity, adv, cash):
        n = len(self.sigma)
        desired = np.r_[delta, 0.0, 0.0] - held
        if k == T:
            return desired
        spot, q, gamma, model_delta = physical_terms(
            self.opening,
            self.scale[k, :n],
            signal[:n],
            self.sigma,
            self.expiry - (k - 30 / 240),
            self.weights,
        )
        np.testing.assert_allclose(
            model_delta * self.weights, delta, atol=1e-14, rtol=1e-13
        )
        eligible = capacity[:n] > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            impact = 0.2 * self.sigma * spot * np.sqrt(spot / adv[:n])
        widths, anchor = band_widths(
            q,
            gamma,
            spot,
            self.sigma,
            5.0,
            spot * self.rate,
            spot * (0.0004 + self.taxes[k] / 2),
            impact,
            eligible=eligible,
        )
        good = np.isfinite(widths)
        act = ~good | outside(delta, held[:n], self.weights, widths)
        desired[:n] *= act
        self.widths.append(widths.copy())
        self.rows.append(
            dict(
                k=k,
                names=n,
                available=int(eligible.sum()),
                valid=int(good.sum()),
                no_capacity=int((~eligible).sum()),
                invalid_eligible=int((eligible & ~good).sum()),
                deferred=int((good & ~act).sum()),
                below_one_lot=int(np.count_nonzero(q * widths < 100)),
                median_lambda=anchor,
                median_width=np.nanmedian(widths) if good.any() else np.nan,
            )
        )
        return desired


def physical_check(p, scale, ledger, states, wants_fills, taxes, dist, method, widths):
    """Recompute legal shares, cash and model liability without economic ledger arithmetic."""
    n = len(p.members)
    s0 = p.raw_prices[0]
    weight = np.full(n, 1 / n)
    physical = np.rint(states[0][0] * CAPITAL / s0).astype(int)
    locked = np.zeros_like(physical)
    cash = states[0][1]
    outstanding = {}
    worst_slack = None
    for k, ((want, fill), day) in enumerate(zip(wants_fills, p.dates[1:]), 1):
        prev = physical.copy()
        change = np.rint(prev * (scale[k] / scale[k - 1] - 1)).astype(int)
        np.testing.assert_allclose(
            change, prev * (scale[k] / scale[k - 1] - 1), atol=1e-7, rtol=0
        )
        physical = prev + change
        locked += change
        spot, q, _, model_delta = physical_terms(
            s0[:n],
            scale[k, :n],
            p.preclose_prices[k, :n],
            p.sigma[:n],
            p.expiry_days - (k - 30 / 240),
            weight,
        )
        raw_want = q * model_delta - physical[:n]
        if method != "daily" and k < len(p.dates) - 1:
            band = widths[k - 1] if method == "renewal" else np.full(n, 0.02)
            distance = abs(raw_want) - band * q
            trigger = ~np.isfinite(band) | (distance > 0)
            raw_want *= trigger
        np.testing.assert_allclose(
            raw_want, want[:n] * CAPITAL * scale[k, :n] / s0[:n], atol=1e-7, rtol=1e-11
        )
        cap = np.where(p.preclose_tradable[k, :n], 0.01 * p.adv[k - 1, :n] / spot, 0.0)
        lots = np.sign(raw_want) * np.floor(np.minimum(abs(raw_want), cap) / 100 + 0.5)
        cap_lots = np.floor(cap / 100)
        submitted = (
            100 * np.clip(lots, -np.minimum(physical[:n] // 100, cap_lots), cap_lots)
        ).astype(int)
        free = (physical[:n] - locked[:n] + np.minimum(submitted, 0))[locked[:n] > 0]
        if np.any(change):
            safe_today = (physical[:n] - change[:n] + np.minimum(submitted, 0))[
                change[:n] > 0
            ]
            assert min(safe_today) >= 0, (
                method,
                day,
                "new shares needed before next session",
                safe_today,
            )
        if len(free):
            worst_slack = (
                int(free.min())
                if worst_slack is None
                else min(worst_slack, int(free.min()))
            )
        shares = np.where(
            ((submitted > 0) & ~p.buy[k, :n]) | ((submitted < 0) & ~p.sell[k, :n]),
            0,
            submitted,
        )
        np.testing.assert_array_equal(
            shares, np.rint(fill[:n] * CAPITAL * scale[k, :n] / s0[:n])
        )
        assert np.all(fill[n:] == 0)
        if dist is not None:
            for j, pay, amount in dist.schedule.get(day, ()):
                outstanding[pay] = (
                    outstanding.get(pay, 0.0)
                    + prev[j] * s0[j] / scale[k - 1, j] / CAPITAL * amount
                )
        last = p.dates[k - 1]
        for pay in sorted({d for d in outstanding if d <= day} | {day}):
            interest = max(-cash, 0.0) * 0.03 * (pay - last).days / 365
            cash += outstanding.pop(pay, 0.0) - interest
            last = pay
        if dist is None:
            cash += prev @ (s0 / scale[k - 1] / CAPITAL * p.cash_dividends[k])
        value = shares * p.raw_prices[k, :n] / CAPITAL
        limit = np.array(
            [
                3000 if code.startswith(("300", "301", "302")) else 10000
                for code in p.members
            ]
        )
        full, last_lots = np.divmod(abs(shares) // 100, limit)
        per_lot = 0.0001 * 100 * p.raw_prices[k, :n]
        fees = (
            np.sum(
                full * np.maximum(5.0, per_lot * limit)
                + (last_lots > 0) * np.maximum(5.0, per_lot * last_lots)
            )
            / CAPITAL
        )
        fees += np.sum(
            abs(value)
            * (
                0.0004
                + 0.2 * p.sigma[:n] * np.sqrt(abs(value) * CAPITAL / p.adv[k - 1, :n])
            )
        )
        fees += taxes[k] * np.maximum(-value, 0).sum()
        cash -= value.sum() + fees
        physical[:n] += shares
        assert min(physical) >= 0
        np.testing.assert_allclose(
            physical * s0 / scale[k] / CAPITAL, states[k][0], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(cash, states[k][1], atol=1e-13, rtol=0)
    # A lock through the whole window is a sensitivity. Legal availability is
    # checked on the ex-date below, even under an extra one-session delay.
    final = (
        cash
        + sum(outstanding.values())
        + physical @ p.raw_prices[-1] / CAPITAL
        - p.option_value(p.prices[-1, :n], k)
    )
    np.testing.assert_allclose(final, ledger["net"], atol=1e-13, rtol=0)
    return worst_slack


def evaluate(entry, cov, p, scenes, ratio, execution, taxes, *, src, scale, delivery):
    n = len(p.members)
    assert (
        p.strike == 1.0
        and p.weights is None
        and p.expiry_days == 30
        and len(p.dates) == 11
    )
    if delivery:
        p.preclose_prices = p.preclose_prices * scale
        p.prices = p.raw_prices * scale / p.raw_prices[0]
        check_contract(p, scale)
    schedule = None if src is None else event_schedule(p, src["events"])
    ledgers, audit, days, bands = {}, {}, [], []
    for method in METHODS:
        lots = CalendarLots(p, scale) if delivery else execution
        if delivery:
            dist = ShareAccount(p, schedule, scale, "exact", False, [])
        else:
            dist = None if schedule is None else DistributionAccount(p.dates, schedule)
        choose = None
        if method == "band02":
            choose = policy(np.ones(n, bool), np.full(n, 1 / n))
        if method == "renewal":
            choose = Renewal(
                p.raw_prices[0, :n],
                p.sigma[:n],
                p.expiry_days,
                scale,
                taxes,
                execution.rate[:n],
            )
        states, orders = [], []
        acct = account(
            p,
            CAPITAL,
            1,
            np.zeros((2, n)),
            "lag_limits_long",
            execution=lots,
            sell_tax=taxes,
            distribution_account=dist,
            joint_policy=choose,
            state_history=states,
            audit=orders,
        )
        if method == "renewal":
            days = choose.rows
            bands = choose.widths
        slack = physical_check(
            p, scale, acct, states, orders, taxes, dist, method, bands
        )
        ledgers[method] = acct
        audit[method] = dict(
            min_new_shares_locked_slack=slack,
            peak_debt_pct=max(max(0, -c) for _, c in states) * 100,
            receivable_bp=0 if dist is None else dist.receivable * BP,
        )
    results = []
    for method, ref in (
        ("daily", "daily"),
        ("band02", "daily"),
        ("renewal", "daily"),
        ("renewal", "band02"),
    ):
        acct, base = ledgers[method], ledgers[ref]
        result = compare(base, acct) | audit[method]
        result.update(method=method, reference=ref, holding_gain_bp=-result["D_bp"])
        for key in COSTS:
            result[key + "_bp"] = acct[key] * BP
        results.append(result)
    widths = np.concatenate(bands)
    quant = (
        np.nanpercentile(widths, [10, 50, 90])
        if np.isfinite(widths).any()
        else [np.nan] * 3
    )
    for r in results:
        if r["method"] == "renewal":
            r.update(zip(["width_p10", "width_p50", "width_p90"], quant))
    return results, days


def save(result, days, part):
    for name, rows in (("windows", result), ("decisions", days)):
        pd.DataFrame(rows).to_csv(
            DATA / f"china_renewal_{name}_{part}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


def verify(rows, prior):
    for method in ("daily", "band02"):
        r = next(x for x in rows if x["method"] == method)
        old = prior.loc["band02" if method == "daily" else method]
        if method == "daily":
            assert r["alt_fills"] == old.daily_fills
            np.testing.assert_allclose(
                r["alt_loss_bp"], old.daily_loss_bp, atol=5e-8, rtol=0
            )
        else:
            np.testing.assert_allclose(
                [r[x] for x in CHECKS],
                old[list(CHECKS)].astype(float),
                atol=5e-8,
                rtol=0,
            )


def forward():
    from china_market_data.china_independent_source import CALENDAR, load
    from china_market_data.china_independent_source_nov import load as november

    material = pd.concat(
        [
            pd.read_csv(DATA / f"china_stock_cost_{file}.csv")
            for file in ("forward_windows", "deliveries_windows", "november")
        ]
    ).set_index(["signal", "method"])
    records, decisions = [], []
    for start in [*CALENDAR[:-1], pd.Timestamp("2026-11-02")]:
        later = start.month == 11
        e, c, p, src = november() if later else load(start, share_delivery_ledger=True)
        delivery = e["status"] == "share_delivery_ledger_required"
        scale = terms(p, src)[1] if delivery else np.ones_like(p.raw_prices)
        rows, days = intraday_window(
            e,
            c,
            p,
            src,
            True,
            partial(evaluate, src=src, scale=scale, delivery=delivery),
        )
        verify(rows, material.loc[e["signal"]])
        meta = {k: e[k] for k in KEY + ["terminal"]} | dict(
            scope="november" if later else "fixed_2026",
            source="share_delivery" if delivery else "ordinary",
            year=2026,
        )
        records.extend(meta | r for r in rows)
        decisions.extend(meta | r for r in days)
        print(start.date(), len(rows), flush=True)
    save(records, decisions, 2026)


def annual(year):
    from china_cash_distributions import CashDistributions
    from china_historical import inputs
    from china_reentry_run import minute
    from size_execution import prepared_books

    src = inputs(year)
    cash = CashDistributions.load()
    reference = (
        pd.read_csv(DATA / f"china_band_windows_{year}.csv.gz")
        .query("method=='band02'")
        .set_index(KEY)
    )
    cover = (
        pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
        .query("year==@year")
        .set_index(KEY)
    )
    keys = cover.index[cover.status.eq("complete")]
    assert set(reference.index) == set(keys)
    records, decisions = [], []
    for e, c, p in prepared_books(
        cash_inputs=True,
        fixed_signals=sorted(set(keys.get_level_values("signal"))),
        **src,
    ):
        key = tuple(e[k] for k in KEY)
        if key not in keys:
            continue
        assert cash.reconcile(p)[0] == "complete"
        rows, days = intraday_window(
            e,
            c,
            p,
            src | dict(minute_reader=minute),
            True,
            partial(
                evaluate, src=None, scale=np.ones_like(p.raw_prices), delivery=False
            ),
        )
        verify(rows, reference.loc[[key]].reset_index().set_index("method"))
        meta = dict(zip(KEY, key)) | dict(
            terminal=str(p.dates[-1].date()),
            scope="historical",
            source="ordinary",
            year=year,
        )
        records.extend(meta | r for r in rows)
        decisions.extend(meta | r for r in days)
        if len(records) % 160 == 0:
            print(year, len(records) // 4, flush=True)
    assert len(records) == 4 * len(reference)
    save(records, decisions, year)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("year", type=int, choices=[2024, 2025, 2026])
    year = ap.parse_args().year
    forward() if year == 2026 else annual(year)
