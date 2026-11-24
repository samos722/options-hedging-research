"""Fixed-date Shenzhen mirrored bands, common opening holdings and full seller accounts."""

from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_forward_replay import DistributionAccount, event_schedule
from china_historical import inputs
from china_locked_actions import CalendarLots, ShareAccount
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_reentry_run import minute
from china_split_terms import check_contract
from china_risk.china_stock_cost_deliveries import terms
from delta_bands import DATA
from size_execution import BP, account, matched_groups, prepared_books
from split_policy import HERE

RULES = {
    "daily": (0.0, 0.0),
    "ref02": (0.02, 0.02),
    "buy04": (0.04, 0.02),
    "sell04": (0.02, 0.04),
    "sym03": (0.03, 0.03),
}
COSTS = ("commission", "spread", "impact", "stamp_tax", "funding")
GROUPS = [("high", "large", 50), ("low", "small", 100)]


def request(k, T, spot, held, delta, capacity, adv, cash, *, buy, sell):
    n = len(delta)
    center = delta - held[:n]
    w = 1 / n
    if k < T:
        hit = (delta > w * (held[:n] / w + buy)) | (delta < w * (held[:n] / w - sell))
        center = np.where(hit, center, 0.0)
    return np.r_[center, -held[n:]]


def evaluate(e, c, p, scenes, ratio, execution, taxes, *, src, scale, delivery):
    if delivery:
        p.preclose_prices *= scale
        p.prices = p.raw_prices * scale / p.raw_prices[0]
        check_contract(p, scale)
    n = len(p.members)
    H = p.history_returns - p.history_returns.mean(axis=0)
    assert H.shape == (120, n + 2) and np.isfinite(H).all() and H[:, -2] @ H[:, -2] > 0
    beta = H[:, :n].T @ H[:, -2] / (H[:, -2] @ H[:, -2])
    change = np.diff(p.prices, axis=0) + p.cash_dividends[1:]
    fund = change[:, -2] / p.prices[:-1, -2]
    market = dict(
        fund_return_pct=100 * (np.prod(1 + fund) - 1),
        min_fund_day_pct=100 * min(fund),
        max_fund_day_pct=100 * max(fund),
    )
    results, histories = {}, {}
    side = {}
    for method, (buy, sell) in RULES.items():
        ex = CalendarLots(p, scale) if delivery else execution
        schedule = event_schedule(p, src["events"]) if src is not None else None
        dist = (
            ShareAccount(p, schedule, scale, "exact", False, [])
            if delivery
            else (
                DistributionAccount(p.dates, schedule) if schedule is not None else None
            )
        )
        tape, states = [], []
        result = account(
            p,
            CAPITAL,
            1,
            np.zeros((2, n)),
            "lag_limits_long",
            execution=ex,
            distribution_account=dist,
            audit=tape,
            state_history=states,
            sell_tax=taxes,
            joint_policy=partial(request, buy=buy, sell=sell),
        )
        held = np.array([h for h, _ in states])
        assert np.all(held[:, -2:] == 0)
        np.testing.assert_allclose(
            np.sum(held[:-1] * change), result["gross"], atol=5e-12, rtol=0
        )
        if histories:
            np.testing.assert_array_equal(held[0], histories["daily"][0])
        buys = sells = 0
        amount = np.zeros(2)
        for k, (want, fill) in enumerate(tape, 1):
            side_ex = ex.lots[k] if delivery else ex
            buys += side_ex.tickets(np.maximum(fill, 0), k)
            sells += side_ex.tickets(np.minimum(fill, 0), k)
            amount += [
                np.maximum(fill, 0) @ p.prices[k],
                -np.minimum(fill, 0) @ p.prices[k],
            ]
            shares = fill * scale[k] * CAPITAL / p.raw_prices[0]
            old = held[k - 1] * scale[k - 1] * CAPITAL / p.raw_prices[0]
            np.testing.assert_allclose(
                shares / 100, np.rint(shares / 100), atol=1e-8, rtol=0
            )
            assert np.all(np.maximum(-np.rint(shares), 0) <= np.rint(old))
            target = p.delta(p.preclose_prices[k, :n], k - 30 / 240)
            gap = (target - held[k - 1, :n]) * n
            # Independent decision check in per-call delta units, apart from numerical ties.
            far = (abs(gap - buy) > 1e-10) & (abs(gap + sell) > 1e-10)
            expected = target - held[k - 1, :n]
            if k < 10:
                expected = np.where((gap > buy) | (gap < -sell), expected, 0.0)
            np.testing.assert_allclose(want[:n][far], expected[far], atol=1e-14)
        assert buys + sells == result["fills"]
        side[method] = dict(
            buy_tickets=buys,
            sell_tickets=sells,
            buy_turnover_bp=amount[0] * BP,
            sell_turnover_bp=amount[1] * BP,
        )
        results[method], histories[method] = result, held
    rows, days = [], []
    ref = results["ref02"]
    for method, w in results.items():
        delta_h = (histories[method] - histories["ref02"])[:-1, :n]
        dollar = delta_h * p.prices[:-1, :n]
        exposure = dollar.sum(axis=1) * BP
        beta_exp = (dollar @ beta) * BP
        factor = beta_exp * fund
        gross = (delta_h * change[:, :n]).sum(axis=1) * BP
        costs = {key + "_saved_bp": (ref[key] - w[key]) * BP for key in COSTS}
        gain = (w["net"] - ref["net"]) * BP
        np.testing.assert_allclose(gain, sum(costs.values()) + gross.sum(), atol=3e-9)
        rows.append(
            dict(
                method=method,
                loss_bp=-w["net"] * BP,
                net_vs_ref_bp=gain,
                net_vs_daily_bp=(w["net"] - results["daily"]["net"]) * BP,
                gross_vs_ref_bp=gross.sum(),
                saved_vs_ref_bp=sum(costs.values()),
                gross_market_bp=factor.sum(),
                gross_residual_bp=(gross - factor).sum(),
                mean_exposure_bp=exposure.mean(),
                mean_beta_exposure_bp=beta_exp.mean(),
                peak_abs_net_exposure_bp=max(abs(exposure)),
                tickets=w["fills"],
                rejected=w["rejected"],
                funding_bp=w["funding"] * BP,
                **side[method],
                **market,
                **costs,
            )
        )
        for k in range(10):
            days.append(
                dict(
                    method=method,
                    holding_day=str(p.dates[k + 1].date()),
                    k=k + 1,
                    market_day_pct=100 * fund[k],
                    exposure_bp=exposure[k],
                    beta_exposure_bp=beta_exp[k],
                    gross_market_bp=factor[k],
                    gross_residual_bp=gross[k] - factor[k],
                    gross_bp=gross[k],
                )
            )
    return rows, days


def planned(year):
    if year == 2020:
        ordinary = pd.read_csv(HERE / "china_alt_ordinary_2020.csv")
        actions = (
            pd.read_csv(HERE / "china_alt_actions_coverage.csv")
            .query("year==2020")
            .copy()
        )
        actions["status"] = "outside_ordinary_scope:" + actions.status
        cols = ["signal", "status"]
        frame = pd.concat([ordinary[cols], actions[cols]]).assign(
            names=50, adv_band="high", cap_band="large"
        )
    elif year in (2024, 2025):
        frame = pd.read_csv(HERE / "china_reentry_coverage.csv.gz").query("year==@year")
        frame = pd.concat(
            [
                frame.query("names==@n and cap_band==@c and adv_band==@a")
                for a, c, n in GROUPS
            ]
        )
    else:
        from china_market_data.china_independent_source import CALENDAR

        dates = list(CALENDAR[:-1]) + [pd.Timestamp("2026-11-02")]
        frame = pd.DataFrame(
            dict(
                signal=[str(d.date()) for d in dates],
                status="complete",
                names=50,
                adv_band="high",
                cap_band="large",
            )
        )
    return (
        frame[["signal", "status", "names", "adv_band", "cap_band"]]
        .sort_values(["signal", "names"])
        .assign(year=year)
    )


def verify(year, frame):
    key = ["signal", "names", "method"]
    vals = ["loss_bp", "tickets", "rejected"]
    own = frame.set_index(key).sort_index()

    def check(ref):
        np.testing.assert_allclose(
            own.loc[ref.index, vals], ref[vals], atol=1e-7, rtol=0
        )
        return len(ref)

    if year == 2020:
        old = (
            pd.read_csv(HERE / "china_alt_ordinary_2020.csv")
            .assign(method="daily")
            .set_index(key)
        )
        return check(
            old.rename(
                columns=dict(
                    daily_loss_bp="loss_bp",
                    daily_fills="tickets",
                    daily_rejected="rejected",
                )
            )
        )
    old = (
        pd.read_csv(DATA / f"china_persistent_etf_windows_{year}.csv.gz")
        .query("not overlay")
        .copy()
    )
    old["method"] = old.method.map(
        dict(symmetric="ref02", asymmetric="buy04", daily="daily")
    )
    tested = check(old.rename(columns=dict(blocked="rejected")).set_index(key))
    if year != 2026:
        low = pd.read_csv(DATA / f"china_renewal_windows_{year}.csv.gz").query(
            "names==100 and cap_band=='small' and adv_band=='low' and method=='band02' and reference=='daily'"
        )
        for label, tag in [("daily", "daily"), ("ref02", "alt")]:
            tested += check(
                low.assign(method=label)
                .rename(
                    columns={
                        tag + "_loss_bp": "loss_bp",
                        tag + "_fills": "tickets",
                        tag + "_rejected": "rejected",
                    }
                )
                .set_index(key)
            )
    return tested


def run(year):
    rows, days = [], []
    coverage = planned(year)
    complete = coverage[coverage.status.eq("complete")]

    def window(e, c, p, src, delivery, scale):
        meta = {key: e[key] for key in ["signal", "names", "adv_band", "cap_band"]}
        meta.update(year=year, terminal=str(p.dates[-1].date()), delivery=delivery)
        w, d = intraday_window(
            e,
            c,
            p,
            src,
            True,
            partial(
                evaluate,
                src=src if year == 2026 else None,
                delivery=delivery,
                scale=scale,
            ),
        )
        rows.extend(meta | r for r in w)
        days.extend(meta | r for r in d)
        print(year, e["signal"], e["names"], flush=True)

    if year == 2026:
        from china_market_data.china_independent_source import load
        from china_market_data.china_independent_source_nov import load as november

        for start in complete.signal:
            e, c, p, src = (
                november()
                if start == "2026-11-02"
                else load(pd.Timestamp(start), share_delivery_ledger=True)
            )
            delivery = e["status"] == "share_delivery_ledger_required"
            window(
                e,
                c,
                p,
                src,
                delivery,
                terms(p, src)[1] if delivery else np.ones_like(p.raw_prices),
            )
    else:
        source = inputs(year)
        cash = CashDistributions.load()
        for tup in GROUPS:
            adv, cap, n = tup
            signals = sorted(complete.query("names==@n").signal)
            if not signals:
                continue

            def target(a, b, day):
                return (g for g in matched_groups(a, b, day) if g[:3] == tup)

            for e, c, p in prepared_books(
                cash_inputs=True, group_builder=target, fixed_signals=signals, **source
            ):
                assert cash.reconcile(p)[0] == "complete"
                if year == 2020:
                    from china_locked_alternate import augment_source

                    src = augment_source(p, source)
                else:
                    src = source | dict(minute_reader=minute)
                window(e, c, p, src, False, np.ones_like(p.raw_prices))
    w = pd.DataFrame(rows)
    assert (
        len(w) == len(complete) * 5
        and not w.duplicated(["signal", "names", "method"]).any()
    )
    assert set(zip(w.signal, w.names)) == set(zip(complete.signal, complete.names))
    print("old-account checks", year, verify(year, w), flush=True)
    for tag, df in [
        ("coverage", coverage),
        ("windows", w),
        ("daily", pd.DataFrame(days)),
    ]:
        df.to_csv(
            DATA / f"china_mirror_{tag}_{year}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("year", type=int, choices=[2020, 2024, 2025, 2026])
    run(ap.parse_args().year)
