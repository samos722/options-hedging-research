"""Frozen delta-curve transport and paired US sell-side hedge replays."""

from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from conditional_tail_policy import top_mean
from split_policy import HERE
from us_bands.us_guard_incremental import diagnose
from us_bands.us_guard_optimizer import TOL
from us_bands.us_guard_study import registered, risks
from us_portfolios.us_industry_impact import price_orders
from us_joint_hedge import Market
from us_joint_run import COST, replay
from us_market_data.us_long_validation import load, sized

SIGNALS = ("stale", "linear", "bounded", "bounded_clock")
METHODS = {"daily": 0, "joint": 0, "quantity_guard": 0}


def transport(previous, gamma, previous_spot, spot, strike, time_ratio, fallback):
    """All prices use previous-share units. Only inputs from the known prior close and new spot."""
    d, g, s, p, k, u, fb = np.broadcast_arrays(
        *[
            np.asarray(x, dtype=float)
            for x in (previous, gamma, previous_spot, spot, strike, time_ratio, fallback)
        ]
    )
    observed = (
        np.isfinite(p)
        & (p > 0)
        & np.isfinite(s)
        & (s > 0)
        & np.isfinite(d)
        & (d >= 0)
        & (d <= 1)
        & np.isfinite(g)
        & (g >= 0)
    )
    lin = fb.copy()
    with np.errstate(over="ignore"):
        lin[observed] = np.clip(d[observed] + g[observed] * (p[observed] - s[observed]), 0, 1)
    valid = observed & (d > 0) & (d < 1) & (g > 0) & np.isfinite(k) & (k > 0) & np.isfinite(u) & (u > 0)
    bounded = lin.copy()
    aged = lin.copy()
    z = ndtri(d[valid])
    log_scale = np.log(s[valid]) + np.log(g[valid]) + 0.5 * np.log(2 * np.pi) + z * z / 2

    def scaled(move):
        # Computing only nonzero moves keeps the anchor exact even with a subnormal delta.
        out = np.zeros_like(move)
        nonzero = move != 0
        with np.errstate(over="ignore", under="ignore"):
            out[nonzero] = np.sign(move[nonzero]) * np.exp(np.log(abs(move[nonzero])) + log_scale[nonzero])
        return out

    moves = np.log(p[valid]) - np.log(s[valid])
    ratio = u[valid]
    bounded[valid] = np.where(moves == 0, d[valid], ndtr(z + scaled(moves)))
    adjusted = moves + (1 - ratio) * (np.log(s[valid]) - np.log(k[valid]))
    aged[valid] = np.where(
        (moves == 0) & (ratio == 1), d[valid], ndtr(z * np.sqrt(ratio) + scaled(adjusted) / np.sqrt(ratio))
    )
    return {"stale": fb.copy(), "linear": lin, "bounded": bounded, "bounded_clock": aged}, observed


def surfaces(z, m):
    pre = {k: m.signals["prior"].copy() for k in SIGNALS}
    closing = {k: m.signals["prior"].copy() for k in SIGNALS}
    amended = np.zeros(m.contracts.shape, bool)
    moves = np.full(m.contracts.shape, np.nan)
    for j in range(1, len(m.dates)):
        prev = m.stock_close[j - 1]
        live = m.regular[j]
        mid = m.preclose[j, : m.n] * m.splits[j, : m.n] if live else np.full(m.n, np.nan)
        lag = m.signals["prior"][j]
        expiry = (m.expiry - m.dates[j - 1]).days.to_numpy() + (0 if m.regular[j - 1] else 3 / 24)
        remaining = (m.expiry - m.dates[j]).days.to_numpy() + (0 if live else 3 / 24)
        args = (z.delta.iloc[j - 1].to_numpy(), z.gamma.iloc[j - 1].to_numpy(), prev)
        left, valid = transport(*args, mid, m.strikes[j - 1], (remaining + 15 / 1440) / expiry, lag)
        right, _ = transport(
            *args, m.stock_close[j] * m.splits[j, : m.n], m.strikes[j - 1], remaining / expiry, lag
        )
        for k in SIGNALS:
            pre[k][j] = left[k]
            closing[k][j] = right[k]
        amended[j] = valid
        moves[j] = abs(args[1] * (mid - prev))
    np.testing.assert_allclose(pre["linear"], m.signals["preclose"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(amended, z.preclose_used.to_numpy() & m.regular[:, None])
    return pre, closing, amended, moves


def accuracy(z, m, pre, closing, observed, moves):
    rows = []
    label = z.delta.to_numpy()
    valid = np.isfinite(label) & (label >= 0) & (label <= 1)
    valid[0] = False
    rowsize = np.broadcast_to(m.contracts[0] * m.stock_close[0], valid.shape)
    cuts = {
        "all": valid,
        "stock_quote_and_greeks": valid & observed,
        "fallback": valid & ~observed,
        "predicted_move_ge_0.10": valid & observed & (moves >= 0.10),
        "predicted_move_lt_0.10": valid & observed & (moves < 0.10),
    }
    for name, signal in pre.items():
        for subset, mask in cuts.items():
            if not mask.any():
                continue
            diff = (signal - label)[mask]
            close_error = (closing[name] - label)[mask]
            last_leg = (signal - closing[name])[mask]
            np.testing.assert_allclose(diff, last_leg + close_error, atol=1e-14)
            row = dict(
                signal=name,
                subset=subset,
                observations=mask.sum(),
                abs_error=abs(diff).sum(),
                squared_error=(diff @ diff),
                signed_error=diff.sum(),
                max_abs_error=abs(diff).max(),
                weight=rowsize[mask].sum(),
                weighted_abs_error=abs(diff) @ rowsize[mask],
            )
            # Decompose only where there was a valid live decision-time update.
            if subset not in ("all", "fallback"):
                row.update(
                    last_leg_signed=last_leg.sum(),
                    last_leg_abs=abs(last_leg).sum(),
                    close_residual_signed=close_error.sum(),
                    close_residual_abs=abs(close_error).sum(),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def books(year):
    if year == 2024:
        for start, _, _, n, data in registered(year):
            if data is None:
                continue
            data.block_unknown_capacity = not data.history_complete
            unit = 100 * data.stock_mid.iloc[0].to_numpy()
            counts = np.maximum(1, np.floor(5e6 / n / unit + 0.5))
            yield start, n, data, counts, "fixed_total"
    else:
        eligible = pd.read_csv(HERE / f"us_long_{year}_preclose_coverage.csv").query(
            "status=='complete' and oi_10pct=='formed'"
        )
        for row in eligible.itertuples():
            data, b = load(row.start, row.names, "preclose")
            counts = next(v for size, v, _ in sized(data, b) if size == "oi_10pct")
            data.block_unknown_capacity = not data.history_complete
            yield row.start, row.names, data, counts, "oi_10pct"


def run_book(m, signal, fallback):
    m.signals["preclose"] = signal
    windows, journal, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=fallback,
        additional={"quantity_guard": partial(diagnose, reference="global")},
        method_budgets=METHODS,
    )
    windows = windows.merge(risks(m, journal, trace), on="method", validate="one_to_one")
    guard = journal[journal.method.eq("quantity_guard")]
    if "global_upper_bp" in guard:
        active = guard.loc[guard.global_upper_bp.notna()]
    else:
        active = guard.iloc[:0]
    observed = bool(len(active))
    guard_row = windows.method.eq("quantity_guard")
    total = int(windows.loc[guard_row, "infeasible"].item())
    assert len(active) == int(windows.loc[guard_row, "decisions"].item())
    sunk = int(active.global_upper_bp.lt(-TOL).sum()) if observed else 0
    relaxed = int(active.relaxation_breach_bp.gt(TOL).sum()) if observed else 0
    assert sunk <= relaxed <= total
    windows.loc[
        guard_row,
        ["sunk_impossible", "relaxed_impossible", "unproven_integer_failures", "worst_combined_breach_bp"],
    ] = [sunk, relaxed, total - relaxed, active.exact_combined_breach_bp.max() if observed else 0.0]

    es_breach = active.forecast_excess_usd.mul(10000 / m.net_notional).gt(TOL)
    stress_breach = active.get("forecast_common_adverse_bp", pd.Series(index=active.index, dtype=float)).gt(
        TOL
    )
    counts = [
        int((es_breach & ~stress_breach).sum()),
        int((stress_breach & ~es_breach).sum()),
        int((stress_breach & es_breach).sum()),
    ]
    assert sum(counts) == total
    windows.loc[guard_row, ["selected_es_only", "selected_stress_only", "selected_both"]] = counts

    book_orders = {}
    for k, name, order in trace:
        book_orders[k, name] = order
    return windows, book_orders


def check_reference(result, reference):
    assert set(result.method) == set(reference.method)
    fields = [
        "net_gain_bp",
        "cost_saved_bp",
        "daily_pnl_bp",
        "alt_pnl_bp",
        "daily_tickets",
        "tickets",
        "infeasible",
    ]
    left, right = [f.set_index("method").sort_index() for f in [result, reference]]
    np.testing.assert_allclose(left[fields], right[fields], atol=2e-8, rtol=1e-11)


def run(year):
    priorfile = "us_guard_2024_windows.csv.gz" if year == 2024 else f"us_long_{year}_preclose_windows.csv.gz"
    baseline = pd.read_csv(HERE / priorfile)
    if year != 2024:
        baseline = baseline[baseline.boundary.eq("existing_mark")]
    wins = []
    errors = []
    impact = []
    for start, n, z, counts, size in books(year):
        m = Market(z, initial_lots=counts, existing_mark=True)
        pre, closing, ok, moves = surfaces(z, m)
        reference = baseline[
            (baseline.start == start)
            & (baseline.names == n)
            & (baseline.size_rule == size)
            & baseline.method.isin(METHODS)
        ]
        if year == 2024:
            original = Market(z, initial_lots=counts, existing_mark=False)
            check_reference(run_book(original, pre["linear"], not m.has_history)[0], reference)
        errors.append(accuracy(z, m, pre, closing, ok, moves).assign(start=start, year=year, names=n))
        control, orders = run_book(m, pre["linear"], not m.has_history)
        if year != 2024:
            check_reference(control, reference)
        for name in SIGNALS:
            w, chosen = (control, orders) if name == "linear" else run_book(m, pre[name], not m.has_history)
            m.signals["preclose"] = pre[name]
            impact.append(price_orders(m, z, w, chosen).assign(start=start, year=year, names=n, signal=name))
            for method in METHODS:
                pairs = [(q, orders[k, method]) for (k, meth), q in chosen.items() if meth == method]
                w.loc[w.method.eq(method), "changed_order_days_vs_linear"] = sum(
                    np.any(x != y) for x, y in pairs
                )
                w.loc[w.method.eq(method), "changed_orders_vs_linear"] = sum((x != y).sum() for x, y in pairs)
            wins.append(
                w.assign(
                    signal=name,
                    start=start,
                    terminal=str(m.dates[-1].date()),
                    year=year,
                    names=n,
                    size_rule=size,
                    daily_fallback=not m.has_history,
                )
            )
        print(year, start, n, flush=True)
    w = pd.concat(wins, ignore_index=True)
    w.to_csv(HERE / f"us_delta_{year}_windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(impact, ignore_index=True).to_csv(
        HERE / f"us_delta_{year}_impact.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.concat(errors).to_csv(
        HERE / f"us_delta_{year}_errors.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def summarize_pnl(w):
    assert not w.duplicated(["start", "names", "signal", "method"]).any()
    linear_daily = w.query("signal=='linear' and method=='daily'")[["start", "names", "daily_pnl_bp"]].rename(
        columns={"daily_pnl_bp": "linear_daily_pnl_bp"}
    )
    w = w.merge(linear_daily, on=["start", "names"], validate="many_to_one")
    np.testing.assert_allclose(
        w.alt_pnl_bp - w.linear_daily_pnl_bp, w.net_gain_bp + w.daily_pnl_bp - w.linear_daily_pnl_bp, atol=2e-8
    )
    rows = []
    for key, g in w.groupby(["year", "names", "signal", "method"]):
        g = g.sort_values("start")
        assert (g.terminal.iloc[:-1].to_numpy() <= g.start.iloc[1:].to_numpy()).all()
        d, a = top_mean(-g[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
        drop = []
        for j in g.index:
            q = g.drop(j)
            dd, aa = top_mean(-q[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
            drop.append((q.net_gain_bp.mean(), aa - dd))
        rows.append(
            dict(zip(["year", "names", "signal", "method"], key))
            | dict(
                windows=len(g),
                net_gain_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                gross_holding_gain_bp=g.gross_holding_gain_bp.mean(),
                daily_es95_bp=d,
                alt_es95_bp=a,
                es_change_bp=a - d,
                daily_pnl_bp=g.daily_pnl_bp.mean(),
                alt_pnl_bp=g.alt_pnl_bp.mean(),
                daily_tickets=g.daily_tickets.mean(),
                alt_tickets=g.tickets.mean(),
                infeasible=g.infeasible.sum(),
                daily_signal_pnl_shift_bp=(g.daily_pnl_bp - g.linear_daily_pnl_bp).mean(),
                gain_vs_linear_daily_bp=(g.alt_pnl_bp - g.linear_daily_pnl_bp).mean(),
                es_change_vs_linear_daily_bp=a - top_mean(-g.linear_daily_pnl_bp.to_numpy())[0],
                holding_tracking_rms_bp=np.sqrt(np.mean(g.gross_holding_gain_bp**2)),
                average_debt_pct=g.alt_avg_debt_pct.mean(),
                peak_debt_pct=g.alt_peak_debt_pct.max(),
                stress_down_iv_up_worst_bp=g.market_down_iv_up.max(),
                stress_up_iv_up_worst_bp=g.market_up_iv_up.max(),
                stress_largest_jump_worst_bp=g.largest_issuer_jump.max(),
                decisions=g.decisions.sum(),
                changed_order_days_vs_linear=g.changed_order_days_vs_linear.sum(),
                changed_orders_vs_linear=g.changed_orders_vs_linear.sum(),
                leave_one_gain_low_bp=min(x for x, _ in drop),
                leave_one_es_high_bp=max(y for _, y in drop),
                **{c + "_saved_bp": g[c + "_saved_bp"].mean() for c in COST},
            )
        )
        if key[-1] == "quantity_guard":
            rows[-1].update(
                selected_es_only=int(g.selected_es_only.sum()),
                selected_stress_only=int(g.selected_stress_only.sum()),
                selected_both=int(g.selected_both.sum()),
                sunk_impossible=int(g.sunk_impossible.sum()),
                relaxed_impossible=int(g.relaxed_impossible.sum()),
                unproven_integer_failures=int(g.unproven_integer_failures.sum()),
                worst_combined_breach_bp=g.worst_combined_breach_bp.max(),
            )
    pd.DataFrame(rows).to_csv(HERE / "us_delta_paired_summary.csv", index=False)


def summarize_error(errors):
    groups = []
    for key, g in errors.groupby(["year", "names", "signal", "subset"]):
        n = g.observations.sum()
        groups.append(
            dict(zip(["year", "names", "signal", "subset"], key))
            | dict(
                observations=n,
                windows=len(g),
                mae=g.abs_error.sum() / n,
                rmse=np.sqrt(g.squared_error.sum() / n),
                bias=g.signed_error.sum() / n,
                max_abs_error=g.max_abs_error.max(),
                notional_weighted_mae=g.weighted_abs_error.sum() / g.weight.sum(),
                **{
                    v: g[v].sum(min_count=1) / n
                    for v in ["last_leg_signed", "last_leg_abs", "close_residual_signed", "close_residual_abs"]
                },
            )
        )
    pd.DataFrame(groups).to_csv(HERE / "us_delta_accuracy.csv", index=False)


def summarize_impact(impact):
    impact_rows = []
    for key, g in impact.groupby(["year", "names", "signal", "method", "eta"]):
        ok = g.loc[g.verified]
        if ok.empty:
            continue
        # Price every coefficient on the same supported dates for an apples-to-apples comparison.
        reference = (
            impact[
                (impact.year == key[0])
                & (impact.names == key[1])
                & (impact.signal == key[2])
                & (impact.method == key[3])
                & (impact.eta == 0)
            ]
            .set_index("start")
            .loc[ok.start]
        )
        daily, alt = top_mean(-ok[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
        zero_daily, zero_alt = top_mean(-reference[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
        impact_rows.append(
            dict(zip(["year", "names", "signal", "method", "eta"], key))
            | dict(
                eligible_windows=len(g),
                priced_windows=len(ok),
                net_gain_bp=ok.net_gain_bp.mean(),
                es_change_bp=alt - daily,
                impact_saved_bp=ok.impact_saved_bp.mean(),
                matched_zero_net_gain_bp=reference.net_gain_bp.mean(),
                matched_zero_es_change_bp=zero_alt - zero_daily,
            )
        )
    pd.DataFrame(impact_rows).to_csv(HERE / "us_delta_impact_summary.csv", index=False)


def summarize_missing(w, years):
    missing_rows = []
    for year in sorted(set(years) & {2020, 2025}):
        cap = pd.read_csv(HERE / f"us_long_{year}_capacity.csv")
        openings = cap.query("size_rule=='oi_10pct' and horizon_within_source and status=='formed'")
        for key, g in w[(w.year == year) & w.method.ne("daily")].groupby(["names", "signal", "method"]):
            formed = set(openings.loc[openings.names.eq(key[0]), "start"])
            observed = set(g.start)
            assert observed <= formed and len(observed) == len(g)
            missing = sorted(formed - observed)
            missing_rows.append(
                dict(zip(["names", "signal", "method"], key))
                | dict(
                    year=year,
                    formed=len(formed),
                    valued=len(g),
                    missing=len(missing),
                    missing_starts="|".join(missing),
                    valued_mean_gain_bp=g.net_gain_bp.mean(),
                    missing_mean_gain_for_full_mean_zero_bp=-g.net_gain_bp.sum() / len(missing)
                    if missing
                    else np.nan,
                    max_fraction_of_full_es_mass_missing=min(1.0, len(missing) / (0.05 * len(formed))),
                )
            )
    pd.DataFrame(missing_rows).to_csv(HERE / "us_delta_missing_windows.csv", index=False)


def summarize(years=(2020, 2024, 2025)):
    def annual_files(tag):
        return pd.concat([pd.read_csv(HERE / f"us_delta_{y}_{tag}.csv.gz") for y in years], ignore_index=True)

    w = annual_files("windows")
    summarize_pnl(w)
    summarize_error(annual_files("errors"))
    summarize_impact(annual_files("impact"))
    summarize_missing(w, years)
    if 2020 in years:
        from style_calendar_bounds import simultaneous

        stress = (
            w[(w.year == 2020) & w.method.ne("daily")]
            .rename(columns={"signal": "delta_signal", "start": "signal"})
            .copy()
        )
        coverage = pd.read_csv(HERE / "us_long_2020_preclose_coverage.csv").rename(columns={"start": "signal"})
        assert (
            coverage.signal.nunique() == 25
            and stress.groupby(["names", "delta_signal", "method"]).ngroups == 16
        )
        stress["daily_loss_bp"] = -stress.daily_pnl_bp
        stress["alt_loss_bp"] = -stress.alt_pnl_bp
        pd.concat(
            [
                simultaneous(stress, coverage, b, group_columns=["names", "delta_signal", "method"])
                for b in (3, 6)
            ]
        ).to_csv(HERE / "us_delta_2020_calendar_bounds.csv", index=False)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("years", nargs="*", type=int, choices=None)
    cli.add_argument("--summarize", action="store_true")
    args = cli.parse_args()
    for year in args.years:
        if year not in (2020, 2024, 2025):
            raise ValueError(year)
        run(year)
    if args.summarize:
        summarize()
