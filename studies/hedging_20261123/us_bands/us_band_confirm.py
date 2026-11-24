"""Confirm the frozen 50-stock center band on complete, source-audited annual calendars."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.structural_tail_attribution import components, weights
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_band import decide
from us_bands.us_band_attribution import attribution
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_tail_fee import TicketMarket
from us_risk.us_tail_fee_study import frozen

YEARS = (2013, 2014, 2015)


def match_source_coverage(year, stage):
    source = pd.read_csv(HERE / f"us_earlier_source_{year}_coverage.csv").rename(
        columns={"strict_status": "original_status"}
    )
    fields = [
        "start",
        "terminal",
        "names",
        "status",
        "original_status",
        "formation_status",
        "source_sha256",
    ]
    pd.testing.assert_frame_equal(
        stage[fields].sort_values("start").reset_index(drop=True),
        source[fields].sort_values("start").reset_index(drop=True),
        check_dtype=False,
    )
    if (
        not source.source_ready.all()
        or source.source_stage.isin(["pending", "pending_close_audit"]).any()
    ):
        raise ValueError("the source coverage is not final")


METHODS = ("daily", "band02")
COSTS = ("commission", "equity_spread", "slippage", "impact", "funding")
PREFIX = "us_band_confirm"


def save(tag, frame):
    frame.to_csv(DATA / f"{PREFIX}_{tag}.csv", index=False, float_format="%.12g")


def score_book(z, lots):
    z.block_unknown_capacity = True
    m = TicketMarket(z, lots)
    if m.n != 50 or len(m.dates) != 11:
        raise ValueError(
            "confirmation requires the same fixed 50 names and ten subsequent closes"
        )
    # Neither policy consults a risk forecast. Both use all causal inputs to the unguarded stock rule.
    w, j, orders = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(METHODS, 0),
        session_rules={"band02": partial(decide, width=0.02)},
    )
    w = w.merge(risks(m, j, orders), on="method", validate="one_to_one")
    w = w.merge(attribution(m, orders, w), on="method", validate="one_to_one")
    for _, _, q in orders:
        assert not q[m.n :].any()
    np.testing.assert_allclose(
        w.net_gain_bp, w.cost_saved_bp + w.gross_holding_gain_bp, atol=5e-8
    )
    reprice = frozen(m, orders, w, methods=METHODS)
    return w, reprice


def run_stage(year):
    from us_market_data.us_earlier_source import planned_starts, stream

    dates = tuple(planned_starts(year))
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("stage requires audited local source inputs"),
    ):
        items = list(stream(year))
    if len(items) != len(dates) or [str(a) for a, _, _, _, _ in items] != list(dates):
        raise ValueError("stage does not cover exactly the registered annual calendar")
    windows, prices, coverage = [], [], []
    for start, n, z, lots, meta in items:
        if (
            n != 50
            or not meta["source_ready"]
            or meta["source_stage"] == "pending_close_audit"
            or meta["status"].startswith("pending")
        ):
            raise ValueError(f"source audit pending for {start}")
        ids = dict(
            year=year,
            start=start,
            names=n,
            terminal=meta["terminal"],
            status=meta["status"],
            original_status=meta["strict_status"],
            formation_status=meta["formation_status"],
            source_sha256=meta["source_sha256"],
        )
        if meta["status"] == "complete":
            # Record the multiplier path and actual strike for every stock and every date.
            digest = sha256()
            for array in (
                z.strike_path
                if hasattr(z, "strike_path")
                else np.broadcast_to(z.strike, (len(z.dates), n)),
                getattr(z, "contract_counts", np.ones((len(z.dates), n))),
                lots,
            ):
                digest.update(np.asarray(array, dtype="<f8").tobytes(order="C"))
            ids["contract_terms_sha256"] = digest.hexdigest()
        coverage.append(ids)
        if meta["status"] == "complete":
            w, r = score_book(z, lots)
            windows.append(w.assign(**ids))
            prices.append(r.assign(**ids))
    match_source_coverage(year, pd.DataFrame(coverage))
    if not windows:
        save(f"{year}_coverage", pd.DataFrame(coverage))
        raise ValueError("no source-supported books in this stage")
    for key, frame in (
        ("coverage", pd.DataFrame(coverage)),
        ("windows", pd.concat(windows)),
        ("repriced", pd.concat(prices)),
    ):
        save(f"{year}_{key}", frame)


def all_stages():
    def table(part):
        return pd.concat(
            [pd.read_csv(DATA / f"{PREFIX}_{year}_{part}.csv") for year in YEARS],
            ignore_index=True,
        )

    c, w, r = [table(part) for part in ("coverage", "windows", "repriced")]
    assert not c.duplicated(["start", "names"]).any() and c.names.eq(50).all()
    assert set(c.year) == set(YEARS) and c.groupby("year").start.nunique().ge(24).all()
    for year in YEARS:
        match_source_coverage(year, c[c.year.eq(year)])
    supported = c[c.status.eq("complete")]
    expect = set(
        zip(supported.start, supported.source_sha256, supported.contract_terms_sha256)
    )
    for name in METHODS:
        a = w[w.method.eq(name)]
        assert (
            not a.start.duplicated().any()
            and set(zip(a.start, a.source_sha256, a.contract_terms_sha256)) == expect
        )
    assert (
        set(r.method) == set(METHODS)
        and not r.duplicated(["start", "method", "minimum", "eta"]).any()
    )
    assert set(zip(r.start, r.source_sha256, r.contract_terms_sha256)) == expect
    return c, w, r


def missing_books(c, w):
    rows = []
    observed = w[w.method.eq("band02")].set_index("start")
    for name in ("all", *sorted(c.year.unique())):
        scheduled = c if name == "all" else c[c.year.eq(name)]
        formed = scheduled[scheduled.formation_status.eq("formed")]
        signed = formed[formed.status.eq("complete")]
        delta = observed.loc[signed.start, "net_gain_bp"]
        count = len(formed)
        if not count:
            continue
        missing = count - len(delta)
        total = delta.sum()
        row = dict(
            period=name,
            scheduled=len(scheduled),
            formed=count,
            valued=len(delta),
            unformed=len(scheduled) - count,
            missing=missing,
            sum_observed_gain_bp=total,
            mean_missing_gain_at_breakeven_bp=-total / missing if missing else np.nan,
            maximum_missing_es_weight=min(1, missing / (0.05 * count)),
        )
        for b in (1, 5, 10):
            row[f"lower_mean_if_abs_gain_le_{b}bp"] = (total - b * missing) / count
            row[f"upper_mean_if_abs_gain_le_{b}bp"] = (total + b * missing) / count
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(c, w, r):
    coverage_sensitivity = (
        missing_books(c, w) if "formation_status" in c else pd.DataFrame()
    )
    c = c.rename(columns={"start": "signal"})
    w = w[w.method.eq("band02")].copy().rename(columns={"start": "signal"})
    w["daily_loss_bp"], w["alt_loss_bp"] = -w.daily_pnl_bp, -w.alt_pnl_bp
    rows, intervals, tails, charged = [], [], [], []
    for scope, eligible in (
        ("verified", w),
        ("strict", w[w.original_status.eq("complete")]),
    ):
        if eligible.empty:
            continue
        groups = [("all", eligible, c)]
        for y in sorted(c.year.unique()):
            groups.extend(
                [
                    (str(y), eligible[eligible.year.eq(y)], c[c.year.eq(y)]),
                    (f"without_{y}", eligible[eligible.year.ne(y)], c[c.year.ne(y)]),
                ]
            )
        for label, g, planned in groups:
            if g.empty:
                continue
            b, a = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            ids = dict(period=label, scope=scope)
            row = ids | dict(
                windows=len(g),
                planned=planned.signal.nunique(),
                tail_mass=0.05 * len(g),
                net_gain_bp=g.net_gain_bp.mean(),
                holding_gain_bp=g.gross_holding_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                daily_es_bp=b,
                alt_es_bp=a,
                es_change_bp=a - b,
                daily_fills=g.daily_tickets.mean(),
                alt_fills=g.tickets.mean(),
                mean_nominal_usd=g.nominal_usd.mean(),
                tracking_rms_bp=np.sqrt(np.mean(g.gross_holding_gain_bp**2)),
                worst_stress_up_iv_bp=g.market_up_iv_up.max(),
                peak_debt_pct=g.alt_peak_debt_pct.max(),
                rejected=g.rejected.sum(),
                terminal_unmatched=int(g.end_remaining_shares.gt(0).sum()),
            )
            row.update({k + "_saved_bp": g[k + "_saved_bp"].mean() for k in COSTS})
            rows.append(
                row
                | components(
                    g.daily_loss_bp,
                    g.alt_loss_bp,
                    g.cost_saved_bp,
                    g.gross_holding_gain_bp,
                )
            )
            if label == "all" or label.isdigit():
                for block in (3, 6):
                    result = simultaneous(
                        g,
                        planned,
                        block,
                        group_columns=["names", "method"],
                        require_joint_coverage=True,
                        strata_column="year",
                    )
                    intervals.append(result.assign(**ids))
                for ledger, loss in (
                    ("daily", g.daily_loss_bp),
                    ("band02", g.alt_loss_bp),
                ):
                    prob = weights(loss)
                    for k in np.flatnonzero(prob):
                        h = g.iloc[k]
                        tails.append(
                            ids
                            | dict(
                                ledger=ledger,
                                signal=h.signal,
                                weight=prob[k],
                                loss_bp=loss.iloc[k],
                                net_gain_bp=h.net_gain_bp,
                                cost_saved_bp=h.cost_saved_bp,
                                holding_gain_bp=h.gross_holding_gain_bp,
                            )
                        )
            re = r[r.start.isin(g.signal) & r.method.eq("band02")]
            for (eta, minimum), s in re.groupby(["eta", "minimum"]):
                assert set(s.start) == set(g.signal) and len(s) == len(g)
                bd, al = top_mean(-s[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
                charged.append(
                    ids
                    | dict(
                        eta=eta,
                        minimum=minimum,
                        windows=len(s),
                        net_gain_bp=s.net_gain_bp.mean(),
                        cost_saved_bp=s.cost_saved_bp.mean(),
                        daily_es_bp=bd,
                        alt_es_bp=al,
                        es_change_bp=al - bd,
                    )
                )
    return dict(
        summary=pd.DataFrame(rows),
        bounds=pd.concat(intervals),
        tail_dates=pd.DataFrame(tails),
        fee_sensitivity=pd.DataFrame(charged),
        missing_books=coverage_sensitivity,
    )


def regression():
    from us_risk.us_reset_study import read
    from us_reset_data import panels

    c, w, r = [
        read("complement", tag).query("names==50")
        for tag in ("coverage", "windows", "repriced")
    ]
    # A read-only regression on the already published cohort. It never scores the earlier confirmation.
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("unexpected external query"),
    ):
        entry = next(
            (row, z, lots)
            for row, z, lots in panels("complement")
            if row["names"] == 50 and row["status"] == "complete"
        )
        row, z, lots = entry
        actual, _ = score_book(z, lots)
    expected = (
        w[w.start.eq(row["start"]) & w.method.isin(METHODS)]
        .set_index("method")
        .loc[list(METHODS)]
    )
    check = actual.set_index("method").loc[list(METHODS)]
    for col in (
        "net_gain_bp",
        "daily_pnl_bp",
        "alt_pnl_bp",
        "impact_bp",
        "cost_saved_bp",
        "tickets",
        "rejected",
        "market_up_iv_up",
    ):
        np.testing.assert_allclose(check[col], expected[col], rtol=0, atol=5e-8)
    out = (
        summarize(c, w, r)["summary"]
        .query("scope=='verified' and period=='all'")
        .iloc[0]
    )
    previous = (
        read("complement", "summary")
        .query("names==50 and method=='band02' and scope=='verified'")
        .iloc[0]
    )
    np.testing.assert_allclose(
        [out.net_gain_bp, out.es_change_bp],
        [previous.mean_net_bp, previous.es_diff_bp],
        atol=3e-8,
    )
    print(
        "Reconciled mechanical orders, costs, absolute tails and repricing on the earlier published cohort."
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("stage", "summarize", "check"))
    cli.add_argument("--year", type=int, choices=YEARS)
    args = cli.parse_args()
    if args.action == "check":
        regression()
    elif args.action == "stage":
        if args.year is None:
            cli.error("stage requires --year")
        run_stage(args.year)
    else:
        for key, tab in summarize(*all_stages()).items():
            save(key, tab)
