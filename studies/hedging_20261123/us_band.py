"""Replay fixed per-name delta bands, a conditional portfolio ES guard and a two-ETF overlay."""

from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd

from conditional_tail_policy import etf_cover
from delta_bands import DATA
from split_policy import HERE
from us_bands.us_band_attribution import attribution, summarize_attribution
from us_bands.us_band_fees import commission_paths
from us_bands.us_guard_optimizer import TOL
from us_bands.us_guard_study import risks
from us_portfolios.us_industry_impact import price_orders
from us_joint_hedge import BP, Market, full_order
from us_joint_run import match_daily_inventory, replay
from us_market_data.us_reentry import COST_RULES, KEY, RecoveryMarket, entry_order, panels

WIDTHS = {"band02": 0.02, "band05": 0.05, "band10": 0.10}
GUARDS = ("band05_es", "band05_es_etf")
COMPLEX = ("expanded_es", "expanded_cost")
SIMPLE = ("alternate", *WIDTHS, *GUARDS)
YEARS = (2020, 2021, 2022, 2024, 2025)


def band_trade(signal, exposure_shares, held, full, width):
    """Round the order only after comparing the raw delta with actual hedge shares."""
    center = held / exposure_shares
    # Compare directly with the two represented endpoints so the first float beyond either one trades.
    outside = (signal > center + width) | (signal < center - width)
    return np.where(outside, full, 0.0)


def decide(
    m, k, book, info, scene, budget, ref, daily, *, width, guard=False, etfs=False
):
    spot, target, limit, _, live = info
    follow = match_daily_inventory(book, ref, daily, limit)
    log = dict(
        stock="band",
        overlay="close",
        risk_checked=False,
        infeasible=False,
        forecast_excess_usd=np.nan,
        band_admitted=False,
        etf_attempt=False,
        etf_admitted=False,
    )
    if guard and (scene is None or not live):
        return follow, log | {"stock": "follow"}
    q = full_order(book, info)
    signal = m.signals["preclose" if live else "prior"][k]
    n = m.n
    q[:n] = band_trade(signal, 100 * m.contracts[k], book.held[:n], q[:n], width)
    if not guard:
        return q, log
    tol = TOL * m.net_notional / BP
    excess = scene.score(q[None, :], book)[0][0] - budget
    log.update(risk_checked=True, band_excess_bp=excess * BP / m.net_notional)
    if excess <= tol:
        return q, log | {"band_admitted": True, "forecast_excess_usd": excess}

    if etfs:
        log["etf_attempt"] = True
        held = book.held[n:]
        low = np.maximum(0, held - limit[n:]) * spot[n:]
        high = (held + limit[n:]) * spot[n:]
        residual = (target - book.held[:n] - q[:n]) * spot[:n]
        funds = etf_cover(residual, m.cov[:n, n:], m.cov[n:, n:], low, high)
        proposed = np.floor(funds / spot[n:] + 0.5) - held
        unconstrained = np.linalg.lstsq(
            m.cov[n:, n:], m.cov[n:, :n] @ residual, rcond=None
        )[0]
        log["etf_unconstrained_negative"] = bool((unconstrained < -1e-7).any())
        log["etf_candidate_changed"] = bool(np.any(q[n:] != proposed))
        q[n:] = proposed
        assert (np.abs(q[n:]) <= limit[n:]).all() and (q[n:] + held >= 0).all()
        extra = scene.score(q[None, :], book)[0][0] - budget
        log["overlay_es_change_bp"] = (extra - excess) * BP / m.net_notional
        if extra <= tol:
            return q, log | {
                "overlay": "cover",
                "etf_admitted": True,
                "forecast_excess_usd": extra,
            }
    final = scene.score(follow[None, :], book)[0][0] - budget
    return follow, log | {
        "stock": "follow",
        "forecast_excess_usd": final,
        "infeasible": final > tol,
    }


def study(year):
    windows, impacts, journals = [], [], []
    traits = []
    fees = []
    quote_records = []
    fresh = year == 2021
    policies = {name: partial(decide, width=b) for name, b in WIDTHS.items()}
    policies.update(
        {
            name: partial(decide, width=0.05, guard=True, etfs=(name == GUARDS[1]))
            for name in GUARDS
        }
    )
    programs = (
        {
            name: partial(
                entry_order,
                extended=True,
                common_shock=True,
                require_all=False,
                fee_objective=name in COST_RULES,
            )
            for name in COMPLEX
        }
        if fresh
        else {}
    )
    methods = dict.fromkeys(("daily", *SIMPLE, *programs), 0)
    if fresh:
        control = pd.read_csv(HERE / f"us_long_{year}_preclose_windows.csv.gz").query(
            "boundary=='existing_mark' and size_rule=='oi_10pct' and method=='daily'"
        )
    else:
        control = pd.read_csv(HERE / f"us_reentry_{year}_windows.csv.gz").query(
            "method=='daily'"
        )
    names = ["start", "names", "size_rule"] if fresh else [*KEY, "start"]
    control = control.set_index(names)
    for meta, z, counts in panels(year):
        m = (
            RecoveryMarket(z, counts)
            if fresh
            else Market(z, counts, existing_mark=True)
        )
        w, j, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=not m.has_history,
            additional=programs,
            method_budgets=methods,
            rejoin_methods=(*GUARDS, *programs),
            session_rules=policies,
        )
        previous = control.loc[tuple(meta[c] for c in names)]
        daily = w.set_index("method").loc["daily"]
        for col in (
            "daily_pnl_bp",
            "daily_tickets",
            "nominal_usd",
            "funding_bp",
            "commission_bp",
        ):
            np.testing.assert_allclose(daily[col], previous[col], rtol=0, atol=2e-8)
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        keep = [
            "k",
            "date",
            "method",
            "stock",
            "overlay",
            "stock_tickets",
            "etf_tickets",
            "wealth_bp",
            "risk_checked",
            "band_admitted",
            "etf_attempt",
            "etf_admitted",
            "infeasible",
            "forecast_excess_usd",
            "band_excess_bp",
            "etf_unconstrained_negative",
            "etf_candidate_changed",
            "overlay_es_change_bp",
        ]
        for col in ("band_admitted", "etf_attempt", "etf_admitted", "risk_checked"):
            count = j.loc[j[col].eq(True)].groupby("method").size() if col in j else {}
            w[col] = w.method.map(count).fillna(0).astype(int)
        w["effective_names"] = 1 / np.sum(
            (100 * counts * m.mid[0, : m.n] / m.net_notional) ** 2
        )
        half = (
            50
            * m.contracts[-1]
            * (m.option_ask[-1] - m.option_bid[-1])
            * BP
            / m.net_notional
        )
        ids = z.optionid.reindex(z.names)
        assert (
            ids.is_unique
            and ids.notna().all()
            and np.isfinite(half).all()
            and (half >= 0).all()
        )
        quote_records.append(
            (meta, str(m.dates[-1].date()), pd.Series(half, index=ids.to_numpy()))
        )
        fees.append(commission_paths(m, trace, w).assign(**meta))
        traits.append(
            attribution(m, trace, w)
            .merge(
                w[
                    [
                        "method",
                        "effective_names",
                        "nominal_usd",
                        "cost_saved_bp",
                        "net_gain_bp",
                    ]
                ],
                on="method",
                validate="one_to_one",
            )
            .assign(**meta)
        )
        windows.append(
            w.assign(
                **meta, terminal=str(m.dates[-1].date()), fallback=not m.has_history
            )
        )
        impacts.append(
            price_orders(m, z, w, {(k, name): q for k, name, q in trace}).assign(**meta)
        )
        journals.append(j.reindex(columns=keep).assign(**meta))
    for tag, parts in (("windows", windows), ("impact", impacts), ("orders", journals)):
        pd.concat(parts, ignore_index=True).to_csv(
            DATA / f"us_band_{year}_{tag}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    pd.concat(fees, ignore_index=True).to_csv(
        DATA / f"us_band_{year}_fee_paths.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    from us_bands.us_band_qualification import verify_marks

    verify_marks(quote_records).to_csv(DATA / f"us_band_{year}_quotes.csv", index=False)
    trait_windows = pd.concat(traits, ignore_index=True)
    trait_windows.to_csv(
        DATA / f"us_band_{year}_attribution.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    summarize_attribution(trait_windows).to_csv(
        DATA / f"us_band_{year}_factors.csv", index=False
    )
    print(year, len(windows), "valued books")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", type=int, nargs="+", choices=YEARS)
    for year in parser.parse_args().years:
        study(year)
