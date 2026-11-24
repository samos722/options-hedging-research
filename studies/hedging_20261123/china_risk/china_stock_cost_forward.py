"""Score the frozen 50-name Shenzhen book with point-in-time masks and dated cash rights."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd

from china_portfolios.china_band_forward import journal
from china_forward_replay import DistributionAccount, event_schedule
from china_preclose_data import CACHE as BAR_CACHE, VERSIONS
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_risk.china_stock_cost import assign_tail_order, tail_averages
from china_risk.china_stock_subset import assign, policy
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast, historical_bars
from provider_audit import OUT
from size_execution import BP, account, compare

METHODS = ("band02", "subset", "fees_es", "fees_all_tails")


@lru_cache(None)
def historical_directions():
    from china_market_data.china_independent_source import NAMES, tables, verified

    source = verified(OUT / "china_historical_universe" / "shenzhen_a_2025.csv")
    fields = ["stkcd", "trddt", "dnshrtrd", "filling", "clsprc", "limitup", "limitdown"]
    old = pd.read_csv(
        source, usecols=fields, dtype={"stkcd": str}, parse_dates=["trddt"]
    )
    old = old[old.stkcd.isin(NAMES)].copy()
    active = old.filling.eq(0) & old.dnshrtrd.gt(0)
    known = (
        old[["filling", "dnshrtrd", "clsprc", "limitup", "limitdown"]]
        .notna()
        .all(axis=1)
    )
    known &= old.limitup.gt(0) & old.limitdown.gt(0)
    old["buy"] = (active & old.clsprc.lt(old.limitup - 0.005 - 1e-9)).where(known)
    old["sell"] = (active & old.clsprc.gt(old.limitdown + 0.005 + 1e-9)).where(known)
    t = tables()
    return [
        pd.concat(
            [
                old.pivot(index="trddt", columns="stkcd", values=side)[NAMES],
                t[side][NAMES],
            ]
        )
        for side in ("buy", "sell")
    ]


def select(p, src, hist):
    ann = {}
    for r in src["events"].itertuples():
        if r.announcement < p.dates[0]:
            ann.setdefault((r.symbol, r.ex), []).append((r.announcement, r.cash))
    diag, paths = forecast(p, hist, ann, stock_paths=True, with_savings=True)
    n = len(p.members)
    masks = {"band02": np.ones(n, bool)}
    predicted = {}
    for name, solver in (
        ("subset", assign),
        ("fees_es", assign),
        ("fees_all_tails", assign_tail_order),
    ):
        if paths is None:
            masks[name] = np.zeros(n, bool)
        else:
            w, g, saving = paths
            mask, stats = solver(
                w, g, objective=None if name == "subset" else saving.mean(axis=0)
            )
            direct = forecast(p, hist, ann, band_stocks=mask)
            np.testing.assert_allclose(
                [
                    stats["predicted_net_bp"],
                    stats["predicted_es_diff_bp"],
                    (saving @ mask).mean(),
                ],
                [
                    direct["predicted_net_bp"],
                    direct["predicted_es_diff_bp"],
                    direct["predicted_saved_bp"],
                ],
                atol=2e-8,
                rtol=0,
            )
            if name == "fees_all_tails":
                assert (tail_averages(-w - g @ mask) - tail_averages(-w)).max() <= 1e-9
            masks[name] = mask
            predicted[name] = direct
    predicted["band02"] = diag
    return diag, masks, predicted


def paired(p, src, masks, ex, taxes, *, methods=METHODS):
    n = len(p.members)
    setup = (p, CAPITAL, 1, np.zeros((2, n)), "lag_limits_long")
    schedule = event_schedule(p, src["events"])
    result = {}
    tapes = []
    for name in ("daily", *methods):
        dist = DistributionAccount(p.dates, schedule)
        states, orders = [], []
        selected = None if name == "daily" else policy(masks[name], np.full(n, 1 / n))
        ledger = account(
            *setup,
            execution=ex,
            sell_tax=taxes,
            distribution_account=dist,
            joint_policy=selected,
            state_history=states,
            audit=orders,
        )
        days = journal(p, ex, taxes, states, orders, ledger, dist, name, [])
        tapes.extend(days)
        if name == "daily":
            base = ledger
        metrics = compare(base, ledger)
        assert len(days) == 10
        result[name] = metrics | dict(
            peak_debt_pct=max(max(0, -cash) for _, cash in states) * 100,
            ending_receivable_bp=dist.receivable * BP,
        )
    return result, tapes


def history(p, src, bar_lookup):
    from china_market_data.china_independent_source import ASSETS

    hist = src["history_returns"]
    if hist.index[-1] != p.dates[0] or len(hist) != 120 or list(hist.columns) != ASSETS:
        raise ValueError("Opening-date history or fixed roster mismatch")
    data = hist[p.members].to_numpy()
    np.testing.assert_array_equal(data, p.history_returns[:, : len(p.members)])
    buy, sell = historical_directions()
    return historical_bars(
        p.members, hist.index, data, src["panels"][6], buy, sell, bar_lookup
    )


def score():
    import json
    from china_market_data.china_independent_source import BASE, NAMES, CALENDAR, load

    # Both registered caches are reductions of the exact same full minute files.
    for code in NAMES:
        for kind in ("", "recent"):
            ends = [
                folder / VERSIONS["stock"] / kind / (code + ".json")
                for folder in (BASE / "minutes", BAR_CACHE)
            ]
            hashes = [
                json.loads(path.read_text())["full_sha256"] if path.is_file() else None
                for path in ends
            ]
            if hashes[0] != hashes[1] or (kind == "" and hashes[0] is None):
                raise ValueError(f"Source mismatch for {code} {kind}")
    bars = bars_for_year(2026)
    rows, coverage, journals = [], [], []
    for day in CALENDAR[:-1]:
        e, c, p, src = load(day)
        row = dict(
            signal=e["signal"],
            terminal=e["terminal"],
            roster_asof=e["roster_asof"],
            status=e["status"],
        )
        if p is not None:
            hist = history(p, src, bars)
            diag, masks, predicted = select(p, src, hist)
            row.update(
                reason=diag["reason"],
                paths=diag["paths"],
                known_history_days=diag["known_history_days"],
                cash_events=len(src["events"]),
            )

            def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
                return paired(path, src, masks, ex, taxes)

            ledgers, tape = intraday_window(
                e, c, p, src, last_trade=True, evaluator=evaluate
            )
            journals.extend(dict(signal=e["signal"]) | r for r in tape)
            for name, metrics in ledgers.items():
                mask = masks.get(name, np.zeros(len(p.members), bool))
                pred = predicted.get(name, {})
                rows.append(
                    row
                    | dict(
                        method=name,
                        selected_names=int(mask.sum()),
                        mask_fingerprint=sha256(mask.tobytes()).hexdigest()[:16],
                        predicted_saving_bp=pred.get("predicted_saved_bp", 0.0),
                        predicted_net_bp=pred.get("predicted_net_bp", 0.0),
                        predicted_es_diff_bp=pred.get("predicted_es_diff_bp", 0.0),
                    )
                    | metrics
                )
        coverage.append(row)
    for kind, records in (("coverage", coverage), ("windows", rows)):
        pd.DataFrame(records).to_csv(
            DATA / f"china_stock_cost_forward_{kind}.csv",
            index=False,
            float_format="%.12g",
        )
    pd.DataFrame(journals).to_csv(
        DATA / "china_stock_cost_forward_days.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )


def summary():
    wc = pd.read_csv(DATA / "china_stock_cost_forward_coverage.csv")
    w = pd.read_csv(DATA / "china_stock_cost_forward_windows.csv")
    ok = wc[wc.status.eq("verified")]
    assert len(wc) == 12 and set(w.signal) == set(ok.signal) and len(w) == len(ok) * 5
    rows = []
    for method, g in w.groupby("method"):
        daily, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
        np.testing.assert_allclose(
            g.net_gain_bp, g.cost_saved_bp - g.D_bp, atol=2e-8, rtol=0
        )
        rows.append(
            dict(
                method=method,
                scheduled=len(wc),
                valued=len(g),
                forecast_books=g.reason.eq("forecast").sum(),
                selected_names=g.selected_names.mean(),
                net_gain_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                holding_gain_bp=-g.D_bp.mean(),
                fills_saved=(g.daily_fills - g.alt_fills).mean(),
                daily_es_bp=daily,
                candidate_es_bp=alt,
                es_change_bp=alt - daily,
                tail_mass=0.05 * len(g),
                daily_worst_date=g.loc[g.daily_loss_bp.idxmax(), "signal"],
                candidate_worst_date=g.loc[g.alt_loss_bp.idxmax(), "signal"],
            )
        )
    pd.DataFrame(rows).to_csv(
        DATA / "china_stock_cost_forward_summary.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["score", "summary"])
    if parser.parse_args().action == "score":
        score()
    summary()
