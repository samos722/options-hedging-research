"""Cross-check real and synthetic account entry points, time splits and probability witnesses."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from portfolio_methods.paired_tv import PairedBudget
from us_bands.us_directional_bands import WIDTHS, read
from us_fixed_book import simulate, read_bundle, export
from us_fixed_book_checks import write_example, write_historical_bundle, independent
from us_risk.us_paired_budget import load_exports, evaluate
from us_risk.us_renewal import source


def check_orders(folder):
    tables, _ = simulate(folder, directional_bands=True)
    independent(folder, tables, center_band=True)
    m, _, _, _, _ = read_bundle(folder, center_band=True)
    o = tables["orders"]
    for (method, day), part in o[o.kind.eq("stock")].groupby(["method", "date"]):
        k = m.dates.get_loc(day)
        g = part.set_index("asset").reindex(m.assets[: m.n])
        held = g.shares_before.to_numpy()
        covered = 100 * m.contracts[k]
        raw = g.option_delta.to_numpy()
        target = np.floor(raw * covered + 0.5)
        gap = target - held
        qty = np.clip(gap, -g.capacity_shares.to_numpy(), g.capacity_shares.to_numpy())
        if method != "daily" and k < len(m.dates) - 1:
            buy, sell = WIDTHS[method]
            qty = np.where(
                (raw > held / covered + buy) | (raw < held / covered - sell), qty, 0
            )
        np.testing.assert_array_equal(qty, g.requested_shares)
    return tables


def check_archived_split():
    parts = []
    for year in (2013, 2014, 2015):
        w = read(f"{year}_windows")
        for q in ("mid", "both_ask"):
            shift = w.both_ask_shift_bp if q == "both_ask" else 0.0
            parts.append(
                w.assign(
                    start=pd.to_datetime(w.start),
                    terminal=pd.to_datetime(w.terminal),
                    convention=q,
                    daily_loss_bp=-w.daily_pnl_bp + shift,
                    alt_loss_bp=-w.alt_pnl_bp + shift,
                    fee_schedule="research",
                )
            )
    t = pd.concat(parts)
    r = evaluate(t, "2013-12-31", 0.01, 0.0)[0]
    f = read("selection").query("radius==.01 and allowance_bp==0 and chosen").iloc[0]
    assert (
        r["train_windows"] == 23
        and r["test_windows"] == 46
        and r["straddling_windows"] == 0
        and r["selected"] == f.method
    )
    for q, col in (("mid", "worst_es_mid_bp"), ("ask", "worst_es_both_ask_bp")):
        ref = (
            read("bounds")
            .query(
                "period=='early' and method==@f.method and radius==.01 and quote==@q"
            )
            .iloc[0]
        )
        np.testing.assert_allclose(r["holdout"][col], ref.worst_es_change_bp, atol=1e-7)
        np.testing.assert_allclose(
            r["holdout"]["worst_mean_gain_bp"], ref.worst_gain_bp, atol=1e-7
        )
    result = evaluate(t, "2013-01-09", 0.01, 0.0)[0]
    assert result["train_windows"] == 0 and result["straddling_windows"] == 1


def check_witnesses():
    f = read("witnesses")
    ts = read("bounds")
    for key, g in f.groupby(["period", "names", "method", "quote", "metric"]):
        period, n, m, quote, metric = key
        years = [2014, 2015] if period == "early" else [2019, 2021, 2023, 2025]
        raw = pd.concat([read(f"{y}_windows") for y in years])
        t = raw[raw.names.eq(n) & raw.method.eq(m)].set_index("start").sort_index()
        if period == "late_common":
            t = t.loc[
                sorted(
                    set(raw[raw.names.eq(50)].start) & set(raw[raw.names.eq(100)].start)
                )
            ]
        shift = t.both_ask_shift_bp if quote == "ask" else 0.0
        model = PairedBudget(
            (-t.daily_pnl_bp + shift).to_numpy(), (-t.alt_pnl_bp + shift).to_numpy()
        )
        weights = pd.Series(model.p0.copy(), index=t.index)
        weights.loc[g.start] = g.weight_after.to_numpy()
        assert (
            abs(weights.sum() - 1) < 1e-8
            and model.radius(weights.to_numpy()) <= 0.0100001
        )
        score = (
            model.es_gap(weights.to_numpy())
            if metric == "es"
            else weights.to_numpy() @ model.gain
        )
        target = ts.query(
            "period==@period and names==@n and method==@m and quote==@quote and radius==.01"
        ).iloc[0]
        np.testing.assert_allclose(
            score,
            target.worst_es_change_bp if metric == "es" else target.worst_gain_bp,
            atol=2e-7,
        )


def main(licensed):
    check_archived_split()
    check_witnesses()
    with TemporaryDirectory() as d:
        root = Path(d)
        folder = root / "input"
        write_example(folder)
        check_orders(folder)
        out = root / "output"
        export(folder, out, directional_bands=True)
        f = load_exports([out])
        result = evaluate(f, "2030-01-01", 0.01, 0.0)[0]
        assert (
            result["train_windows"] == 1
            and result["test_windows"] == 0
            and result["holdout"] is None
        )
        try:
            load_exports([out, out])
        except ValueError as e:
            assert "one book" in str(e)
        else:
            raise AssertionError("duplicate calendar book was counted twice")
        if licensed:
            for y, day, n in ((2014, "2014-05-28", 50), (2023, "2023-01-03", 100)):
                meta, z, lots = next(
                    x for x in source(y) if x[0]["start"] == day and x[0]["names"] == n
                )
                assert meta["status"] == "complete"
                where = root / day
                write_historical_bundle(where, z, lots)
                actual = check_orders(where)["summary"].set_index("method").sort_index()
                old = (
                    read(f"{y}_windows")
                    .query("start==@day and names==@n")
                    .set_index("method")
                    .sort_index()
                )
                fields = [
                    "alt_pnl_bp",
                    "cost_saved_bp",
                    "net_gain_bp",
                    "impact_bp",
                    "tickets",
                    "rejected",
                ]
                np.testing.assert_allclose(
                    actual[fields], old[fields], atol=2e-7, rtol=0
                )
    print(
        "Checked dated selection, out-of-time evaluation, paired probability witnesses and every submitted stock order."
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--licensed", action="store_true")
    main(parser.parse_args().licensed)
