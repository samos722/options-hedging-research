"""Replay five older, disjoint common-volatility episodes on a frozen Shenzhen roster."""

from argparse import ArgumentParser
from hashlib import sha256

import numpy as np
import pandas as pd

from china_risk.china_stock_cost_forward import history
from china_risk.china_stock_subset import assign
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast, historical_bars
from provider_audit import OUT


def historical_panels(year, members):
    from china_market_data.china_independent_source import verified

    fields = [
        "stkcd",
        "trddt",
        "filling",
        "dnshrtrd",
        "clsprc",
        "adjprcwd",
        "limitup",
        "limitdown",
        "dretwd",
    ]
    frames = []
    calendars = []
    for archive_year in range(year - 5, year):
        path = verified(OUT / "china_historical_universe" / f"shenzhen_a_{archive_year}.csv")
        raw = pd.read_csv(
            path, usecols=fields, dtype={"stkcd": str}, parse_dates=["trddt"]
        )
        active = raw.filling.eq(0) & raw.dnshrtrd.gt(0)
        calendars.append(
            pd.DatetimeIndex(raw.loc[active, "trddt"].unique()).sort_values()
        )
        frames.append(raw[raw.stkcd.isin(members)].copy())
    dates = calendars[0].append(calendars[1:])
    rows = pd.concat(frames, ignore_index=True)
    active = rows.filling.eq(0) & rows.dnshrtrd.gt(0)
    known = (
        rows[["filling", "dnshrtrd", "clsprc", "limitup", "limitdown"]]
        .notna()
        .all(axis=1)
    )
    known &= (rows[["limitup", "limitdown", "clsprc"]] > 0).all(axis=1)
    rows["buy"] = (active & rows.clsprc.lt(rows.limitup - 0.005 - 1e-9)).where(known)
    rows["sell"] = (active & rows.clsprc.gt(rows.limitdown + 0.005 + 1e-9)).where(known)

    def panel(col):
        return rows.pivot(index="trddt", columns="stkcd", values=col).reindex(
            index=dates, columns=members
        )

    returns = panel("adjprcwd").pct_change(fill_method=None)
    reference = panel("dretwd")
    close = panel("clsprc")
    return dates, returns, reference, close, panel("buy"), panel("sell")


def long_history():
    from china_market_data.china_independent_source import NAMES

    dates, returns, reference, close, buy, sell = historical_panels(2026, NAMES)
    # Both vendor fields have finite stored precision. Quantify discrepancies separately.
    comparable = np.isfinite(returns) & np.isfinite(reference)
    difference = (returns - reference).abs()
    metadata = pd.DataFrame(
        {
            "complete_return_cells": np.isfinite(returns).sum(axis=1),
            "vendor_comparisons": comparable.sum(axis=1),
            "vendor_diff_gt_1bp": (comparable & difference.gt(0.0001)).sum(axis=1),
            "max_vendor_diff_bp": difference.where(comparable).max(axis=1) * 10000,
        },
        index=dates,
    )
    bundle = historical_bars(
        NAMES,
        dates,
        returns.to_numpy(),
        close,
        buy,
        sell,
        bars_for_year(2025, first_year=2021),
        days=len(dates),
    )
    return dates, bundle, metadata


def worst_blocks(returns, eligible, count=5):
    if len(returns) < 10:
        raise ValueError("At least ten dated market sessions required")
    ix = np.arange(len(returns) - 9)[:, None] + np.arange(10)
    valid = (np.isfinite(returns) & (returns > -1)).all(axis=1)
    common = returns.mean(axis=1)
    score = np.square(common[ix]).sum(axis=1)
    complete = valid[ix].all(axis=1)
    candidates = np.flatnonzero((valid & eligible)[ix].all(axis=1))
    ordered = candidates[np.argsort(-score[candidates], kind="stable")]
    selected = []
    used = np.zeros(len(returns), bool)
    for start in ordered:
        if not used[ix[start]].any():
            selected.append(start)
            used[ix[start]] = True
            if len(selected) == count:
                break
    return (
        ix[selected],
        score[selected],
        dict(
            sessions=len(returns),
            ten_day_windows=len(ix),
            valid_return_windows=complete.sum(),
            replayable_windows=len(candidates),
            max_common_daily_data=score[complete].max() if complete.any() else np.nan,
            max_common_replayable=score[ordered[0]] if len(ordered) else np.nan,
        ),
    )


def measured():
    files = ["forward_windows", "deliveries_windows", "november"]
    frame = pd.concat(
        [pd.read_csv(DATA / f"china_stock_cost_{name}.csv") for name in files]
    )
    return frame.query("method=='fees_es'").set_index("signal", verify_integrity=True)


def score():
    from china_market_data.china_independent_source import CALENDAR, NAMES, load
    from china_market_data.china_independent_source_nov import START, load as load_nov
    from china_risk.china_stock_cost_november import opening_history as history_nov

    dates, archive, metadata = long_history()
    measured_rows = measured()
    recent_bars = bars_for_year(2026)
    cases = []
    coverage = []
    for stamp in [*CALENDAR[:-1], pd.Timestamp(START)]:
        if stamp == pd.Timestamp(START):
            e, _, p, src = load_nov()
            ordinary = history_nov(p, src)
        else:
            e, _, p, src = load(stamp, share_delivery_ledger=True)
            ordinary = history(p, src, recent_bars)
        key = e["signal"]
        assert list(p.members) == list(NAMES) and p.weights is None
        cutoff = src["history_returns"].index.min()
        keep = dates < cutoff
        eligible = archive[5] & keep
        ix, scores, counts = worst_blocks(archive[0][keep], eligible[keep])
        selected_meta = metadata.loc[keep]
        counts.update(
            incomplete_return_sessions=int(
                (selected_meta.complete_return_cells < len(NAMES)).sum()
            ),
            vendor_comparisons=int(selected_meta.vendor_comparisons.sum()),
            vendor_diff_gt_1bp=int(selected_meta.vendor_diff_gt_1bp.sum()),
            max_vendor_diff_bp=selected_meta.max_vendor_diff_bp.max(),
        )
        ann = {}
        for row in src["events"].itertuples():
            if row.announcement < stamp:
                ann.setdefault((row.symbol, row.ex), []).append(
                    (row.announcement, row.cash)
                )
        diag, paths = forecast(p, ordinary, ann, stock_paths=True, with_savings=True)
        w, g, saving = paths
        mask, _ = assign(w, g, objective=saving.mean(axis=0))
        if stamp == CALENDAR[0]:
            from portfolio_methods.horizon_band import blocks

            gross, indices = blocks(ordinary[0], ordinary[5])
            aligned = (gross - 1, *ordinary[1:])
            direct, charges = forecast(
                p, aligned, ann, band_stocks=mask, stress_index=indices
            )
            np.testing.assert_allclose(direct[0], w, rtol=0, atol=2e-8)
            np.testing.assert_allclose(
                direct[1] - direct[0], g @ mask, rtol=0, atol=2e-8
            )
            np.testing.assert_allclose(
                charges[0] - charges[1], saving @ mask, rtol=0, atol=2e-8
            )
        original = measured_rows.loc[key]
        fingerprint = sha256(mask.tobytes()).hexdigest()[:16]
        assert fingerprint == original.mask_fingerprint and len(w) == original.paths
        if len(ix):
            assert (
                keep[: len(selected_meta)].all()
                and dates.take(ix.ravel()).max() < cutoff
            )
            wealth, charge = forecast(
                p, archive, ann, band_stocks=mask, stress_index=ix
            )
            for rank, (ids, energy) in enumerate(zip(ix, scores), 1):
                base, alt = -wealth[:, rank - 1]
                cases.append(
                    dict(
                        signal=key,
                        rank=rank,
                        first=str(dates[ids[0]].date()),
                        last=str(dates[ids[-1]].date()),
                        common_energy=energy,
                        daily_loss_bp=base,
                        fees_loss_bp=alt,
                        gain_bp=base - alt,
                        saved_bp=charge[0, rank - 1] - charge[1, rank - 1],
                    )
                )
        coverage.append(
            dict(
                signal=key,
                recent_first=str(cutoff.date()),
                last_historical_session=str(dates[keep][-1].date()),
                ordinary_paths=diag["paths"],
                ordinary_max_daily_loss_bp=-w.min(),
                ordinary_max_fees_loss_bp=-(w + g @ mask).min(),
                paths=len(ix),
                selected_names=mask.sum(),
                mask_fingerprint=fingerprint,
                **counts,
            )
        )
    for name, rows in (("paths", cases), ("coverage", coverage)):
        pd.DataFrame(rows).to_csv(
            DATA / f"china_long_stress_{name}.csv", index=False, float_format="%.12g"
        )
    summarize()


def summarize():
    cover = pd.read_csv(DATA / "china_long_stress_coverage.csv").set_index("signal")
    paths = pd.read_csv(DATA / "china_long_stress_paths.csv")
    actual = measured()
    assert len(cover) == 13 and set(cover.index) == set(actual.index)
    rows = []
    for signal, c in cover.iterrows():
        s = paths[paths.signal == signal].sort_values("rank")
        assert len(s) == c.paths
        assert s["rank"].tolist() == list(range(1, len(s) + 1))
        if len(s):
            assert s["last"].max() < c.recent_first
            ordered = s.sort_values("first")
            assert (
                ordered["last"].to_numpy()[:-1] < ordered["first"].to_numpy()[1:]
            ).all()
            assert s.common_energy.is_monotonic_decreasing
            np.testing.assert_allclose(
                s.daily_loss_bp - s.fees_loss_bp, s.gain_bp, atol=2e-8, rtol=0
            )
        a = actual.loc[signal]
        assert a.mask_fingerprint == c.mask_fingerprint
        accepted = len(s) == 5 and s.gain_bp.min() >= -1e-8
        daily_max, fees_max = s.daily_loss_bp.max(), s.fees_loss_bp.max()
        rows.append(
            dict(
                signal=signal,
                terminal=a.terminal,
                accepted=accepted,
                paths=len(s),
                worst_stress_gain_bp=s.gain_bp.min(),
                daily_loss_bp=a.daily_loss_bp,
                fees_loss_bp=a.alt_loss_bp,
                gated_loss_bp=a.alt_loss_bp if accepted else a.daily_loss_bp,
                ordinary_max_daily_loss_bp=c.ordinary_max_daily_loss_bp,
                stress_max_daily_loss_bp=daily_max,
                ordinary_max_fees_loss_bp=c.ordinary_max_fees_loss_bp,
                stress_max_fees_loss_bp=fees_max,
                fees_net_bp=a.net_gain_bp,
                gated_net_bp=a.net_gain_bp if accepted else 0,
                fees_saving_bp=a.cost_saved_bp,
                gated_saving_bp=a.cost_saved_bp if accepted else 0,
                fees_fills_saved=a.daily_fills - a.alt_fills,
                gated_fills_saved=(a.daily_fills - a.alt_fills) if accepted else 0,
            )
        )
    r = pd.DataFrame(rows)
    r.to_csv(DATA / "china_long_stress_windows.csv", index=False, float_format="%.12g")
    summary = []
    for period, f in r.groupby(
        np.where(r.signal.str.startswith("2026-11"), "november", "feb_jul"), sort=False
    ):
        d, fee, gate = top_mean(
            f[["daily_loss_bp", "fees_loss_bp", "gated_loss_bp"]].to_numpy().T
        )
        summary.append(
            dict(
                period=period,
                windows=len(f),
                accepted=f.accepted.sum(),
                daily_es_bp=d,
                fee_net_bp=f.fees_net_bp.mean(),
                gated_net_bp=f.gated_net_bp.mean(),
                fee_es_diff_bp=fee - d,
                gated_es_diff_bp=gate - d,
                fee_saving_bp=f.fees_saving_bp.mean(),
                gated_saving_bp=f.gated_saving_bp.mean(),
                fee_fills_saved=f.fees_fills_saved.mean(),
                gated_fills_saved=f.gated_fills_saved.mean(),
                daily_above_ordinary=(
                    f.daily_loss_bp > f.ordinary_max_daily_loss_bp
                ).sum(),
                daily_above_union=(
                    f.daily_loss_bp
                    > f[["ordinary_max_daily_loss_bp", "stress_max_daily_loss_bp"]].max(
                        axis=1
                    )
                ).sum(),
                fee_above_ordinary=(f.fees_loss_bp > f.ordinary_max_fees_loss_bp).sum(),
                fee_above_union=(
                    f.fees_loss_bp
                    > f[["ordinary_max_fees_loss_bp", "stress_max_fees_loss_bp"]].max(
                        axis=1
                    )
                ).sum(),
            )
        )
    out = pd.DataFrame(summary)
    out.to_csv(
        DATA / "china_long_stress_summary.csv", index=False, float_format="%.12g"
    )
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["score", "summary"])
    if parser.parse_args().action == "score":
        score()
    else:
        summarize()
