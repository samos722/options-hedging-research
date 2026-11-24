"""Pair opening decisions with the two existing mechanical ledgers on the same full calendars."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_us import COHORTS
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_risk.us_reset_study import read


def inputs(market):
    if market == "us":
        keys = ["names"]
        w = (
            pd.concat([read(y, "windows") for y in COHORTS])
            .query("method == 'band02'")
            .copy()
        )
        w["daily_loss_bp"], w["alt_loss_bp"] = -w.daily_pnl_bp, -w.alt_pnl_bp
        w = w.rename(
            columns={
                "start": "signal",
                "daily_tickets": "daily_fills",
                "tickets": "alt_fills",
            }
        )
        c = pd.concat([read(y, "coverage") for y in COHORTS]).rename(
            columns={"start": "signal"}
        )
        fs = COHORTS
    else:
        keys = ["names", "adv_band", "cap_band"]
        fs = (2024, 2025)
        w = pd.concat(
            [pd.read_csv(DATA / f"china_band_windows_{y}.csv.gz") for y in fs]
        ).query("method == 'band02'")
        c = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    cols = ["year", "signal", *keys]
    val = [
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "daily_fills",
        "alt_fills",
    ]
    forecast = pd.concat(
        [pd.read_csv(DATA / f"horizon_band_{market}_{y}.csv") for y in fs]
    )
    combined = w[cols + val].merge(
        forecast, on=cols, how="outer", validate="one_to_one", indicator=True
    )
    assert combined._merge.eq("both").all()
    assert set(map(tuple, c[c.status.eq("complete")][cols].to_numpy())) == set(
        map(tuple, combined[cols].to_numpy())
    )
    np.testing.assert_allclose(
        combined.net_gain_bp, combined.daily_loss_bp - combined.alt_loss_bp, atol=5e-8
    )
    return keys, c, combined.drop(columns="_merge")


def summarize(comparisons, keys, c, paired):
    all_pairs = pd.concat(comparisons, ignore_index=True)
    groups = keys + ["allowance_bp", "reference"]
    summary, bounds = [], []
    periods = (
        ["pooled", *sorted(paired.year.unique())]
        if paired.year.nunique() > 1
        else list(paired.year.unique())
    )
    for period in periods:
        w, calendar = (
            (all_pairs, c)
            if period == "pooled"
            else (all_pairs[all_pairs.year.eq(period)], c[c.year.eq(period)])
        )
        for key, g in w.groupby(groups):
            daily, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            summary.append(
                dict(zip(groups, key))
                | dict(
                    period=period,
                    windows=len(g),
                    selected=int(g.selected.sum()),
                    daily_es_bp=daily,
                    selected_es_bp=alt,
                    es_change_bp=alt - daily,
                    net_gain_bp=g.net_gain_bp.mean(),
                    cost_saved_bp=g.cost_saved_bp.mean(),
                    holding_gain_bp=(g.net_gain_bp - g.cost_saved_bp).mean(),
                    fills_saved=g.fills_saved.mean(),
                )
            )
        for block in (3, 6):
            bounds.append(
                simultaneous(
                    w,
                    calendar,
                    block,
                    group_columns=groups,
                    require_joint_coverage=True,
                    strata_column="year",
                ).assign(period=period)
            )
    return pd.DataFrame(summary), pd.concat(bounds)


def evaluate(market):
    keys, c, paired = inputs(market)
    paired = paired.sort_values(["year", "signal", *keys])
    use = paired.reason.eq("forecast")
    assert (
        paired.loc[use, "paths"].ge(60).all()
        and paired.loc[~use, "predicted_es_diff_bp"].isna().all()
    )
    comparisons = []
    for allowance in (0, 5, 10, 25):
        chosen = (
            use
            & paired.predicted_net_bp.gt(0)
            & paired.predicted_es_diff_bp.le(allowance)
        )
        for reference in ("daily", "band02") if allowance == 0 else ("daily",):
            # Switch the complete terminal book, including the option, cash and all inventory.
            base = reference == "band02"
            signed = chosen.astype(int) - int(base)
            comparisons.append(
                paired[["year", "signal", *keys]].assign(
                    allowance_bp=allowance,
                    reference=reference,
                    selected=chosen,
                    daily_loss_bp=paired.alt_loss_bp if base else paired.daily_loss_bp,
                    alt_loss_bp=paired.alt_loss_bp.where(chosen, paired.daily_loss_bp),
                    net_gain_bp=paired.net_gain_bp * signed,
                    cost_saved_bp=paired.cost_saved_bp * signed,
                    fills_saved=(paired.daily_fills - paired.alt_fills) * signed,
                )
            )
    summary, bounds = summarize(comparisons, keys, c, paired)
    calibration = []
    for key, g in paired[use].groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        chosen = g.predicted_net_bp.gt(0) & g.predicted_es_diff_bp.le(0)
        for label, t in (
            ("forecast", g),
            ("selected", g[chosen]),
            ("declined", g[~chosen]),
        ):
            if t.empty:
                continue
            daily, alt = top_mean(t[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            calibration.append(
                dict(zip(keys, key))
                | dict(
                    sample=label,
                    windows=len(t),
                    mean_forecast_gain_bp=t.predicted_net_bp.mean(),
                    realized_mean_gain_bp=t.net_gain_bp.mean(),
                    mean_forecast_saving_bp=t.predicted_saved_bp.mean(),
                    realized_mean_saving_bp=t.cost_saved_bp.mean(),
                    mean_conditional_es_change_bp=t.predicted_es_diff_bp.mean(),
                    realized_group_es_change_bp=alt - daily,
                )
            )
    for part, frame in (
        ("summary", summary),
        ("bounds", bounds),
        ("calibration", pd.DataFrame(calibration)),
    ):
        frame.to_csv(
            DATA / f"horizon_band_{market}_{part}.csv",
            index=False,
            float_format="%.12g",
        )
    print(market, len(paired), "valued books", flush=True)


def shared_threshold(market):
    keys, calendar, w = inputs(market)
    years = [2023, 2025] if market == "us" else [2025]
    calendar = calendar[calendar.year.isin(years)]
    w = w[w.year.isin(years)].copy()
    ok = w.reason.eq("forecast")
    assert w.u_bp.notna().all() and w.loc[ok, "predicted_hinge_diff_bp"].notna().all()
    assert (w.latest_training_close < w.signal).all()
    choose = ok & w.predicted_net_bp.gt(0) & w.predicted_hinge_diff_bp.le(0)
    conditional = ok & w.predicted_net_bp.gt(0) & w.predicted_es_diff_bp.le(0)
    comparisons = []
    for ref, base in (
        ("daily", np.zeros(len(w), bool)),
        ("band02", np.ones(len(w), bool)),
        ("conditional", conditional),
    ):
        signed = choose.astype(int) - np.asarray(base, int)
        comparisons.append(
            w[["year", "signal", *keys]].assign(
                allowance_bp=0,
                reference=ref,
                selected=choose,
                daily_loss_bp=w.alt_loss_bp.where(base, w.daily_loss_bp),
                alt_loss_bp=w.alt_loss_bp.where(choose, w.daily_loss_bp),
                net_gain_bp=w.net_gain_bp * signed,
                cost_saved_bp=w.cost_saved_bp * signed,
                fills_saved=(w.daily_fills - w.alt_fills) * signed,
            )
        )
    summary, bounds = summarize(comparisons, keys, calendar, w)
    w = w.assign(
        selected=choose, selected_loss=w.alt_loss_bp.where(choose, w.daily_loss_bp)
    )
    detail = []
    for key, g in w.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        u = g.u_bp.iloc[0]
        assert g.u_bp.eq(u).all()
        daily, alt = top_mean(g[["daily_loss_bp", "selected_loss"]].to_numpy().T)
        fb = u + np.maximum(g.daily_loss_bp - u, 0).mean() / 0.05
        fa = u + np.maximum(g.selected_loss - u, 0).mean() / 0.05
        assert fa - fb + (fb - daily) >= alt - daily - 1e-8
        detail.append(
            dict(zip(keys, key))
            | dict(
                u_bp=u,
                training_books=g.training_books.iloc[0],
                latest_training_close=g.latest_training_close.iloc[0],
                training_above=int(g.observed_above.iloc[0]),
                realized_daily_above=int(g.daily_loss_bp.gt(u).sum()),
                realized_band_above=int(g.alt_loss_bp.gt(u).sum()),
                realized_either_above=int(
                    g[["daily_loss_bp", "alt_loss_bp"]].max(axis=1).gt(u).sum()
                ),
                selected_unforecast_exceedances=int(
                    (
                        g.selected
                        & g.paths_over_u.eq(0)
                        & g[["daily_loss_bp", "alt_loss_bp"]].max(axis=1).gt(u)
                    ).sum()
                ),
                test_books=len(g),
                forecasts=g.reason.eq("forecast").sum(),
                choices=g.selected.sum(),
                forecasts_with_zero_exceedances=g.paths_over_u.eq(0).sum(),
                choices_with_zero_exceedances=(g.selected & g.paths_over_u.eq(0)).sum(),
                realized_benchmark_threshold_slack_bp=fb - daily,
                realized_threshold_change_bp=fa - fb,
                realized_es_upper_bp=fa - daily,
                realized_es_change_bp=alt - daily,
            )
        )
    for label, frame in (
        ("summary", summary),
        ("bounds", bounds),
        ("thresholds", pd.DataFrame(detail)),
    ):
        frame.to_csv(
            DATA / f"horizon_hinge_{market}_{label}.csv",
            index=False,
            float_format="%.12g",
        )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("markets", nargs="+", choices=["us", "shenzhen"])
    for market in p.parse_args().markets:
        evaluate(market)
        shared_threshold(market)
