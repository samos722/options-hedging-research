"""Synchronized full-calendar limits across two rules, eight cohorts and two endpoints."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from china_historical import inputs
from china_reentry_run import GROUP, KEY, save
from split_policy import HERE
from style_calendar_bounds import simultaneous


def rebuild_calendar():
    calendar = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    windows = pd.concat(
        [pd.read_csv(HERE / f"china_reentry_windows_{y}.csv.gz") for y in (2024, 2025)]
    )
    methods = ["mean_es", "all_scenarios"]
    fixed = calendar.merge(pd.DataFrame({"method": methods}), how="cross")
    fields = [
        "terminal",
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "D_bp",
    ]
    ledger = windows[windows.method.isin(methods)][KEY + ["method"] + fields]
    panel = fixed.merge(ledger, on=KEY + ["method"], how="left", validate="one_to_one")
    assert len(panel) == 48 * 8 * 2 and panel.signal.nunique() == 48
    assert np.array_equal(panel.status.eq("complete"), panel.net_gain_bp.notna())
    assert panel.groupby("signal").size().eq(16).all()
    actual = {}
    for year, part in calendar.groupby("year"):
        trading = inputs(year)["panels"][0].index
        for start in part.signal.unique():
            pos = trading.get_loc(pd.Timestamp(start))
            actual[start] = trading[pos : pos + 11]
    check = panel[panel.terminal.notna()]
    assert all(
        r.terminal == str(actual[r.signal][-1].date()) for r in check.itertuples()
    )
    panel["planned_terminal"] = [str(actual[s][-1].date()) for s in panel.signal]
    panel = panel.sort_values(["signal", "names", "adv_band", "cap_band", "method"])
    save(panel, "bounds_input")
    timeline = []
    starts = sorted(actual)
    for j, s in enumerate(starts):
        next_dates = (
            actual[starts[j + 1]] if j < len(starts) - 1 else pd.DatetimeIndex([])
        )
        groups = calendar[calendar.signal.eq(s)]
        timeline.append(
            dict(
                signal=s,
                terminal=str(actual[s][-1].date()),
                phase=int(groups.phase.iloc[0]),
                valued_groups=int(groups.status.eq("complete").sum()),
                planned_groups=8,
                shared_boundary=int(
                    len(next_dates) > 0 and actual[s][-1] == next_dates[0]
                ),
                overlapping_return_days=len(actual[s][1:].intersection(next_dates[1:])),
            )
        )
    t = pd.DataFrame(timeline)
    assert t.shared_boundary.sum() == 47 and t.overlapping_return_days.sum() == 0
    t.to_csv(HERE / "china_reentry_calendar.csv", index=False)


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--rebuild-calendar",
        action="store_true",
        help="Recreate the published calendar and paired inputs from the source trading days.",
    )
    if parser.parse_args().rebuild_calendar:
        rebuild_calendar()
    panel = pd.read_csv(HERE / "china_reentry_bounds_input.csv.gz")
    calendar = pd.read_csv(HERE / "china_reentry_calendar.csv")
    assert not calendar.signal.duplicated().any() and len(calendar) == 48
    assert len(panel) == 48 * 8 * 2 and not panel.duplicated(KEY + ["method"]).any()
    assert set(calendar.signal) == set(panel.signal)
    assert np.array_equal(panel.status.eq("complete"), panel.net_gain_bp.notna())
    ends = panel.signal.map(calendar.set_index("signal").terminal)
    assert (panel.planned_terminal == ends).all()
    sample = panel[panel.status.eq("complete")]
    assert (sample.terminal == sample.planned_terminal).all()
    np.testing.assert_allclose(
        sample.net_gain_bp, sample.daily_loss_bp - sample.alt_loss_bp, atol=1e-8
    )
    np.testing.assert_allclose(
        sample.net_gain_bp, sample.cost_saved_bp - sample.D_bp, atol=1e-8
    )
    expected = (
        pd.read_csv(HERE / "china_reentry_summary.csv")
        .query("scope=='pooled' and method!='daily'")
        .set_index(GROUP)
    )
    results = []
    for block in (3, 6):
        q = simultaneous(
            sample, calendar, block, group_columns=GROUP, require_joint_coverage=True
        )
        assert len(q) == 16 and q.bootstrap_retained.eq(10000).all()
        aligned = q.set_index(GROUP).loc[expected.index]
        np.testing.assert_allclose(aligned.net_gain_bp, expected.net_bp, atol=1e-10)
        np.testing.assert_allclose(
            aligned.es_change_bp, expected.es_change_bp, atol=1e-10
        )
        z = q[q.method.eq("all_scenarios")]
        np.testing.assert_allclose(
            z[["net_joint_lo", "es_joint_hi", "net_boot_se", "es_boot_se"]],
            0.0,
            atol=1e-12,
        )
        assert np.array_equal(
            q.joint_pass, q.net_joint_lo.gt(1e-8) & q.es_joint_hi.le(1e-8)
        )
        results.append(q)
    out = pd.concat(results)
    out.to_csv(HERE / "china_reentry_bounds.csv", index=False)
    print(out.groupby("block")[["point_pass", "joint_pass"]].sum().to_string())
    print(
        out[out.method.eq("mean_es")][
            [
                "block",
                "names",
                "adv_band",
                "cap_band",
                "net_joint_lo",
                "es_joint_hi",
                "joint_critical",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
