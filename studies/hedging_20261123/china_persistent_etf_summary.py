"""Same-calendar whole-book losses and isolated ETF contribution."""

import numpy as np
import pandas as pd
from conditional_tail_policy import top_mean
from delta_bands import DATA


def read(kind):
    return pd.concat(
        [
            pd.read_csv(DATA / f"china_persistent_etf_{kind}_{y}.csv.gz")
            for y in (2024, 2025, 2026)
        ],
        ignore_index=True,
    )


def run():
    w, d, c = map(read, ("windows", "daily", "coverage"))
    assert len(w) == 53 * 5 and len(d) == 53 * 20 and len(c) == 61
    assert c.status.eq("complete").sum() == 53
    assert not w.duplicated(["signal", "method", "overlay"]).any()
    assert not d.duplicated(["signal", "day", "method"]).any()
    assert d.query("k<10").history_rows.eq(120).all()
    assert d.terminal.eq(d.groupby(["signal", "method"]).day.transform("max")).all()
    rows = []
    for label, subset in (
        ("2024", w[w.year == 2024]),
        ("2025", w[w.year == 2025]),
        ("2024-25", w[w.year < 2026]),
        ("2026_12", w[w.scope == "fixed_2026"]),
        ("november", w[w.scope == "november"]),
    ):
        for (m, overlay), g in subset.groupby(["method", "overlay"]):
            baseline = (
                subset[subset.method.eq("daily")].set_index("signal").loc[g.signal]
            )
            alone = (
                subset[subset.method.eq(m) & ~subset.overlay]
                .set_index("signal")
                .loc[g.signal]
            )
            daily_es, noetf_es, own_es = top_mean(
                np.stack([baseline.loss_bp, alone.loss_bp, g.loss_bp])
            )
            np.testing.assert_allclose(
                baseline.loss_bp.to_numpy() - g.loss_bp, g.net_vs_daily_bp, atol=1e-8
            )
            np.testing.assert_allclose(
                alone.loss_bp.to_numpy() - g.loss_bp, g.net_etf_bp, atol=1e-8
            )
            np.testing.assert_allclose(
                g.net_etf_bp, g.etf_gross_bp - g.etf_cost_bp, atol=1e-8
            )
            np.testing.assert_allclose(
                g.net_vs_daily_bp, g.gross_vs_daily_bp + g.saved_vs_daily_bp, atol=1e-8
            )
            a = dict(
                period=label,
                method=m,
                overlay=overlay,
                windows=len(g),
                tail_mass=0.05 * len(g),
                mean_loss_bp=g.loss_bp.mean(),
                mean_net_vs_daily_bp=g.net_vs_daily_bp.mean(),
                mean_saved_vs_daily_bp=g.saved_vs_daily_bp.mean(),
                mean_holding_vs_daily_bp=g.gross_vs_daily_bp.mean(),
                mean_etf_net_bp=g.net_etf_bp.mean(),
                mean_etf_gross_bp=g.etf_gross_bp.mean(),
                mean_etf_cost_bp=g.etf_cost_bp.mean(),
                etf_better_windows=int((g.net_etf_bp > 1e-8).sum()),
                total_tickets=int(g.tickets.sum()),
                mean_tickets=g.tickets.mean(),
                etf_tickets=int(g.etf_tickets.fillna(0).sum()),
                etf_active_windows=int(g.etf_tickets.gt(0).sum()),
                etf_holding_nights=int(g.etf_active_days.fillna(0).sum()),
                etf_carry_no_trade_days=int(
                    g.etf_unchanged_positive_days.fillna(0).sum()
                ),
                etf_blocked=int(g.etf_blocked.fillna(0).sum()),
                terminal_residual_windows=int(g.terminal_lots.gt(0).sum()),
                realized_worst_date=g.loc[g.loss_bp.idxmax(), "signal"],
                realized_worst_loss_bp=g.loss_bp.max(),
                mean_exposure_bp=g.mean_etf_inventory_bp.mean(),
                peak_exposure_bp=g.peak_etf_inventory_bp.max(),
            )
            for field in ("commission", "spread", "impact", "funding", "stamp_tax"):
                a["etf_" + field + "_bp"] = g[field + "_added_bp"].mean()
            for key, val in (
                ("es95_daily_bp", daily_es),
                ("es95_method_bp", own_es),
                ("es95_noetf_bp", noetf_es),
                ("es95_vs_daily_bp", own_es - daily_es),
                ("es95_etf_increment_bp", own_es - noetf_es),
            ):
                a[key] = val if len(g) > 1 else np.nan
            if overlay:
                ds = d[
                    d.signal.isin(g.signal)
                    & d.method.eq(m)
                    & d.k.lt(10)
                    & d.tracking_es_choice_bp.notna()
                ]
                a["mean_forecast_tracking_reduction_bp"] = (
                    ds.tracking_es_without_bp - ds.tracking_es_choice_bp
                ).mean()
                a["forecast_days"] = len(ds)
                a["dividend_earned_bp_sum"] = g.dividends_earned_bp.sum()
                assert len(ds) == 9 * len(g)
            rows.append(a)
    summary = pd.DataFrame(rows)
    summary.to_csv(
        DATA / "china_persistent_etf_summary.csv", index=False, float_format="%.12g"
    )
    print(
        summary.query("period in ['2024-25','2026_12','november'] and method!='daily'")[
            [
                "period",
                "method",
                "overlay",
                "mean_net_vs_daily_bp",
                "es95_vs_daily_bp",
                "mean_etf_net_bp",
                "mean_etf_gross_bp",
                "mean_etf_cost_bp",
                "es95_etf_increment_bp",
                "mean_loss_bp",
                "etf_tickets",
                "etf_active_windows",
                "etf_holding_nights",
                "mean_forecast_tracking_reduction_bp",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
