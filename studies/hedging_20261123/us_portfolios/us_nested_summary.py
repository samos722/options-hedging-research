"""Absolute ten-day book ES, paired size contrasts, and synchronized circular-block intervals."""

from itertools import combinations

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import ragged_es
from us_portfolios.us_nested_study import RULES, SIZES

KEY = ["rule", "names"]
COMPARE = list(combinations(SIZES, 2))


def summary(g):
    dates = g.start.nunique()
    assert dates == len(g)
    row = dict(windows=dates, tail_mass=0.05 * dates)
    for side in ("daily", "alt"):
        loss = g[side + "_loss_bp"].to_numpy()
        row.update(
            {
                side + "_mean_pnl_bp": -loss.mean(),
                side + "_es95_bp": top_mean(loss)[0],
                side + "_worst_bp": max(loss),
                side + "_worst_start": g.start.iloc[np.argmax(loss)],
            }
        )
    row["es_diff_bp"] = row["alt_es95_bp"] - row["daily_es95_bp"]
    cols = [
        "net_gain_bp",
        "holding_gain_bp",
        "cost_saved_bp",
        "daily_tickets",
        "band_tickets",
        "daily_rejected",
        "band_rejected",
        "daily_cost_bp",
        "band_cost_bp",
        "equity_spread_saved_bp",
        "commission_saved_bp",
        "slippage_saved_bp",
        "funding_saved_bp",
        "mean_gross_gap_bp",
        "max_gross_gap_bp",
        "mean_signed_gap_bp",
        "mean_abs_signed_gap_bp",
        "mean_daily_target_residual_bp",
        "mean_band_target_residual_bp",
        "nominal_usd",
        "effective_names",
        "max_weight_pct",
        "top5_weight_pct",
        "cap_names",
        "contract_count",
    ]
    row.update(g[cols].mean().to_dict())
    row["mean_gain_usd"] = (g.net_gain_bp * g.nominal_usd / 10000).mean()
    row["mean_cost_saved_usd"] = (g.cost_saved_bp * g.nominal_usd / 10000).mean()
    return row


def blocks(dates, w, block):
    groups = []
    differences = []

    def get(size, rule):
        return w[(w.names == size) & (w.rule == rule)].set_index("start").reindex(dates)

    rng = np.random.default_rng(23112026 + block)
    total = len(dates)
    starts = rng.integers(total, size=(10000, int(np.ceil(total / block))))
    ix = ((starts[:, :, None] + np.arange(block)) % total).reshape(len(starts), -1)[:, :total]
    valid = np.isfinite(get(SIZES[0], RULES[0]).net_gain_bp.to_numpy())
    ix = ix[valid[ix].any(axis=1)]
    for rule in RULES:
        samples = {}
        for size in SIZES:
            g = get(size, rule)
            a, b, gain = g.daily_loss_bp.to_numpy(), g.alt_loss_bp.to_numpy(), g.net_gain_bp.to_numpy()
            assert np.array_equal(np.isfinite(gain), valid)
            observed = np.array([gain[valid].mean(), top_mean(b[valid])[0] - top_mean(a[valid])[0]])
            draws = np.stack([np.nanmean(gain[ix], axis=1), ragged_es(b[ix]) - ragged_es(a[ix])], axis=1)
            samples[size] = (observed, draws)
            groups.append((rule, str(size), observed, draws))
        for lo, hi in COMPARE:
            e, d = samples[hi]
            base, ref = samples[lo]
            differences.append((rule, f"{hi}-{lo}", e - base, d - ref))
    study = groups + differences
    deltas = np.column_stack([draws - est for _, _, est, draws in study])
    sd = deltas.std(axis=0, ddof=1)
    standardized = np.divide(deltas, sd, out=np.zeros_like(deltas), where=sd > 1e-10)
    critical = np.quantile(np.abs(standardized).max(axis=1), 0.95)
    records = []
    for k, (rule, which, est, draws) in enumerate(study):
        for j, label in enumerate(("net_gain_bp", "es_diff_bp")):
            lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
            width = critical * sd[2 * k + j]
            records.append(
                dict(
                    rule=rule,
                    names_or_contrast=which,
                    metric=label,
                    block=block,
                    estimate=est[j],
                    pct_lower=lo,
                    pct_upper=hi,
                    joint_lower=est[j] - width,
                    joint_upper=est[j] + width,
                    standard_error=sd[2 * k + j],
                    joint_critical=critical,
                    planned_dates=total,
                    common_dates=int(valid.sum()),
                    replicates_requested=10000,
                    replicates_kept=len(ix),
                )
            )
    return records


def main():
    cov = pd.read_csv(DATA / "us_nested_coverage.csv")
    w = pd.read_csv(DATA / "us_nested_windows.csv.gz")
    traits = ["effective_names", "max_weight_pct", "top5_weight_pct", "cap_names", "contract_count"]
    w = w.merge(cov[["start", *KEY, *traits]], on=["start", *KEY], validate="one_to_one")
    dates = sorted(cov.start.unique())
    good = w.groupby("start").size()
    common = good[good.eq(len(SIZES) * len(RULES))].index
    shared = w.loc[w.start.isin(common)]
    summaries = []
    for population, df in (("complete_per_cell", w), ("common_dates", shared)):
        for (rule, n), g in df.groupby(KEY):
            summaries.append(dict(scope=population, rule=rule, names=n, **summary(g)))
    out = pd.DataFrame(summaries)
    out.to_csv(DATA / "us_nested_summary.csv", index=False)
    contrast = []
    for rule in RULES:
        a = out[(out.scope == "common_dates") & (out.rule == rule)].set_index("names")
        for low, high in COMPARE:
            cols = [
                "net_gain_bp",
                "holding_gain_bp",
                "cost_saved_bp",
                "es_diff_bp",
                "alt_es95_bp",
                "daily_es95_bp",
                "band_tickets",
                "daily_tickets",
                "mean_gross_gap_bp",
                "mean_gain_usd",
                "nominal_usd",
                "effective_names",
            ]
            contrast.append(
                dict(
                    rule=rule,
                    larger=high,
                    smaller=low,
                    common_dates=len(common),
                    **(a.loc[high, cols].astype(float) - a.loc[low, cols].astype(float)).to_dict(),
                )
            )
    pd.DataFrame(contrast).to_csv(DATA / "us_nested_contrasts.csv", index=False)
    pd.DataFrame(blocks(dates, shared, 3) + blocks(dates, shared, 6)).to_csv(
        DATA / "us_nested_blocks.csv", index=False
    )


if __name__ == "__main__":
    main()
