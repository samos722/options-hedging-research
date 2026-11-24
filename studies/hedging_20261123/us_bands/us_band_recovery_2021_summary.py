"""Offline paired ES, coverage, costs and frozen policy selection after source-based repair."""

import numpy as np
import pandas as pd

from portfolio_methods.band_selection import evaluate, planned
from portfolio_methods.common_mark_bounds import upper
from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_band_recovery_2021 import PREFIX, SCOPES, sample

GROUP = ["names", "method"]
COST = [
    "commission_saved_bp",
    "equity_spread_saved_bp",
    "slippage_saved_bp",
    "funding_saved_bp",
    "option_spread_saved_bp",
]
STRESS = [
    "market_up_iv_up",
    "market_down_iv_up",
    "largest_issuer_jump",
    "iv_up",
    "common_relative",
]


def risk_summary(g, scope):
    g = g.sort_values("signal")
    base, alt = g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T
    gain = base - alt
    daily_es, alt_es = top_mean(np.stack([base, alt]))
    half = g.linked_halfspread_bp.to_numpy()
    n = len(g)
    keep = ~np.eye(n, dtype=bool)
    remove = lambda x: np.broadcast_to(x, (n, n))[keep].reshape(n, n - 1)
    delta = top_mean(remove(alt)) - top_mean(remove(base))
    decrease = remove(gain).mean(axis=1)
    missing = 25 - n if scope != "recovered_only" else np.nan
    return dict(
        scope=scope,
        windows=n,
        eligible=25 if scope != "recovered_only" else n,
        unvalued_windows=missing,
        tail_mass=0.05 * n,
        missing_mean_to_reverse_bp=-gain.sum() / missing if missing > 0 else np.nan,
        daily_es95_bp=daily_es,
        alt_es95_bp=alt_es,
        es_change_bp=alt_es - daily_es,
        worst_daily_start=g.signal.iloc[base.argmax()],
        worst_alt_start=g.signal.iloc[alt.argmax()],
        net_gain_bp=gain.mean(),
        cost_saved_bp=g.cost_saved_bp.mean(),
        holding_gain_bp=g.holding_gain_bp.mean(),
        daily_fills=g.daily_fills.mean(),
        alt_fills=g.alt_fills.mean(),
        rejected=g.rejected.sum(),
        daily_rejected=g.daily_rejected.sum(),
        tracking_rms_bp=np.sqrt((g.holding_gain_bp**2).mean()),
        worst_loss_bp=alt.max(),
        minimum_omit_one_net_bp=decrease.min(),
        upper_omit_one_es_bp=delta.max(),
        omit_one_point_passes=((decrease > 1e-8) & (delta <= 1e-8)).sum(),
        min_quote_es_bp=-upper(alt, base, -half, half)[0],
        max_quote_es_bp=upper(base, alt, -half, half)[0],
        **g[
            COST
            + [
                "daily_avg_debt_pct",
                "alt_avg_debt_pct",
                "daily_peak_debt_pct",
                "alt_peak_debt_pct",
            ]
        ].mean(),
        **{f"{s}_worst_bp": g[s].max() for s in STRESS},
    )


def as_losses(w):
    x = w.rename(
        columns={
            "start": "signal",
            "tickets": "alt_fills",
            "daily_tickets": "daily_fills",
            "gross_holding_gain_bp": "holding_gain_bp",
        }
    ).copy()
    x["daily_loss_bp"] = -x.daily_pnl_bp
    x["alt_loss_bp"] = -x.alt_pnl_bp
    np.testing.assert_allclose(
        x.net_gain_bp, x.daily_loss_bp - x.alt_loss_bp, rtol=0, atol=3e-8
    )
    np.testing.assert_allclose(
        x.net_gain_bp, x.holding_gain_bp + x.cost_saved_bp, rtol=0, atol=3e-8
    )
    np.testing.assert_allclose(x.cost_saved_bp, x[COST].sum(axis=1), rtol=0, atol=3e-8)
    return x


def summarize():
    w = as_losses(pd.read_csv(DATA / f"{PREFIX}windows.csv.gz"))
    q = pd.read_csv(DATA / f"{PREFIX}quotes.csv").rename(columns={"start": "signal"})
    impact = pd.read_csv(DATA / f"{PREFIX}impact.csv.gz")
    calendar = planned("us", 2021)
    choices = pd.read_csv(DATA / "us_band_frozen_selection.csv")
    assert not w.duplicated(GROUP + ["signal"]).any()
    summaries = []
    bounds = []
    selections = []
    impact_rows = []
    for scope in SCOPES:
        all_books = sample(w, scope)
        z = all_books.merge(
            q[q.scope.eq(scope)][["signal", "names", "linked_halfspread_bp"]],
            on=["signal", "names"],
            validate="many_to_one",
        )
        assert len(z) == len(all_books)
        for key, g in z.groupby(GROUP):
            summaries.append(dict(zip(GROUP, key)) | risk_summary(g, scope))
        for family, raw in [
            ("targeted", z[z.method.eq("band02")]),
            ("mechanical", z[z.method.ne("daily")]),
        ]:
            for block in (3, 6):
                bounds.append(
                    simultaneous(
                        raw, calendar, block, GROUP, require_joint_coverage=True
                    ).assign(scope=scope, family=family)
                )
        selections.append(evaluate(choices, z).assign(scope=scope))
        for (n, m, eta), g in sample(impact, scope).groupby(["names", "method", "eta"]):
            ok = g[g.verified]
            es = top_mean(-ok[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
            impact_rows.append(
                dict(
                    scope=scope,
                    names=n,
                    method=m,
                    eta=eta,
                    windows=len(g),
                    priced=len(ok),
                    net_gain_bp=ok.net_gain_bp.mean(),
                    es_change_bp=es[1] - es[0],
                    impact_saved_bp=ok.impact_saved_bp.mean(),
                )
            )
    # Use the opening-mark linkage of the verified calendars for these descriptive subsets.
    recovered = w[w.source_stage.ne("original")].merge(
        q[q.scope.eq("verified")][["signal", "names", "linked_halfspread_bp"]],
        on=["signal", "names"],
        validate="many_to_one",
    )
    for key, g in recovered.groupby(GROUP):
        summaries.append(dict(zip(GROUP, key)) | risk_summary(g, "recovered_only"))
    summary = pd.DataFrame(summaries)
    conf = pd.concat(bounds, ignore_index=True)
    # Reproduce the exact originally disclosed, targeted bounds using the same calendar.
    old = (
        pd.read_csv(DATA / "us_band_2021_targeted.csv")
        .set_index(["names", "method", "block"])
        .sort_index()
    )
    ref = (
        conf.query("scope=='original' and family=='targeted'")
        .set_index(["names", "method", "block"])
        .sort_index()
    )
    cols = [
        "net_gain_bp",
        "es_change_bp",
        "net_joint_lo",
        "es_joint_hi",
        "bootstrap_retained",
    ]
    np.testing.assert_allclose(old[cols], ref[cols], atol=2e-8)
    for tag, frame in [
        ("summary", summary),
        ("bounds", conf),
        ("selection", pd.concat(selections)),
        ("impact_summary", pd.DataFrame(impact_rows)),
    ]:
        frame.to_csv(DATA / f"{PREFIX}{tag}.csv", index=False)
    print(
        summary.query("method=='band02'")[
            [
                "scope",
                "names",
                "windows",
                "cost_saved_bp",
                "holding_gain_bp",
                "net_gain_bp",
                "es_change_bp",
                "max_quote_es_bp",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    summarize()
