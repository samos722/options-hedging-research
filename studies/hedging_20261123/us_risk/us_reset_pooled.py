"""Re-sort four years of comparable book losses and hold each year fixed in synchronized resampling."""

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.reset_control_bounds import METHODS
from portfolio_methods.structural_tail_attribution import components, weights
from style_calendar_bounds import simultaneous
from us_risk.us_reset_study import read

COHORTS = ("2019", "2021", "annual2023", "2025")


def main():
    w = pd.concat([read(t, "windows") for t in COHORTS], ignore_index=True)
    c = pd.concat([read(t, "coverage") for t in COHORTS], ignore_index=True)
    assert c.start.nunique() == 98 and not c.duplicated(["names", "start"]).any()
    assert not w.duplicated(["names", "start", "method"]).any()
    assert (
        w.portfolio.eq("high_large").all()
        and w.funds.eq("SPY_QQQ").all()
        and w.size_rule.eq("oi_10pct").all()
    )
    c = c.rename(columns={"start": "signal"})
    data = w[w.method.isin(METHODS)].rename(columns={"start": "signal"}).copy()
    data["daily_loss_bp"], data["alt_loss_bp"] = -data.daily_pnl_bp, -data.alt_pnl_bp
    out, tails = [], []
    for (n, method), g in data.groupby(["names", "method"]):
        for exclude in (0, 2019, 2021, 2023, 2025):
            use = g[g.year.ne(exclude)]
            daily, alt = use.daily_loss_bp.to_numpy(), use.alt_loss_bp.to_numpy()
            b, a = top_mean(np.stack([daily, alt]))
            fees, holding = use.cost_saved_bp, use.gross_holding_gain_bp
            net = use.net_gain_bp.mean()
            np.testing.assert_allclose(net, fees.mean() + holding.mean(), atol=5e-8)
            covered = c[c.year.ne(exclude) & c.names.eq(n)]
            row = dict(
                names=n,
                method=method,
                exclude_year=exclude,
                scheduled=covered.signal.nunique(),
                windows=len(use),
                tail_mass=0.05 * len(use),
                net_gain_bp=net,
                cost_saved_bp=fees.mean(),
                holding_gain_bp=holding.mean(),
                daily_es_bp=b,
                alt_es_bp=a,
                es_change_bp=a - b,
                daily_fills=use.daily_tickets.mean(),
                alt_fills=use.tickets.mean(),
                **{
                    k: getattr(use, k).mean()
                    for k in (
                        "commission_saved_bp",
                        "equity_spread_saved_bp",
                        "slippage_saved_bp",
                        "impact_saved_bp",
                        "funding_saved_bp",
                    )
                },
            )
            row.update(
                {
                    k: v
                    for k, v in components(daily, alt, fees, holding).items()
                    if k != "windows"
                }
            )
            out.append(row)
            if not exclude:
                for label, loss in (("daily", daily), ("candidate", alt)):
                    prob = weights(loss)
                    for i in np.flatnonzero(prob):
                        h = use.iloc[i]
                        tails.append(
                            dict(
                                names=n,
                                method=method,
                                account=label,
                                weight=prob[i],
                                start=h.signal,
                                year=h.year,
                                loss_bp=loss[i],
                                net_gain_bp=h.net_gain_bp,
                                cost_saved_bp=h.cost_saved_bp,
                                holding_gain_bp=h.gross_holding_gain_bp,
                            )
                        )
    bounds = pd.concat(
        [
            simultaneous(
                data,
                c,
                block,
                group_columns=["names", "method"],
                require_joint_coverage=True,
                strata_column="year",
            )
            for block in (3, 6)
        ]
    )
    summary = pd.DataFrame(out)
    check = summary[summary.exclude_year.eq(0)].set_index(["names", "method"])
    for _, part in bounds.groupby("block"):
        seq = part.set_index(["names", "method"]).reindex(check.index)
        np.testing.assert_allclose(
            seq[["net_gain_bp", "es_change_bp"]],
            check[["net_gain_bp", "es_change_bp"]],
            atol=1e-8,
        )
    for label, frame in (
        ("summary", summary),
        ("bounds", bounds),
        ("tail_dates", pd.DataFrame(tails)),
    ):
        frame.to_csv(
            DATA / f"us_reset_pooled_{label}.csv", index=False, float_format="%.12g"
        )
    print(
        check[["windows", "cost_saved_bp", "net_gain_bp", "es_change_bp"]]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
