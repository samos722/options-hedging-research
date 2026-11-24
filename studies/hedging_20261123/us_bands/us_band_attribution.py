"""Stock and two-factor variance of the filled hedge gap and its subsequent dividend-inclusive P&L."""

import numpy as np
import pandas as pd

from us_joint_hedge import BP
from us_joint_run import Account


def factor_split(dollars, covariance, next_return):
    """Exposure in bp of notional, covariance in daily return units; variance is bp squared."""
    factor_cov = covariance[-2:, -2:]
    cross = covariance[-2:] @ dollars
    factor = np.linalg.pinv(factor_cov, hermitian=True) @ cross
    total = float(dollars @ covariance @ dollars)
    systematic = float(factor @ factor_cov @ factor)
    tolerance = 1e-10 * max(total, 1.0)
    assert total >= -tolerance and -tolerance <= systematic <= total + tolerance
    return (
        max(0.0, total),
        max(0.0, min(systematic, total)),
        float(factor @ next_return[-2:]),
    )


def attribution(m, trace, w):
    names = list(w.method)
    orders = {(k, method): q for k, method, q in trace}
    held = {name: Account(m).held.copy() for name in names}
    totals = {
        name: dict(
            holding_bp=0.0,
            factor_holding_bp=0.0,
            daily_var_bp2=0.0,
            factor_daily_var_bp2=0.0,
            squared_holding_bp2=0.0,
        )
        for name in names
    }
    for k in range(len(m.dates) - 1):
        if k:
            for name in names:
                held[name] = held[name] * m.splits[k] + orders[k, name] * m.tradeable[k]
        div = np.zeros(len(m.assets))
        for issuer, _, amount in m.events.get(m.dates[k + 1], []):
            div[issuer] += amount
        next_return = m.splits[k + 1] * (m.mid[k + 1] + div) / m.mid[k] - 1.0
        for name in names:
            dollars = (held[name] - held["daily"]) * m.mid[k] * BP / m.net_notional
            gross = float(dollars @ next_return)
            row = totals[name]
            row["holding_bp"] += gross
            row["squared_holding_bp2"] += gross**2
            if m.has_history:
                variance, common, factor = factor_split(dollars, m.cov, next_return)
                row["daily_var_bp2"] += variance
                row["factor_daily_var_bp2"] += common
                row["factor_holding_bp"] += factor
    frame = pd.DataFrame(totals).T.rename_axis("method")
    np.testing.assert_allclose(
        frame.holding_bp,
        w.set_index("method").loc[frame.index, "gross_holding_gain_bp"],
        rtol=0,
        atol=3e-8,
    )
    varcols = ["daily_var_bp2", "factor_daily_var_bp2"]
    frame[varcols + ["squared_holding_bp2"]] /= len(m.dates) - 1
    if not m.has_history:
        frame[varcols + ["factor_holding_bp"]] = np.nan
    frame["residual_holding_bp"] = frame.holding_bp - frame.factor_holding_bp
    return frame.reset_index()


def summarize_attribution(frame):
    group = ["year", "adv_band", "cap_band", "size_rule", "method"]
    rows = []
    for keys, sample in frame.groupby(group):
        by_size = {n: g.set_index("start") for n, g in sample.groupby("names")}
        shared = sorted(
            set.intersection(
                *(set(g.index[g.daily_var_bp2.notna()]) for g in by_size.values())
            )
        )
        assert set(by_size) == {50, 100}
        for n, g in by_size.items():
            for scope, part in (
                ("complete_history", g.dropna(subset="daily_var_bp2")),
                ("common_dates", g.loc[shared]),
            ):
                if part.empty:
                    continue
                var = part.daily_var_bp2.mean()
                sys = part.factor_daily_var_bp2.mean()
                rows.append(
                    dict(zip(group, keys))
                    | dict(
                        names=n,
                        scope=scope,
                        windows=len(part),
                        all_windows=len(g),
                        effective_names=part.effective_names.mean(),
                        nominal_usd=part.nominal_usd.mean(),
                        gap_daily_sd_bp=np.sqrt(var),
                        factor_portion=sys / var if var > 0 else np.nan,
                        common_daily_sd_bp=np.sqrt(sys),
                        residual_daily_sd_bp=np.sqrt(max(0.0, var - sys)),
                        realized_holding_rms_daily_bp=np.sqrt(
                            part.squared_holding_bp2.mean()
                        ),
                        holding_gain_bp=part.holding_bp.mean(),
                        factor_gain_bp=part.factor_holding_bp.mean(),
                        residual_gain_bp=part.residual_holding_bp.mean(),
                        cost_saved_bp=part.cost_saved_bp.mean(),
                        net_gain_bp=part.net_gain_bp.mean(),
                    )
                )
    return pd.DataFrame(rows)
