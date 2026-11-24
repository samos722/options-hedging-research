"""Split absolute ES change into fee, holding and tail-membership effects, with exact empirical weights."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from split_policy import HERE

USA = ("names", "portfolio", "size_rule", "funds")
CHINA = ("names", "adv_band", "cap_band")


def weights(loss, alpha=0.95):
    loss = np.asarray(loss, dtype=float)
    if len(loss) == 0 or not np.isfinite(loss).all() or not 0 < alpha < 1:
        raise ValueError("need finite losses and an interior confidence level")
    mass = len(loss) * (1 - alpha)
    if np.isclose(mass, round(mass), rtol=0, atol=1e-12) and round(mass) > 0:
        mass = round(mass)
    cutoff = np.sort(loss)[::-1][int(np.ceil(mass)) - 1]
    above = loss > cutoff
    tied = loss == cutoff
    out = (above + tied * ((mass - above.sum()) / tied.sum())) / mass
    assert np.isclose(out.sum(), 1)
    return out


def components(daily_loss, alt_loss, fees, holdings):
    base, new = np.asarray(daily_loss), np.asarray(alt_loss)
    w0, w1 = weights(base), weights(new)
    np.testing.assert_allclose(base - new, fees + holdings, atol=5e-8, rtol=0)
    change = top_mean(new)[0] - top_mean(base)[0]
    cost = -(w0 @ fees)
    hold = -(w0 @ holdings)
    replace = (w1 - w0) @ new
    np.testing.assert_allclose(change, cost + hold + replace, atol=5e-8, rtol=0)
    assert replace >= -2e-9
    return dict(
        windows=len(base),
        realized_es_change_bp=change,
        daily_tail_fee_term_bp=cost,
        daily_tail_holding_term_bp=hold,
        tail_reselection_bp=replace,
        tail_weight_turnover=0.5 * np.abs(w0 - w1).sum(),
    )


def annual_us(year):
    raw = pd.read_csv(HERE / f"delta_bands/us_structural_{year}_windows.csv.gz")
    data = raw[raw.method.eq("structural")]
    rows = []
    for scope in ("verified", "strict") if year in (2019, 2023) else ("verified",):
        use = data if scope == "verified" else data[data.original_status.eq("complete")]
        for key, g in use.groupby(list(USA)):
            rows.append(
                dict(
                    market="US",
                    period=str(year),
                    scope=scope,
                    **dict(zip(USA, key)),
                    **components(
                        -g.daily_pnl_bp,
                        -g.alt_pnl_bp,
                        g.cost_saved_bp,
                        g.gross_holding_gain_bp,
                    ),
                )
            )
    return rows


def annual_china():
    data = pd.concat(
        [
            pd.read_csv(HERE / f"china_structural_windows_{y}.csv.gz")
            for y in (2024, 2025)
        ]
    )
    data = data[data.method.eq("structural")]
    rows = []
    for period in ("pooled", "2024", "2025"):
        use = data if period == "pooled" else data[data.year.eq(int(period))]
        for key, g in use.groupby(list(CHINA)):
            rows.append(
                dict(
                    market="Shenzhen",
                    period=period,
                    scope="verified",
                    **dict(zip(CHINA, key)),
                    **components(
                        g.daily_loss_bp, g.alt_loss_bp, g.cost_saved_bp, -g.D_bp
                    ),
                )
            )
    return rows


def check():
    # Ties split available mass equally. When an alternative worse day enters the tail, charge its excess.
    np.testing.assert_allclose(weights([1, 3, 3, -5]), [0, 0.5, 0.5, 0])
    a = components(
        np.array([10.0, 8.0]),
        np.array([9.0, 11.0]),
        np.array([0.25, 0.25]),
        np.array([0.75, -3.25]),
    )
    np.testing.assert_allclose(
        [a["realized_es_change_bp"], a["tail_reselection_bp"]], [1.0, 2.0]
    )
    for n in (7, 12, 20, 21, 40, 41):
        loss = np.arange(n, dtype=float)
        np.testing.assert_allclose(weights(loss) @ loss, top_mean(loss)[0], atol=1e-10)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    check()
    if not args.check:
        rows = annual_china()
        for year in (2019, 2021, 2022, 2023, 2025):
            rows.extend(annual_us(year))
        pd.DataFrame(rows).to_csv(
            HERE / "structural_tail_attribution.csv", index=False, float_format="%.12g"
        )
