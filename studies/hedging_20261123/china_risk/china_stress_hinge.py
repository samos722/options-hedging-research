"""Evaluate the previously frozen whole-book loss attachment on five long stress paths."""

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA


def run():
    ordinary = pd.concat(
        [pd.read_csv(DATA / f"china_stock_cost_{y}.csv.gz") for y in (2024, 2025)]
    )
    training = ordinary.query(
        "names==50 and adv_band=='high' and cap_band=='large' and method=='fees_es' and terminal<'2026-02-03'"
    )
    assert training.signal.is_unique and len(training) == 40
    k = np.quantile(training.daily_loss_bp, 0.95, method="inverted_cdf")
    stress = pd.read_csv(DATA / "china_long_stress_paths.csv")
    windows = pd.read_csv(DATA / "china_long_stress_windows.csv")
    stress["excess_change_bp"] = (stress.fees_loss_bp - k).clip(lower=0) - (
        stress.daily_loss_bp - k
    ).clip(lower=0)
    groups = stress.groupby("signal").agg(
        worst_excess_bp=("excess_change_bp", "max"), cases=("rank", "size")
    )
    w = windows.join(groups, on="signal", validate="one_to_one")
    w["hinge_ok"] = w.cases.eq(5) & w.worst_excess_bp.le(1e-8)
    assert not (w.accepted & ~w.hinge_ok).any()
    w["hinge_loss_bp"] = w.fees_loss_bp.where(w.hinge_ok, w.daily_loss_bp)
    w["hinge_net_bp"] = w.fees_net_bp.where(w.hinge_ok, 0.0)
    w["hinge_saving_bp"] = w.fees_saving_bp.where(w.hinge_ok, 0.0)
    w["hinge_fills_saved"] = w.fees_fills_saved.where(w.hinge_ok, 0)
    np.testing.assert_allclose(
        w.daily_loss_bp - w.hinge_loss_bp, w.hinge_net_bp, atol=2e-8
    )
    fields = [
        "signal",
        "terminal",
        "worst_excess_bp",
        "hinge_ok",
        "hinge_loss_bp",
        "hinge_net_bp",
        "hinge_saving_bp",
        "hinge_fills_saved",
    ]
    w[fields].to_csv(
        DATA / "china_stress_hinge_windows.csv", index=False, float_format="%.12g"
    )
    rows = []
    for period, g in w.groupby(
        np.where(w.signal.str.startswith("2026-11"), "november", "feb_jul"), sort=False
    ):
        daily, alt = top_mean(g[["daily_loss_bp", "hinge_loss_bp"]].to_numpy().T)
        rows.append(
            dict(
                period=period,
                prior_books=len(training),
                last_training_terminal=training.terminal.max(),
                attachment_bp=k,
                windows=len(g),
                accepted=g.hinge_ok.sum(),
                daily_es_bp=daily,
                candidate_es_bp=alt,
                es_change_bp=alt - daily,
                net_gain_bp=g.hinge_net_bp.mean(),
                cost_saved_bp=g.hinge_saving_bp.mean(),
                holding_gain_bp=g.hinge_net_bp.mean() - g.hinge_saving_bp.mean(),
                fills_saved=g.hinge_fills_saved.mean(),
            )
        )
    f = pd.DataFrame(rows)
    f.to_csv(DATA / "china_stress_hinge_summary.csv", index=False, float_format="%.12g")
    print(f.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
