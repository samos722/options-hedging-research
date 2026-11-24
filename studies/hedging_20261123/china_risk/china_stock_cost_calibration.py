"""Compare frozen start-date scenarios to the two realized losses on twelve subsequent books."""

import numpy as np
import pandas as pd

from china_risk.china_stock_cost_forward import METHODS, history, select
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast


def run():
    from china_market_data.china_independent_source import CALENDAR, load

    measured = pd.concat(
        [
            pd.read_csv(DATA / f"china_stock_cost_{source}_windows.csv")
            for source in ("forward", "deliveries")
        ]
    ).set_index(["signal", "method"])
    bars = bars_for_year(2026)
    rows = []
    for start in CALENDAR[:-1]:
        entry, _, p, src = load(start, share_delivery_ledger=True)
        hist = history(p, src, bars)
        summary, masks, _ = select(p, src, hist)
        ann = {}
        for r in src["events"].itertuples():
            if r.announcement < start:
                ann.setdefault((r.symbol, r.ex), []).append((r.announcement, r.cash))
        _, (w, g, fees) = forecast(p, hist, ann, stock_paths=True, with_savings=True)
        masks["daily"] = np.zeros(len(p.members), bool)
        for name in ("daily", *METHODS):
            true = measured.loc[(entry["signal"], name)]
            mask = masks[name]
            preds = g @ mask
            loss = -w - preds
            q95 = np.quantile(loss, 0.95, method="inverted_cdf")
            rows.append(
                dict(
                    signal=entry["signal"],
                    method=name,
                    paths=summary["paths"],
                    selected_names=mask.sum(),
                    actual_loss_bp=true.alt_loss_bp,
                    actual_net_gain_bp=true.net_gain_bp,
                    actual_saving_bp=true.cost_saved_bp,
                    predicted_net_gain_bp=preds.mean(),
                    predicted_saving_bp=(fees @ mask).mean(),
                    predicted_loss_q95_bp=q95,
                    predicted_es_bp=top_mean(loss)[0],
                    maximum_scenario_loss_bp=loss.max(),
                    scenarios_loss_at_least_actual=int(
                        (loss >= true.alt_loss_bp).sum()
                    ),
                    loss_above_q95=bool(true.alt_loss_bp > q95),
                    loss_above_max=bool(true.alt_loss_bp > loss.max()),
                )
            )
    f = pd.DataFrame(rows)
    assert len(f) == 60
    f.to_csv(
        DATA / "china_stock_cost_calibration.csv", index=False, float_format="%.12g"
    )
    print(f.groupby("method")[["loss_above_q95", "loss_above_max"]].sum().to_string())
    print(
        f.query("signal=='2026-07-08'")[
            [
                "method",
                "actual_loss_bp",
                "predicted_es_bp",
                "maximum_scenario_loss_bp",
                "scenarios_loss_at_least_actual",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
