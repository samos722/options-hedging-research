"""Exact model-call time decay and convexity loss in realized and forecast paths."""

import numpy as np
import pandas as pd

from delta_bands import DATA
from portfolio_methods.horizon_band import blocks
from portfolio_methods.horizon_band_china import bars_for_year, forecast
from size_execution import BP, call_price


def break_down(p, path):
    # axis order: market dates, scenarios, stock names, in economic units.
    n = len(p.members)
    weight = np.full(n, 1 / n) if p.weights is None else p.weights
    curve = decay = linear = None
    for k, (previous, current) in enumerate(zip(path[:-1], path[1:]), 1):
        spot_move = current - previous

        def value(s, age):
            return call_price(s, p.sigma[:n], p.expiry_days - age, p.strike) * weight

        old = value(previous, k - 1)
        rolled = value(previous, k)
        delta = p.delta(previous, k)
        bend = value(current, k) - rolled - delta * spot_move
        if bend.min() < -1e-13:
            raise ValueError("Convexity sign failed")
        if k == 1:
            curve = np.zeros_like(bend)
            decay = np.zeros_like(bend)
            linear = np.zeros_like(bend)
        curve += bend
        decay += old - rolled
        linear += delta * spot_move
    lhs = p.option_value(path[-1], len(path) - 1) - p.option_value(path[0], 0)
    np.testing.assert_allclose(
        lhs, (curve - decay + linear).sum(axis=-1), rtol=0, atol=2e-14
    )
    return curve * BP, decay * BP


def run():
    from china_market_data.china_independent_source import CALENDAR, load
    from china_risk.china_stock_cost_forward import history

    a = (
        pd.read_csv(DATA / "china_stock_cost_calibration.csv")
        .query("method=='daily'")
        .set_index("signal")
    )
    lookup = bars_for_year(2026)
    result = []
    for start in CALENDAR[:-1]:
        entry, _, p, src = load(start, share_delivery_ledger=True)
        hist = history(p, src, lookup)
        ann = {}
        n = len(p.members)
        normalized = p.raw_prices[:, :n] / p.raw_prices[0, :n]
        for r in src["actions"].itertuples():
            if r.announcement < start:
                ann.setdefault((r.symbol, r.ex), []).append((r.announcement, r.cash))
            if r.bonus:
                normalized[p.dates >= r.ex, p.members.index(r.symbol)] *= 1 + r.bonus
        _, (w, _) = forecast(p, hist, ann, stock_paths=True)
        real_curve, real_decay = break_down(p, normalized[:, None, :])
        gross, indices = blocks(hist[0], hist[5])
        modeled = [np.ones((len(indices), n))]
        valid = np.ones(len(indices), bool)
        for k, date in enumerate(p.dates[1:], 1):
            cash = (
                np.array(
                    [
                        sum(v for _, v in ann.get((stock, date), ()))
                        for stock in p.members
                    ]
                )
                / p.raw_prices[0, :n]
            )
            price = modeled[-1] * gross[indices[:, k - 1]] - cash
            valid &= (price > 0).all(axis=1)
            price[~valid] = 1
            modeled.append(price)
        sc, theta = break_down(p, np.stack(modeled)[:, valid])
        assert len(w) == len(sc)
        worst = np.argmin(w)
        realized = a.loc[entry["signal"]]
        np.testing.assert_allclose(
            -w[worst], realized.maximum_scenario_loss_bp, rtol=0, atol=1e-8
        )
        for label, conv, dec, net_loss in (
            ("realized", real_curve[0], real_decay[0], realized.actual_loss_bp),
            ("worst_forecast", sc[worst], theta[worst], -w[worst]),
        ):
            top = np.sort(conv)[::-1]
            result.append(
                dict(
                    signal=entry["signal"],
                    scope=label,
                    paths=len(w),
                    daily_loss_bp=net_loss,
                    convexity_loss_bp=conv.sum(),
                    time_decay_gain_bp=dec.sum(),
                    other_net_loss_bp=net_loss - (conv.sum() - dec.sum()),
                    top_five_convexity_share=top[:5].sum() / top.sum(),
                    effective_convexity_names=top.sum() ** 2 / (top @ top),
                    maximum_forecast_convexity_bp=sc.sum(axis=-1).max(),
                )
            )
    f = pd.DataFrame(result)
    f.to_csv(DATA / "china_stock_cost_convexity.csv", index=False, float_format="%.12g")
    print(f.query("signal=='2026-07-08'").round(3).to_string(index=False))


if __name__ == "__main__":
    run()
