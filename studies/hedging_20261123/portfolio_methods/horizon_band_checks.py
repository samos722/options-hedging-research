"""Verify whole-horizon choices, calendar alignment, ES aggregation and opening-only access."""

from copy import copy

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from portfolio_methods.horizon_band import blocks, prediction
from portfolio_methods.horizon_band_china import forecast as china
from portfolio_methods.horizon_band_us import forecast as us
from size_execution import MarketPath
from us_reset_data import distribution_source, panels, schedule
from us_tail_fee import TicketMarket


def same(a, b):
    assert a["reason"] == b["reason"] == "forecast"
    for key in a.keys() - {"reason"}:
        assert np.isclose(a[key], b[key], atol=1e-9, rtol=0, equal_nan=True), key


def check():
    r = np.tile(np.linspace(-0.03, 0.03, 120)[:, None], (1, 2))
    gross, idx = blocks(r)
    assert idx.shape == (111, 10)
    np.testing.assert_allclose(gross.mean(axis=0), 1)
    r[60, 0] = np.nan
    _, idx = blocks(r)
    assert idx.shape == (101, 10) and 60 not in idx

    daily = np.r_[100.0, 70.0, np.zeros(18)]
    band = np.r_[99.0, 98.0, np.full(18, -2.0)]
    other = np.ones(20)
    assert daily.mean() > band.mean() and top_mean(daily)[0] > top_mean(band)[0]
    mix = np.array([np.r_[daily, other], np.r_[band, other]])
    np.testing.assert_allclose(top_mean(mix), [85, 98.5])
    # Replicate the finite distribution to exercise the 60-path forecast minimum.
    loss = np.tile(mix, (1, 2))
    d = prediction(-loss, np.zeros_like(loss), u=1)
    assert np.isclose(d["predicted_hinge_diff_bp"], 13.5)
    assert d["predicted_net_bp"] > 0 and d["paths_over_u"] == 4

    items = list(panels("complement"))
    db = distribution_source("complement", items)
    _, z, lots = next(
        it for it in items if it[0]["status"] == "complete" and it[0]["names"] == 50
    )
    z.block_unknown_capacity = True
    m = TicketMarket(z, lots)
    div, chg, _ = schedule(z, db)
    history = z.history_returns.to_numpy()
    first = us(m, history, div, chg, 30)
    # Allow the opening values, future calendar and already-declared actions alone.
    dup = copy(m)
    for attr in [
        "signals",
        "mid",
        "option_mid",
        "option_bid",
        "stock_close",
        "iv",
        "strikes",
        "half",
        "adv",
        "sigma",
        "contracts",
    ]:
        if attr == "signals":
            dup.signals = {"prior": m.signals["prior"][:1].copy()}
        else:
            end = 2 if attr == "sigma" else 1
            setattr(dup, attr, getattr(m, attr)[:end].copy())
    same(first, us(dup, history, div, chg, 30))
    assert (
        us(dup, history, div, {m.dates[1]: [m.dates[0] - pd.Timedelta(days=1)]})[
            "reason"
        ]
        == "announced_contract_change"
    )

    n = 3
    dates = pd.bdate_range("2024-06-01", periods=11)
    stock = np.array(["000001", "000002", "300001"])
    rng = np.random.default_rng(2301)
    ret = rng.normal(0, 0.015, (120, n))
    path = MarketPath(
        np.ones((11, n + 2)),
        np.full((11, n + 2), 2e8),
        None,
        None,
        np.diff(dates).astype("timedelta64[D]").astype(int),
        np.full(n + 2, 0.015),
    )
    path.members = list(stock)
    path.dates = dates
    path.raw_prices = np.full((11, n + 2), 12.0)
    ratio = np.exp(rng.normal(0, 0.003, (120, n)))
    on = np.ones_like(ret, bool)
    history = (ret, ratio, on, on, on, np.ones(120, bool), 0)
    ann = {(stock[0], dates[4]): [(dates[0] - pd.Timedelta(days=1), 0.12)]}
    initial = china(path, history, ann, 20)
    truncated = copy(path)
    truncated.prices, truncated.buy, truncated.sell = None, None, None
    truncated.raw_prices = path.raw_prices[:1]
    truncated.adv = path.adv[:1]
    additional = {(stock[1], dates[5]): [(dates[0], 1.0)]}
    same(initial, china(truncated, history, ann | additional, 20))
    print(
        "Verified ten-day blocks, cross-date ES, opening-only data and capped cash ledgers."
    )


if __name__ == "__main__":
    check()
