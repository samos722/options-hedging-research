"""Ten-day joint historical paths and inception-only policy comparisons."""

import numpy as np

from conditional_tail_policy import top_mean


def blocks(returns, available=None):
    returns = np.asarray(returns, float)
    if returns.ndim != 2 or len(returns) != 120:
        raise ValueError("the registered history contains exactly 120 market days")
    gross = 1 + returns
    usable = np.isfinite(gross) & (gross > 0)
    mean = np.divide(
        np.where(usable, gross, 0).sum(axis=0),
        usable.sum(axis=0),
        out=np.full(gross.shape[1], np.nan),
        where=usable.any(axis=0),
    )
    idx = np.arange(111)[:, None] + np.arange(10)
    good = usable.all(axis=1)
    if available is not None:
        good &= np.asarray(available, bool)
    return gross / mean, idx[good[idx].all(axis=1)]


def prediction(wealth=None, charge=None, *, reason=None, count=0, u=None):
    if wealth is not None:
        count = wealth.shape[1]
    enough = reason is None and count >= 60
    if enough:
        if (
            wealth.shape != charge.shape
            or wealth.shape[0] != 2
            or not np.isfinite([wealth, charge]).all()
        ):
            raise ValueError("two finite, aligned wealth and cost arrays required")
        gain = (wealth[1] - wealth[0]).mean()
        saved = (charge[0] - charge[1]).mean()
        daily, band = top_mean(-wealth)
    else:
        gain = saved = daily = band = np.nan
    excess = over = np.nan
    if enough and u is not None:
        above = np.maximum(-wealth - u, 0)
        excess = (above[1] - above[0]).mean() / 0.05
        over = int(np.any(above > 0, axis=0).sum())
    return dict(
        predicted_hinge_diff_bp=excess,
        paths_over_u=over,
        reason="forecast" if enough else reason or "insufficient_history",
        paths=count,
        predicted_net_bp=gain,
        predicted_saved_bp=saved,
        predicted_holding_bp=gain - saved,
        predicted_daily_es_bp=daily,
        predicted_band_es_bp=band,
        predicted_es_diff_bp=band - daily,
    )


def training_thresholds(market):
    import pandas as pd

    from delta_bands import DATA
    from split_policy import HERE
    from us_risk.us_reset_study import read

    if market == "us":
        keys = ["names"]
        w = (
            pd.concat([read(y, "windows") for y in ("2019", "2021")])
            .query("method == 'daily'")
            .copy()
        )
        w["daily_loss_bp"] = -w.daily_pnl_bp
        first = read("annual2023", "coverage").start.min()
    else:
        keys = ["names", "adv_band", "cap_band"]
        w = pd.read_csv(DATA / "china_band_windows_2024.csv.gz").query(
            "method == 'band02'"
        )
        first = (
            pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
            .query("year == 2025")
            .signal.min()
        )
    complete = w[w.terminal < first]
    thresholds = {}
    for key, group in complete.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        loss = group.daily_loss_bp.to_numpy()
        level = np.quantile(loss, 0.95, method="inverted_cdf")
        np.testing.assert_allclose(
            level + np.maximum(loss - level, 0).mean() / 0.05,
            top_mean(loss)[0],
            atol=1e-9,
        )
        thresholds[key] = dict(
            u_bp=level,
            training_books=len(loss),
            latest_training_close=group.terminal.max(),
            observed_above=int((loss > level).sum()),
        )
    return thresholds
