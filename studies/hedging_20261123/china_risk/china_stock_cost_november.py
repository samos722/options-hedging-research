"""Compare the locked rules on a subsequent, trade-verified November minute clock."""

from functools import lru_cache
from hashlib import sha256

import numpy as np
import pandas as pd

from china_preclose_pilot import intraday_window
from china_risk.china_stock_cost_forward import paired, select
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, historical_bars


def opening_history(p, src):
    from china_market_data.china_independent_source_nov import HISTORY, minutes

    old = bars_for_year(2026)
    split = pd.Timestamp("2026-08-06")
    raw = src["panels"][6]

    @lru_cache(None)
    def bars(code):
        before = old(code).loc[:split]
        days = HISTORY[HISTORY > split]
        minute = minutes(code)[1].set_index("timestamp").sort_index()

        def at(offset):
            f = minute.reindex(days + pd.Timedelta(minutes=offset)).copy()
            f.index = days
            return f

        t = at(870)
        pre = t.close.where(t.volume.gt(0) & t.close.gt(0))
        close = at(900).close
        # Every post-August source day has its full 240-minute file or confirmed
        # absence. Only matched closing days can be eligible scenarios below.
        if pre.isna().any():
            recent = minutes(code, True)[1]
            recent = recent[recent.timestamp.dt.normalize().isin(days)]
            gap = (
                recent.timestamp.dt.normalize()
                + pd.Timedelta(minutes=870)
                - recent.timestamp
            ).dt.total_seconds() / 60
            assert (gap.between(0, 30) & recent.volume.gt(0) & recent.close.gt(0)).all()
            last = recent.set_index(recent.timestamp.dt.normalize()).close
            pre = pre.fillna(last.reindex(days))
        after = pd.DataFrame(
            dict(pre=pre, close=close, known=np.ones(len(days))), index=days
        )
        return pd.concat([before, after]).reindex(HISTORY)

    return historical_bars(
        p.members,
        HISTORY,
        p.history_returns[:, : len(p.members)],
        raw,
        src["history_buy"],
        src["history_sell"],
        bars,
    )


def run():
    from china_market_data.china_independent_source_nov import DATES, load, minutes
    from china_market_data.china_independent_source_nov_checks import trade_clock

    e, c, p, src = load()
    raw = src["panels"][6]
    diag, masks, predicted = select(p, src, opening_history(p, src))
    for code in raw.columns:
        main = minutes(code)[1].set_index("timestamp")
        for day in DATES:
            field = main.loc[day + pd.Timedelta(minutes=870)]
            price, _ = trade_clock(code, day)
            np.testing.assert_allclose(price, field.close, rtol=0, atol=1e-6)
            assert field.volume > 0

    rows, days = [], []
    path = p

    def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
        return paired(path, src, masks, ex, taxes)

    outcomes, journal = intraday_window(
        e,
        c,
        path,
        src,
        last_trade=True,
        evaluator=evaluate,
    )
    for name, result in outcomes.items():
        mask = masks.get(name, np.zeros(len(p.members), bool))
        pred = predicted.get(name, {})
        rows.append(
            dict(
                signal=e["signal"],
                terminal=e["terminal"],
                clock="minute",
                method=name,
                reason=diag["reason"],
                paths=diag["paths"],
                known_history_days=diag["known_history_days"],
                selected_names=int(mask.sum()),
                mask_fingerprint=sha256(mask.tobytes()).hexdigest()[:16],
                predicted_saving_bp=pred.get("predicted_saved_bp", 0.0),
                predicted_net_bp=pred.get("predicted_net_bp", 0.0),
                predicted_es_diff_bp=pred.get("predicted_es_diff_bp", 0.0),
            )
            | result
        )
    days.extend(dict(clock="minute") | r for r in journal)
    f = pd.DataFrame(rows)
    assert f.groupby("method").mask_fingerprint.nunique().eq(1).all()
    np.testing.assert_allclose(
        f.net_gain_bp, f.daily_loss_bp - f.alt_loss_bp, rtol=0, atol=1e-8
    )
    f.to_csv(DATA / "china_stock_cost_november.csv", index=False, float_format="%.12g")
    pd.DataFrame(days).to_csv(
        DATA / "china_stock_cost_november_days.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        f[
            [
                "clock",
                "method",
                "paths",
                "selected_names",
                "cost_saved_bp",
                "net_gain_bp",
                "daily_loss_bp",
                "alt_loss_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
