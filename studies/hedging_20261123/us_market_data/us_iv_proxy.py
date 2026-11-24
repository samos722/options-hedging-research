"""Registered stock-to-market IV loadings and terminal marks for the 69 fixed US books."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.special import ndtr

from delta_bands import DATA
from portfolio_methods.structural_tail_attribution import weights
from us_market_data.us_earlier_source import REGISTRY
from us_market_data.us_iv_proxy_source import YEARS, read_private

PREFIX = "us_iv_proxy"
PROXIES = ("spx", "vix")


def save(tag, rows):
    result = pd.DataFrame(rows)
    result.to_csv(DATA / f"{PREFIX}_{tag}.csv", index=False, float_format="%.13g")
    return result


def read(tag):
    return pd.read_csv(DATA / f"{PREFIX}_{tag}.csv")


def call(s, k, t, vol):
    stdev = vol * np.sqrt(t)
    d1 = np.log(s / k) / stdev + 0.5 * stdev
    return s * ndtr(d1) - k * ndtr(d1 - stdev)


def exposures(stocks):
    stock = stocks.copy()
    opening = stock.iv0.where(stock.iv0.gt(0))
    scale = opening * np.sqrt(stock.term0)
    d1 = np.log(stock.under0 / stock.strike0) / scale + 0.5 * scale
    stock["log_vega"] = (
        100
        * stock.count0
        * stock.under0
        * np.exp(-0.5 * d1**2)
        / np.sqrt(2 * np.pi)
        * scale
    )
    stock["nominal0"] = 100 * stock.count0 * stock.mid_stock0
    return stock


def responses(stocks):
    out = []
    for start, g in stocks.groupby("start"):
        assert len(g) == 50 and g.secid.is_unique and g.nominal.nunique() == 1
        np.testing.assert_allclose(
            g.nominal0.sum(), g.nominal.iloc[0], atol=0.001, rtol=0
        )
        for target, cols in (
            ("contract", ["iv0", "iv1"]),
            ("constant_maturity", ["atm0", "atm1"]),
        ):
            ok = (
                (g[cols] > 0).all(axis=1)
                & np.isfinite(g[cols]).all(axis=1)
                & g.log_vega.gt(0)
            )
            w = g.loc[ok, "log_vega"]
            nominal = g.loc[ok, "nominal0"].sum() / g.nominal0.sum()
            row = dict(
                start=start,
                terminal=g.terminal.iloc[0],
                year=int(start[:4]),
                target=target,
                names=int(ok.sum()),
                nominal_share=nominal,
                vega_share=w.sum() / g.log_vega.sum(),
                initial_iv_missing=int(g.log_vega.isna().sum()),
                eligible=ok.sum() >= 45 and nominal >= 0.95,
            )
            if len(w):
                move = np.log(g.loc[ok, cols[1]] / g.loc[ok, cols[0]])
                row["stock_change"] = np.average(move, weights=w)
                row["stock_cross_section_sd"] = np.sqrt(
                    np.average((move - row["stock_change"]) ** 2, weights=w)
                )
            for name in PROXIES:
                ratio = g[name + "1"] / g[name + "0"]
                assert ratio.nunique() == 1 and ratio.iloc[0] > 0
                row[name] = np.log(ratio.iloc[0])
            out.append(row)
    return save("responses", out)


def slope(x, y):
    return np.sum(x * y, axis=-1) / np.sum(x * x, axis=-1)


def bootstrap(g, proxy, block):
    xdraw, ydraw = [], []
    rng = np.random.default_rng(23112026 + block)
    for year in sorted(g.year.unique()):
        year_data = g[g.year == year].set_index("start").reindex(REGISTRY[year])
        n = len(year_data)
        chunks = rng.integers(n, size=(10000, int(np.ceil(n / block))))
        ix = ((chunks[:, :, None] + np.arange(block)) % n).reshape(len(chunks), -1)[
            :, :n
        ]
        observed = year_data.stock_change.notna()
        xdraw.append(year_data[proxy].where(observed, 0).to_numpy()[ix])
        ydraw.append(year_data.stock_change.fillna(0).to_numpy()[ix])
    x, y = np.concatenate(xdraw, axis=1), np.concatenate(ydraw, axis=1)
    use = (x * x).sum(axis=1) > 0
    return np.quantile(slope(x[use], y[use]), [0.025, 0.975])


def calibrate(response):
    out = []
    for target, g in response[response.eligible].groupby("target"):
        train = g[g.year == 2013]
        assert train.terminal.max() < g[g.year > 2013].start.min()
        for name in PROXIES:
            fitted = slope(train[name].to_numpy(), train.stock_change.to_numpy())
            for period, part in (
                ("pooled", g),
                ("train", train),
                ("holdout", g[g.year > 2013]),
                ("2014", g[g.year == 2014]),
                ("2015", g[g.year == 2015]),
            ):
                x, y = part[name].to_numpy(), part.stock_change.to_numpy()
                free, intercept = np.polyfit(x, y, 1)
                row = dict(
                    target=target,
                    proxy=name,
                    period=period,
                    books=len(part),
                    fully_covered=part.names.eq(50).sum(),
                    slope=slope(x, y),
                    slope_with_intercept=free,
                    intercept=intercept,
                    train_slope=fitted,
                    corr=np.corrcoef(x, y)[0, 1],
                    rmse_frozen=np.sqrt(np.mean(y * y)),
                    rmse_unit=np.sqrt(np.mean((y - x) ** 2)),
                    rmse_train=np.sqrt(np.mean((y - fitted * x) ** 2)),
                    stock_cross_section_sd=part.stock_cross_section_sd.mean(),
                )
                for block in (3, 6):
                    row[f"beta_lo_{block}"], row[f"beta_hi_{block}"] = bootstrap(
                        part, name, block
                    )
                out.append(row)
    return save("elasticity", out)


def influence(response):
    out = []
    for target, g in response[response.eligible].groupby("target"):
        train = g[g.year == 2013]
        test = g[g.year > 2013]
        for name in PROXIES:
            x, y = train[name].to_numpy(), train.stock_change.to_numpy()
            z, v = test[name].to_numpy(), test.stock_change.to_numpy()
            fit = ((x * y).sum() - x * y) / ((x * x).sum() - x * x)
            assert len(train) > 1 and len(test) > 1
            errors = (v[None, :] - fit[:, None] * z[None, :]) ** 2
            mse = (errors.sum(axis=1)[:, None] - errors) / (len(test) - 1)
            zero = (np.sum(v**2) - v**2) / (len(test) - 1)
            one = (np.sum((v - z) ** 2) - (v - z) ** 2) / (len(test) - 1)
            out.append(
                dict(
                    target=target,
                    proxy=name,
                    training_dates=len(train),
                    evaluation_dates=len(test),
                    paired_deletions=mse.size,
                    min_train_slope=fit.min(),
                    max_train_slope=fit.max(),
                    max_train_leverage=(x * x).max() / (x * x).sum(),
                    max_eval_leverage=(z * z).max() / (z * z).sum(),
                    min_rmse_advantage_vs_frozen=np.min(np.sqrt(zero) - np.sqrt(mse)),
                    min_rmse_advantage_vs_unit=np.min(np.sqrt(one) - np.sqrt(mse)),
                )
            )
    return save("influence", out)


def repricing(g, proxy, beta):
    ok = (g[["iv0", "iv1"]] > 0).all(axis=1) & np.isfinite(g[["iv0", "iv1"]]).all(
        axis=1
    )
    valid = g[ok]
    factor = valid[proxy + "1"] / valid[proxy + "0"]
    predicted = valid.iv0 * factor**beta

    def at_vol(vol):
        return call(valid.under1, valid.strike1, valid.term1, vol)

    model_move = at_vol(predicted) - at_vol(valid.iv1)
    reference = valid.mid1
    lower = np.minimum(reference, np.maximum(valid.under1 - valid.strike1, 0))
    upper = np.maximum(reference, valid.under1)
    raw = reference + model_move
    modeled = raw.clip(lower, upper)
    limited = modeled.clip(valid.bid1, valid.ask1)
    weight = 1e6 * valid.count1 / g.nominal.iloc[0]  # 100 shares × 10,000 bp
    outside = (modeled < valid.bid1 - 1e-9) | (modeled > valid.ask1 + 1e-9)
    common = dict(
        iv_names=len(valid),
        unchanged_missing=50 - len(valid),
        out_of_quotes=int(outside.sum()),
        bounds_clips=int((np.abs(raw - modeled) > 1e-9).sum()),
        close_source_names=50,
        terminal_observed_weight=g.loc[ok, "nominal0"].sum() / g.nominal0.sum(),
        log_iv_rmse=np.sqrt(
            np.average(np.log(predicted / valid.iv1) ** 2, weights=valid.log_vega)
        ),
    )
    for quote, value in (("proxy", modeled), ("quote_clipped", limited)):
        linear = weight * (value - reference)
        shift = linear.sum()
        assert np.isfinite(shift)
        yield dict(
            mark=quote,
            liability_shift_bp=shift,
            abs_name_error_sum_bp=linear.abs().sum(),
            **common,
        )


def score():
    stocks = exposures(pd.concat([read_private(y) for y in YEARS], ignore_index=True))
    assert len(stocks) == 3450
    response = responses(stocks)
    fits = calibrate(response)
    fit = (
        fits.query("period=='train' and target=='contract'")
        .set_index("proxy")
        .train_slope
    )
    out = []
    for start, g in stocks.groupby("start"):
        year = int(start[:4])
        for name in PROXIES:
            settings = {"frozen": 0.0, "unit": 1.0}
            if year > 2013:
                settings["train"] = fit.at[name]
            for mode, beta in settings.items():
                for row in repricing(g, name, beta):
                    out.append(
                        row
                        | dict(
                            start=start,
                            year=year,
                            terminal=g.terminal.iloc[0],
                            proxy=name,
                            rule=mode,
                            beta=beta,
                            observed_daily_bp=g.base_loss.iloc[0],
                            observed_band_bp=g.alt_loss.iloc[0],
                            gain_bp=g.gain.iloc[0],
                        )
                    )
    save("windows", out)


def summarize():
    w = read("windows")
    response = read("responses")
    fits = calibrate(response)
    influence(response)
    rows = []
    for key, g in w.groupby(["proxy", "rule", "mark"]):
        for period, part in (
            ("all_available", g),
            ("holdout", g[g.year > 2013]),
            *((str(y), g[g.year == y]) for y in YEARS),
        ):
            for coverage, p in (
                ("all", part),
                ("fully_observed", part[part.iv_names == 50]),
            ):
                if p.empty:
                    continue
                daily, band = (
                    p.observed_daily_bp.to_numpy(),
                    p.observed_band_bp.to_numpy(),
                )
                shift = p.liability_shift_bp.to_numpy()
                np.testing.assert_allclose(daily - band, p.gain_bp, atol=2e-8, rtol=0)
                old_d, old_a = weights(daily), weights(band)
                new_d, new_a = weights(daily + shift), weights(band + shift)
                e0, e1 = (
                    old_a @ band - old_d @ daily,
                    new_a @ (band + shift) - new_d @ (daily + shift),
                )
                rows.append(
                    dict(zip(("proxy", "rule", "mark"), key))
                    | dict(
                        period=period,
                        coverage=coverage,
                        books=len(p),
                        avg_names=p.iv_names.mean(),
                        fully_observed=int(p.iv_names.eq(50).sum()),
                        mean_net_bp=p.gain_bp.mean(),
                        old_es_change_bp=e0,
                        new_es_change_bp=e1,
                        observed_daily_es_bp=old_d @ daily,
                        proxy_daily_es_bp=new_d @ (daily + shift),
                        observed_band_es_bp=old_a @ band,
                        proxy_band_es_bp=new_a @ (band + shift),
                        daily_tail_weight_replaced=abs(old_d - new_d).sum() / 2,
                        band_tail_weight_replaced=abs(old_a - new_a).sum() / 2,
                        old_daily_worst=p.start.iloc[daily.argmax()],
                        proxy_daily_worst=p.start.iloc[(daily + shift).argmax()],
                        old_band_worst=p.start.iloc[band.argmax()],
                        proxy_band_worst=p.start.iloc[(band + shift).argmax()],
                        mean_abs_shift_bp=np.abs(shift).mean(),
                        mean_shift_bp=shift.mean(),
                        mean_abs_name_sum_bp=p.abs_name_error_sum_bp.mean(),
                        mean_out_of_quotes=p.out_of_quotes.mean(),
                        iv_log_rmse_equal_book=np.sqrt((p.log_iv_rmse**2).mean()),
                        total_clipped=p.bounds_clips.sum(),
                    )
                )
    result = save("summary", rows)
    print(
        fits.query("target=='contract' and period in ('train','holdout')")[
            [
                "proxy",
                "period",
                "books",
                "slope",
                "rmse_frozen",
                "rmse_unit",
                "rmse_train",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        result.query("period=='holdout' and coverage=='all' and mark=='proxy'")[
            [
                "proxy",
                "rule",
                "books",
                "old_es_change_bp",
                "new_es_change_bp",
                "mean_abs_shift_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["score", "summary"])
    if parser.parse_args().mode == "score":
        score()
    summarize()
