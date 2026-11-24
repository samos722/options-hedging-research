"""Assign a ten-date band to inception spread/gamma groups with a certified book ES budget."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_market_data.us_earlier_source import REGISTRY
from us_market_data.us_iv_proxy_source import YEARS, calendar, read_private
from us_market_data.us_iv_quote_bounds import delta, extremum, quote_replay, structure

PREFIX = "us_quote_gate"
TOL = 1e-8


def save(tag, rows):
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"{PREFIX}_{tag}.csv", index=False, float_format="%.13g")
    return df


def features(stocks):
    rows = []
    for start, g in stocks.groupby("start"):
        ok = (
            np.isfinite(g[["bid0", "ask0", "gamma0", "under0"]]).all().all()
            and g.gamma0.ge(0).all()
            and g.bid0.ge(0).all()
            and g.ask0.ge(g.bid0).all()
        )
        h = 100 * g.count0 * g.gamma0 * g.under0**2
        good = ok and h.sum() > 0
        rows.append(
            dict(
                start=start,
                year=int(start[:4]),
                eligible=good,
                opening_width_bp=((g.ask0 - g.bid0) * 0.5 * g.count0).sum()
                * 1e6
                / g.nominal.iloc[0]
                if good
                else np.nan,
                gamma_names=h.sum() ** 2 / (h @ h) if good else np.nan,
            )
        )
    f = pd.DataFrame(rows).set_index("start").sort_index()
    train = f[f.eligible & f.year.eq(2013)]
    cut = train[["opening_width_bp", "gamma_names"]].median()
    high = f[["opening_width_bp", "gamma_names"]].gt(cut).astype(int)
    f["cell"] = (2 * high.opening_width_bp + high.gamma_names).where(f.eligible, -1)
    f["spread_cut_bp"], f["gamma_cut"] = cut
    return f


def active(mask, cells):
    return np.array([c >= 0 and bool(mask & (1 << c)) for c in cells])


def select(train, H):
    b, g = train.base_loss.to_numpy(), train.gain.to_numpy()
    rows = []
    cells = train.cell.to_numpy()
    for mask in range(16):
        use = active(mask, cells)
        if any(mask & (1 << c) for c in set(range(4)).difference(cells)):
            continue
        gain = use * g
        a = b - gain
        top, inside, _ = extremum(b, a, H, 1.0)
        point = delta(b, a, np.zeros(len(b)))
        rows.append(
            dict(
                mask=mask,
                ncells=mask.bit_count(),
                books=len(train),
                band_books=use.sum(),
                gain_bp=gain.mean(),
                mid_es_change_bp=point,
                robust_upper_bp=top,
                witness_bp=inside,
                risk_status="feasible"
                if top <= TOL
                else "violated"
                if inside > TOL
                else "unresolved",
            )
        )
    choices = save("training", rows)
    chosen = {"daily": 0, "always": 15}
    for policy, admissible in (
        ("mid_fit", choices.mid_es_change_bp <= TOL),
        ("robust_fit", choices.risk_status == "feasible"),
    ):
        valid = choices[admissible]
        winners = valid[valid.gain_bp.ge(valid.gain_bp.max() - 1e-10)]
        chosen[policy] = int(winners.sort_values(["ncells", "mask"]).iloc[0]["mask"])
    return chosen


def summary(w):
    rows = []
    for period, g in (
        ("train", w[w.year == 2013]),
        ("holdout", w[w.year > 2013]),
        ("2014", w[w.year == 2014]),
        ("2015", w[w.year == 2015]),
    ):
        for method, part in g.groupby("method"):
            b, a = part[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T
            daily, alt = top_mean(np.array([b, a]))
            rows.append(
                dict(
                    period=period,
                    method=method,
                    books=len(part),
                    band_books=part.active.sum(),
                    gain_bp=part.net_gain_bp.mean(),
                    saving_bp=part.saving_bp.mean(),
                    holding_bp=part.holding_bp.mean(),
                    fills_saved=part.fills_saved.mean(),
                    daily_es_bp=daily,
                    alt_es_bp=alt,
                    mid_es_change_bp=alt - daily,
                    both_ask_change_bp=delta(b, a, part.both_ask_shift_bp.to_numpy()),
                )
            )
    return save("summary", rows)


def resample(w):
    held = w[w.year > 2013].copy()
    conditions = []
    for field in ("mid", "ask"):
        for name, g in held[held.method.ne("daily")].groupby("method"):
            m = (
                g[["start", "daily_loss_bp", "alt_loss_bp", "net_gain_bp"]]
                .rename(columns={"start": "signal"})
                .copy()
            )
            m["quote"] = field
            m["method"] = name
            if field == "ask":
                for col in ("daily_loss_bp", "alt_loss_bp"):
                    m[col] = m[col] + g.both_ask_shift_bp
            conditions.append(m)
    sched = pd.DataFrame(
        [dict(signal=s, year=y) for y in (2014, 2015) for s in REGISTRY[y]]
    )
    grouped = pd.concat(conditions)
    z = pd.concat(
        [
            simultaneous(
                grouped,
                sched,
                i,
                ["method", "quote"],
                require_joint_coverage=True,
                strata_column="year",
            )
            for i in (3, 6)
        ]
    )
    return save("bounds", z)


def run():
    stocks = pd.concat([read_private(y) for y in YEARS])
    feature = features(stocks)
    original = (
        pd.concat([calendar(y) for y in YEARS])
        .sort_index()
        .rename(columns={"daily_tickets": "daily_fills", "tickets": "alt_fills"})
    )
    books = feature.join(
        original[
            [
                "terminal",
                "daily_pnl_bp",
                "alt_pnl_bp",
                "net_gain_bp",
                "cost_saved_bp",
                "gross_holding_gain_bp",
                "daily_fills",
                "alt_fills",
            ]
        ],
        validate="one_to_one",
    )
    books["base_loss"] = -books.daily_pnl_bp
    books["gain"] = books.net_gain_bp
    assert books.loc[books.year == 2013, "terminal"].max() < min(
        books.index[books.year > 2013]
    )
    periods = {
        "train": stocks[stocks.start < "2014"],
        "holdout": stocks[stocks.start >= "2014"],
        "2014": stocks[stocks.start.str.startswith("2014")],
        "2015": stocks[stocks.start.str.startswith("2015")],
    }
    shapes = {label: structure(part, "both") for label, part in periods.items()}
    days, H, _, _, _ = shapes["train"]
    policies = select(books.loc[days], H)
    windows = []
    cert = []
    for label, part in periods.items():
        days, H, spread, _, mapping = shapes[label]
        info = books.loc[days]
        b = info.base_loss.to_numpy()
        for method, mask in policies.items():
            use = active(mask, info.cell)
            gain = info.gain.to_numpy() * use
            a = b - gain
            top, worse, qhigh = extremum(b, a, H, 1.0)
            invtop, better, qlow = extremum(a, b, H, 1.0)
            for q, aim in ((qhigh, worse), (qlow, -better)):
                u = quote_replay(part, "both", mapping, q)
                np.testing.assert_allclose(delta(b, a, u), aim, atol=3e-8, rtol=0)
            cert.append(
                dict(
                    period=label,
                    method=method,
                    mask=mask,
                    books=len(b),
                    band_books=use.sum(),
                    max_outer_bp=top,
                    max_feasible_bp=worse,
                    min_outer_bp=-invtop,
                    min_feasible_bp=-better,
                )
            )
            if label not in ("train", "holdout"):
                continue
            for j, (date, row) in enumerate(info.iterrows()):
                z = int(use[j])
                windows.append(
                    dict(
                        start=date,
                        terminal=row.terminal,
                        year=row.year,
                        method=method,
                        mask=mask,
                        cell=row.cell,
                        opening_width_bp=row.opening_width_bp,
                        gamma_names=row.gamma_names,
                        spread_cut_bp=row.spread_cut_bp,
                        gamma_cut=row.gamma_cut,
                        active=z,
                        eligible=row.eligible,
                        daily_loss_bp=b[j],
                        alt_loss_bp=a[j],
                        net_gain_bp=gain[j],
                        saving_bp=z * row.cost_saved_bp,
                        holding_bp=z * row.gross_holding_gain_bp,
                        fills_saved=z * (row.daily_fills - row.alt_fills),
                        both_ask_shift_bp=spread[j],
                    )
                )
    save("certificates", cert)
    return save("windows", windows)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["score", "summary"])
    if parser.parse_args().mode == "score":
        run()
    w = pd.read_csv(DATA / f"{PREFIX}_windows.csv")
    np.testing.assert_allclose(
        w.net_gain_bp, w.saving_bp + w.holding_bp, atol=2e-8, rtol=0
    )
    print(
        summary(w)
        .query("period in ('train','holdout')")
        .round(3)
        .to_string(index=False)
    )
    print(
        resample(w)[
            ["method", "quote", "block", "net_joint_lo", "es_joint_hi", "joint_pass"]
        ]
        .round(3)
        .to_string(index=False)
    )
