"""Fifty-name siblings from each eligible 100-name book, matched on turnover-decile counts."""

from argparse import ArgumentParser
from copy import copy
from functools import partial

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_band import WIDTHS, decide
from us_portfolios.us_capacity_sizing import lots_for
from us_joint_hedge import Market
from us_joint_run import replay
from us_market_data.us_long_pool import CACHE, calendar
from us_market_data.us_long_validation import load, sized
from us_option_pilot import cached

MODELS = ("volatility", "cash_gamma")
SIZES = ("parent_lots", "fixed_total_oi")
GROUP = ["sorting", "half", "size_rule", "method"]


def subpanel(z, idx):
    child = copy(z)
    names = [z.names[i] for i in idx]
    all_assets = [*z.names, *z.funds]
    take = [*names, *z.funds]
    for key, v in vars(z).items():
        if isinstance(v, pd.DataFrame):
            if list(v.columns) == z.names:
                setattr(child, key, v[names])
            elif list(v.columns) == all_assets:
                setattr(child, key, v[take])
        elif isinstance(v, pd.Series):
            if list(v.index) == z.names:
                setattr(child, key, v.loc[names])
            elif list(v.index) == all_assets:
                setattr(child, key, v.loc[take])
    ai = [*idx, len(z.names), len(z.names) + 1]
    for key in (
        "contract_counts",
        "strike_path",
        "tradeable",
        "crossed_marks",
        "half_forecast",
    ):
        if hasattr(z, key):
            v = np.asarray(getattr(z, key))
            cols = idx if v.shape[1] == len(z.names) else ai
            assert v.shape[1] in (len(z.names), len(all_assets))
            setattr(child, key, v[:, cols])
    child.names = names
    child.requested = len(names)
    child.distributions = z.distributions[z.distributions.asset.isin(take)].copy()
    assert (
        list(child.optionid.index) == names
        and list(child.history_returns.columns) == take
    )
    return child


def ranked_halves(adv, signal):
    assert (
        len(adv) == len(signal) == 100
        and np.isfinite(adv).all()
        and np.isfinite(signal).all()
    )
    low = []
    high = []
    for bucket in np.array_split(np.argsort(adv, kind="stable"), 10):
        order = bucket[np.lexsort((bucket, signal[bucket]))]
        low.extend(order[:5])
        high.extend(order[5:])
    assert sorted(low + high) == list(range(100))
    return dict(low=np.sort(low), high=np.sort(high))


def prior_history(day, z):
    days = calendar(int(day[:4]))
    pos = days.index(day)
    first = days[pos - 120]
    extra = cached(
        "band_rank_prior_return",
        """SELECT permno,dlycaldt AS date,dlyprevdt,dlyret
        FROM crsp.dsf_v2 WHERE dlycaldt=%s AND permno=ANY(%s) ORDER BY permno""",
        (first, list(map(int, z.names))),
        CACHE / day[:4] / day / "market",
    )
    assert not extra.permno.duplicated().any() and extra.date.eq(first).all()
    older = extra.set_index("permno").reindex(z.names)
    prior = older.dlyret.where(older.dlyprevdt.eq(days[pos - 121])).to_numpy(float)
    hist = z.history_returns.loc[:, z.names].iloc[:-1]
    assert list(hist.index.strftime("%Y-%m-%d")) == days[pos - 119 : pos]
    assert str(z.history_returns.index[-1].date()) == day
    adv = z.history_dollar_volume.loc[:, z.names].iloc[-21:-1]
    assert len(adv) == 20 and str(adv.index[-1].date()) == days[pos - 1]
    return np.vstack([prior, hist.to_numpy()]), adv.to_numpy(float).mean(axis=0)


def run(year, *, scorer=None):
    capacity = pd.read_csv(HERE / f"us_long_{year}_capacity.csv").query(
        "names==100 and size_rule=='oi_10pct' and horizon_within_source"
    )
    coverage = (
        pd.read_csv(HERE / f"us_long_{year}_preclose_coverage.csv")
        .query("names==100")
        .set_index("start")
    )
    rows = []
    cases = []
    for row in capacity.itertuples():
        day = row.start
        status = coverage.at[day, "status"]
        known = status == "complete" and coverage.at[day, "oi_10pct"] == "formed"
        if known:
            z, listing = load(day, 100, "preclose")
            assert list(listing.index) == z.names
            parent = next(n for size, n, _ in sized(z, listing) if size == "oi_10pct")
            history, adv = prior_history(day, z)
            z.block_unknown_capacity = not z.history_complete
            m = Market(z, parent, existing_mark=True)
            spot = m.mid[0, : m.n]
            unit = 100 * spot
            features = {
                "volatility": np.std(history, ddof=1, axis=0) * np.sqrt(252),
                "cash_gamma": spot * z.gamma.iloc[0].to_numpy(),
            }
            data_ok = (
                np.isfinite(adv).all()
                and all(np.isfinite(v).all() for v in features.values())
                and (
                    (features["cash_gamma"] >= 0).all()
                    and np.isfinite(z.delta.iloc[0]).all()
                    and np.isfinite(listing.dlycap).all()
                )
            )
        for label in MODELS:
            if known and data_ok:
                halves = ranked_halves(adv, features[label])
            for size in SIZES:
                meta = dict(year=year, start=day, sorting=label, size_rule=size)
                if not known or not data_ok:
                    reason = (
                        status
                        if status != "complete"
                        else (
                            "rank_history_or_initial_features"
                            if known
                            else str(coverage.at[day, "oi_10pct"])
                        )
                    )
                    cases.append(meta | dict(status=reason))
                    continue
                allocation = {}
                reason = []
                for half, idx in halves.items():
                    if size == "parent_lots":
                        allocation[half] = parent[idx]
                    else:
                        count, flag = lots_for(
                            unit[idx], listing.prior_oi.to_numpy()[idx], 0.1
                        )
                        if count is None:
                            reason.append(half + ":" + flag)
                        allocation[half] = count
                if reason:
                    cases.append(meta | dict(status="|".join(reason)))
                    continue
                cases.append(meta | dict(status="complete"))
                if size == "parent_lots":
                    np.testing.assert_allclose(
                        sum(unit[idx] @ allocation[h] for h, idx in halves.items()),
                        m.net_notional,
                    )
                for half, idx in halves.items():
                    b = subpanel(z, idx)
                    count = allocation[half]
                    mm = Market(b, count, existing_mark=True)
                    np.testing.assert_equal(
                        mm.signals["preclose"], m.signals["preclose"][:, idx]
                    )
                    assert np.all(
                        count <= np.floor(listing.prior_oi.to_numpy()[idx] * 0.1)
                    )
                    if scorer is None:
                        w, _, _ = replay(
                            mm,
                            "preclose",
                            fallback=True,
                            method_budgets=dict(daily=0, band02=0, band05=0),
                            session_rules={
                                name: partial(decide, width=WIDTHS[name])
                                for name in ("band02", "band05")
                            },
                        )
                    else:
                        w = scorer(b, count)
                    weights = unit[idx] * count / mm.net_notional
                    corr = np.corrcoef(history[:, idx], rowvar=False)[
                        np.triu_indices(50, 1)
                    ]
                    measured = dict(
                        volatility=weights @ features["volatility"][idx],
                        cash_gamma=weights @ features["cash_gamma"][idx],
                        delta=weights @ z.delta.iloc[0].to_numpy()[idx],
                        spot_over_strike=weights @ (spot[idx] / mm.strike),
                        dte_days=weights @ (mm.expiry - mm.dates[0]).days.to_numpy(),
                        avg_correlation=np.mean(corr),
                        effective_names=1 / (weights @ weights),
                        weighted_cap_bn=weights @ listing.dlycap.to_numpy()[idx] / 1e6,
                        weighted_adv_million=weights @ adv[idx] / 1e6,
                    )
                    rows.append(
                        w.assign(
                            **meta,
                            half=half,
                            terminal=str(mm.dates[-1].date()),
                            **measured,
                        )
                    )
    c = pd.DataFrame(cases)
    w = pd.concat(rows, ignore_index=True)
    assert not c.duplicated(["start", "size_rule", "sorting"]).any() and len(
        c
    ) == 4 * len(capacity)
    assert (
        not w.duplicated(["start", *GROUP]).any()
        and len(w) == 2 * w.method.nunique() * c.status.eq("complete").sum()
    )
    if scorer is not None:
        return w, c
    w.to_csv(
        DATA / f"us_band_{year}_trait_windows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    c.to_csv(DATA / f"us_band_{year}_trait_coverage.csv", index=False)
    return w, c


def summarize(year):
    w = pd.read_csv(DATA / f"us_band_{year}_trait_windows.csv.gz")
    c = pd.read_csv(DATA / f"us_band_{year}_trait_coverage.csv")
    sample = w.query("method!='daily'").assign(
        daily_loss_bp=lambda b: -b.daily_pnl_bp, alt_loss_bp=lambda b: -b.alt_pnl_bp
    )
    data = sample.rename(columns={"start": "signal"})
    limits = pd.concat(
        [
            simultaneous(
                data,
                c.rename(columns={"start": "signal"}),
                block,
                GROUP,
                require_joint_coverage=True,
            )
            for block in (3, 6)
        ]
    )
    cols = [
        "cost_saved_bp",
        "gross_holding_gain_bp",
        "daily_tickets",
        "tickets",
        "volatility",
        "cash_gamma",
        "delta",
        "dte_days",
        "spot_over_strike",
        "avg_correlation",
        "effective_names",
        "nominal_usd",
        "weighted_cap_bn",
        "weighted_adv_million",
    ]
    joined = limits.merge(
        data.groupby(GROUP)[cols].mean().reset_index(), on=GROUP, validate="many_to_one"
    )
    joined.to_csv(DATA / f"us_band_{year}_traits.csv", index=False)
    contrast = []
    for key, part in sample.groupby(["sorting", "size_rule", "method"]):
        a = part.query("half=='high'").set_index("start").sort_index()
        b = part.query("half=='low'").set_index("start").sort_index()
        assert a.index.equals(b.index)
        base_h, alt_h, base_l, alt_l = top_mean(
            np.stack([a.daily_loss_bp, a.alt_loss_bp, b.daily_loss_bp, b.alt_loss_bp])
        )
        contrast.append(
            dict(zip(["sorting", "size_rule", "method"], key))
            | dict(
                windows=len(a),
                high_minus_low_net_bp=(a.net_gain_bp - b.net_gain_bp).mean(),
                high_minus_low_cost_saved_bp=(a.cost_saved_bp - b.cost_saved_bp).mean(),
                high_minus_low_es_change_bp=(alt_h - base_h) - (alt_l - base_l),
            )
        )
    pd.DataFrame(contrast).to_csv(
        DATA / f"us_band_{year}_trait_differences.csv", index=False
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("years", type=int, nargs="+", choices=[2020, 2021, 2025])
    p.add_argument("--published", action="store_true")
    args = p.parse_args()
    for y in args.years:
        if not args.published:
            run(y)
        summarize(y)
