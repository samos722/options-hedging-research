"""Opening-date ten-day forecasts for two stock-only Shenzhen hedges with physical lots."""

from argparse import ArgumentParser
from functools import lru_cache

import numpy as np
import pandas as pd

from china_band import outside
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_data import CACHE, VERSIONS, minute_marks
from china_reentry import CAPITAL, cap_lots, costs, fill
from china_transfer_lots import LotExecution
from delta_bands import DATA
from portfolio_methods.horizon_band import blocks, prediction, training_thresholds
from size_execution import BP, prepared_books
from split_policy import HERE


def opening_history(p, panels, bar_data):
    n = len(p.members)
    adj, _, _, buy, sell, _, raw = panels[:7]
    span = raw.index[raw.index <= p.dates[0]][-121:]
    hist = span[1:]
    if len(hist) != 120 or hist[-1] != p.dates[0]:
        raise ValueError("invalid history horizon")
    series = adj.loc[span, p.members].pct_change(fill_method=None).iloc[1:].to_numpy()
    np.testing.assert_allclose(series, p.history_returns[:, :n], rtol=0, atol=1e-12)
    return historical_bars(p.members, hist, series, raw, buy, sell, bar_data)


def historical_bars(members, hist, series, raw, buy, sell, bar_data, *, days=120):
    if len(hist) != days or not hist.is_monotonic_increasing or not hist.is_unique:
        raise ValueError(f"Expected {days} unique chronological historical sessions")
    bars = np.stack(
        [bar_data(code).reindex(hist).to_numpy(dtype=float) for code in members],
        axis=-1,
    )
    pre, close, known = bars[:, 0, :], bars[:, 1, :], bars[:, 2, :]
    auction = raw.loc[hist, members].to_numpy()
    match = np.isfinite(close) & (np.abs(close - auction) < 0.005) & (close > 0)
    live = np.isfinite(pre) & (pre > 0)
    fraction = np.divide(pre, close, out=np.ones_like(close), where=live & match)
    sides = [panel.loc[hist, members] for panel in (buy, sell)]
    known_sides = np.logical_and.reduce(
        [side.notna().all(axis=1).to_numpy() for side in sides]
    )
    b, s = [side.eq(True).to_numpy(bool) for side in sides]
    # Without a signed last-trade file a zero-volume minute has unknown pre-order availability.
    eligible = match.all(axis=1) & (known == 1).all(axis=1) & known_sides
    return series, fraction, live, b, s, eligible, int((~(known == 1) & match).sum())


def bars_for_year(year, *, first_year=None):
    first = year - 1 if first_year is None else first_year

    @lru_cache(None)
    def bars(code):
        def extract(recent):
            df = minute_marks(code, last_trade=recent)
            return df[
                (df.timestamp.dt.year >= first) & (df.timestamp.dt.year <= year)
            ].copy()

        base = extract(False)
        base["day"] = base.timestamp.dt.normalize()
        trades = base[base.timestamp.dt.hour.eq(14)].set_index("day")
        closes = base[base.timestamp.dt.hour.eq(15)].set_index("day").close
        signal = trades.close.where(trades.volume.gt(0) & trades.close.gt(0)).reindex(
            closes.index
        )
        known = signal.notna()
        recent = CACHE / VERSIONS["stock"] / "recent" / code
        if (
            (~known).any()
            and recent.with_suffix(".parquet").is_file()
            and recent.with_suffix(".json").is_file()
        ):
            last = extract(True)
            age = (
                last.timestamp.dt.normalize()
                + pd.Timedelta(hours=14, minutes=30)
                - last.timestamp
            ).dt.total_seconds() / 60
            if not (age.between(0, 30) & last.volume.gt(0) & last.close.gt(0)).all():
                raise ValueError("invalid historical pre-order stock trade")
            last = last.set_index(last.timestamp.dt.normalize()).close
            signal = signal.fillna(last.reindex(signal.index))
            known[:] = True
        return pd.DataFrame(dict(pre=signal, close=closes, known=known.astype(float)))

    return bars


def forecast(
    p,
    history,
    announced,
    u=None,
    *,
    stock_paths=False,
    band_stocks=None,
    with_savings=False,
    stress_index=None,
):
    n = len(p.members)
    if with_savings and not stock_paths:
        raise ValueError("Per-stock savings require per-stock paths")
    if band_stocks is None:
        band_stocks = np.ones(n, bool)
    elif band_stocks.shape != (n,) or band_stocks.dtype != bool:
        raise ValueError("One boolean band choice is required per stock")
    hist, ratio, live, buy, sell, available, unknown = history
    if stress_index is None:
        gross, ix = blocks(hist, available)
    else:
        ix = np.asarray(stress_index)
        gross = 1 + hist
        if (
            u is not None
            or ix.ndim != 2
            or ix.shape[1] != 10
            or len(ix) == 0
            or ix.dtype.kind not in "iu"
            or ix.min() < 0
            or ix.max() >= len(hist)
            or not np.all(np.diff(ix, axis=1) == 1)
            or not available[ix].all()
            or not np.isfinite(gross[ix]).all()
            or not (gross[ix] > 0).all()
        ):
            raise ValueError(
                "Stress replay requires complete, chronological ten-day paths"
            )
    extra = dict(known_history_days=int(available.sum()), unknown_trade_cells=unknown)
    if stress_index is None and len(ix) < 60:
        report = prediction(reason="insufficient_history", count=len(ix)) | extra
        return (report, None) if stock_paths else report
    ex = LotExecution(p, CAPITAL)
    unit, rate, adv, sigma = ex.units[:n], ex.rate[:n], p.adv[0, :n], p.sigma[:n]
    weight = np.full(n, 1 / n) if p.weights is None else p.weights
    initial = ex.initial(np.r_[p.delta(np.ones(n), 0), 0, 0])[:n]
    held = np.broadcast_to(np.rint(initial / unit), (2, len(ix), n)).copy()
    cash = np.full(held.shape[:2], p.option_value(np.ones(n), 0) - initial.sum())
    charge = np.zeros_like(cash)
    stock_gain = np.zeros_like(cash)
    price = np.ones(held.shape[1:])
    good = np.ones(len(ix), bool)
    if stock_paths:
        # Relative per-name cash starts at zero. A common financing branch makes
        # the difference additive even when individual names have positive cash.
        cash_gap = np.zeros_like(price)
        certified = np.ones(len(ix), bool)
        if with_savings:
            saved = np.zeros_like(price)
    for k, date in enumerate(p.dates[1:], 1):
        amount = np.zeros(n)
        for j, code in enumerate(p.members):
            amount[j] = (
                sum(v for ann, v in announced.get((code, date), ()) if ann < p.dates[0])
                / p.raw_prices[0, j]
            )
        interest = 0.03 * p.calendar_days[k - 1] / 365
        if stock_paths:
            hi = cash[0] + np.maximum(cash_gap, 0).sum(axis=1)
            lo = cash[0] + np.minimum(cash_gap, 0).sum(axis=1)
            certified &= (hi <= 0) | (lo >= 0)
            if with_savings:
                saved += interest * (hi <= 0)[:, None] * cash_gap
            cash_gap *= 1 + interest * (hi <= 0)[:, None]
            cash_gap += (held[1] - held[0]) * unit * amount
        funding = np.maximum(-cash, 0) * interest
        charge += funding
        cash += (held * unit * amount).sum(axis=-1) - funding
        index = ix[:, k - 1]
        last = price
        price = last * gross[index] - amount
        good &= (price > 0).all(axis=1)
        price[~good] = 1
        stock_gain += (held * unit * (price - last + amount)).sum(axis=-1)
        signal = price * ratio[index]
        target = p.delta(signal, k - 30 / 240)
        want = target - held * unit
        if k != 10:
            want[1] = np.where(
                ~band_stocks | outside(target, held[1] * unit, weight, 0.02), want[1], 0
            )
        want[np.abs(want) < 1e-14] = 0
        limit = np.where(live[index], 0.01 * adv / (CAPITAL * signal), 0)
        req = np.clip(want, -limit, limit)
        lots = np.sign(req) * np.floor(np.abs(req) / unit + 0.5)
        q = fill(cap_lots(lots, held, np.floor(limit / unit)), buy[index], sell[index])
        asset_fees = costs(
            q, price, adv, sigma, unit, ex.ticket_lots[k, :n], rate, 0.0004, 0.0005
        )
        fees_paid = asset_fees.sum(axis=-1)
        if stock_paths:
            cash_gap -= (q[1] - q[0]) * unit * price + asset_fees[1] - asset_fees[0]
        if with_savings:
            saved += asset_fees[0] - asset_fees[1]
        cash -= (q * unit * price).sum(axis=-1) + fees_paid
        charge += fees_paid
        held += q
    wealth = cash + (held * unit * price).sum(axis=-1) - p.option_value(price, 10)
    expected = (
        stock_gain + p.option_value(np.ones(n), 0) - p.option_value(price, 10) - charge
    )
    np.testing.assert_allclose(wealth[:, good], expected[:, good], rtol=0, atol=1e-12)
    if stress_index is not None:
        if not good.all():
            raise ValueError("Nonpositive price on a registered stress path")
        if not stock_paths:
            return wealth * BP, charge * BP
        report = dict(reason="stress", paths=len(ix)) | extra
    else:
        report = prediction(wealth[:, good] * BP, charge[:, good] * BP, u=u) | extra
    if not stock_paths:
        return report
    if stress_index is None and good.sum() < 60:
        return report, None
    if not certified[good].all():
        report["reason"] = "uncertain_funding_branch"
        return report, None
    gain = (cash_gap + (held[1] - held[0]) * unit * price)[good] * BP
    np.testing.assert_allclose(
        gain.sum(axis=1), np.diff(wealth[:, good], axis=0)[0] * BP, atol=2e-8
    )
    paths = (wealth[0, good] * BP, gain)
    if with_savings:
        saved = saved[good] * BP
        np.testing.assert_allclose(
            saved.sum(axis=1),
            (charge[0, good] - charge[1, good]) * BP,
            rtol=0,
            atol=2e-8,
        )
        paths += (saved,)
    return report, paths


def run(year):
    coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz").query(
        "year == @year"
    )
    key = ["signal", "names", "adv_band", "cap_band"]
    eligible = set(map(tuple, coverage[coverage.status.eq("complete")][key].to_numpy()))
    source = inputs(year)
    cash = CashDistributions.load()
    notices = {}
    equity = cash.equity[cash.equity.disttyp.eq("CA")].copy()
    equity["ann"] = pd.to_datetime(
        equity.annodt.astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
    )
    for r in equity.itertuples():
        notices.setdefault((r.stkcd, r.Index), []).append((r.ann, r.amount))
    get_bars = bars_for_year(year)
    thresholds = training_thresholds("shenzhen") if year == 2025 else {}
    result = []
    for e, _, p in prepared_books(
        cash_inputs=True, fixed_signals=sorted(coverage.signal.unique()), **source
    ):
        if tuple(e[k] for k in key) not in eligible:
            continue
        history = opening_history(p, source["panels"], get_bars)
        threshold = thresholds.get((e["names"], e["adv_band"], e["cap_band"]), {})
        row = forecast(p, history, notices, threshold.get("u_bp")) | threshold
        result.append({k: e[k] for k in key} | dict(year=year) | row)
    frame = pd.DataFrame(result)
    assert len(frame) == len(eligible)
    frame.to_csv(
        DATA / f"horizon_band_shenzhen_{year}.csv", index=False, float_format="%.12g"
    )
    print(year, len(frame), frame.reason.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", nargs="+", type=int, choices=[2024, 2025])
    for year in parser.parse_args().years:
        run(year)
