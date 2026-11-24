"""Choose the fee-saving stock subset under recent ES and five dated stress constraints."""

from argparse import ArgumentParser
from hashlib import sha256

import numpy as np
import pandas as pd

from china_risk.china_long_stress import historical_panels, worst_blocks
from china_risk.china_stock_subset import EPS_BP, assign
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast, historical_bars

METHODS = ("fees_es", "veto", "stress_subset")


class StockArchive:
    """Shared, checksum-verified daily panels; gather synchronized bars only for this roster."""

    def __init__(self, year, names):
        self.dates, self.returns, reference, self.close, self.buy, self.sell = (
            historical_panels(year, names)
        )
        difference = (self.returns - reference).abs()
        self.discrepancy = difference.gt(0.0001)
        self.vendor_difference = difference
        self.bars = bars_for_year(year - 1, first_year=year - 5)

    def episodes(self, names, cutoff):
        days = self.dates[self.dates < cutoff]
        series = self.returns.loc[days, names].to_numpy()
        hist = historical_bars(
            names,
            days,
            series,
            self.close,
            self.buy,
            self.sell,
            self.bars,
            days=len(days),
        )
        ix, energy, meta = worst_blocks(series, hist[5])
        meta.update(
            archive_first=str(days[0].date()),
            archive_last=str(days[-1].date()),
            day_coverage=hist[5].sum(),
            paths_stress=len(ix),
            same_vendor_diff_gt_1bp=self.discrepancy.loc[days, names].to_numpy().sum(),
            max_same_vendor_diff_bp=self.vendor_difference.loc[days, names].max().max()
            * 10000,
        )
        return hist, ix, energy, days, meta


def select(p, ordinary, archive, cutoff, ann, *, contributions=False):
    n = len(p.members)
    zero = np.zeros(n, bool)
    hist, ix, energy, days, meta = archive.episodes(p.members, cutoff)
    diag, paths = forecast(p, ordinary, ann, stock_paths=True, with_savings=True)
    reason = diag["reason"]
    meta.update(paths=diag["paths"], risk_history_first=str(cutoff.date()))
    assert days[-1] < cutoff <= p.dates[0]
    old, gated, chosen = zero, zero, zero
    coefficients = np.zeros(n)
    stats = dict(solver_status=-1, objective_upper_bp=np.nan, certificate_gap_bp=np.nan)
    stress_paths = None
    if paths is not None:
        w, g, s = paths
        coefficients = s.mean(axis=0)
        old, _ = assign(w, g, objective=coefficients)
        if len(ix) == 5:
            sr, stress_paths = forecast(p, hist, ann, stock_paths=True, stress_index=ix)
            if stress_paths is None:
                reason = sr["reason"]
            else:
                _, h = stress_paths
                gated = old if (h @ old >= -1e-8).all() else zero
                chosen, stats = assign(
                    w, g, objective=coefficients, stress_gains=h, incumbent=old
                )
                assert (h @ chosen >= -EPS_BP).all()
                reason = "solved"
        else:
            reason = "insufficient_long_stress"
    masks = dict(zip(METHODS, (old, gated, chosen)))
    details = []
    pred = {}
    for method, mask in masks.items():
        row = dict(
            selected_names=int(mask.sum()),
            mask_fingerprint=sha256(mask.tobytes()).hexdigest()[:16],
            restored=int((old & ~mask).sum()),
            added=int((~old & mask).sum()),
            predicted_saving_bp=coefficients @ mask,
            predicted_net_bp=0.0,
            predicted_es_diff_bp=0.0,
            worst_stress_net_bp=np.nan,
        )
        if paths is not None:
            direct = forecast(p, ordinary, ann, band_stocks=mask)
            net = g @ mask
            es = top_mean(-w - net)[0] - top_mean(-w)[0]
            np.testing.assert_allclose(
                [net.mean(), es, coefficients @ mask],
                [
                    direct["predicted_net_bp"],
                    direct["predicted_es_diff_bp"],
                    direct["predicted_saved_bp"],
                ],
                atol=2e-8,
                rtol=0,
            )
            assert es <= EPS_BP
            row.update(predicted_net_bp=net.mean(), predicted_es_diff_bp=es)
        if stress_paths is not None:
            base, h = stress_paths
            payoff = h @ mask
            direct, _ = forecast(p, hist, ann, band_stocks=mask, stress_index=ix)
            np.testing.assert_allclose(direct[0], base, atol=2e-8, rtol=0)
            np.testing.assert_allclose(direct[1] - direct[0], payoff, atol=2e-8, rtol=0)
            row["worst_stress_net_bp"] = payoff.min()
            for k, ids in enumerate(ix):
                details.append(
                    dict(
                        method=method,
                        rank=k + 1,
                        first=str(days[ids[0]].date()),
                        last=str(days[ids[-1]].date()),
                        common_energy=energy[k],
                        daily_loss_bp=-base[k],
                        alt_loss_bp=-direct[1, k],
                        net_gain_bp=payoff[k],
                    )
                )
        pred[method] = row
    meta.update(
        reason=reason,
        **{
            k: stats[k]
            for k in ("solver_status", "objective_upper_bp", "certificate_gap_bp")
        },
    )
    selections = [
        dict(
            symbol=symbol,
            expected_saving_bp=coefficients[j],
            **{name: int(mask[j]) for name, mask in masks.items()},
        )
        for j, symbol in enumerate(p.members)
    ]
    if contributions and stress_paths is not None:
        rank = int(np.argmin(h @ old))
        for j, stock in enumerate(selections):
            stock.update(
                worst_original_stress_rank=rank + 1,
                stress_gain_contribution_bp=h[rank, j],
            )
    return masks, pred, meta, details, selections


def save(label, records):
    for name, frame in records.items():
        pd.DataFrame(frame).to_csv(
            DATA / f"china_stress_assignment_{label}_{name}.csv.gz",
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


def check_old(outcome, old):
    for field in (
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "daily_fills",
        "alt_fills",
    ):
        np.testing.assert_allclose(outcome[field], old[field], atol=2e-8, rtol=0)


def subsequent():
    from china_market_data.china_independent_source import CALENDAR, NAMES, load
    from china_market_data.china_independent_source_nov import START, load as load_nov
    from china_risk.china_long_stress import measured
    from china_preclose_pilot import intraday_window
    from china_risk.china_stock_cost_deliveries import delivery_ledgers, terms
    from china_risk.china_stock_cost_forward import history, paired
    from china_risk.china_stock_cost_november import opening_history as history_nov

    archive = StockArchive(2026, NAMES)
    reader = bars_for_year(2026)
    old = measured()
    registered = pd.read_csv(DATA / "china_long_stress_windows.csv").set_index("signal")
    episodes = pd.read_csv(DATA / "china_long_stress_paths.csv").set_index(
        ["signal", "rank"]
    )
    records = {key: [] for key in ("windows", "stress", "choices")}
    for stamp in [*CALENDAR[:-1], pd.Timestamp(START)]:
        if stamp == pd.Timestamp(START):
            e, c, p, src = load_nov()
            ordinary = history_nov(p, src)
        else:
            e, c, p, src = load(stamp, share_delivery_ledger=True)
            ordinary = history(p, src, reader)
        ann = {}
        for r in src["events"].itertuples():
            if r.announcement < stamp:
                ann.setdefault((r.symbol, r.ex), []).append((r.announcement, r.cash))
        base = dict(
            signal=e["signal"],
            terminal=e["terminal"],
            names=len(p.members),
            adv_band="high",
            cap_band="large",
            year=2026,
        )
        masks, pred, meta, details, stocks = select(
            p,
            ordinary,
            archive,
            src["history_returns"].index.min(),
            ann,
            contributions=True,
        )
        assert (
            pred["fees_es"]["mask_fingerprint"]
            == old.loc[e["signal"], "mask_fingerprint"]
        )
        for r in details:
            if r["method"] == "fees_es":
                ref = episodes.loc[(e["signal"], r["rank"])]
                assert (ref["first"], ref["last"]) == (r["first"], r["last"])
                np.testing.assert_allclose(
                    ref.gain_bp, r["net_gain_bp"], rtol=0, atol=2e-8
                )
        masks.update(zip(p.members, np.eye(len(p.members), dtype=bool)))
        methods = tuple(masks)
        if e["status"] == "share_delivery_ledger_required":
            _, scale = terms(p, src)

            def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
                rows, _, _ = delivery_ledgers(
                    entry, path, src, scale, taxes, masks, meta, methods=methods
                )
                return {r["method"]: r for r in rows}
        else:

            def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
                return paired(path, src, masks, ex, taxes, methods=methods)[0]

        rows = intraday_window(e, c, p, src, last_trade=True, evaluator=evaluate)
        for stock in stocks:
            single = rows[stock["symbol"]]
            for field in (
                "net_gain_bp",
                "cost_saved_bp",
                "D_bp",
                "commission_saved_bp",
                "spread_saved_bp",
                "impact_saved_bp",
                "funding_saved_bp",
                "stamp_tax_saved_bp",
            ):
                stock[field] = single[field]
            stock["fills_saved"] = single["daily_fills"] - single["alt_fills"]
        for method in METHODS:
            for field in (
                "net_gain_bp",
                "cost_saved_bp",
                "D_bp",
                "commission_saved_bp",
                "spread_saved_bp",
                "impact_saved_bp",
                "funding_saved_bp",
                "stamp_tax_saved_bp",
            ):
                np.testing.assert_allclose(
                    sum(stock[method] * stock[field] for stock in stocks),
                    rows[method][field],
                    atol=2e-8,
                    rtol=0,
                )
            assert (
                sum(stock[method] * stock["fills_saved"] for stock in stocks)
                == rows[method]["daily_fills"] - rows[method]["alt_fills"]
            )
        check_old(rows["fees_es"], old.loc[e["signal"]])
        np.testing.assert_allclose(
            rows["veto"]["net_gain_bp"],
            registered.loc[e["signal"], "gated_net_bp"],
            atol=2e-8,
            rtol=0,
        )
        for m in METHODS:
            records["windows"].append(rows[m] | base | meta | dict(method=m) | pred[m])
        records["choices"].extend(base | r for r in stocks)
        records["stress"].extend(base | r for r in details)
    save("2026", records)


def annual(year):
    from china_portfolios.china_band_run import notices
    from china_cash_distributions import CashDistributions
    from china_historical import inputs
    from china_preclose_pilot import intraday_window
    from china_reentry import CAPITAL
    from china_reentry_run import KEY, minute
    from china_risk.china_stock_subset import policy
    from portfolio_methods.horizon_band_china import opening_history
    from size_execution import account, compare, prepared_books

    old = (
        pd.read_csv(DATA / f"china_stock_cost_{year}.csv.gz")
        .query("method=='fees_es'")
        .set_index(KEY, verify_integrity=True)
    )
    signals = sorted(old.index.get_level_values("signal").unique())
    source = inputs(year)
    books = [
        (e, c, p)
        for e, c, p in prepared_books(cash_inputs=True, fixed_signals=signals, **source)
        if tuple(e[k] for k in KEY) in old.index
    ]
    assert len(books) == len(old)
    names = sorted({s for _, _, p in books for s in p.members})
    archive = StockArchive(year, names)
    cash = CashDistributions.load()
    ann = notices(cash)
    bars = bars_for_year(year)
    source = source | dict(minute_reader=minute)
    records = {key: [] for key in ("windows", "stress", "choices")}
    for j, (e, c, p) in enumerate(books, 1):
        key = tuple(e[k] for k in KEY)
        base = dict(zip(KEY, key)) | dict(year=year, terminal=str(p.dates[-1].date()))
        hist = opening_history(p, source["panels"], bars)
        cal = source["panels"][6].index
        cutoff = cal[cal <= p.dates[0]][-120]
        masks, pred, meta, details, stocks = select(p, hist, archive, cutoff, ann)
        assert cash.reconcile(p)[0] == "complete"

        def evaluate(entry, cov, path, scenes, ratio, ex, taxes):
            n = len(path.members)
            setup = (path, CAPITAL, 1, np.zeros((2, n)), "lag_limits_long")
            kwargs = dict(execution=ex, sell_tax=taxes)
            daily = account(*setup, **kwargs)
            weight = np.full(n, 1 / n)
            return {
                m: compare(
                    daily, account(*setup, **kwargs, joint_policy=policy(mask, weight))
                )
                for m, mask in masks.items()
            }

        rows = intraday_window(e, c, p, source, last_trade=True, evaluator=evaluate)
        check_old(rows["fees_es"], old.loc[key])
        for method in METHODS:
            records["windows"].append(
                base | meta | dict(method=method) | pred[method] | rows[method]
            )
        records["choices"].extend(base | r for r in stocks)
        records["stress"].extend(base | r for r in details)
        if j % 25 == 0:
            print(year, j, "/", len(books), flush=True)
    save(year, records)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("year", type=int, choices=[2024, 2025, 2026])
    year = parser.parse_args().year
    if year == 2026:
        subsequent()
    else:
        annual(year)
