"""Assign two stock hedge rules jointly under an empirical whole-book ES constraint."""

from argparse import ArgumentParser
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csc_matrix, eye, hstack

from china_band import outside
from china_portfolios.china_band_run import notices
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_reentry_run import KEY, minute
from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.horizon_band_china import bars_for_year, forecast, opening_history
from size_execution import account, compare, prepared_books
from split_policy import HERE
from style_calendar_bounds import simultaneous

GROUP = ["names", "adv_band", "cap_band"]
EPS_BP = 1e-9


def assign(daily, gains, *, objective=None, stress_gains=None, incumbent=None):
    """Solve the finite-path problem and independently validate the returned mask."""
    paths, names = gains.shape
    if (
        daily.shape != (paths,)
        or not np.isfinite(gains).all()
        or not np.isfinite(daily).all()
    ):
        raise ValueError("Gains and benchmark P&L must be finite on the same scenarios")
    risk = top_mean(-daily)[0]
    avg = gains.mean(axis=0) if objective is None else np.asarray(objective, float)
    if avg.shape != (names,) or not np.isfinite(avg).all():
        raise ValueError("One finite objective coefficient is required per stock")
    # The unrestricted auxiliary threshold is expressed relative to daily ES.
    matrix = bmat(
        [
            [csc_matrix(gains), np.ones((paths, 1)), eye(paths)],
            [
                csc_matrix((1, names)),
                np.ones((1, 1)),
                np.full((1, paths), 1 / (0.05 * paths)),
            ],
        ],
        format="csc",
    )
    constraint = LinearConstraint(
        matrix, np.r_[-daily - risk, -np.inf], np.r_[np.full(paths, np.inf), 0]
    )
    constraints = [constraint]
    if stress_gains is not None:
        if (
            stress_gains.ndim != 2
            or stress_gains.shape[1] != names
            or not np.isfinite(stress_gains).all()
        ):
            raise ValueError("Each stress needs one finite wealth gain per stock")
        padded = hstack(
            [csc_matrix(stress_gains), csc_matrix((len(stress_gains), paths + 1))],
            format="csc",
        )
        constraints.append(LinearConstraint(padded, 0, np.inf))
    bounds = Bounds(
        np.r_[np.zeros(names), -np.inf, np.zeros(paths)],
        np.r_[np.ones(names), np.full(paths + 1, np.inf)],
    )
    result = milp(
        np.r_[-avg, np.zeros(paths + 1)],
        integrality=np.r_[np.ones(names), np.zeros(paths + 1)],
        bounds=bounds,
        constraints=constraints,
        options={"node_limit": 128, "mip_rel_gap": 1e-4},
    )
    best = np.zeros(names, bool)
    best_gain = best_risk_change = 0.0
    masks = [np.ones(names, bool)]
    if incumbent is not None:
        if incumbent.dtype != bool or incumbent.shape != (names,):
            raise ValueError("Expected one boolean incumbent decision per stock")
        masks.append(incumbent)
    if result.x is not None and np.isfinite(result.x[:names]).all():
        raw = result.x[:names]
        if np.max(np.abs(raw - np.rint(raw))) <= 1e-6 and np.all(
            (np.rint(raw) >= 0) & (np.rint(raw) <= 1)
        ):
            masks.append(np.rint(raw).astype(bool))
    for mask in masks:
        payoff = gains @ mask
        gain = payoff.mean() if objective is None else avg @ mask
        excess = top_mean(-daily - payoff)[0] - risk
        stress_ok = stress_gains is None or (stress_gains @ mask >= -EPS_BP).all()
        if stress_ok and excess <= EPS_BP and gain > best_gain + EPS_BP:
            best, best_gain, best_risk_change = mask, gain, excess
    bound = getattr(result, "mip_dual_bound", None)
    upper = np.nan if bound is None else -bound
    if np.isfinite(upper) and upper < best_gain - 1e-6:
        raise ArithmeticError("Verified incumbent exceeds solver upper bound")
    return best, dict(
        solver_status=result.status,
        objective_upper_bp=upper,
        certificate_gap_bp=upper - best_gain,
        predicted_net_bp=best_gain if objective is None else (gains @ best).mean(),
        predicted_es_diff_bp=best_risk_change,
    )


def random_subset(entry, symbols, count):
    label = "|".join(str(entry[k]) for k in KEY)
    order = sorted(
        range(len(symbols)),
        key=lambda i: sha256(f"{label}|{symbols[i]}".encode()).digest(),
    )
    mask = np.zeros(len(symbols), bool)
    mask[order[:count]] = True
    return mask


def policy(mask, weights):
    def choose(k, horizon, spot, held, delta, cap, adv, cash):
        full = np.r_[delta, 0.0, 0.0] - held
        if k < horizon:
            eligible = ~mask | outside(delta, held[:-2], weights, 0.02)
            full[:-2] *= eligible
        return full

    return choose


def score_book(p, ex, taxes, mask, random, reference, *, extra_masks=None):
    n = len(p.members)
    masks = {"band02": np.ones(n, bool), "subset": mask, "random": random}
    if extra_masks:
        masks.update(extra_masks)
    setup = (p, CAPITAL, 1, np.zeros((2, n)), "lag_limits_long")
    kwargs = dict(execution=ex, sell_tax=taxes)
    daily = account(*setup, **kwargs)
    weights = np.full(n, 1 / n) if p.weights is None else p.weights
    rows = {}
    for name, selected in masks.items():
        result = account(*setup, **kwargs, joint_policy=policy(selected, weights))
        rows[name] = compare(daily, result)
    for field in (
        "daily_loss_bp",
        "alt_loss_bp",
        "net_gain_bp",
        "cost_saved_bp",
        "daily_fills",
        "alt_fills",
        "alt_rejected",
    ):
        np.testing.assert_allclose(
            rows["band02"][field], reference[field], rtol=0, atol=2e-8
        )
    return rows


def annual(year, *, fee_study=False):
    source = inputs(year)
    cash = CashDistributions.load()
    announced = notices(cash)
    with_reader = source | dict(minute_reader=minute)
    bars = bars_for_year(year)
    old = (
        pd.read_csv(DATA / f"china_band_windows_{year}.csv.gz")
        .query("method=='band02'")
        .set_index(KEY)
    )
    prior_forecasts = pd.read_csv(DATA / f"horizon_band_shenzhen_{year}.csv").set_index(
        KEY
    )
    coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz").query("year==@year")
    rows = []
    for e, cov, p in prepared_books(
        cash_inputs=True, fixed_signals=sorted(coverage.signal.unique()), **source
    ):
        key = tuple(e[k] for k in KEY)
        if key not in old.index:
            continue
        hist = opening_history(p, source["panels"], bars)
        diag, paths = forecast(
            p, hist, announced, stock_paths=True, with_savings=fee_study
        )
        prior = prior_forecasts.loc[key]
        for field in ("paths", "predicted_net_bp", "predicted_es_diff_bp"):
            np.testing.assert_allclose(
                diag[field], prior[field], equal_nan=True, rtol=1e-9, atol=2e-8
            )
        if paths is None:
            mask = np.zeros(len(p.members), bool)
            model = dict(
                solver_status=-1,
                objective_upper_bp=np.nan,
                certificate_gap_bp=np.nan,
                predicted_net_bp=0.0,
                predicted_es_diff_bp=0.0,
            )
        else:
            mask, model = assign(*paths[:2])
        random = random_subset(e, p.members, mask.sum())
        masks = {"subset": mask, "random": random, "band02": np.ones(len(mask), bool)}
        fee_models = {}
        if fee_study:
            from china_risk.china_stock_cost import assign_tail_order

            for label, solve in (
                ("fees_es", assign),
                ("fees_all_tails", assign_tail_order),
            ):
                if paths is None:
                    masks[label], fee_models[label] = mask, dict(model)
                else:
                    masks[label], fee_models[label] = solve(
                        *paths[:2], objective=paths[2].mean(axis=0)
                    )
        forecasts = {}
        for method, selected in masks.items():
            if paths is not None:
                w, g = paths[:2]
                increment = g @ selected
                direct = (
                    diag
                    if method == "band02"
                    else forecast(p, hist, announced, band_stocks=selected)
                )
                np.testing.assert_allclose(
                    [increment.mean(), top_mean(-w - increment)[0] - top_mean(-w)[0]],
                    [direct["predicted_net_bp"], direct["predicted_es_diff_bp"]],
                    atol=2e-8,
                    rtol=0,
                )
                forecasts[method] = {
                    k: direct[k]
                    for k in (
                        "predicted_net_bp",
                        "predicted_saved_bp",
                        "predicted_holding_bp",
                        "predicted_es_diff_bp",
                    )
                }
                if fee_study:
                    np.testing.assert_allclose(
                        (paths[2] @ selected).mean(),
                        direct["predicted_saved_bp"],
                        rtol=0,
                        atol=2e-8,
                    )
            elif not selected.any():
                forecasts[method] = dict(
                    predicted_net_bp=0.0,
                    predicted_saved_bp=0.0,
                    predicted_holding_bp=0.0,
                    predicted_es_diff_bp=0.0,
                )
            else:
                forecasts[method] = {}
        forecasts["subset"].update(model)
        for label, result in fee_models.items():
            forecasts[label].update(result)
        assert cash.reconcile(p)[0] == "complete"

        def evaluate(entry, covariance, path, scenes, ratio, ex, taxes):
            return score_book(
                path,
                ex,
                taxes,
                mask,
                random,
                old.loc[key],
                extra_masks={label: masks[label] for label in fee_models},
            )

        outcomes = intraday_window(
            e, cov, p, with_reader, last_trade=True, evaluator=evaluate
        )
        for method, outcome in outcomes.items():
            meta = dict(zip(KEY, key)) | dict(
                year=year,
                terminal=str(p.dates[-1].date()),
                method=method,
                paths=diag["paths"],
                reason=diag["reason"],
            )
            selected = masks[method]
            rows.append(
                meta
                | outcome
                | dict(selected_names=int(selected.sum()))
                | (
                    dict(different_from_net=int(np.count_nonzero(selected != mask)))
                    if fee_study
                    else {}
                )
                | forecasts[method]
            )
        if len(rows) % (30 * len(masks)) == 0:
            print(year, len(rows) // len(masks), "books", flush=True)
    count = 5 if fee_study else 3
    assert len(rows) == len(old) * count
    frame = pd.DataFrame(rows).sort_values(KEY + ["method"])
    prefix = "china_stock_cost" if fee_study else "china_stock_subset"
    if fee_study:
        published = (
            pd.read_csv(DATA / f"china_stock_subset_{year}.csv.gz")
            .set_index(KEY + ["method"])
            .sort_index()
        )
        check = frame.set_index(KEY + ["method"]).loc[published.index]
        for name in published.select_dtypes("number"):
            np.testing.assert_allclose(
                check[name], published[name], rtol=2e-10, atol=2e-8, equal_nan=True
            )
    frame.to_csv(
        DATA / f"{prefix}_{year}.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )


def summary():
    c = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    w = pd.concat(
        [pd.read_csv(DATA / f"china_stock_subset_{y}.csv.gz") for y in (2024, 2025)]
    )
    rows = []
    for period, sample in (
        ("pooled", w),
        ("2024", w[w.year == 2024]),
        ("2025", w[w.year == 2025]),
    ):
        for key, g in sample.groupby(GROUP + ["method"]):
            daily, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            rows.append(
                dict(zip(GROUP + ["method"], key))
                | dict(
                    period=period,
                    windows=len(g),
                    forecast_books=int(g.reason.eq("forecast").sum()),
                    mean_names=g.selected_names.mean(),
                    solver_certified=int(g.certificate_gap_bp.le(1e-6).sum()),
                    mean_predicted_gain_bp=g.predicted_net_bp.mean(),
                    mean_predicted_saving_bp=g.predicted_saved_bp.mean(),
                    mean_predicted_holding_bp=g.predicted_holding_bp.mean(),
                    mean_predicted_es_delta_bp=g.predicted_es_diff_bp.mean(),
                    net_gain_bp=g.net_gain_bp.mean(),
                    cost_saved_bp=g.cost_saved_bp.mean(),
                    holding_gain_bp=-g.D_bp.mean(),
                    fills_saved=(g.daily_fills - g.alt_fills).mean(),
                    daily_es_bp=daily,
                    candidate_es_bp=alt,
                    es_change_bp=alt - daily,
                )
            )
    pd.DataFrame(rows).to_csv(
        DATA / "china_stock_subset_summary.csv", index=False, float_format="%.12g"
    )
    alt = w[w.method == "subset"]
    bounds = pd.concat(
        [
            simultaneous(
                alt,
                c,
                block,
                group_columns=GROUP,
                require_joint_coverage=True,
                strata_column="year",
            )
            for block in (3, 6)
        ]
    )
    bounds.to_csv(
        DATA / "china_stock_subset_bounds.csv", index=False, float_format="%.12g"
    )
    print(bounds.groupby("block")[["point_pass", "joint_pass"]].sum().to_string())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["2024", "2025", "summary"])
    arg = parser.parse_args().action
    summary() if arg == "summary" else annual(int(arg))
