"""Choose a hedging rule on completed books and evaluate later books under the same ten-day budget."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import pandas as pd
from portfolio_methods.paired_tv import PairedBudget
from us_bands.us_directional_bands import METHODS


def load_exports(paths):
    frames = []
    for folder in paths:
        folder = Path(folder)
        meta = json.loads((folder / "run.json").read_text())
        if not meta.get("directional_bands") or meta["dates"] != 11:
            raise ValueError(
                f"{folder}: supply a ten-session --directional-bands export"
            )
        f = pd.read_csv(
            folder / "option_valuations.csv", parse_dates=["start", "terminal"]
        )
        f = f[f.convention.isin(["mid", "both_ask"])].copy()
        if (
            len(f) != 2 * len(METHODS)
            or f[["convention", "method"]].duplicated().any()
            or set(f.method) != set(METHODS)
            or f.start.nunique() != 1
            or f.terminal.nunique() != 1
            or (f.terminal <= f.start).any()
        ):
            raise ValueError(
                f"{folder}: inconsistent date, method or valuation coverage"
            )
        for _, g in f.groupby("convention"):
            if g.daily_loss_bp.nunique() != 1 or set(g.method) != set(METHODS):
                raise ValueError(
                    f"{folder}: mismatched benchmark or candidate population"
                )
        if not np.allclose(
            f.daily_loss_bp - f.alt_loss_bp, f.net_gain_bp, rtol=0, atol=2e-7
        ):
            raise ValueError(f"{folder}: paired accounting does not reconcile")
        base = f[f.method.eq("daily")]
        if not np.allclose(base.net_gain_bp, 0, rtol=0, atol=2e-7):
            raise ValueError(f"{folder}: daily control must reproduce its own account")
        wide = f.pivot(index="method", columns="convention", values="net_gain_bp")
        if not np.allclose(wide.mid, wide.both_ask, rtol=0, atol=2e-7):
            raise ValueError(
                f"{folder}: common option marks must cancel in paired net gains"
            )
        frames.append(
            f.assign(
                names=meta["names"],
                fee_schedule=json.dumps(meta["equity_costs"], sort_keys=True),
            )
        )
    table = pd.concat(frames, ignore_index=True)
    if table.duplicated(["names", "start", "method", "convention"]).any():
        raise ValueError(
            "one book per size and start is needed for equal calendar weights; evaluate distinct series separately"
        )
    return table


def score(g, method, radius):
    by_quote = {}
    for quote in ("mid", "both_ask"):
        v = g[g.method.eq(method) & g.convention.eq(quote)].sort_values("start")
        m = PairedBudget(v.daily_loss_bp.to_numpy(), v.alt_loss_bp.to_numpy())
        by_quote[quote] = m.worst_es(radius).value
        if quote == "mid":
            mean = m.worst_mean(radius).value
            nominal = m.gain.mean()
    return dict(
        method=method,
        observed_mean_gain_bp=nominal,
        worst_mean_gain_bp=mean,
        worst_es_mid_bp=by_quote["mid"],
        worst_es_both_ask_bp=by_quote["both_ask"],
    )


def evaluate(table, through, radius, allowance):
    cutoff = pd.Timestamp(through)
    if (
        pd.isna(cutoff)
        or not 0 <= radius <= 1
        or not np.isfinite(allowance)
        or allowance < 0
    ):
        raise ValueError(
            "supply a valid cutoff, radius in [0,1], and nonnegative finite ES allowance"
        )
    reports = []
    for names, w in table.groupby("names"):
        train = w[w.terminal <= cutoff]
        test = w[w.start > cutoff]
        skipped = w[(w.start <= cutoff) & (w.terminal > cutoff)]
        info = dict(
            names=int(names),
            train_windows=train.start.nunique(),
            test_windows=test.start.nunique(),
            straddling_windows=skipped.start.nunique(),
            fee_schedules=w.fee_schedule.nunique(),
            probability_radius=radius,
            es_allowance_bp=allowance,
            training_through=str(cutoff.date()),
        )
        if train.empty:
            reports.append(
                info | dict(status="no completed training dates for this size")
            )
            continue
        metrics = [score(train, m, radius) for m in METHODS]
        feasible = [
            m
            for m in metrics
            if max(m["worst_es_mid_bp"], m["worst_es_both_ask_bp"]) <= allowance + 1e-8
        ]
        optimum = max(m["worst_mean_gain_bp"] for m in feasible)
        winner = next(m for m in feasible if m["worst_mean_gain_bp"] >= optimum - 1e-8)
        method = winner["method"]
        evaluation = score(test, method, radius) if len(test) else None
        reports.append(
            info
            | dict(
                status="evaluated" if evaluation else "awaiting later windows",
                selected=method,
                training=metrics,
                holdout=evaluation,
            )
        )
    return reports


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument(
        "--train-through",
        required=True,
        help="last eligible training-close date (YYYY-MM-DD)",
    )
    parser.add_argument("--radius", type=float, default=0.01)
    parser.add_argument("--allowance-bp", type=float, default=0.0)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                load_exports(args.exports),
                args.train_through,
                args.radius,
                args.allowance_bp,
            ),
            indent=2,
            allow_nan=False,
        )
    )
