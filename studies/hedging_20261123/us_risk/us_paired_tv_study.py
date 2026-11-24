"""Select a whole ten-session stock policy under a common probability budget and transfer it."""

from argparse import ArgumentParser
import numpy as np
import pandas as pd
from portfolio_methods.paired_tv import PairedBudget
from us_bands.us_directional_bands import METHODS, read, save

RADII = (0.0, 0.01, 0.025, 0.05)
ALLOWANCES = (0.0, 1.0, 5.0)
PERIODS = {
    "early": (2014, 2015),
    "late": (2019, 2021, 2023, 2025),
    "2017": (2017,),
    "2018": (2018,),
}


def evaluate(w, period, with_failures=False):
    rows, witnesses, failures = [], [], []
    for (n, method), g in w.groupby(["names", "method"], sort=False):
        g = g.sort_values("start")
        for quote in ("mid", "ask"):
            shift = g.both_ask_shift_bp if quote == "ask" else 0.0
            experiment = PairedBudget(
                (-g.daily_pnl_bp + shift).to_numpy(), (-g.alt_pnl_bp + shift).to_numpy()
            )
            key = dict(period=period, names=n, method=method, quote=quote)
            caps = []
            for rho in RADII:
                mean, es = experiment.worst_mean(rho), experiment.worst_es(rho)
                caps.append(es.value)
                rows.append(
                    key
                    | dict(
                        radius=rho,
                        windows=len(g),
                        nominal_gain_bp=experiment.gain.mean(),
                        nominal_es_change_bp=experiment.es_gap(experiment.p0),
                        worst_gain_bp=mean.value,
                        worst_es_change_bp=es.value,
                    )
                )
                if with_failures and rho == 0.01 and method != "daily":
                    for metric, sol in (("mean", mean), ("es", es)):
                        for i in np.flatnonzero(
                            abs(sol.weights - experiment.p0) > 1e-8
                        ):
                            witnesses.append(
                                key
                                | dict(
                                    radius=rho,
                                    metric=metric,
                                    start=g.iloc[i].start,
                                    spy_ten_day_pct=g.iloc[i].spy_ten_day_pct,
                                    weight_before=experiment.p0[i],
                                    weight_after=sol.weights[i],
                                    net_gain_bp=experiment.gain[i],
                                    reference_loss_bp=experiment.b[i],
                                    candidate_loss_bp=experiment.a[i],
                                )
                            )
            if with_failures and method != "daily":
                mean = experiment.failure_radius(measure="mean")
                upper = next((rho for rho, cap in zip(RADII, caps) if cap >= 1e-5), 1.0)
                risk = experiment.failure_radius(measure="es", upper=upper)
                failures.append(
                    key
                    | dict(
                        mean_break_even_tv=mean.value,
                        es_excess_tv=risk.value,
                        es_at_witness_bp=experiment.es_gap(risk.weights)
                        if np.isfinite(risk.value)
                        else np.nan,
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(witnesses), pd.DataFrame(failures)


def train():
    s, _, _ = evaluate(read("2013_windows"), "train")
    rank = s.groupby(["radius", "method"], sort=False).agg(
        gain=("worst_gain_bp", "min"), es=("worst_es_change_bp", "max")
    )
    rows = []
    for rho in RADII:
        g = rank.loc[rho]
        for allowance in ALLOWANCES:
            feasible = [m for m in METHODS if g.loc[m, "es"] <= allowance + 1e-8]
            best = max(g.loc[m, "gain"] for m in feasible)
            selected = next(m for m in feasible if g.loc[m, "gain"] >= best - 1e-8)
            rows.extend(
                dict(
                    radius=rho,
                    allowance_bp=allowance,
                    method=m,
                    worst_net_bp=g.loc[m, "gain"],
                    worst_es_change_bp=g.loc[m, "es"],
                    feasible=m in feasible,
                    chosen=m == selected,
                )
                for m in METHODS
            )
    save("train_bounds", s)
    return save("selection", pd.DataFrame(rows))


def summarize():
    out, wit, failed = [], [], []
    for period, years in PERIODS.items():
        sample = pd.concat([read(f"{y}_windows") for y in years])
        sets = [(period, sample)]
        if period == "late":
            calendar = sample.query("method=='daily'").groupby("start").names.nunique()
            sets.append(
                (
                    "late_common",
                    sample[sample.start.isin(calendar[calendar.eq(2)].index)],
                )
            )
        for label, books in sets:
            a, b, c = evaluate(
                books, label, with_failures=label in ("early", "late", "late_common")
            )
            out.append(a)
            if len(b):
                wit.append(b)
            if len(c):
                failed.append(c)
    save("bounds", pd.concat(out))
    save("witnesses", pd.concat(wit))
    save("failure_radii", pd.concat(failed))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=["train", "summarize"])
    if p.parse_args().action == "train":
        print(
            train()
            .query("chosen")[
                [
                    "radius",
                    "allowance_bp",
                    "method",
                    "worst_net_bp",
                    "worst_es_change_bp",
                ]
            ]
            .to_string(index=False)
        )
    else:
        summarize()
