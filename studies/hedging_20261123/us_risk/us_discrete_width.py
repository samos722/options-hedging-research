"""Evaluate fee-minimizing center-reset bandwidths for an explicitly daily clock."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd
from delta_bands import DATA
from portfolio_methods.discrete_renewal import GRID, widths
from us_band import decide
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_risk.us_renewal import MULTIPLES, YEARS, RenewalPolicy, cost_inputs, source, summary_row
from us_tail_fee import StockExecutionMarket

METHODS = ("daily", "band02", "grid_one", "grid_four", "grid_quarter")
TAGS = tuple(MULTIPLES)


def save(tag, x):
    x.to_csv(DATA / f"us_discrete_{tag}.csv", index=False, float_format="%.13g")
    return x


def read(tag):
    return pd.read_csv(DATA / f"us_discrete_{tag}.csv")


class DiscretePolicy:
    def __init__(self, gamma):
        self.gamma = np.asarray(gamma, float)
        self.cache = {}
        self.features = []

    def order(self, m, k, account, info, scene, budget, ref, daily, *, tag):
        if k not in self.cache:
            inputs, valid = cost_inputs(m, k, info, self.gamma)
            w, choices, anchor, n_anchor = widths(
                *inputs, valid, tuple(MULTIPLES.values())
            )
            for j, label in enumerate(TAGS):
                ok = np.isfinite(w[j])
                self.features.append(
                    dict(
                        date=m.dates[k].date().isoformat(),
                        tag=label,
                        anchor=anchor,
                        n_anchor=n_anchor,
                        n_valid=ok.sum(),
                        n_widest=(choices[j] == len(GRID) - 1).sum(),
                        n_daily=(choices[j] == 0).sum(),
                        median_width=np.median(w[j, ok]) if ok.any() else np.nan,
                    )
                )
            self.cache[k] = np.nan_to_num(w, nan=0.0)
        return decide(
            m,
            k,
            account,
            info,
            scene,
            budget,
            ref,
            daily,
            width=self.cache[k][TAGS.index(tag)],
        )


def book(z, qty):
    from us_fixed_book import endpoint_valuations

    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    discrete = DiscretePolicy(z.gamma)
    continuous = RenewalPolicy(z.gamma)
    rules = {f"grid_{tag}": partial(discrete.order, tag=tag) for tag in TAGS}
    rules.update(
        band02=partial(decide, width=0.02),
        renew_four=partial(continuous.order, tag="four", uniform=False),
    )
    w, j, orders = replay(
        m,
        "preclose",
        fallback=True,
        debug=True,
        method_budgets=dict.fromkeys(["daily", *rules], 0),
        session_rules=rules,
    )
    w = w.merge(risks(m, j, orders), on="method", validate="one_to_one")
    w["both_ask_shift_bp"] = (
        endpoint_valuations(m, w)
        .query("convention=='both_ask'")
        .common_shift_bp.iloc[0]
    )
    return w, pd.DataFrame(discrete.features)


def run(year):
    w, f = [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("use audited local sources only"),
    ):
        for meta, z, qty in source(year):
            if meta["status"] != "complete":
                continue
            windows, features = book(z, qty)
            info = dict(
                year=year,
                start=meta["start"],
                terminal=meta["terminal"],
                names=meta["names"],
            )
            w.append(windows.assign(**info))
            f.append(features.assign(**info))
    w = save(f"{year}_windows", pd.concat(w))
    save(f"{year}_widths", pd.concat(f))
    print(year, w.groupby("names").start.nunique().to_dict())


def train():
    w = read("2013_windows")
    scores = {m: summary_row(w[w.method.eq(m)]) for m in METHODS}
    r = []
    for budget in (0, 1, 5):
        ok = [
            m
            for m, s in scores.items()
            if max(s["es_mid_bp"], s["es_ask_bp"]) <= budget + 1e-8
        ]
        best = max(ok, key=lambda m: round(scores[m]["net_gain_bp"], 10))
        for m, s in scores.items():
            r.append(
                dict(
                    allowance=budget, method=m, chosen=m == best, feasible=m in ok, **s
                )
            )
    return save("selection", pd.DataFrame(r))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["replay", "train"])
    ap.add_argument("year", nargs="?", type=int, choices=YEARS)
    args = ap.parse_args()
    if args.action == "train":
        print(
            train()
            .query("chosen")[
                ["allowance", "method", "net_gain_bp", "es_mid_bp", "es_ask_bp"]
            ]
            .to_string(index=False)
        )
    elif args.year is None:
        ap.error("replay requires a year")
    else:
        run(args.year)
