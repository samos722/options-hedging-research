"""Value an overnight mark error on executable relative stock and fund inventories in Shenzhen."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256

import numpy as np
import pandas as pd

from china_industry_source import known_codes
from china_reentry import BP, EPS, Selector, fill, run_book
from china_reentry_run import annual
from provider_audit import OUT
from split_policy import HERE
from us_structural import stress_returns

PARAMETERS = {
    "reachable": (0, 0.0),
    "market_guard": (1, 1 / 121),
    "industry_guard": (2, 1 / 121),
    "structural": (3, 1 / 121),
    "six_stresses": (3, 6 / 126),
}
RULES = ("mean_es", *PARAMETERS)


def mark_floor(forecast, order, spot, shocks):
    # A mark error applies to shares actually carried. Only assets whose tickets
    # differ can enter. Keep buy and sell restrictions synchronized on each date.
    diff = order != forecast.first_order
    if not diff.any() or not len(shocks):
        return 0.0
    h = forecast.hist
    qty = fill(order[diff], h.first_buy[:, diff], h.first_sell[:, diff])
    gap = np.unique(qty - forecast.r1[:, diff], axis=0)
    nominal = gap * forecast.units[diff] * spot[diff]
    return min(0.0, float((nominal @ shocks[:, diff].T).min()))


class HoldingGuard(Selector):
    def __init__(self, *args, shocks, families):
        super().__init__(*args)
        family, self.epsilon = PARAMETERS.get(self.rule, (0, 0.0))
        self.shocks = shocks[families <= family]

    def qualify(self, projection, orders, cash, spot, row):
        if self.rule == "mean_es":
            return super().qualify(projection, orders, cash, spot, row)
        mean, any_pass, reach, worst, local_worst, global_mean = projection.metrics(
            orders, cash, return_means=True
        )
        strict = any_pass & reach & (worst >= -EPS)
        passed = any_pass & reach
        margin = np.minimum(mean, global_mean)
        if self.epsilon:
            for i in np.flatnonzero(passed):
                margin[i] += self.epsilon * mark_floor(projection, orders[i], spot, self.shocks)
            passed &= margin > EPS
        row["stress_pass"] = int(passed.sum())
        if passed.any():
            best = np.flatnonzero(passed & (mean >= mean[passed].max() - EPS))[0]
            row["selected_margin_bp"] = float(margin[best] * BP)
        return mean, any_pass, reach, worst, local_worst, strict, passed


def run(entry, cov, path, source, announcements, scenes, ratio, ex, taxes, check_future=False):
    vintage, codes = known_codes(entry["signal"], path.members)
    labels = np.asarray(codes, dtype=int)
    shocks, families = stress_returns(path.history_returns, labels)
    make_selector = partial(HoldingGuard, shocks=shocks, families=families)
    w, j = run_book(entry, cov, path, source, announcements, scenes, ratio, ex, taxes,
                    check_future=check_future, rules=RULES, selector_factory=make_selector)
    for row in w:
        row.update(industry_vintage=vintage, classified_names=int((labels >= 0).sum()),
                   verified_groups=len(set(labels[labels >= 0])))
    return w, j


def score(year, limit=None):
    key = sha256()
    for name in ("china_structural.py", "china_industry_sources.csv", "china_industry_source.py",
                 "china_structural_protocol.md","china_reentry.py", "us_structural.py",
                 "china_reentry_run.py", "china_preclose_pilot.py", "size_execution.py",
                 "china_transfer_lots.py", "china_preclose_data.py","china_historical.py"):
        key.update((HERE/name).read_bytes())
    folder = OUT / "china_structural" / key.hexdigest()[:20]
    w, d = annual(year, limit, book_runner=run, checkpoint_dir=folder,
                  prefix="china_structural", method_count=1 + len(RULES))
    # Independently match the unmodified original policy and both account endpoints.
    keys = ["signal", "names", "adv_band", "cap_band", "method"]
    prior = pd.read_csv(HERE / f"china_reentry_windows_{year}.csv.gz").set_index(keys)
    common = w[w.method.isin(["daily", "mean_es"])].set_index(keys)
    for col in ("net_gain_bp", "cost_saved_bp", "D_bp", "daily_loss_bp", "alt_loss_bp", "alt_fills"):
        np.testing.assert_allclose(common[col], prior.loc[common.index, col], rtol=0, atol=1e-8)
    return w, d


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=(2024, 2025))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    score(args.year, args.limit)
