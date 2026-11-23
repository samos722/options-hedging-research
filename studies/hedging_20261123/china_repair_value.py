"""Value unpaid repair tickets and the additional market exposure of residual Shenzhen inventory."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256

import numpy as np
import pandas as pd

from china_reentry_run import annual, KEY
from china_reset import Selector, projected, run
from conditional_tail_policy import top_mean
from provider_audit import OUT
from split_policy import HERE

METHODS = ("repair_fee", "repair_reserve")


def mark_reserve(gap, units, prices, returns):
    value = gap * units * prices
    support = returns[np.isfinite(returns).all(axis=1)]
    if not len(support):
        raise ValueError("no joint historical moves to price the remaining inventory")
    return np.maximum(0.0, -np.min(value @ support.T, axis=-1))


class ValueSelector(Selector):
    require_rejoin = False

    @property
    def cache_group(self):
        return self.method

    def metrics(self, inputs):
        proj, *_, path = inputs
        wealth, reachable, rate, average, worst, gap = projected(
            *inputs, repair_detail=True, include_gap=True
        )
        unpaid = proj.fee(-gap, proj.p2, proj.k + 1, proj.tax2, slice(None)).sum(axis=2)
        reserve = (
            mark_reserve(gap, proj.units, proj.p2, path.history_returns)
            if self.method == "repair_reserve"
            else 0.0
        )
        wealth -= unpaid
        mean = (wealth - proj.ref_wealth).mean(axis=1)
        es = top_mean(-wealth + reserve) - top_mean(-proj.ref_wealth)[0]
        return mean, es, reachable, rate, average, worst


def score(year):
    digest = sha256()
    for name in (
        "china_repair_value_protocol.md",
        "china_repair_value.py",
        "china_reset.py",
        "china_reentry.py",
        "china_preclose_pilot.py",
        "china_reentry_run.py",
        "size_execution.py",
    ):
        digest.update((HERE / name).read_bytes())
    runner = partial(run, methods=METHODS, selector=ValueSelector)
    w, j = annual(
        year,
        None,
        book_runner=runner,
        checkpoint_dir=OUT / "china_repair_value" / digest.hexdigest()[:20],
        prefix="china_repair_value",
        method_count=len(METHODS) + 1,
    )
    base = (
        pd.read_csv(HERE / f"china_reset_windows_{year}.csv.gz")
        .query("method=='daily'")
        .set_index(KEY)
    )
    daily = w[w.method.eq("daily")].set_index(KEY)
    np.testing.assert_allclose(
        daily.alt_loss_bp, base.loc[daily.index, "alt_loss_bp"], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        w.net_gain_bp, w.cost_saved_bp - w.D_bp, atol=1e-8, rtol=0
    )
    assert j[j.gate.eq("pass")].excess_bp.le(1e-7).all()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=(2024, 2025))
    score(parser.parse_args().year)
