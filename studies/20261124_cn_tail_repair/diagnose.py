"""Why the original candidates lost: fixed-tail cash attribution and re-sorting."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from hybrid_ledger import (
    HERE,
    GROUPS,
    N,
    PREV,
    CONTROL,
    load,
    prepare,
    stock_run,
    cached,
    fund_inputs,
    fund,
    fund_path,
)

CASES = [("r100", 2014, "ETF159915_every15_weekend", 1), ("C03", 2017, "buy04sell10", 2)]
PARTS = [
    "under_down",
    "under_up",
    "over_down",
    "over_up",
    "stock_funding",
    "stock_saved",
    "etf_move",
    "etf_funding",
    "etf_saved",
]


def main():
    set_num_threads(6)
    p = load()
    df = fund("159915")
    summary = []
    starts = []
    periods = []
    annual = pd.read_csv(PREV / "annual.csv").set_index(["group", "year", "rule"])
    for g, y, rule, ix in CASES:
        months = [m for m in p.starts if m // 100 == y]
        base = []
        cand = []
        for m in months:
            from types import SimpleNamespace

            z = SimpleNamespace(m=m)
            base.append(cached(z, "books_final", g, "daily")[:, 0])
            cand.append(cached(z, "etf_verified" if ix == 1 else "books_final", g, rule)[:, 0])
        base = np.array(base)
        cand = np.array(cand)
        k = base.size // 20
        ids = np.argsort(cand.ravel(), kind="stable")[:k]
        did = np.argsort(base.ravel(), kind="stable")[:k]
        den = GROUPS[g] * N / 10000
        sums = np.zeros(len(PARTS))
        market = {}
        for j, m in enumerate(months):
            z = prepare(p, m)
            cash, plans, trace = stock_run(z, CONTROL, True)
            bk = z.books[g]
            T = z.dt - z.start + 1
            slow = cash[bk, ix].sum(axis=1)
            daily = cash[bk, 0].sum(axis=1)
            np.testing.assert_allclose(base[j], daily[:, 0], atol=0.003)
            np.testing.assert_allclose(
                slow, cached(z, "books_final", g, ["daily", "every15", "buy04sell10"][ix]), atol=0.003
            )
            tix = ids[ids // 500 == j] % 500
            dix = did[did // 500 == j] % 500
            starts.append(
                dict(
                    group=g,
                    year=y,
                    cohort=m,
                    strategy_tail=len(tix),
                    daily_tail=len(dix),
                    paired_loss_bp_contribution=(cand[j, tix] - base[j, tix]).sum() / k / den,
                )
            )
            if len(tix) == 0:
                continue
            h = np.bincount(bk[tix].ravel(), minlength=len(z.valid))
            lag = np.pad(trace[:, ix, :-1, 0] - trace[:, 0, :-1, 0], ((0, 0), (1, 0)))
            prev = pd.DataFrame(z.close.T).ffill().shift().to_numpy().T
            move = np.nan_to_num(z.close - prev)
            pnl = lag * move * N
            comps = np.column_stack(
                [
                    h @ np.where((lag < 0) == under, np.where((move < 0) == down, pnl, 0.0), 0.0)
                    for under, down in [(True, True), (True, False), (False, True), (False, False)]
                ]
                + [
                    h @ np.where(np.isfinite(z.close), -lag * np.nan_to_num(prev) * N * 0.02 / 252, 0.0),
                    h @ (trace[:, 0, :, 1] - trace[:, ix, :, 1]),
                ]
            )
            additions = np.zeros((len(z.ii), 3))
            if ix == 1:
                beta, tape = fund_inputs(z, df)
                target = beta[:, None] * (plans[:, 0, :T] - plans[:, ix, :T]) * N
                for b in tix:
                    detail = np.zeros((T, 3))
                    v = fund_path(target[bk[b]].sum(axis=0), tape, 1.0, 1, detail)
                    np.testing.assert_allclose(slow[b, 0] + v[0], cand[j, b], atol=0.003)
                    additions[:T] += detail
                additions[:, 2] *= -1
            combined = np.column_stack([comps, additions])
            np.testing.assert_allclose(combined.sum(), (cand[j, tix] - base[j, tix]).sum(), atol=0.1)
            sums += combined.sum(axis=0)
            for date, values in zip(p.dates[z.ii].to_period("M").astype(str), combined):
                market[date] = market.get(date, np.zeros(len(PARTS))) + values
        selection = (base.ravel()[ids].mean() - base.ravel()[did].mean()) / den
        v = dict(zip(PARTS, sums / k / den))
        raw = (cand.ravel()[ids].mean() - base.ravel()[did].mean()) / den
        assert abs(raw - selection - sum(v.values())) < 1e-6
        assert abs(raw - annual.loc[(g, y, rule), "tail_gain_bp"]) < 1e-6
        summary.append(
            dict(
                group=g,
                year=y,
                rule=rule,
                books=base.size,
                tail_books=k,
                shared=len(set(ids) & set(did)),
                mean_bp=(cand - base).mean() / den,
                tail_bp=raw,
                selection_bp=selection,
                paired_bp=sum(v.values()),
                **v,
            )
        )
        for date, values in sorted(market.items()):
            periods.append(
                dict(
                    group=g,
                    year=y,
                    calendar_month=date,
                    paired_bp=values.sum() / k / den,
                    **dict(zip(PARTS, values / k / den)),
                )
            )
    for name, rows in [("old_tail", summary), ("old_tail_cohorts", starts), ("old_tail_calendar", periods)]:
        pd.DataFrame(rows).to_csv(
            HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.9f"
        )
    print(pd.DataFrame(summary).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
