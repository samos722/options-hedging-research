"""Certify the empirical ES sign over a continuous index-volatility loading."""

from functools import lru_cache

import numpy as np
import pandas as pd

from china_market_data.china_index_iv_mark import PREFIX, liability_book
from portfolio_methods.common_mark_bounds import upper
from delta_bands import DATA
from size_execution import call_price

TOL = 1e-9


def classify(b, a, shifts, left, right):
    s0, s1 = shifts(left), shifts(right)
    lo, hi = np.minimum(s0, s1), np.maximum(s0, s1)
    # Positive call vega makes this box valid for every loading in the interval.
    bottom = -upper(a, b, lo, hi)[0]
    top = upper(b, a, lo, hi)[0]
    for k in (left, (left + right) / 2, right):
        change = np.max(a + shifts(k)) - np.max(b + shifts(k))
        assert bottom - TOL <= change <= top + TOL
    if bottom > TOL:
        sign = "more_loss"
    elif top < -TOL:
        sign = "less_loss"
    elif abs(bottom) <= TOL and abs(top) <= TOL:
        sign = "equal"
    elif right - left <= 0.0001:
        sign = "boundary"
    else:
        mid = (left + right) / 2
        yield from classify(b, a, shifts, left, mid)
        yield from classify(b, a, shifts, mid, right)
        return
    yield dict(left=left, right=right, sign=sign, es_lower_bp=bottom, es_upper_bp=top)


def run():
    ledger = pd.read_csv(DATA / f"{PREFIX}_windows.csv").query("signal<'2026-11'")
    dates = sorted(ledger.signal.unique())
    assert len(dates) == 12 and ledger.status.eq("covered").all()
    loaded = [liability_book(d) for d in dates]
    spot = np.stack([s for _, _, _, s, _ in loaded])
    n = spot.shape[1]
    sigma = np.stack([p.sigma[:n] for _, p, _, _, _ in loaded])
    assert all(
        np.all(p.strike == 1) and p.expiry_days - age == 20
        for _, p, _, _, age in loaded
    )
    initial = call_price(spot, sigma, 20).mean(axis=1)
    out = []
    for quote, g in ledger.groupby("quote"):
        observed = g[g.method == "fees_es"].set_index("signal").loc[dates]
        ratio = observed.iv_ratio.to_numpy()[:, None]

        @lru_cache(maxsize=None)
        def shifts(k):
            return 1e4 * (call_price(spot, sigma * ratio**k, 20).mean(axis=1) - initial)

        np.testing.assert_allclose(
            shifts(1), observed.liability_shift_bp, rtol=0, atol=1e-8
        )
        for method, part in g.groupby("method"):
            part = part.set_index("signal").loc[dates]
            b = part.old_daily_loss_bp.to_numpy()
            a = part.old_alt_loss_bp.to_numpy()
            intervals = list(classify(b, a, shifts, 0.0, 1.0))
            merged = []
            for item in intervals:
                if (
                    merged
                    and merged[-1]["sign"] == item["sign"]
                    and item["sign"] != "boundary"
                ):
                    r = merged[-1]
                    assert r["right"] == item["left"]
                    r.update(
                        right=item["right"],
                        es_lower_bp=min(r["es_lower_bp"], item["es_lower_bp"]),
                        es_upper_bp=max(r["es_upper_bp"], item["es_upper_bp"]),
                    )
                else:
                    merged.append(item)
            out.extend(dict(quote=quote, method=method, **r) for r in merged)
    result = pd.DataFrame(out)
    result.to_csv(DATA / f"{PREFIX}_loading.csv", index=False, float_format="%.15g")
    print(result.to_string(index=False))


if __name__ == "__main__":
    run()
