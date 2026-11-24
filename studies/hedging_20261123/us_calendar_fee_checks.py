"""Use independent cash ledgers and discrete ES ranks to check customer repricing and missing tails."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from us_calendar_fee import customer
from us_calendar_fee_summary import fee_segments
from us_fixed_book_checks import write_example
from us_risk.us_missing_tail import envelope


def test_custom():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "example"
        write_example(folder, 75)
        file = folder / "book.json"
        config = json.loads(file.read_text())
        signs = set()
        for opening in (-1e6, 0.0, 1e6):
            config["opening_cash_usd"] = opening
            file.write_text(json.dumps(config))
            v = customer(folder, 0.0037, 0.213).iloc[0]
            signs.add(np.sign(v.daily_min_zero_fee_debt_pct))
            np.testing.assert_allclose(
                v.net_gain_bp, v.holding_bp + v.cost_saved_bp, rtol=0, atol=2e-7
            )
        assert {-1.0, 1.0}.issubset(signs)


def test_missing():
    # Both accounts attain each reported upper/lower bound inside envelope().
    # Enumerate alternative hidden absolute losses and paired signs without using its formula.
    from itertools import product

    b = np.array([-1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 9.0, 10.0])
    a = np.array([-2.0, 0.0, 3.0, 3.0, 7.0, 5.0, 11.0, 8.0])
    for missing, h in [(0, 2.0), (1, 1.8), (2, 2.0), (2, 1.6), (3, 1.6)]:
        M = 1.0
        hi, _ = envelope(b, a, missing, M, h)
        neglo, _ = envelope(a, b, missing, M, h)
        weights = np.clip(h - np.arange(len(a) + missing), 0, 1) / h
        for xb in product((-3.0, 4.0, 10.0, 12.0), repeat=missing):
            for d in product((-1.0, 0.0, 1.0), repeat=missing):
                ba = np.sort(np.r_[b, xb])[::-1]
                aa = np.sort(np.r_[a, np.array(xb) + d])[::-1]
                diff = (aa - ba) @ weights
                assert -neglo - 1e-9 <= diff <= hi + 1e-9
        if missing >= h:
            assert hi >= M - 1e-9 and neglo >= M - 1e-9


def test_interior():
    # Independent direct rank calculation at off-grid commission levels checks strict/closed intervals.
    sample = pd.read_csv(DATA / "us_calendar_fee_2013.csv.gz")
    frame = sample[sample.per_share.eq(0.005)]
    intervals = fee_segments(frame)
    for v in np.r_[np.linspace(0, 0.35, 143), 0.17964, 0.17970]:
        k = min(int(v * 200), 69)
        f = (v - k / 200) * 200
        left = frame[frame.minimum.eq(k / 200)].sort_values("signal")
        right = frame[frame.minimum.eq((k + 1) / 200)].sort_values("signal")
        li = left[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T
        ri = right[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T
        losses = li + (ri - li) * f
        gains = (losses[0] - losses[1]).mean()
        marks = [top_mean(losses), top_mean(losses + left.shift_bp.to_numpy())]
        by_rank = gains > 1e-10 and all(es[1] - es[0] <= 1e-10 for es in marks)
        inside = any(
            (v > p["lower"] or (p["lower_included"] and v == p["lower"]))
            and (v < p["upper"] or (p["upper_included"] and v == p["upper"]))
            for p in intervals
        )
        assert by_rank == inside


if __name__ == "__main__":
    test_custom()
    test_missing()
    test_interior()
    print(
        "Verified customer commissions, signed cash, missing-tail witnesses and off-grid fee intervals."
    )
