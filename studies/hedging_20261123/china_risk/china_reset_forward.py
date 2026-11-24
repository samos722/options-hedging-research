"""Hold the January 2026 Shenzhen portfolio continuously and change only the reset depth."""

from functools import partial

import numpy as np
import pandas as pd

from china_portfolios.china_band_forward import KEY, evaluate, load, original, reader, segments
from china_preclose_pilot import intraday_window
from china_reset import DEPTH, Mechanical
from delta_bands import DATA


def run():
    earlier = pd.read_csv(DATA / "china_band_forward_tape.csv.gz").set_index(
        KEY + ["horizon", "method", "k"]
    )
    out = []

    def factory(rule, ref, scenes, ex, weights):
        return Mechanical(rule, ex, weights)

    for n, adv, size in earlier.index.droplevel(["horizon", "method", "k"]).unique():
        for t in (10, 20):
            e, c, p, src = (
                original(adv, size, n, carry_halts=True)
                if t == 10
                else load(adv, size, n)
            )
            fn = partial(
                evaluate, source=src, methods=tuple(DEPTH), policy_class=factory
            )
            f = intraday_window(e, c, p, src | dict(minute_reader=reader), True, fn)
            f = f.assign(names=n, adv_band=adv, cap_band=size, horizon=t)
            sample = f[f.method.isin(["daily", "band02"])].set_index(
                KEY + ["horizon", "method", "k"]
            )
            old = earlier.loc[sample.index]
            assert np.array_equal(sample.ending_lots_hash, old.ending_lots_hash)
            for field in [
                "ending_cash_bp",
                "receivable_bp",
                "wealth_bp",
                "tickets",
                "rejected",
            ]:
                np.testing.assert_allclose(sample[field], old[field], atol=1e-8, rtol=0)
            if t == 10:
                first = f.set_index(["method", "k"]).sort_index()
            else:
                both = f[f.k <= 9].set_index(["method", "k"]).sort_index()
                assert np.array_equal(
                    both.ending_lots_hash, first.loc[both.index, "ending_lots_hash"]
                )
            out.append(f)
    tape = pd.concat(out).sort_values(KEY + ["horizon", "method", "k"])
    assert len(tape) == 8 * 4 * 30
    tape.to_csv(
        DATA / "china_reset_forward_tape.csv.gz",
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    segments(tape).to_csv(
        DATA / "china_reset_forward_segments.csv", index=False, float_format="%.12g"
    )
    print("Verified 8 fixed Shenzhen books, 10 and 20 consecutive days, four rules.")


if __name__ == "__main__":
    run()
