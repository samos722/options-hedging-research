# Compare two strengths with the caches of studies 52 and 53, and recompute sample books of every strength with a plain loop.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dial54 import GROUPS, PERIOD, ROOT, SETTINGS, N, inputs, replay, setup  # noqa: E402

EARLIER = ROOT / "outputs" / "20261126_cn_protection_theory"
SAMPLE = [201406, 201702, 202011, 202307]


def lots(order, held, shares):
    count = math.floor(abs(order) * shares / 100.0 + 0.5)
    if order < 0:
        count = -min(count, math.floor(held * shares / 100.0 + 1e-9))
    return 100.0 * count / shares


def book(ids, k, check, mult, common):
    """linear, impact, funding and stock P&L of one book, one stock at a time."""
    close, target, width, shares, sd, adv, lim, fix, last, phase, window = common[:11]
    cash = np.zeros(4)
    for i in ids:
        held = before = 0.0
        count = -1
        opened = again = False
        for t in range(last[i] + 1):
            px = close[i, t]
            if not math.isfinite(px):
                continue
            count += 1
            if count > 0:
                cash[3] += held * (px - before)
                cash[2] += held * before * 0.02 / 252.0
            before = px
            closing = t >= fix[i]
            aim = 0.0 if closing else target[i, t]
            if not math.isfinite(aim):
                continue
            order, due = 0.0, False
            band = mult * width[i, t]
            if closing:
                order = -held
            elif not opened:
                order = lots(aim - held, held, shares[i, t])
            else:
                due = (count + phase[i] % k) % k == 0 or again
                if due:
                    order = lots(aim - held, held, shares[i, t])
                elif check[t] and t < window and abs(aim - held) > band:
                    order = lots(min(max(held, aim - band), aim + band) - held, held, shares[i, t])
            blocked = order * lim[i, t] > 0
            again = due and blocked
            if order != 0.0 and not blocked:
                value = abs(order) * px
                size = math.sqrt(value * 3_000_000.0 / adv[i, t] + 1e-10)
                cash[0] += value * (0.0002 if order > 0 else 0.0007)
                cash[1] += value * 0.2 * sd[i, t] * size * min(1.0, size / math.sqrt(0.001))
                held += order
                opened = True
        assert abs(held) < 1e-9
    return cash * N


def main():
    p, market, models, drift = setup()
    rows = []
    for m in SAMPLE:
        z, calendars, common = inputs(p, market, models, drift, m)
        with np.load(EARLIER / f"{m}.npz") as old:
            for g in GROUPS:
                ids, k = z.books[g], PERIOD[g]
                gaps = dict(month=m, group=g, weekend_vs_53=np.abs(replay(ids, k, calendars[1], 1.0, *common)[:, :4] - old[g][:, 0, :4]).max(),
                            twice_vs_53=np.abs(replay(ids, k, calendars[2], 1.0, *common)[:, :4] - old[g][:, 7, :4]).max())
                for name, (days, band) in SETTINGS.items():
                    gaps["loop_" + name] = np.abs(replay(ids[:1], k, calendars[days], band, *common)[0, :4] - book(ids[0], k, calendars[days], band, common)).max()
                rows.append(gaps)
        print(m, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print(t.drop(columns="month").groupby("group").max().T.to_string())


if __name__ == "__main__":
    main()
