# Recompute sample books of every setting with a plain day-by-day loop, and compare the weekend check with study 52's cache.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shield53 import GROUPS, PERIOD, ROOT, SETTINGS, N, inputs, run, setup  # noqa: E402

EARLIER = ROOT / "outputs" / "20261126_cn_tail_protection"
SAMPLE = [201406, 201702, 202011, 202307]


def lots(order, held, shares):
    count = math.floor(abs(order) * shares / 100.0 + 0.5)
    if order < 0:
        count = -min(count, math.floor(held * shares / 100.0 + 1e-9))
    return 100.0 * count / shares


def clip(held, aim, band):
    return min(max(held, aim - band), aim + band)


def normal(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def book(ids, k, setting, checks, common):
    """linear, impact, funding and stock P&L of one book, one day at a time."""
    mode, track, ramp, jump, side = setting
    close, target, width, shares, sd, adv, lim, mid, tau, fix, last, phase, window, drift = common[:14]
    state = {i: dict(held=0.0, before=math.nan, count=-1, opened=False, again=False, anchor=1.0, part=0.0, carry=0.0) for i in ids}
    cash = np.zeros(4)
    for t in range(close.shape[1]):
        move = drift[t]
        if track == 2 and t > 0:
            both = [mid[i, t] / mid[i, t - 1] - 1.0 for i in ids if math.isfinite(mid[i, t]) and math.isfinite(mid[i, t - 1])]
            move = sum(both) / len(both) if both else 0.0
        for i in ids:
            s = state[i]
            if s["opened"]:
                s["anchor"] *= 1.0 + move
            px = close[i, t]
            if not math.isfinite(px) or t > last[i]:
                continue
            s["count"] += 1
            prior = s["before"]
            if s["count"] > 0:
                cash[3] += s["held"] * (px - prior)
                cash[2] += s["held"] * prior * 0.02 / 252.0
            s["before"] = px
            closing = t >= fix[i]
            aim = 0.0 if closing else target[i, t]
            if not math.isfinite(aim):
                continue
            order, due, to_delta, tracked = 0.0, False, False, False
            held, w = s["held"], width[i, t]
            if closing:
                order = -held
            elif not s["opened"]:
                order, to_delta = lots(aim - held, held, shares[i, t]), True
            else:
                due = (s["count"] + phase[i] % k) % k == 0 or s["again"]
                if due or (ramp > 0 and t >= window - ramp) or (jump > 0 and abs(mid[i, t] / prior - 1.0) >= jump):
                    order, to_delta = lots(aim - held, held, shares[i, t]), True
                elif checks[mode][t] and t < window and abs(aim - held) > w:
                    order = lots(clip(held, aim, w) - held, held, shares[i, t])
                elif (side == 1 and aim - held > w) or (side == 2 and held - aim > w):
                    order = lots(clip(held, aim, w) - held, held, shares[i, t])
                elif track > 0:
                    vol = max(sd[i, t] * math.sqrt(252.0 * max(tau[t], 1e-12)), 1e-12)
                    fresh = normal((math.log(s["anchor"]) + (0.02 + 126.0 * sd[i, t] ** 2) * max(tau[t], 0.0)) / vol)
                    s["carry"] += fresh - s["part"]
                    s["part"] = fresh
                    order, tracked = lots(s["carry"], held, shares[i, t]), True
                if track > 0 and not tracked and not to_delta:
                    vol = max(sd[i, t] * math.sqrt(252.0 * max(tau[t], 1e-12)), 1e-12)
                    s["part"] = normal((math.log(s["anchor"]) + (0.02 + 126.0 * sd[i, t] ** 2) * max(tau[t], 0.0)) / vol)
            blocked = order * lim[i, t] > 0
            s["again"] = due and blocked
            if order != 0.0 and not blocked:
                value = abs(order) * px
                size = math.sqrt(value * 3_000_000.0 / adv[i, t] + 1e-10)
                cash[0] += value * (0.0002 if order > 0 else 0.0007)
                cash[1] += value * 0.2 * sd[i, t] * size * min(1.0, size / math.sqrt(0.001))
                s["held"] += order
                s["opened"] = True
                if tracked:
                    s["carry"] -= order
            if to_delta and not blocked:
                s["anchor"], s["carry"], s["part"] = mid[i, t], 0.0, aim
    assert max(abs(s["held"]) for s in state.values()) < 1e-9
    return cash * N


def main():
    p, market, models, drift = setup()
    rows = []
    for m in SAMPLE:
        z, premium, checks, common = inputs(p, market, models, drift, m)
        with np.load(EARLIER / f"{m}.npz") as old:
            for g in GROUPS:
                ids, k = z.books[g], PERIOD[g]
                gaps = dict(month=m, group=g, weekend_vs_52=np.abs(run(ids, k, SETTINGS["W"], checks, common)[:, :4] - old[g][:, 1, :4]).max())
                for name, setting in SETTINGS.items():
                    gaps["loop_" + name] = np.abs(run(ids[:1], k, setting, checks, common)[0, :4] - book(ids[0], k, setting, checks, common)).max()
                rows.append(gaps)
        print(m, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print(t.drop(columns="month").groupby("group").max().to_string())


if __name__ == "__main__":
    main()
