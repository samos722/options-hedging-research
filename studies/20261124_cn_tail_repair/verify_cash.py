"""Scalar cash replay of selected books, independent of the batched stock/ETF kernels."""

import math
import numpy as np
import pandas as pd
from hybrid_ledger import HERE, OUT, N, GROUP, load, prepare, fund, fund_inputs, catalog


def charge(amount, sd, adv):
    r = math.sqrt(abs(amount) / adv + 1e-10)
    fixed = abs(amount) * (0.0002 if amount > 0 else 0.0007)
    return fixed + abs(amount) * 0.2 * sd * r * min(1, r / math.sqrt(0.001)), fixed


def single(z, i, mode, period, band):
    q = last = cost = lin = mark = 0.0
    net = z.option[i] * N
    counter = -1
    pending = opened = False
    planned = np.zeros(z.dt - z.start + 1)
    for t in range(z.last[i] + 1):
        px = z.close[i, t]
        signal = z.delta[i, t]
        if np.isfinite(px):
            counter += 1
            if last:
                net += q * (px - last - last * 0.02 / 252) * N
            last = px
        expiry = t >= z.fix[i]
        if not np.isfinite(px) or (not expiry and not np.isfinite(signal)):
            if t < len(planned):
                planned[t] = mark
            if np.isfinite(px):
                mark = q * px
            continue
        target = 0.0 if expiry else signal
        gap = target - q
        slot = (counter + z.phase[i]) % period == 0 or pending
        due = slot and opened and not expiry
        width = z.width[i, t] if band == "W" else (0.05 if band == "F" else (0.04 if gap > 0 else 0.10))
        weekend = z.p.week[z.start + t]
        if expiry or not opened or mode == "daily" or (mode == "A" and due):
            goal = target
        elif (due if mode == "B" else weekend) and abs(gap) > width:
            goal = np.clip(q, target - width, target + width) if band == "W" else target
        else:
            goal = q
        order = goal - q
        u = z.units[i, t]
        if not expiry:
            lots = max(
                np.sign(order) * math.floor(abs(order) * u / 100 + 0.5), -math.floor(q * u / 100 + 1e-9)
            )
            order = lots * 100 / u
        if t < len(planned):
            planned[t] = 0.0 if expiry else (q + order) * z.mid[i, t]
        blocked = z.p.limit[z.start + t, z.valid[i]] * order > 0
        pending = bool(due and blocked)
        if order and not blocked:
            paid, fixed = charge(order * px * N, z.sd[i, t], z.adv[i, t])
            net -= paid
            cost += paid
            lin += fixed
            q += order
            opened = True
        mark = q * px
        if expiry and abs(q) < 1e-11:
            break
    assert abs(q) < 1e-9
    return np.array([net, cost, lin]), planned


def replay(z, g, b, key, fs):
    spec, share, code, frac, clock = key.split("_")
    ids = z.books[g][b]
    slow = set(ids if share == "100" else np.sort(ids)[1::2])
    T = z.dt - z.start + 1
    total = np.zeros(3)
    target = np.zeros(T)
    beta, tape = fund_inputs(z, fs[code if code != "none" else "159915"])
    for i in ids:
        daily, p0 = single(z, i, "daily", 1, "F")
        if i in slow:
            new, p1 = single(z, i, spec[0], int(spec[1:-1]), spec[-1])
            total += new
            target += beta[i] * (p0 - p1) * N
        else:
            total += daily
    if code == "none":
        return total
    value = 0.0
    for t, (ret, close, mid, prior, vol, adv, volume, week, can) in enumerate(tape):
        pre_shares = value / prior
        if t:
            total[0] += value * ret - abs(value) * (0.02 if value >= 0 else 0.08) / 252
            value *= 1 + ret
        if not volume or (t + 1 < T and (not np.isfinite(mid) or not can or (clock == "hold" and not week))):
            continue
        goal = target[t] * int(frac) / 100 if t + 1 < T and (clock != "weekend" or week) else 0.0
        if goal == 0:
            order = -value
        else:
            gap = goal - pre_shares * mid
            order = np.sign(gap) * math.floor(abs(gap) / mid / 100 + 0.5) * 100 * close
        if order:
            paid, fixed = charge(order, vol, adv)
            total += np.array([-paid, paid, fixed])
            value += order
    assert abs(value) < 1e-5
    return total


def main():
    w = pd.read_csv(HERE / "decisions.csv")
    p = load()
    f = {c: fund(c) for c in ["159915", "510300"]}
    tests = 0
    maxerr = 0.0
    for m in (201301, 201407, 201711, 202511):
        z = prepare(p, m)
        with np.load(OUT / f"{m}.npz") as ref:
            for g in GROUP:
                keys = list(
                    dict.fromkeys(
                        [*w[w.group.eq(g)].rule, "B5W_50_510300_50_hold", "A15U_100_159915_100_weekend"]
                    )
                )
                for key in keys:
                    n = catalog().index(key)
                    for b in (0, 307):
                        got = replay(z, g, b, key, f)
                        expected = ref[g][b, n]
                        err = abs(got - expected).max()
                        maxerr = max(maxerr, err)
                        tests += 1
                        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0.003)
    print(f"Independent stock and ETF book cash cases: {tests}, max difference CNY {maxerr:.7f}")


if __name__ == "__main__":
    main()
