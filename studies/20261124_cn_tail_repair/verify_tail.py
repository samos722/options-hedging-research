"""Reconstruct every winning and baseline book in the weakest year with a second implementation."""

import numpy as np
import pandas as pd
from hybrid_ledger import HERE, OUT, load, prepare, fund, fund_inputs, N, GROUPS, catalog


def stock(z, key, guard="base"):
    n, T = z.close.shape
    sel = key[0]
    p = int(key[1:-1]) if key != "daily" else 1
    q = np.zeros(n)
    paid = np.zeros(n)
    linear = np.zeros(n)
    net = N * z.option.copy()
    prev = np.zeros(n)
    older = np.zeros(n)
    daily_sd = z.hist.std(axis=1)
    seen = np.zeros(n, bool)
    count = np.full(n, -1)
    retry = seen.copy()
    mark = np.zeros(n)
    projected = np.zeros((n, z.dt - z.start + 1))
    limits = z.tape("limit")
    for t in range(T):
        px = z.close[:, t]
        valid = (t <= z.last) & np.isfinite(px)
        markable = valid & (prev > 0)
        net[markable] += q[markable] * N * (px[markable] - prev[markable] * (1 + 0.02 / 252))
        if guard != "base":
            signal_move = np.log(np.divide(z.mid[:, t], prev, out=np.ones(n), where=prev > 0))
            down = (older > 0) & (prev < older) & (signal_move <= -daily_sd)
            up = (older > 0) & (prev > older) & (signal_move >= daily_sd)
            older[valid] = prev[valid]
        prev[valid] = px[valid]
        count[valid] += 1
        expiry = t >= z.fix
        signal = valid & (expiry | np.isfinite(z.delta[:, t]))
        target = np.where(expiry, 0.0, z.delta[:, t])
        gap = target - q
        width = (
            z.width[:, t]
            if key.endswith("W")
            else np.where(gap > 0, 0.04, 0.10)
            if key.endswith("U")
            else 0.05
        )
        slot = (((count + z.phase) % p == 0) | retry) & seen & ~expiry
        forced = expiry | ~seen | (key == "daily") | ((sel == "A") & slot)
        check = slot if sel == "B" else z.p.week[z.start + t]
        if guard != "base":
            check = check | (down & (gap < 0)) | ((guard == "both") & up & (gap > 0))
        toward = np.clip(q, target - width, target + width) if key.endswith("W") else target
        want = np.where(forced, target, np.where(check & (abs(gap) > width), toward, q)) - q
        units = z.units[:, t]
        lots = np.maximum(
            np.sign(want) * np.floor(abs(want) * units / 100 + 0.5), -np.floor(q * units / 100 + 1e-9)
        )
        order = np.where(signal, np.where(expiry, want, lots * 100 / units), 0.0)
        if t < projected.shape[1]:
            projected[:, t] = np.where(signal, np.where(expiry, 0, (q + order) * z.mid[:, t]), mark)
        blocked = order * limits[:, t] > 0
        retry[signal] = (slot & blocked)[signal]
        fill = (order != 0) & ~blocked
        value = order[fill] * px[fill] * N
        root = np.sqrt(abs(value) / z.adv[fill, t] + 1e-10)
        fixed = abs(value) * np.where(value > 0, 0.0002, 0.0007)
        cost = fixed + abs(value) * 0.2 * z.sd[fill, t] * root * np.minimum(1, root / np.sqrt(0.001))
        net[fill] -= cost
        paid[fill] += cost
        linear[fill] += fixed
        q[fill] += order[fill]
        seen |= fill
        mark[valid] = q[valid] * px[valid]
    assert abs(q).max() < 1e-9
    return np.column_stack([net, paid, linear]), projected


def book(z, g, key, f):
    path, share, code, ratio, clock = key.split("_")
    ids = z.books[g]
    slow = ids if share == "100" else np.sort(ids, axis=1)[:, 1::2]
    a, ap = stock(z, "daily")
    b, bp = stock(z, path)
    base = a[ids].sum(axis=1)
    new = base + (b - a)[slow].sum(axis=1)
    beta, tape = fund_inputs(z, f)
    goals = (beta[:, None] * (ap - bp))[slow].sum(axis=1) * N * int(ratio) / 100
    v = np.zeros(len(ids))
    for t, r in enumerate(tape):
        ret, px, mid, prior, sd, adv, vol, week, can = r
        shares = v / prior
        if t:
            new[:, 0] += v * ret - abs(v) * np.where(v < 0, 0.08, 0.02) / 252
            v *= 1 + ret
        last = t + 1 == len(tape)
        if vol <= 0 or (not last and (not np.isfinite(mid) or not can or (clock == "hold" and not week))):
            continue
        goal = goals[:, t] if not last and (clock != "weekend" or week) else np.zeros(len(v))
        gap = goal - shares * mid
        order = np.where(goal == 0, -v, np.sign(gap) * np.floor(abs(gap) / mid / 100 + 0.5) * 100 * px)
        lin = abs(order) * np.where(order > 0, 0.0002, 0.0007)
        root = np.sqrt(abs(order) / adv + 1e-10)
        fee = lin + abs(order) * 0.2 * sd * root * np.minimum(1, root / np.sqrt(0.001))
        new[:, 0] -= fee
        new[:, 1] += fee
        new[:, 2] += lin
        v += order
    assert np.max(abs(v)) < 1e-5
    return base, new


def main():
    p = load()
    w = pd.read_csv(HERE / "decisions.csv")
    results = []
    for winner in w.itertuples():
        y = winner.weak_tail_gain_bp_year
        g = winner.group
        name = winner.rule
        f = fund(name.split("_")[2])
        vb = []
        vd = []
        err = 0.0
        for m in p.starts:
            if m // 100 != y or m == 201601:
                continue
            b, v = book(prepare(p, m), g, name, f)
            with np.load(OUT / f"{m}.npz") as r:
                ref = r[g][:, catalog().index(name)]
                idx = 0 if g == "r100" else 1
                err = max(err, np.max(abs(v - ref)), np.max(abs(b - r["daily"][idx * 500 : (idx + 1) * 500])))
            vb.extend(v[:, 0])
            vd.extend(b[:, 0])
        assert err < 0.003
        a = np.sort(vb)
        d = np.sort(vd)
        k = len(a) // 20
        cents = (np.rint(a[:k] * 100).mean() - np.rint(d[:k] * 100).mean()) / 100
        margin = a[:k].mean() - d[:k].mean()
        assert abs(margin / (N * GROUPS[g] / 10000) - winner.min_tail_gain_bp) < 1e-7
        results.append(
            dict(
                group=g,
                rule=name,
                year=y,
                books=len(a),
                tail_books=k,
                max_independent_error_cny=err,
                tail_gain_cny=margin,
                tail_gain_after_rounding_to_fen=cents,
            )
        )
    f = pd.DataFrame(results)
    f.to_csv(HERE / "tail_verification.csv", index=False, float_format="%.9f", lineterminator="\n")
    print(f.to_string(index=False))


if __name__ == "__main__":
    main()
