"""Independently rebuild each main decision's weakest year's ledger, including sorted tail."""

import numpy as np
import pandas as pd
from families22 import HERE, OUT, NAMES, old
from verify_tail import stock
from score_intraday import months


def subset(z, ids, choice):
    if choice == "all":
        return ids
    if choice == "even":
        return np.sort(ids, axis=1)[:, 1::2]
    n = ids.shape[1] * int(choice[3:]) // 100
    history = z.hist.T
    if choice.startswith("res"):
        design = np.column_stack([np.ones(60), history.mean(axis=1)])
        history = history - design @ np.linalg.lstsq(design, history, rcond=None)[0]
    ratings = np.array(
        [np.corrcoef(r[:-1], r[1:])[0, 1] if r[:-1].std() and r[1:].std() else np.inf for r in history.T]
    )
    codes = z.p.codes[z.valid]
    return np.array([sorted(row, key=lambda i: (ratings[i], codes[i]))[:n] for row in ids])


def replay(z, g, name, funds):
    selection, period, guard, overlay = name.split("-")
    ids = z.books[g]
    keep = subset(z, ids, selection)
    a, ap = stock(z, "daily")
    b, bp = stock(z, f"A{period}W", guard)
    base = a[ids].sum(axis=1)
    result = base + (b - a)[keep].sum(axis=1)
    if overlay == "none":
        return base, result
    code, mode = overlay.split("_")
    beta, tape = old.fund_inputs(z, funds[code])
    goals = (beta[:, None] * (ap - bp))[keep].sum(axis=1) * old.N
    if mode == "long":
        goals = np.maximum(0, goals)
    elif mode == "short":
        goals = np.minimum(0, goals)
    value = np.zeros(len(ids))
    for t, (ret, px, mid, prior, sd, adv, vol, week, can) in enumerate(tape):
        shares = value / prior
        if t:
            result[:, 0] += value * ret - abs(value) * np.where(value < 0, 0.08, 0.02) / 252
            value *= 1 + ret
        last = t + 1 == len(tape)
        if vol <= 0 or (not last and (not np.isfinite(mid) or not can)):
            continue
        target = goals[:, t] if week and not last else np.zeros(len(ids))
        wanted = target - shares * mid
        order = np.where(
            target == 0, -value, np.sign(wanted) * np.floor(abs(wanted) / mid / 100 + 0.5) * 100 * px
        )
        fixed = abs(order) * np.where(order > 0, 0.0002, 0.0007)
        size = np.sqrt(abs(order) / adv + 1e-10)
        cost = fixed + abs(order) * 0.2 * sd * size * np.minimum(1.0, size / np.sqrt(0.001))
        result[:, 0] -= cost
        result[:, 1] += cost
        result[:, 2] += fixed
        value += order
    assert abs(value).max() < 1e-5
    return base, result


def main():
    picks = pd.read_csv(HERE / "decisions.csv").query("role == 'joint'")
    panel = old.load()
    funds = {code: old.fund(code) for code in old.CODES}
    rows = []
    for row in picks.itertuples():
        g, name, year = row.group, row.rule, row.weak_tail_gain_bp_year
        gj = old.GROUP.index(g)
        base, new = [], []
        max_error = 0.0
        for m in months(year):
            d, c = replay(old.prepare(panel, m), g, name, funds)
            with np.load(OUT / f"{m}.npz") as f:
                for values, ref in [
                    (d, f["daily"][500 * gj : 500 * (gj + 1)]),
                    (c, f[g][:, NAMES.index(name)]),
                ]:
                    max_error = max(max_error, float(np.max(abs(values - ref))))
                    np.testing.assert_allclose(values, ref, rtol=0, atol=0.002)
            base.extend(d[:, 0])
            new.extend(c[:, 0])
        k = len(base) // 20

        def tail(v):
            return np.sort(np.rint(np.asarray(v) * 100))[:k].mean() / 100

        delta = tail(new) - tail(base)
        assert delta > 0 and abs(delta - row.min_tail_gain_bp * old.N * old.GROUPS[g] / 10000) < 0.02
        rows.append(
            dict(
                group=g,
                rule=name,
                year=year,
                books=len(base),
                tail_books=k,
                tail_gain_cny_cent_rounded=delta,
                max_cash_error_cny=max_error,
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "verification.csv", index=False, float_format="%.9f", lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
