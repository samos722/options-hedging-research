# Reconcile the replay with study 44's caches and the per-stock engine, and recompute the new protections with a plain per-stock loop.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from guard52 import GROUPS, PERIOD, ROOT, SETTINGS, N, inputs, run, setup  # noqa: E402
from replay30 import END, STAGGER_CLIP, rule  # noqa: E402
from replay32 import one  # noqa: E402

CACHE = ROOT / "outputs" / "20261125_cn_module96"
SAMPLE = [201303, 201406, 201509, 201612, 201702, 201805, 201908, 202011, 202101, 202204, 202307, 202410, 202503]
OLD = {"N": "10RD-00", "B": "10RD-01", "R": "10RD-10"}


@njit(cache=True, parallel=True)
def engine(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, r):
    """linear, impact, funding and stock P&L of one per-stock rule on every contract, from the study-32 engine."""
    out = np.zeros((close.shape[0], 4))
    for i in prange(close.shape[0]):
        hold = np.zeros(close.shape[1])
        a = one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, r, hold)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = a[1], a[2], a[3], a[4]
    return out


def lots(order, held, shares):
    count = math.floor(abs(order) * shares / 100.0 + 0.5)
    if order < 0:
        count = -min(count, math.floor(held * shares / 100.0 + 1e-9))
    return 100.0 * count / shares


def single(i, k, setting, state, common):
    """One contract under a per-stock setting, written as a plain loop: linear, impact, funding, stock."""
    weekend_mode, _, limit_rule, big, use_state = setting
    close, target, width, shares, sd, adv, lim, _, fix, last, phase, weekend, window = common[:13]
    held = before = 0.0
    count = -1
    opened = again = was_limit = False
    cash = np.zeros(4)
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
        order = 0.0
        due = False
        if math.isfinite(aim):
            if closing:
                order = -held
            elif not opened:
                order = lots(aim - held, held, shares[i, t])
            else:
                due = (count + phase[i] % k) % k == 0 or again
                w = width[i, t]
                if due or (limit_rule and was_limit) or (use_state and state[t]):
                    order = lots(aim - held, held, shares[i, t])
                elif big > 0 and abs(aim - held) > big * w:
                    order = lots(min(max(held, aim - big * w), aim + big * w) - held, held, shares[i, t])
                elif weekend_mode == 1 and weekend[t] and t < window:
                    order = lots(min(max(held, aim - w), aim + w) - held, held, shares[i, t])
            blocked = order * lim[i, t] > 0
            again = due and blocked
            if order != 0.0 and not blocked:
                value = abs(order) * px
                part = math.sqrt(value * 3_000_000.0 / adv[i, t] + 1e-10)
                cash[0] += value * (0.0002 if order > 0 else 0.0007)
                cash[1] += value * 0.2 * sd[i, t] * part * min(1.0, part / math.sqrt(0.001))
                held += order
                opened = True
        was_limit = lim[i, t] != 0
    assert abs(held) < 1e-9
    return cash * N


def main():
    p, market, models, state = setup()
    rows = []
    for m in SAMPLE:
        z, premium, flags, common = inputs(p, market, models, state, m)
        a = [common[0], common[1], common[2], common[3], common[4], common[5], common[6], common[8], common[9], premium, common[10],
             z.p.dates[z.ii].dayofweek.to_numpy().astype(np.int64), common[11]]
        with np.load(CACHE / f"{m}.npz") as old:
            labels = old["ids"].tolist()
            for g in GROUPS:
                ids = z.books[g]
                option = premium[ids].sum(axis=1) * N
                daily = run(z, ids, 1, SETTINGS["N"], flags, common, stagger=False)[:, :4]
                gaps = dict(month=m, group=g, daily=np.abs(np.column_stack([option + daily[:, 3] - daily[:, 2] - daily[:, 0] - daily[:, 1], daily]) - old[g][:, 96]).max())
                for name, label in OLD.items():
                    x = run(z, ids, 10, SETTINGS[name], flags, common)[:, :4]
                    gaps["old_" + name] = np.abs(np.column_stack([option + x[:, 3] - x[:, 2] - x[:, 0] - x[:, 1], x]) - old[g][:, labels.index(label)]).max()
                k = PERIOD[g]
                per_stock = engine(*a, np.array(rule(STAGGER_CLIP, END, period=k), dtype=float)) * N
                gaps["engine_W"] = np.abs(run(z, ids, k, SETTINGS["W"], flags, common)[:, :4] - per_stock[ids].sum(axis=1)).max()
                for name in ("L", "G", "M", "WL"):
                    mine = run(z, ids[:2], k, SETTINGS[name], flags, common)[:, :4]
                    direct = np.array([sum(single(i, k, SETTINGS[name], flags, common) for i in book) for book in ids[:2]])
                    gaps["loop_" + name] = np.abs(mine - direct).max()
                rows.append(gaps)
        print(m, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print(t.drop(columns="month").groupby("group").max().to_string())


if __name__ == "__main__":
    main()
