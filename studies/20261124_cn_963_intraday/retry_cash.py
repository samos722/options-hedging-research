"""Independent stock cash ledger and the original Friday upper-limit retry variants."""

import numpy as np
from numba import njit, prange, set_num_threads
from cohorts import CACHE, N, load, prepare

NAMES = ["daily", "branch_WW_week_x2", "friday_retry_delta", "friday_retry_edge"]


@njit(cache=True, parallel=True)
def independent(close, mid, lim, sd, adv, units, width, fix, last, option, delta, week, friday):
    out = np.zeros((len(last), 4, 3))
    ww = 2 * (0.0007 * 300 / (0.00045 * 1000)) ** (1 / 3)
    for i in prange(len(last)):
        for mode in range(4):
            holding = cost = fee_tax = stock_gain = funding = 0.0
            opened = waiting = False
            prev = 0.0
            for t in range(last[i] + 1):
                px = close[i, t]
                if not np.isfinite(px):
                    continue
                if prev:
                    stock_gain += holding * (px - prev)
                    funding += holding * prev * 0.02 / 252
                prev = px
                expired = t >= fix[i]
                if not expired and not np.isfinite(mid[i, t]):
                    continue
                target = 0.0 if expired else delta[i, t]
                band = width[i, t] * ww
                wanted = holding
                if not opened or expired or mode == 0:
                    wanted = target
                elif week[t]:
                    wanted = np.clip(np.array([holding]), target - band, target + band)[0]
                if waiting and not expired:
                    buy_goal = target if mode == 2 else target - band
                    if buy_goal > holding:
                        wanted = buy_goal
                    elif wanted > holding:
                        wanted = holding
                diff = wanted - holding
                if not expired:
                    lots = np.sign(diff) * np.floor(abs(diff) * units[i, t] / 100 + 0.5)
                    lots = max(lots, -np.floor(holding * units[i, t] / 100 + 1e-9))
                    diff = 100 * lots / units[i, t]
                if mode >= 2:
                    if waiting:
                        if expired or lim[i, t] <= 0:
                            waiting = False
                    elif not expired and friday[t] and diff > 0 and lim[i, t] > 0:
                        waiting = True
                if diff * lim[i, t] <= 0 and diff:
                    value = N * abs(diff) * px
                    linear = value * (0.0002 if diff > 0 else 0.0007)
                    root = np.sqrt(value / adv[i, t] + 1e-10)
                    impact = value * 0.2 * sd[i, t] * root * min(1.0, root / np.sqrt(0.001))
                    fee_tax += linear
                    cost += impact + linear
                    holding += diff
                    opened = True
                if expired and abs(holding) < 1e-11:
                    break
            out[i, mode, 0] = N * (option[i] + stock_gain - funding) - cost if abs(holding) < 1e-9 else np.nan
            out[i, mode, 1] = cost
            out[i, mode, 2] = fee_tax
    return out


def main():
    set_num_threads(3)
    folder = CACHE / "retry"
    folder.mkdir(exist_ok=True)
    p = load()
    log = []
    for m in p.starts:
        if m == 201601:
            continue
        z = prepare(p, m)
        log.append([m, len(z.valid), *[len(v) for v in z.pools.values()]])
        if (folder / f"{m}.npz").exists():
            continue
        cash = independent(
            z.close,
            z.mid,
            z.tape("limit"),
            z.sd,
            z.adv,
            z.units,
            z.width,
            z.fix,
            z.last,
            z.option,
            z.delta,
            p.week[z.ii],
            np.asarray(p.dates[z.ii].dayofweek == 4),
        )
        with np.load(CACHE / "paths_final" / f"{m}.npz") as f:
            labels = list(f["names"])
            ctl = f["cash"][:, [labels.index(k) for k in NAMES[:2]]]
        np.testing.assert_allclose(cash[:, :2], ctl, atol=0.00001, rtol=1e-12)
        assert np.isfinite(cash).all()
        tables = {g: cash[ids, 2:, :].sum(axis=1) for g, ids in z.books.items()}
        tmp = folder / f"{m}.part.npz"
        np.savez(tmp, names=NAMES[2:], **tables)
        tmp.replace(folder / f"{m}.npz")
    import pandas as pd
    from market_sources import HERE
    from cohorts import GROUPS

    log.append([201601, 0, *[0 for _ in GROUPS]])
    pd.DataFrame(log, columns=["cohort", "eligible", *GROUPS]).sort_values("cohort").to_csv(
        HERE / "sample.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
