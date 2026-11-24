"""Where does the weekend-band gain over daily hedging come from?

Replays the repository's own contract ledger (daily vs weekend 0.05 band) on real
price paths and on paths whose daily returns are shuffled within each contract.
Shuffling keeps every return and the cost model but removes serial dependence.
Also reports return autocorrelation with and without limit-close days.
Read-only on research inputs; writes shuffle_test.csv and autocorrelation.csv here.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261123_cn_portfolio_recommendations"))
from simulator import contract_terms, path_ledgers  # noqa: E402

MONTHS = ROOT / "outputs/20261123_cn_portfolio_recommendations/months"
SAMPLE = [f"{y}-{m:02d}" for y in range(2013, 2025) for m in (2, 6, 10)]
WEEK05, DAILY = 2, 0


def ledger(z, spot, limit):
    sd, adv = z["sd"].astype(float), z["adv"].astype(float)
    delta, width, fix, option = contract_terms(z["dm"], spot, sd, "anniversary")
    net, _trades, end = path_ledgers(
        spot, sd, adv, limit, z["mk"], z["dm"], delta, width, fix, option
    )
    settled = (end[:, :, :4] > 0).all(axis=(0, 2))
    gain = (net[:, :, WEEK05] - net[:, :, DAILY]) / 300.0  # bp of 3m notional
    return gain[:, settled]


def main():
    rng = np.random.default_rng(11)
    rows, per_contract = [], []
    acov, avar = np.zeros((2, 7)), np.zeros(2)
    for month in SAMPLE:
        with np.load(MONTHS / f"{month}.npz", allow_pickle=True) as source:
            z = dict(source)
        live = z["dm"][:, 0] == z["first_session"]
        for key in ("S", "sd", "adv", "lim", "mk", "dm"):
            z[key] = z[key][live]
        spot, limit = z["S"].astype(float), z["lim"]
        real = ledger(z, spot, limit)
        returns = np.diff(np.log(spot), axis=1)
        order = np.argsort(rng.random(returns.shape), axis=1)
        mixed = np.take_along_axis(returns, order, axis=1)
        path = np.exp(
            np.concatenate([np.zeros((len(spot), 1)), np.cumsum(mixed, axis=1)], axis=1)
        )
        shuffled = ledger(z, path, np.zeros_like(limit))
        rows.append(
            dict(
                month=month,
                contracts=real.shape[1],
                real_same_close_bp=real[0].mean(),
                real_next_close_bp=real[1].mean(),
                shuffled_same_close_bp=shuffled[0].mean(),
                shuffled_next_close_bp=shuffled[1].mean(),
            )
        )
        per_contract.append(real[1])
        centred = returns - returns.mean(axis=1, keepdims=True)
        at_limit = limit[:, 1:] != 0
        avar += (centred**2).sum(), (centred[~at_limit] ** 2).sum()
        for lag in range(1, 7):
            product = centred[:, :-lag] * centred[:, lag:]
            acov[0, lag] += product.sum()
            acov[1, lag] += product[~(at_limit[:, :-lag] | at_limit[:, lag:])].sum()
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "shuffle_test.csv", index=False, lineterminator="\n", float_format="%.4f")
    pd.DataFrame(
        dict(
            lag=range(1, 7),
            all_days=acov[0, 1:] / avar[0],
            excluding_limit_closes=acov[1, 1:] / avar[1],
        )
    ).to_csv(HERE / "autocorrelation.csv", index=False, lineterminator="\n", float_format="%.5f")
    for column in table.columns[2:]:
        v = table[column]
        print(
            f"{column:26s} mean {v.mean():7.1f} bp  s.e. across months {v.std(ddof=1) / np.sqrt(len(v)):5.1f}"
            f"  months > 0: {(v > 0).sum()}/{len(v)}"
        )
    gains = np.sort(np.concatenate(per_contract))
    n = len(gains)
    print(
        f"per contract, next close: n={n} mean {gains.mean():.1f} median {np.median(gains):.1f}"
        f" share>0 {np.mean(gains > 0):.3f} trimmed(1%) mean {gains[n // 100 : -n // 100].mean():.1f}"
    )


if __name__ == "__main__":
    main()
