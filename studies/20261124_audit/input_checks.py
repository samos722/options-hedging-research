"""Are the archived A-share model inputs strictly backward-looking and from surviving names only?

Rebuilds volatility, average turnover and price paths from the raw quote files,
compares limit flags with the close-to-close return, and counts delisted names
in the 711-stock roster. Read-only; prints a short report.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MONTHS = ROOT / "outputs/20261123_cn_portfolio_recommendations/months"
WEIGHTS = {20: 0.15, 60: 0.25, 120: 0.30, 250: 0.30}
FOLDERS = ("data_ext/stocks", "data/stocks", "data_ext2/stocks", "data_ext3/stocks", "data/stocks_ohlc")


def raw_quotes(code):
    for folder in FOLDERS:
        path = ROOT / folder / f"{code}.csv"
        if path.is_file() and path.open("rb").read(5) == b"date,":
            q = pd.read_csv(path)
            q["day"] = q.date.str.replace("-", "").astype(int)
            return q.set_index("day").sort_index()
    return None


def rebuild(month):
    with np.load(MONTHS / f"{month}.npz", allow_pickle=True) as source:
        z = dict(source)
    worst = dict(sd_trailing=0.0, sd_one_day_ahead=[], adv_lagged=0.0, adv_same_day=[], price=0.0)
    names = 0
    for i in range(0, len(z["code"]), 7):
        q = raw_quotes(str(z["code"][i]))
        days = z["dm"][i][z["dm"][i] > 0]
        if q is None or not np.isin(days, q.index).all():
            continue
        names += 1
        log_return = np.log(q.close).diff()
        sd = sum(w * log_return.rolling(k).std() for k, w in WEIGHTS.items())
        mine, archived = sd.loc[days].to_numpy(), z["sd"][i, : len(days)]
        ok = np.isfinite(mine)
        if ok.sum() > 50:
            worst["sd_trailing"] = max(worst["sd_trailing"], np.abs(mine[ok] - archived[ok]).max())
            ahead = sd.shift(-1).loc[days].to_numpy()[ok]
            worst["sd_one_day_ahead"].append(np.nanmax(np.abs(ahead - archived[ok])))
        if "amount" in q:
            base = q.amount.rolling(20, min_periods=5).mean()
            for label, shift in (("adv_lagged", 1), ("adv_same_day", 0)):
                error = np.nanmedian(
                    np.abs(base.shift(shift).clip(lower=1e6).loc[days].to_numpy() / z["adv"][i, : len(days)] - 1)
                )
                if label == "adv_lagged":
                    worst[label] = max(worst[label], error)
                else:
                    worst[label].append(error)
        close = q.close.loc[days].to_numpy()
        worst["price"] = max(worst["price"], np.abs(close / close[0] - z["S"][i, : len(days)]).max())
    print(
        f"{month}: {names} names | sd vs trailing formula max err {worst['sd_trailing']:.1e}"
        f" (one day ahead would differ by {np.median(worst['sd_one_day_ahead']):.1e})"
        f" | turnover lagged one day max err {worst['adv_lagged']:.1e}"
        f" (same-day would differ by {np.median(worst['adv_same_day']):.1e})"
        f" | price path max err {worst['price']:.1e}"
    )


def limit_flags(months):
    flagged = flagged_at_cap = at_cap = at_cap_flagged = 0
    for month in months:
        with np.load(MONTHS / f"{month}.npz", allow_pickle=True) as z:
            spot, limit, days, code = z["S"], z["lim"][:, 1:], z["dm"][:, 1:], z["code"].astype(str)
        change = spot[:, 1:] / spot[:, :-1] - 1
        wide = np.array([c.startswith("30") for c in code])[:, None] & (days >= 20200824)
        cap = np.where(wide, 0.2, 0.1)
        hit = (np.abs(np.abs(change) - cap) < 0.004) & (days > 0)
        special = np.abs(np.abs(change) - 0.05) < 0.003  # ST names
        flagged += (limit != 0).sum()
        flagged_at_cap += ((limit != 0) & (hit | special)).sum()
        at_cap += hit.sum()
        at_cap_flagged += (hit & (limit != 0) & (np.sign(limit) == np.sign(change))).sum()
    print(
        f"limit flags: {flagged_at_cap / flagged:.1%} of {flagged} flagged closes sit at the legal cap;"
        f" {at_cap_flagged / at_cap:.1%} of {at_cap} closes at the cap carry a flag"
    )


def roster():
    codes = set()
    for path in MONTHS.glob("*.npz"):
        with np.load(path, allow_pickle=True) as z:
            codes |= set(z["code"].astype(str))
    delisted = set(pd.read_csv(ROOT / "data/delisted_exdates.csv", dtype=str).code.str[:6])
    shenzhen = {c for c in delisted if c[:1] in "03"}
    print(
        f"roster: {len(codes)} distinct names over 2013-2024; delisted Shenzhen names on file {len(shenzhen)},"
        f" of which in the roster {len(codes & delisted)}"
    )


if __name__ == "__main__":
    for month in ("2013-05", "2015-06", "2019-03", "2023-08"):
        rebuild(month)
    limit_flags(("2014-03", "2015-06", "2017-05", "2019-03", "2021-09", "2024-02"))
    roster()
