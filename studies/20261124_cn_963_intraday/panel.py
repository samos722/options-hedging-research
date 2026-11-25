"""Build aligned market, signal, liquidity and execution inputs without using today's close in a signal."""

import sys
from io import BytesIO

import numpy as np
import pandas as pd
import requests

from market_sources import CACHE, CODES, HERE, ROOT, SOURCE

sys.path.insert(0, str(HERE.parent / "20261124_cn_fee_objective"))
from paths import obj


def build():
    daily = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("daily_*.parquet"))], ignore_index=True)
    daily["date"] = pd.to_datetime(daily.trade_date.astype(str))
    daily["code"] = daily.ts_code.str[:6]
    ref = daily.set_index(["date", "code"]).sort_index()

    def wide(frame, col):
        return frame[col].unstack().reindex(columns=CODES)

    adj = pd.concat([pd.read_parquet(CACHE / f"adj_factor_{y}.parquet") for y in (2011, 2012, 2013)])
    adj["date"] = pd.to_datetime(adj.trade_date.astype(str))
    adj["code"] = adj.ts_code.str[:6]
    adj = wide(adj.set_index(["date", "code"]), "adj_factor")
    data = pd.read_parquet(
        ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet",
        columns=["code", "date", "close_qfq", "price_1430_qfq", "close_raw", "qfq_multiplier"],
    ).set_index(["date", "code"])
    close, mid, raw = [wide(data, c) for c in ("close_qfq", "price_1430_qfq", "close_raw")]
    # Bridge the warm-up and the project's forward-adjusted panel on each stock's first common quote.
    warm = wide(ref, "close") * adj
    overlap = warm.reindex(close.index) / close
    scale = overlap.bfill().iloc[0]
    full = pd.concat([warm.loc[:"2012-12-31"].div(scale), close]).sort_index()
    full = full.dropna(how="all")
    advraw = wide(ref, "amount").reindex(full.index) * 1000
    sd = full.copy() * np.nan
    adv = sd.copy()
    for c in CODES:
        px = full[c].dropna()
        rr = np.log(px).diff()
        mixed = sum(w * rr.rolling(k).std() for k, w in ((20, 0.15), (60, 0.25), (120, 0.30), (250, 0.30)))
        # Most recent quote strictly before the current market date, including after a suspension.
        sd[c] = mixed.reindex(full.index).ffill().shift()
        amount = advraw[c].dropna()
        adv[c] = amount.rolling(20, min_periods=5).mean().clip(lower=1e6).reindex(full.index).ffill().shift()
    refpx = wide(ref, "pre_close").reindex(close.index)
    stpath = CACHE / "namechange.parquet"
    if not stpath.exists():
        response = requests.get(SOURCE.rsplit("/", 1)[0] + "/basic_info/namechange.parquet", timeout=40)
        response.raise_for_status()
        pd.read_parquet(BytesIO(response.content)).to_parquet(stpath, index=False)
    changes = pd.read_parquet(stpath)
    st = np.zeros(raw.shape, bool)
    for code, name, start, end in changes[["ts_code", "name", "start_date", "end_date"]].itertuples(
        index=False, name=None
    ):
        code = code[:6]
        if code in CODES and "ST" in str(name).upper():
            a = pd.to_datetime(str(start)[:8])
            b = pd.to_datetime(str(end)[:8]) if pd.notna(end) else close.index[-1]
            st[(close.index >= a) & (close.index <= b), CODES.index(code)] = True
    growth = (
        np.array([c.startswith(("30",)) for c in CODES])[None, :] & (close.index >= "2020-08-24")[:, None]
    )
    band = np.where(growth, 0.2, np.where(st & (close.index < "2026-07-06")[:, None], 0.05, 0.1))
    # From 2026-07-06 the main-board risk-warning band is 10% (CSMAR floors take priority when available).
    # If reference prices exist, a board-limit close is determined to the nearest fen.
    upper = np.floor(refpx.to_numpy() * (1 + band) * 100 + 0.50000001) / 100
    lower = np.floor(refpx.to_numpy() * (1 - band) * 100 + 0.50000001) / 100
    lim = np.where(
        raw.to_numpy() >= upper - 0.00001, 1, np.where(raw.to_numpy() <= lower + 0.00001, -1, 0)
    ).astype(np.int8)
    for p in sorted(
        (ROOT / "outputs/data_validation_20261123/china_historical_universe").glob("shenzhen_a_*.csv")
    ):
        d = pd.read_csv(p, usecols=["stkcd", "trddt", "limitup", "limitdown"], dtype={"stkcd": str}).dropna()
        d["stkcd"] = d.stkcd.replace({"300114": "302132"})
        d = d[d.stkcd.isin(CODES)].drop_duplicates(["trddt", "stkcd"])
        ii = close.index.get_indexer(pd.to_datetime(d.trddt))
        jj = pd.Index(CODES).get_indexer(d.stkcd)
        good = (ii >= 0) & (d.limitup.to_numpy() > 0) & (d.limitdown.to_numpy() > 0)
        i, j = ii[good], jj[good]
        px = raw.to_numpy()[i, j]
        lim[i, j] = np.where(
            px >= d.limitup.to_numpy()[good] - 0.00001,
            1,
            np.where(px <= d.limitdown.to_numpy()[good] + 0.00001, -1, 0),
        )
    days = close.index
    market = obj.market_inputs()
    flags = market.shift().reindex(days).ffill()
    sec = pd.read_csv(ROOT / "data/cn_963_shenwan/963只国证一级_202606.csv", dtype=str).set_index("股票代码")
    ret = full.ffill().pct_change(fill_method=None).fillna(0)
    np.savez(
        CACHE / "panel.npz",
        dates=days.to_numpy(),
        codes=np.array(CODES),
        close=close.to_numpy(),
        mid=mid.to_numpy(),
        raw=raw.to_numpy(),
        factor=wide(data, "qfq_multiplier").to_numpy(),
        sd=sd.reindex(days).to_numpy(),
        adv=adv.reindex(days).to_numpy(),
        limit=lim,
        ret=ret.to_numpy(),
        ret_dates=ret.index.to_numpy(),
        easing=flags.easing.to_numpy(bool),
        stress=flags.stress.to_numpy(bool),
        industry=sec.loc[[c + ".SZ" for c in CODES], "一级行业编码"].to_numpy(str),
    )
    print("panel", close.shape, "daily source through", daily.date.max(), flush=True)


if __name__ == "__main__":
    build()
