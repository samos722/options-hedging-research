"""Ex-ante monthly samples, same-day Greeks and a common expiry cash flow."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import ndtr
from market_sources import CACHE

N = 3_000_000.0
GROUPS = {
    "r50": 50,
    "r100": 100,
    "large": 100,
    "small": 100,
    "highvol": 100,
    "lowvol": 100,
    "C03": 50,
    "C08": 50,
    "C02": 50,
    "C04": 50,
}
NAMES = dict(
    zip(
        GROUPS,
        [
            "随机50",
            "随机100",
            "高成交额",
            "低成交额",
            "高波动",
            "低波动",
            "工业",
            "信息技术",
            "原材料",
            "可选消费",
        ],
    )
)


def load():
    with np.load(CACHE / "panel.npz") as f:
        p = SimpleNamespace(**dict(f))
    p.dates = pd.DatetimeIndex(p.dates)
    p.ret_dates = pd.DatetimeIndex(p.ret_dates)
    weeks = p.dates.to_period("W-FRI")
    p.week = np.r_[weeks[1:] != weeks[:-1], True]
    from rules import legacy

    earlier = legacy.obj.market_inputs().index
    p.clock_offset = earlier.get_loc(p.dates[0])
    periods = earlier[: p.clock_offset + 1].to_period("W-FRI")
    prior_weeks = np.count_nonzero(periods[1:] != periods[:-1])
    p.bi = (prior_weeks + p.week.cumsum() - p.week) % 2 == 0
    from market_sources import ROOT

    e = pd.read_csv(ROOT / "data/china_epu_mainland.csv")
    e.index = pd.PeriodIndex.from_fields(year=e.year, month=e.month, freq="M")
    observed = p.dates.to_period("M") - 2
    p.epu = (p.dates.year >= 2019) & (
        e.EPU.reindex(observed).to_numpy() > e.EPU.rolling(60).quantile(0.8).reindex(observed).to_numpy()
    )
    p.starts = {
        int(d.strftime("%Y%m")): i
        for i, d in enumerate(p.dates)
        if d <= pd.Timestamp("2025-11-30") and (i == 0 or d.month != p.dates[i - 1].month)
    }
    return p


def prepare(p, m):
    start = p.starts[m]
    issue = p.dates[start]
    ann = issue + pd.DateOffset(years=1)
    dt = p.dates.searchsorted(ann)
    rid = p.ret_dates.get_loc(issue)
    valid = np.flatnonzero(
        np.isfinite(p.mid[start]) & np.isfinite(p.close[start]) & (p.sd[start] > 0) & (p.adv[start] > 0)
    )
    hist = p.ret[rid - 60 : rid, valid].T.copy()
    hist -= hist.mean(axis=1, keepdims=True)
    eligible = np.arange(len(valid))
    vols = hist.std(axis=1)
    pools = {"r50": eligible, "r100": eligible}
    for feature, low, high in [(vols, "lowvol", "highvol"), (p.adv[start, valid], "small", "large")]:
        order = np.argsort(feature, kind="stable")
        k = len(order) // 3
        pools[low], pools[high] = order[:k], order[-k:]
    for g in list(GROUPS)[-4:]:
        pools[g] = eligible[p.industry[valid] == g]
    books = {}
    for j, (g, n) in enumerate(GROUPS.items()):
        pool = pools[g]
        if len(pool) < n:
            raise ValueError((m, g, len(pool), n))
        rng = np.random.default_rng([2361, m, 0 if g in ("r50", "r100") else j])
        books[g] = pool[np.argsort(rng.random((500, len(pool))), axis=1)[:, :n]]
    # Keep individual fixing and liquidation dates, including blocked expiry sales.
    post = p.close[dt:, valid]
    tradable = np.isfinite(post)
    exit_ok = tradable & (p.limit[dt:, valid] >= 0)
    if not exit_ok.any(axis=0).all():
        raise ValueError(("unsettled", m, p.codes[valid[~exit_ok.any(axis=0)]].tolist()))
    fix = dt - start + tradable.argmax(axis=0)
    last = dt - start + exit_ok.argmax(axis=0)
    ticks = np.arange(last.max() + 1)
    ii = start + ticks

    def tape(name):
        return np.ascontiguousarray(getattr(p, name)[ii[:, None], valid].T)

    strike = p.mid[start, valid, None]
    mid, close = tape("mid") / strike, tape("close") / strike
    sd, adv = tape("sd"), tape("adv")
    factor = tape("factor")
    units = N * factor / strike
    tau = ((ann - p.dates[ii]).days.to_numpy() / 365.0)[None, :]
    scale = np.maximum(sd * np.sqrt(252 * np.maximum(tau, 1e-12)), 1e-12)
    d1 = (np.log(mid) + (0.02 + 126 * sd**2) * np.maximum(tau, 0.0)) / scale
    delta = ndtr(d1)
    gamma = np.exp(-0.5 * d1 * d1) / (np.sqrt(2 * np.pi) * mid * scale)
    width = np.cbrt(1.5 * 0.00045 * mid * gamma**2 / 300)
    high_gamma = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi * 252 * np.maximum(tau, 1e-12)) > 0.025
    premium = delta[:, 0] - np.exp(-0.02 * tau[0, 0]) * ndtr(d1[:, 0] - scale[:, 0])
    option = premium - np.maximum(close[np.arange(len(valid)), fix] - 1.0, 0)
    assert np.isfinite(option).all()
    # At expiry delta is zero and the price for cash settlement is the first actual close.
    phase = np.random.default_rng([9100, m]).integers(0, 420, len(valid))
    return SimpleNamespace(**locals())
