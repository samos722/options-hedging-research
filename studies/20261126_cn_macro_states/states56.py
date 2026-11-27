# Eight state variables known before each trading day, and the replay in which a high state switches the Wednesday check on.

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_overseas_trigger"))
import overseas55  # noqa: E402  sets the corrected panel
from overseas55 import GROUPS, MONTHS, PERIOD, ROOT, index, inputs, replay, setup  # noqa: E402
from shield53 import roster_market  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
LOCAL = ROOT / "data" / "us_fx197"
VARIABLES = ["RV", "TREND", "CORR", "LIMIT", "VIX", "NQ", "FX", "EPU"]
SETTINGS = VARIABLES + ["RAND"]
LOOKBACK, MINIMUM, QUANTILE, SEED = 500, 120, 2.0 / 3.0, 5601


def before(series, dates):
    """For each A-share day, the position of the last observation dated strictly earlier (-1 if none)."""
    return np.searchsorted(series.index.to_numpy(), dates.to_numpy(), side="left") - 1


def variables(p):
    """One row per A-share day t: each variable as known before t (domestic data to the previous close, US data dated before t)."""
    dates = p.dates
    market = roster_market(p)
    with np.errstate(invalid="ignore"):
        r = np.vstack([np.full((1, p.close.shape[1]), np.nan), p.close[1:] / p.close[:-1] - 1.0])
    stuck = (p.limit != 0) & np.isfinite(p.close)
    quoted = np.isfinite(p.close)
    v = pd.DataFrame(np.nan, index=dates, columns=VARIABLES)
    for t in range(21, len(dates)):
        m = market[t - 20 : t]
        sd = m.std()
        v.iat[t, 0] = sd
        v.iat[t, 1] = abs(m.sum()) / (sd * math.sqrt(20.0))
        block = r[t - 20 : t]
        full = np.isfinite(block).all(axis=0)
        v.iat[t, 2] = m.var() / block[:, full].var(axis=0).mean()
        v.iat[t, 3] = stuck[t - 5 : t].sum() / quoted[t - 5 : t].sum()
    vix = pd.read_csv(LOCAL / "vix.csv", parse_dates=["date"]).set_index("date").close
    k = before(vix, dates)
    v["VIX"] = np.where(k >= 0, vix.to_numpy()[np.maximum(k, 0)], np.nan)
    nq = index("ixic").pct_change().dropna()
    k = before(nq, dates)
    v["NQ"] = [nq.to_numpy()[j - 19 : j + 1].std() if j >= 19 else np.nan for j in k]
    fx = pd.read_csv(LOCAL / "usdcny.csv", parse_dates=["date"]).set_index("date").close
    k = before(fx, dates)
    v["FX"] = [abs(math.log(fx.to_numpy()[j] / fx.to_numpy()[j - 20])) if j >= 20 else np.nan for j in k]
    e = pd.read_csv(ROOT / "data" / "china_epu_mainland.csv")
    e.index = pd.PeriodIndex.from_fields(year=e.year, month=e.month, freq="M")
    v["EPU"] = e.EPU.reindex(dates.to_period("M") - 2).to_numpy()
    return v.rename_axis("date")


def high(v):
    """Whether each variable sits above the two-thirds quantile of its own previous LOOKBACK values; plus the random control."""
    out = pd.DataFrame(False, index=v.index, columns=SETTINGS)
    for name in VARIABLES:
        x = v[name].to_numpy()
        for t in range(len(x)):
            past = x[max(0, t - LOOKBACK) : t]
            past = past[np.isfinite(past)]
            out.iat[t, out.columns.get_loc(name)] = bool(len(past) >= MINIMUM and np.isfinite(x[t]) and x[t] > np.quantile(past, QUANTILE))
    out["RAND"] = np.random.default_rng(SEED).random(len(v)) < 1.0 / 3.0
    return out


def month(p, market, models, drift, flags, m):
    """group -> (500, settings, fields): the weekend check plus a Wednesday check when the state is high."""
    z, calendars, common = inputs(p, market, models, drift, m)
    wednesday = z.p.dates[z.ii].dayofweek.to_numpy() == 2
    checks = [calendars[1] | (wednesday & flags[k].to_numpy()[z.ii]) for k in SETTINGS]
    return {g: np.stack([replay(z.books[g], PERIOD[g], np.ascontiguousarray(c), 1.0, *common) for c in checks], axis=1) for g in GROUPS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    v = variables(p)
    flags = high(v)
    v.join(flags.add_prefix("high_")).to_csv(HERE / "states.csv", float_format="%.6f")
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, flags, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
