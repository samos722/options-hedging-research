# Overnight moves of US indices aligned to A-share days, their link with the ten stock pools, and the replay of event check days.

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_protection_dial"))
import dial54  # noqa: E402  sets the corrected panel
from dial54 import GROUPS, MONTHS, PERIOD, ROOT, inputs, replay, setup  # noqa: E402
from shield53 import prepare  # noqa: E402

RAW = ROOT / "data" / "overseas_sina"
OUT = ROOT / "outputs" / HERE.name
SETTINGS = ["W2", "XN", "XS", "XC", "XR"]
LEVEL, WINDOW, SEED = 1.5, 60, 5501


def index(name):
    """Daily closes of one US index from the downloaded file."""
    raw = (RAW / f"{name}.jsonp").read_text(encoding="utf-8")
    d = pd.DataFrame(json.loads(raw[raw.index("x(") + 2 : raw.rindex(")")]))
    s = pd.Series(d.c.astype(float).to_numpy(), index=pd.to_datetime(d.d)).sort_index()
    assert s.index.is_unique and (s > 0).all()
    return s


def overnight(close, dates):
    """Per A-share day: the summed return of the US sessions dated from the previous A-share day up to the day before, and whether it is large."""
    r = close.pct_change().dropna()
    stamp, total = r.index.to_numpy(), np.r_[0.0, np.cumsum(r.to_numpy())]
    before = np.searchsorted(stamp, dates.to_numpy(), side="left")
    move = np.r_[0.0, total[before[1:]] - total[before[:-1]]]
    big = np.zeros(len(dates), dtype=bool)
    for d in range(1, len(dates)):
        k = before[d]
        if k >= WINDOW and before[d] > before[d - 1]:
            big[d] = abs(move[d]) > LEVEL * r.to_numpy()[k - WINDOW : k].std()
    return move, big


def triggers(p):
    """One row per A-share day: the overnight moves and the four event flags."""
    dates = p.dates
    t = pd.DataFrame(index=dates)
    t["nasdaq"], t["XN"] = overnight(index("ixic"), dates)
    t["semis"], t["XS"] = overnight(index("sox"), dates)
    with np.errstate(invalid="ignore"):
        ratio = p.mid[1:] / p.close[:-1] - 1.0
    ok = np.isfinite(ratio)
    local = np.r_[0.0, np.where(ok, ratio, 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)]
    t["local"] = local
    t["XC"] = False
    for d in range(WINDOW, len(dates)):
        t.iloc[d, t.columns.get_loc("XC")] = abs(local[d]) > LEVEL * local[d - WINDOW : d].std()
    rng = np.random.default_rng(SEED)
    t["XR"] = False
    for year, rows in t.groupby(t.index.year):
        chosen = rng.choice(len(rows), size=int(rows.XN.sum()), replace=False)
        t.loc[rows.index[chosen], "XR"] = True
    return t.rename_axis("date")


def pools(p):
    """Equal-weight close-to-close return of each portfolio's monthly stock pool, per A-share day through 2025."""
    with np.errstate(invalid="ignore"):
        r = np.vstack([np.full((1, p.close.shape[1]), np.nan), p.close[1:] / p.close[:-1] - 1.0])
    months = sorted(p.starts)
    out = {g: pd.Series(np.nan, index=p.dates) for g in GROUPS}
    z = None
    for a, m in enumerate(months):
        try:
            z = prepare(p, m)
        except ValueError:
            pass
        hi = p.starts[months[a + 1]] if a + 1 < len(months) else int(np.searchsorted(p.dates, pd.Timestamp("2026-01-01")))
        for g in GROUPS:
            cols = z.valid[z.pools[g]]
            out[g].iloc[p.starts[m] : hi] = np.nanmean(r[p.starts[m] : hi][:, cols], axis=1)
    return pd.DataFrame(out)


def month(p, market, models, drift, flags, m):
    """group -> (500, settings, fields): W2 and the four event settings."""
    z, calendars, common = inputs(p, market, models, drift, m)
    checks = [calendars[2]] + [calendars[2] | np.ascontiguousarray(flags[k].to_numpy()[z.ii]) for k in SETTINGS[1:]]
    return {g: np.stack([replay(z.books[g], PERIOD[g], c, 1.0, *common) for c in checks], axis=1) for g in GROUPS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    flags = triggers(p)
    flags.to_csv(HERE / "triggers.csv", float_format="%.6f")
    pools(p).rename_axis("date").to_csv(HERE / "pool_returns.csv", float_format="%.6f")
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, flags, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
