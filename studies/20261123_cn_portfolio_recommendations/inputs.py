"""Build monthly inputs from the local research archives. All raw records stay local."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "hedging_20261123"))
from portfolio_methods import sector_policy as sector
from portfolio_methods.anniversary import date_table
from portfolio_methods.calendar_risk import month_number

P3 = sector.P3
CACHE = ROOT / "outputs" / HERE.name
MONTHS = CACHE / "months"
FIELDS = ("S", "sd", "adv", "lim", "dm")
PARTS = ("h1315", "h1617", "early", "late")


def date_label(w):
    n = month_number(w)
    return f"{n // 12:04d}-{n % 12 + 1:02d}"


def load_archive(part):
    folder = P3 / ("final_book292" if part == "h1315" else "final_book283")
    feat = pd.read_csv(
        P3 / f"final_book314/feats_{part}.csv", dtype={"code": str, "window": str}
    )
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as z:
        np.testing.assert_array_equal(feat.window, z["window"].astype(str))
        paths = {k: z[k] for k in ("S", "sd", "adv", "lim", "p0", "mk")}
    with np.load(folder / f"cal_{part}.npz") as z:
        cal, rc, cidx, first = (z[k] for k in ("cal", "Rc", "cidx", "first"))
        paths["dm"] = z["dm"]
    codes = np.unique(feat.code)
    np.testing.assert_array_equal(codes[cidx], feat.code)
    np.testing.assert_allclose(feat.adv, paths["adv"][:, 0], rtol=1e-6)
    return feat, paths, cal, rc, codes, first


def save_month(label, part, j, code, industry, paths, cal, rc, all_codes, first):
    if len(set(code)) != len(code):
        raise ValueError(f"Repeated name in issuance {label}")
    idx = np.searchsorted(all_codes, code)
    np.testing.assert_array_equal(all_codes[idx], code)
    start = np.searchsorted(cal, int(label.replace("-", "")) * 100 + 1)
    if start < 60:
        raise ValueError(f"Incomplete market history {label}")
    hist = rc[idx, start - 60 : start].astype(float)
    hist -= hist.mean(axis=1, keepdims=True)
    # Only information before the calendar month is available for beta ranking.
    hist[start - first[idx] < 20] = 0.0
    np.savez(
        MONTHS / f"{label}.npz",
        part=part,
        cohort=j,
        first_session=cal[start],
        code=np.asarray(code, dtype=str),
        industry=np.asarray(industry, dtype=str),
        history=hist,
        **paths,
    )


def market_week_ends():
    dates = pd.read_csv(
        ROOT / "data/prices/sh000300.csv", usecols=["date"], parse_dates=["date"]
    ).date
    return (
        dates.groupby(dates.dt.to_period("W-SUN"))
        .max()
        .dt.strftime("%Y%m%d")
        .astype(int)
        .to_numpy()
    )


@lru_cache(maxsize=None)
def source_quotes(code):
    for folder in (
        "data_ext/stocks",
        "data/stocks",
        "data_ext2/stocks",
        "data_ext3/stocks",
        "data/stocks_ohlc",
    ):
        path = ROOT / folder / f"{code}.csv"
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            usable = stream.read(5) == b"date,"
        if usable:
            q = pd.read_csv(path, usecols=["date", "close"]).sort_values("date")
            if q.date.duplicated().any():
                raise ValueError(f"Duplicated trading dates {path}")
            return q.date.str.replace("-", "", regex=False).astype(
                int
            ).to_numpy(), q.close.to_numpy()
    return np.array([], dtype=int), np.array([])


def supplemental(source, labels, calendar_data, snapshot, industry):
    cal, rc, all_codes, first = calendar_data
    meta = pd.read_csv(P3 / f"{source}_meta.csv", dtype=str)
    meta["month"] = meta.window.map(date_label)
    weeks = market_week_ends()
    with np.load(P3 / f"{source}.npz") as z:
        raw = {k: z[k] for k in ("S", "sd", "adv", "lim", "mask")}
    extra = source == "dl9_call_RA_train"
    for label in labels:
        rows = meta.query("month == @label and market == 'real'").sort_values("code")
        names = rows.code.to_numpy(dtype=str)
        if len(rows) == 0 or not set(names) <= set(industry):
            raise ValueError(f"Unidentified roster in {source} {label}")
        fields = {
            k: np.zeros((len(rows), 260), dtype=int if k == "dm" else float)
            for k in FIELDS
        }
        keep = np.ones(len(rows), dtype=bool)
        for i, (row, code) in enumerate(zip(rows.index, names)):
            dates, close = source_quotes(code)
            begin = np.searchsorted(dates, int(label.replace("-", "")) * 100 + 1)
            ds, spot = dates[begin : begin + 260], close[begin : begin + 260]
            n = len(ds)
            if n and ds[0] // 100 != int(label.replace("-", "")):
                keep[i] = False
                continue
            if n != 260:
                raise ValueError(f"Missing source path for {code} {label}")
            spot = spot / spot[0]
            known = int(raw["mask"][row].sum())
            np.testing.assert_allclose(
                spot[:known],
                raw["S"][row, :known],
                rtol=0.0001,
                atol=0.00002,
                err_msg=f"{source} {code} {label}",
            )
            fields["dm"][i], fields["S"][i] = ds, spot
            for k in ("sd", "adv", "lim"):
                fields[k][i, :known] = raw[k][row, :known]
                if extra:
                    c = np.searchsorted(all_codes, code)
                    dates_in_calendar = np.searchsorted(cal, ds)
                    np.testing.assert_array_equal(cal[dates_in_calendar], ds)
                    old = snapshot[k][c, dates_in_calendar[:known]]
                    overlap = np.isfinite(old)
                    if k == "adv":
                        np.testing.assert_allclose(
                            np.maximum(raw[k][row, :known][overlap], 1e6),
                            old[overlap],
                            rtol=1e-6,
                            atol=0,
                        )
                    else:
                        np.testing.assert_allclose(
                            raw[k][row, :known][overlap],
                            old[overlap],
                            rtol=1e-6,
                            atol=0,
                        )
                if known < n:
                    if not extra:
                        raise ValueError(
                            f"Incomplete source contract for {code} {label}"
                        )
                    c = np.searchsorted(all_codes, code)
                    t = np.searchsorted(cal, ds[known:])
                    np.testing.assert_array_equal(cal[t], ds[known:])
                    tail = snapshot[k][c, t]
                    if not np.isfinite(tail).all():
                        raise ValueError(
                            f"Missing verified daily input {k} {code} {label}"
                        )
                    fields[k][i, known:] = tail
        fields["adv"] = np.maximum(fields["adv"], 1e6)
        fields["mk"] = np.isin(fields["dm"], weeks)
        save_month(
            label,
            "supplement",
            int(label.replace("-", "")),
            names[keep],
            [industry[c] for c in names[keep]],
            {k: v[keep] for k, v in fields.items()},
            cal,
            rc,
            all_codes,
            first,
        )


def build():
    MONTHS.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(P3 / "final_book314/feats_late.csv", dtype=str)
    industry = p.drop_duplicates("code").set_index("code").ind.to_dict()
    all_codes = np.array(sorted(industry))
    with np.load(P3 / "final_book283/cal_late.npz") as z:
        cal, rc, first = (z[k] for k in ("cal", "Rc", "first"))
    snapshots = {
        k: np.full(rc.shape, np.nan, dtype=np.float32) for k in ("sd", "adv", "lim")
    }
    for part in PARTS:
        feat, paths, pc, pr, codes, pf = load_archive(part)
        names, inds, windows = (
            feat[k].to_numpy(dtype=str) for k in ("code", "ind", "window")
        )
        if part != "h1315":
            c = np.searchsorted(all_codes, names)
            for lo in range(0, len(names), 1000):
                sl = slice(lo, lo + 1000)
                dm = paths["dm"][sl]
                row, col = np.where(dm > 0)
                t = np.searchsorted(cal, dm[row, col])
                for k, grid in snapshots.items():
                    grid[c[sl][row], t] = paths[k][sl][row, col]
        for j, w in enumerate(np.unique(windows)):
            label = date_label(w)
            if w == "last1y" or int(label[:4]) > 2024:
                continue
            idx = np.flatnonzero(windows == w)
            save_month(
                label,
                part,
                j,
                names[idx],
                inds[idx],
                {k: v[idx] for k, v in paths.items()},
                pc,
                pr,
                codes,
                pf,
            )
        print("Archived", part, flush=True)
    data = (cal, rc, all_codes, first)
    supplemental(
        "dl9_call290_h1617",
        [f"2016-{m:02d}" for m in range(1, 5)],
        data,
        snapshots,
        industry,
    )
    supplemental(
        "dl9_call_RA_train",
        [f"{y}-{m:02d}" for y in (2018, 2019, 2020) for m in (1, 7)],
        data,
        snapshots,
        industry,
    )
    print("Supplemental cohorts verified", flush=True)


if __name__ == "__main__":
    build()
