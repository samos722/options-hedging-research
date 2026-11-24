"""Confirm slash share classes from signed NYSE master, CRSP and a daily level-one link."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import sleep
from unittest.mock import patch

import numpy as np
import pandas as pd
import psycopg2

from us_option_pilot import cached, source_connection
from us_portfolios.us_persistent_source_2017 import DATES, bind, private_root, snapshot, universe
from us_market_data.us_style_checks import source_csv


def candidates(start, day, market, gaps):
    rt = private_root(start)
    root = rt / "slash_class"
    tag = day.replace("-", "")
    links = source_csv(rt, "link")
    links = links[links.date.eq(day)]
    assets = market.loc[market.date.eq(day)].set_index("permno")
    names = []
    for r in gaps.itertuples():
        if r.reason != "identity":
            continue
        link = links[links.permno.eq(r.permno)]
        if len(link) != 1:
            continue
        item = link.iloc[0]
        stock = assets.loc[r.permno]
        stem, ext = item.sym_root, item.sym_suffix
        if (
            not isinstance(ext, str)
            or not ext.isalpha()
            or not ext.isupper()
            or ext != item.shrcls
            or stem != stock.ticker
            or stock.ticker != item.ticker
            or item.match_lvl != 1
            or item.cusip != item.ncusip
            or stock.cusip != item.cusip
        ):
            continue
        names.append((r.permno, stem, ext, stock.cusip))
    if not names:
        return []
    stems = sorted({n[1] for n in names})
    mm = cached(
        "master_" + tag,
        f"""SELECT date,symbol_15,cta_symbol,sym_root,sym_suffix,cusip,sec_type,test_symbol_flag
            FROM taqm_2017.mastm_{tag} WHERE sym_root=ANY(%s) OR left(cusip,8)=ANY(%s)
            ORDER BY symbol_15""",
        (stems, sorted({n[3] for n in names})),
        root,
    )
    assert mm.date.eq(day).all()
    found = []
    for permno, stem, ext, c8 in names:
        records = mm[
            mm.cusip.str[:8].eq(c8) | (mm.sym_root.eq(stem) & mm.sym_suffix.eq(ext))
        ]
        siblings = mm[
            mm.sym_root.eq(stem) & mm.sec_type.eq("A") & mm.test_symbol_flag.eq("N")
        ]
        if len(records) != 1 or len(siblings) < 2:
            continue
        record = records.iloc[0]
        if not (
            record.symbol_15.split() == [stem, ext]
            and record.cta_symbol == stem + "/" + ext
            and record.cusip[:8] == c8
            and len(record.cusip) == 9
            and record.test_symbol_flag == "N"
            and record.sec_type == "A"
            and siblings.cusip.str[:8].is_unique
            and siblings.sym_suffix.is_unique
        ):
            continue
        assert record.sym_root == stem and record.sym_suffix == ext
        found.append((permno, stem, ext))
    return found


def build(start):
    days, _, _, _, _, _, _, market, _ = universe(start)
    strict = snapshot(start)
    output = strict.copy()
    output["slash_class"] = False
    rt = private_root(start) / "slash_class"
    rt.mkdir(exist_ok=True, parents=True)
    for day, g in strict.loc[strict.mid.isna()].groupby("date"):
        rows = candidates(start, day, market, g)
        if not rows:
            continue
        tag = day.replace("-", "")
        qt = cached(
            "nbbo_" + tag,
            f"""WITH recent AS (
            SELECT sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
                trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
                dense_rank() OVER (PARTITION BY sym_root,sym_suffix ORDER BY time_m DESC) AS r
            FROM taqm_2017.complete_nbbo_{tag} WHERE sym_root=ANY(%s) AND sym_suffix=ANY(%s)
            AND time_m>='15:44:00' AND time_m<='15:45:00')
            SELECT sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
                qu_cond,nbbo_qu_cond,qu_source,natbbo_ind,count(*) records FROM recent WHERE r=1
                GROUP BY sym_root,sym_suffix,time_m,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,qu_cond,nbbo_qu_cond,qu_source,natbbo_ind
                ORDER BY sym_root,sym_suffix,time_m,best_bid,best_ask""",
            (sorted({r[1] for r in rows}), sorted({r[2] for r in rows})),
            rt,
            timeout_seconds=300,
        )
        for permno, stem, ext in rows:
            index = output.index[output.date.eq(day) & output.permno.eq(permno)]
            assert len(index) == 1 and np.isnan(output.loc[index, "mid"].item())
            restored = bind(
                output.loc[index].assign(
                    verified_map=True, strict_map=True, root=stem, suffix=ext
                ),
                qt,
            ).iloc[0]
            for key in [
                "native_time",
                "age_sec",
                "mid",
                "states",
                "reason",
                "verified_map",
                "strict_map",
                "root",
                "suffix",
            ]:
                output.loc[index, key] = restored[key]
            output.loc[index, "slash_class"] = True
        print("Slash class checked", day, flush=True)
    assert (
        len(output) == len(strict)
        and not (strict.mid.notna() & output.slash_class).any()
    )
    pd.testing.assert_series_equal(
        output.loc[~output.slash_class, "mid"], strict.loc[~output.slash_class, "mid"]
    )
    return output


def acquire(start):
    for attempt in range(3):
        try:
            with source_connection():
                t = build(start)
            break
        except (psycopg2.OperationalError, psycopg2.errors.QueryCanceled):
            if attempt == 2:
                raise
            sleep(2**attempt)
    rt = private_root(start) / "slash_class"
    path = rt / "snapshot.csv"
    tmp = path.with_suffix(".tmp")
    t.to_csv(tmp, index=False)
    tmp.replace(path)
    meta = dict(
        rows=len(t),
        sha256=sha256(path.read_bytes()).hexdigest(),
        identity_verified=int(t.slash_class.sum()),
        usable=int((t.slash_class & t.mid.notna()).sum()),
    )
    tmp = rt / "manifest.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(rt / "manifest.json")
    print("Signed slash class", start, meta["usable"], flush=True)


def read(start):
    rt = private_root(start) / "slash_class"
    path = rt / "snapshot.csv"
    sig = json.loads((rt / "manifest.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == sig["sha256"]
    t = pd.read_csv(
        path, keep_default_na=True, dtype={"root": "string", "suffix": "string"}
    )
    assert len(t) == sig["rows"] and t.slash_class.sum() == sig["identity_verified"]
    assert (t.slash_class & t.mid.notna()).sum() == sig["usable"]
    return t


def verify(start):
    t = read(start)
    rebuilt = build(start)
    np.testing.assert_allclose(t.mid, rebuilt.mid, atol=1e-12, rtol=0, equal_nan=True)
    pd.testing.assert_frame_equal(
        t[["date", "permno", "slash_class", "reason"]],
        rebuilt[["date", "permno", "slash_class", "reason"]],
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("mode", choices=["acquire", "verify"])
    ap.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--starts", nargs="+", choices=DATES, default=DATES)
    a = ap.parse_args()
    if a.mode == "acquire":
        with ThreadPoolExecutor(a.workers) as exe:
            list(exe.map(acquire, a.starts))
    else:
        with patch(
            "us_option_pilot.connect", side_effect=AssertionError("offline checks")
        ):
            for start in a.starts:
                verify(start)
