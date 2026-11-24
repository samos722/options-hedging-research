"""Independent WRDS/CSMAR pilot against supplied daily prices; no source overwrites.

Credentials are resolved by libpq from the configured local password file.
Licensed observations and their manifest stay in gitignored outputs.
"""
import hashlib
import json
import os
import sys
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2

import replay
from split_policy import CMS, HERE, P3

OUT = CMS/"outputs/data_validation_20261123"
TARGETS = ["000009", "000155", "000938", "002131", "002349", "300180", "000333", "002594", "300750"]


def connect():
    entries = []
    default = (Path(os.environ.get("APPDATA", Path.home())) / "postgresql" / "pgpass.conf"
               if os.name == "nt" else Path.home() / ".pgpass")
    passfile = Path(os.environ.get("PGPASSFILE", str(default))).expanduser()
    for line in passfile.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            fields = line.split(":")
            if "wrds" in fields[0].lower():
                entries.append(fields)
    if not entries:
        raise RuntimeError("No existing WRDS entry in local libpq configuration")
    host, port, db, user = entries[0][:4]
    c = psycopg2.connect(host=host, port=port if port != "*" else 9737,
        dbname=db if db != "*" else "wrds", user=user, passfile=str(passfile), sslmode="require", connect_timeout=15)
    c.set_session(readonly=True)
    return c


def selected_codes():
    meta = pd.read_csv(P3/"dl9_callH1315_real_meta.csv", dtype={"code": str})
    pool = np.array(sorted(set(meta.code)-set(TARGETS)))
    random = np.random.default_rng(2026112303).choice(pool, 7, replace=False).tolist()
    return sorted(set(TARGETS+random))


def fetch(codes, tag="pilot"):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f"csmar_{tag}.csv"
    manifest_path = OUT/f"csmar_{tag}_manifest.json"
    if tag == "pilot":
        manifest_path = OUT/"csmar_manifest.json"
    if path.exists() and manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m["sha256"]
        assert m["codes"] == codes
        return pd.read_csv(path, dtype={"stkcd": str}, parse_dates=["trddt"])
    query = """SELECT stkcd, trddt, trdsta, filling, opnprc, hiprc, loprc, clsprc,
        dnshrtrd, dnvaltrd, dretwd, dretnd, adjprcwd, adjprcnd,
        precloseprice, limitdown, limitup, limitstatus
        FROM csmar_trade.trdnew_dalyr WHERE stkcd = ANY(%s)
        AND trddt >= %s::date AND trddt <= %s::date ORDER BY stkcd, trddt"""
    c = connect()
    try:
        with c.cursor() as q:
            q.execute("SET LOCAL statement_timeout = '90s'")
            sql = q.mogrify(query, (codes, "2013-01-01", "2026-10-30")).decode()
            staging = path.with_suffix(".staging.csv")
            with staging.open("w") as f:
                q.copy_expert("COPY ("+sql+") TO STDOUT WITH CSV HEADER", f)
            q.execute("""select a.attname, col_description(a.attrelid,a.attnum)
                from pg_attribute a where a.attrelid=to_regclass('csmar_trade.trdnew_dalyr')
                and a.attnum>0 and not a.attisdropped order by a.attnum""")
            fields = dict(q.fetchall())
        d = pd.read_csv(staging, dtype={"stkcd": str}, parse_dates=["trddt"])
        assert len(d) and not d.duplicated(["stkcd", "trddt"]).any()
        staging.replace(path)
        manifest = dict(provider="WRDS / CSMAR", table="csmar_trade.trdnew_dalyr", query=sql,
            retrieved_utc=datetime.now(timezone.utc).isoformat(), source_vintage="unknown; current WRDS snapshot",
            parser="pandas CSV; database numeric values exported without client arithmetic", fields=fields,
            codes=codes, rows=len(d), first_date=str(d.trddt.min().date()), last_date=str(d.trddt.max().date()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            use="Local research under existing WRDS entitlement; raw rows excluded from Git")
        manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
        return d
    finally:
        c.close()


def compare(d, tag="pilot", quiet=False):
    summaries, discrepancies = [], []
    for code, ref in d.groupby("stkcd", sort=True):
        ref = ref.set_index("trddt").sort_index()
        row = dict(code=code, reference_rows=len(ref), reference_positive_volume_rows=int((ref.dnshrtrd>0).sum()), reference_first=str(ref.index.min().date()),
                   reference_last=str(ref.index.max().date()))
        try:
            local, source = replay.quote(code)
        except (AssertionError, ValueError):
            row["local_status"] = "no_readable_adjusted_path"
            summaries.append(row)
            continue
        assert local.index.is_unique
        row.update(local_status="readable", local_source=source, local_rows=len(local),
            local_last=str(local.index.max().date()))
        joined = local.join(ref, how="inner")
        row["overlap"] = len(joined)
        eligible = ref.loc[(ref.dnshrtrd>0)&(ref.index>=local.index.min())&(ref.index<=local.index.max())]
        row["reference_trading_dates_missing_locally"] = len(eligible.index.difference(local.index))
        row["local_dates_with_reference_zero_volume"] = int(joined.dnshrtrd.eq(0).sum())
        amount_rel = (joined.amount-joined.dnvaltrd).abs()/joined.dnvaltrd.replace(0, np.nan)
        row["amount_max_relative_error"] = amount_rel.max()
        row["amount_median_relative_error"] = amount_rel.median()
        row["amount_error_gt_1bp_count"] = int((amount_rel > .0001).sum())
        # Compare on identical consecutive endpoints, not over dissimilar missing-day calendars.
        comparable = pd.DataFrame({"local": joined.close, "csmar": joined.adjprcwd}).pct_change(fill_method=None)
        error = (comparable.local-comparable.csmar)*1e4
        # Local adjusted prices rounded to cents imply a date-varying return tolerance.
        tol = (0.005/joined.close.shift()+0.005*joined.close/joined.close.shift()**2)*1e4+0.01
        row["adjusted_return_median_abs_error_bp"] = error.abs().median()
        row["adjusted_return_p99_abs_error_bp"] = error.abs().quantile(.99)
        row["adjusted_return_max_abs_error_bp"] = error.abs().max()
        row["adjusted_return_gt_rounding_count"] = int((error.abs()>tol).sum())
        row["adjusted_return_gt_10bp_count"] = int((error.abs()>10).sum())
        # Future-vintage adjustment levels can differ. Do not compare HFQ price levels.
        try:
            raw, source_raw = replay.quote(code, raw=True)
            rawj = raw.rename(columns={"close":"local_raw"}).join(ref, how="inner")
            diff = (rawj.local_raw-rawj.clsprc).abs()
            row.update(raw_source=source_raw, raw_overlap=len(rawj), raw_close_max_error_yuan=diff.max(),
                       raw_close_error_gt_half_cent_count=int((diff>.0051).sum()),
                       raw_positive_volume_overlap=int((rawj.dnshrtrd>0).sum()),
                       raw_positive_volume_error_count=int(((diff>.0051)&(rawj.dnshrtrd>0)).sum()))
            for dt in diff[diff>.0051].index:
                discrepancies.append(dict(code=code, date=str(dt.date()), kind="raw_close",
                    local=rawj.at[dt,"local_raw"], reference=rawj.at[dt,"clsprc"], error=diff.at[dt]))
        except (AssertionError, ValueError):
            row["raw_source"] = "unavailable"
        for dt in error[error.abs()>np.maximum(tol, 1.)].index:
            discrepancies.append(dict(code=code, date=str(dt.date()), kind="adjusted_return_bp",
                local=comparable.at[dt,"local"]*1e4, reference=comparable.at[dt,"csmar"]*1e4, error=error.at[dt]))
        summaries.append(row)
    s = pd.DataFrame(summaries)
    summary_path = HERE/"provider_audit_summary.csv" if tag=="pilot" else OUT/f"provider_{tag}_summary.csv"
    s.to_csv(summary_path, index=False)
    pd.DataFrame(discrepancies).to_csv(OUT/f"csmar_{tag}_discrepancies.csv", index=False)
    if not quiet:
        print(s[["code","reference_rows","reference_last","local_status","overlap",
                 "raw_close_error_gt_half_cent_count","adjusted_return_gt_10bp_count","amount_error_gt_1bp_count"]].to_string(index=False))
        print("Raw source and discrepancy rows retained locally in", OUT)
    return s


if __name__ == "__main__":
    warnings.filterwarnings("once", category=FutureWarning, module="replay")
    if sys.argv[1:] == ["--check-connection"]:
        with closing(connect()) as connection, connection.cursor() as cursor:
            cursor.execute("SELECT current_database(), current_setting('transaction_read_only'), 1")
            if cursor.fetchone() != ("wrds", "on", 1):
                raise RuntimeError("Expected a read-only transaction on the WRDS database")
        print("WRDS connected (read-only).")
    elif "--universe" in sys.argv:
        codes = pd.read_csv(P3.parent/"codes.csv", dtype=str).code.tolist()
        assert len(set(codes)) == len(codes) == 711
        results = []
        for j in range(0, len(codes), 50):
            batch = codes[j:j+50]
            tag = f"universe_{j//50:02d}"
            d = fetch(batch, tag)
            s = compare(d, tag, quiet=True)
            assert set(s.code) == set(batch)
            results.append(s)
            pd.concat(results).to_csv(HERE/"provider_universe_summary.csv", index=False)
            print("Verified batch", j//50, "stocks", len(s), "raw price observations", int(s.raw_overlap.sum()), flush=True)
    else:
        codes = selected_codes()
        print("Pilot tickers:", ", ".join(codes), flush=True)
        compare(fetch(codes))
