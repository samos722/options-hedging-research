# Correct the delivered price table in place, at the user's request of 2026-11-25. The vendor version is kept beside it.

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import panel25

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = ROOT / "data/cn_963_1430_close"
MAIN = FOLDER / "prices_963_qfq.parquet"
BACKUP = panel25.PRICES
OLD_SHA = "27a0f7e22867cd6ea782894466b8511f509cfb7fc34318d56180f15880f8b8bb"
LABEL = "TuShare+exchange_reference_20261125"
PRICE_COLUMNS = ["price_1430_qfq", "close_qfq", "qfq_multiplier"]
CSV_FIELDS = {4: "price_1430_qfq", 5: "close_qfq", 14: "qfq_multiplier"}
CRLF = bytes([13, 10])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(x):
    return "" if x != x else "%.12g" % x


def off_reference(path):
    check = pd.read_parquet(path, columns=["code", "date", "close_raw", "qfq_multiplier"]).dropna().sort_values(["code", "date"])
    t = pd.concat([pd.read_parquet(q) for q in sorted(panel25.OLD.glob("daily_20*.parquet"))], ignore_index=True)
    t["date"] = pd.to_datetime(t.trade_date.astype(str))
    t["code"] = t.ts_code.str[:6]
    check = check.merge(t[["code", "date", "pre_close"]], on=["code", "date"], how="left")
    g = check.groupby("code")
    gap = (check.qfq_multiplier / g.qfq_multiplier.shift()) / (g.close_raw.shift() / check.pre_close) - 1
    return int((gap.abs() > panel25.TOL).sum())


def main():
    if not BACKUP.exists():
        assert sha(MAIN) == OLD_SHA, "the table is not the version registered by study 20"
        shutil.copy2(MAIN, BACKUP)
    assert sha(BACKUP) == OLD_SHA
    d = panel25.steps()
    changed = d[d["replace"]]
    codes = sorted(changed.code.unique())
    scales = {c: panel25.rescale(d[d.code == c].set_index("date")) for c in codes}
    source = pq.ParquetFile(BACKUP)
    tmp = MAIN.with_suffix(".fixing.parquet")
    rows_changed = 0
    fixed = {}
    with pq.ParquetWriter(tmp, source.schema_arrow, compression="zstd") as writer:
        for i in range(source.metadata.num_row_groups):
            table = source.read_row_group(i)
            code = table.column("code")[0].as_py()
            if code in scales:
                f = table.to_pandas()
                assert f.code.nunique() == 1
                s = scales[code].reindex(pd.DatetimeIndex(f.date)).ffill().bfill().to_numpy()
                for name in PRICE_COLUMNS:
                    f[name] = f[name].to_numpy() * s
                touched = (np.abs(s - 1) > 1e-12) & f.qfq_multiplier.notna().to_numpy()
                f.loc[touched, "factor_source"] = LABEL
                rows_changed += int(touched.sum())
                fixed[code] = f
                table = pa.Table.from_pandas(f, schema=source.schema_arrow, preserve_index=False)
            writer.write_table(table)
    # every check below runs on the temporary file, before anything is replaced
    new = pq.ParquetFile(tmp)
    assert new.schema_arrow.equals(source.schema_arrow) and new.metadata.num_row_groups == source.metadata.num_row_groups
    assert new.metadata.num_rows == source.metadata.num_rows
    for i in range(source.metadata.num_row_groups):
        a, b = source.read_row_group(i), new.read_row_group(i)
        code = a.column("code")[0].as_py()
        if code not in scales:
            assert a.equals(b), code
        else:
            same = [n for n in a.schema.names if n not in PRICE_COLUMNS + ["factor_source"]]
            assert a.select(same).equals(b.select(same)), code
    with np.load(ROOT / "outputs" / HERE.name / "20261124_cn_963_intraday/panel.npz") as p:
        dates, panel_codes = pd.DatetimeIndex(p["dates"]), list(p["codes"])
        for code, f in fixed.items():
            j = panel_codes.index(code)
            g = f.set_index("date").reindex(dates)
            for name, key in (("close_qfq", "close"), ("price_1430_qfq", "mid"), ("qfq_multiplier", "factor")):
                assert np.array_equal(g[name].to_numpy(), p[key][:, j], equal_nan=True), (code, name)
    assert off_reference(tmp) == 0
    # yearly CSV exports of the same table: build every patched file in memory first
    before = {c: pd.read_parquet(BACKUP, filters=[("code", "==", c)]).set_index("date") for c in fixed}
    after = {c: f.set_index("date") for c, f in fixed.items()}
    old_rows, patched, header = [], {}, None
    for path in sorted((FOLDER / "年度行情").glob("20*.csv")):
        lines = path.read_bytes().split(CRLF)
        header = header or lines[0]
        out, dirty = [], False
        for line in lines:
            code = line[:6].decode("ascii", "ignore")
            if code in fixed and line[6:10] == b".SZ,":
                cells = line.decode("utf-8").split(",")
                assert len(cells) == 17
                day = pd.Timestamp(cells[3])
                for k, name in CSV_FIELDS.items():
                    assert cells[k] == fmt(before[code].at[day, name]), (path.name, code, day, name, cells[k])
                    cells[k] = fmt(after[code].at[day, name])
                new_line = ",".join(cells).encode("utf-8")
                if new_line != line:
                    old_rows.append(line)
                    dirty = True
                out.append(new_line)
            else:
                out.append(line)
        if dirty:
            patched[path] = CRLF.join(out)
    # all checks passed: replace the table, then the yearly exports
    new.close()
    source.close()
    del new, source, a, b, table
    os.replace(tmp, MAIN)
    kept = FOLDER / "年度行情" / "修正前_20261125_000998.csv"
    if old_rows and not kept.exists():
        kept.write_bytes(CRLF.join([header, *old_rows]) + CRLF)
    for path, body in patched.items():
        part = path.with_suffix(".fixing")
        part.write_bytes(body)
        os.replace(part, path)
    report = dict(date="2026-11-25", stocks=codes, replaced_steps=len(changed), table_rows_changed=rows_changed, csv_rows_changed=len(old_rows),
                  csv_files_changed=sorted(p.name for p in patched), sha256_before=OLD_SHA, sha256_after=sha(MAIN), backup=BACKUP.name,
                  label=LABEL, steps_off_reference_after=off_reference(MAIN))
    (HERE / "raw_fix_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
