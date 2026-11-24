"""Index original A-share archive score tables without treating grouped-era or paired tails as annual ES."""
import csv
import re
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]/"outputs/stocks/grid711/p3"
# List the original score-table fields. This makes the boundary checkable without copying trade-level inputs.
def catalog():
    rows = []
    for folder in sorted(P3.glob("final_*")):
        if not folder.is_dir():
            continue
        for file in sorted(folder.glob("*.csv")):
            try:
                with file.open(encoding="utf-8-sig",newline="") as f:
                    cols = next(csv.reader(f))
            except (UnicodeError,StopIteration):
                continue
            has_rule = any(c.lower() in {"rule","strategy","method","design","policy","tag","ver","variant"} for c in cols)
            if not has_rule:
                continue
            cost = [c for c in cols if re.search(r"cost|fee|saved|节费",c,re.I)]
            pnl = [c for c in cols if re.search(r"mean|pnl|gain|收益|均值",c,re.I)]
            tail = [c for c in cols if re.search(r"es_|tail|q05|cvar|尾",c,re.I)]
            if not (cost or pnl or tail):
                continue
            labels = [c for c in cols if c.lower() in {"rule","strategy","method","design","policy","tag","ver","variant"}]
            rows.append(dict(archive_file=file.relative_to(P3).as_posix(),rule_fields="|".join(labels),
                             fee_fields="|".join(cost),pnl_fields="|".join(pnl),tail_fields="|".join(tail),
                             year_field="|".join(c for c in cols if c.lower() in {"year","year0","issuance_year","start_year"})))
    return pd.DataFrame(rows)

if __name__=="__main__":
    catalog().to_csv(HERE/"legacy_catalog.csv",index=False,lineterminator="\n")
