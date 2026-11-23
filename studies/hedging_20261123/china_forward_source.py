"""Read-only WRDS 2026 freshness audit. Licensed source rows stay outside Git."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from provider_audit import OUT, connect
from split_policy import HERE

CACHE = OUT / "china_forward_source"
CUTOFF = "2026-11-23"
FUNDS = ["159915", "510500"]
CHECKS = {
    "sz_a_daily": ("csmar_trade.trdnew_dalyr", "trddt", "markettype in (4,16)", "stkcd", False),
    "sz_a_valid_total_cap": ("csmar_trade.trdnew_dalyr", "trddt", "markettype in (4,16) and dsmvtll>0", "stkcd", False),
    "sz_a_actions_ex": ("csmar_trade.trdnew_cptl", "exdistdt", "markettype in (4,16)", "stkcd", False),
    "all_fund_actions_ex": ("csmar_funds.fund_funddividend", "secondaryexdividenddate", "true", "symbol", True),
}
for code in FUNDS:
    CHECKS[code + "_daily"] = ("csmar_funds.fund_mkt_quotation", "tradingdate", f"symbol='{code}'", "symbol", False)
    CHECKS[code + "_actions_ex"] = ("csmar_funds.fund_funddividend", "secondaryexdividenddate", f"symbol='{code}'", "symbol", True)


def wrds():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    with connect() as con, con.cursor() as q:
        q.execute("SET LOCAL statement_timeout='120s'")
        for name, (table, day, filt, code, num) in CHECKS.items():
            first, last, low = (20260101,20261123,20240101) if num else ("2026-01-01",CUTOFF,"2024-01-01")
            q.execute(f"""SELECT max({day}), count(*) filter (where {day}>=%s),
                count(distinct {code}) filter (where {day}>=%s),
                count(distinct {day}) filter (where {day}>=%s)
                FROM {table} WHERE ({filt}) AND {day} BETWEEN %s AND %s""",
                (first,first,first,low,last))
            most,n,syms,days = q.fetchone()
            rows.append(dict(series=name,provider=table,last_in_2024_to_cutoff=str(most) if most else None,
                rows_2026=n,symbols_2026=syms,dates_2026=days))
            print(rows[-1],flush=True)
        q.execute("""SELECT distinct table_schema,table_name from information_schema.tables
              where table_schema like 'csmar%' and (table_name like '%minut%'
               or table_name like '%intraday%' or table_name like '%highfreq%') order by 1,2""")
        readable = q.fetchall()
    f = pd.DataFrame(rows)
    f.to_csv(HERE/"china_forward_source_wrds.csv",index=False)
    (CACHE/"wrds.json").write_text(json.dumps(dict(retrieved=datetime.now(timezone.utc).isoformat(),
        cutoff=CUTOFF,results=rows,intraday_named_tables=readable),indent=2))


if __name__ == "__main__":
    wrds()
