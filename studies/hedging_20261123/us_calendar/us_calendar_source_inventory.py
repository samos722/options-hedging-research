"""Live read-only access/range and historical fixed-formation receipts, without strategy outcomes."""

import psycopg2
import pandas as pd
from provider_audit import OUT, connect
from split_policy import HERE
from us_market_data.us_long_pool import dates_for, opening, draws, starts
from us_option_pilot import cached, source_connection

PRIVATE = OUT / "us_calendar_source_recovery" / "inventory"
YEARS = (2019, 2021, 2023, 2025)
CATALOG = """SELECT n.nspname AS schema,c.relname AS relation,c.relkind AS kind,
  has_schema_privilege(n.oid,'USAGE') AS schema_usage,has_table_privilege(c.oid,'SELECT') AS rel_select,
  CASE WHEN c.relkind='v' THEN pg_get_viewdef(c.oid,true) END AS view_definition
  FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON c.relnamespace=n.oid
  WHERE c.relkind IN ('r','p','v','m','f') AND
  (c.relname IN ('opprcd2025','secprd2025') OR
   (n.nspname LIKE 'optionm%%' AND c.relname LIKE 'opprcd%%2025%%') OR
   (n.nspname LIKE 'cboe%%' AND c.relname IN ('optprice_2025','ivlisted_2025')))
  ORDER BY n.nspname,c.relname"""


def inventory():
    with source_connection():
        catalog = cached("catalog", CATALOG, (), PRIVATE)
        days = sorted(
            set(d for s in starts(2025) if s >= "2025-08-25" for d in dates_for(s)[0])
        )
        canonical = {}
        counts = {}
        for table in ("opprcd2025", "secprd2025"):
            limits = cached(
                "fresh_range_" + table,
                f"SELECT min(date) AS first,max(date) AS last FROM optionm_all.{table}",
                (),
                PRIVATE,
                300,
            )
            canonical[table] = limits.iloc[0].to_dict()
            q = cached(
                "calendar_presence_" + table,
                f"""SELECT d::date AS date,EXISTS(
               SELECT 1 FROM optionm_all.{table} a WHERE a.date=d::date) AS observed
               FROM unnest(%s::date[]) AS t(d) ORDER BY d""",
                (days,),
                PRIVATE,
                300,
            )
            assert set(q.observed).issubset({"t", "f"})
            counts[table] = dict(zip(q.date, q.observed.eq("t")))
        # Recheck both underlying-market sources independently of option availability.
        stock = cached(
            "spy_december",
            """SELECT count(*) AS sessions,min(dlycaldt) AS first,
            max(dlycaldt) AS last FROM crsp.dsf_v2 WHERE permno=84398 AND ticker='SPY'
            AND dlycaldt BETWEEN '2025-09-02' AND '2025-12-17' AND dlyvol>0""",
            (),
            PRIVATE,
        )
    source_rows = []
    with connect() as c:
        c.set_session(readonly=True)
        for r in catalog.itertuples():
            relation = f"{r.schema}.{r.relation}"
            with c.cursor() as cur:
                try:
                    cur.execute("SET LOCAL statement_timeout='30s'")
                    cur.execute("SELECT 1 FROM " + relation + " LIMIT 1")
                    observed = cur.fetchone() is not None
                    sqlstate = "readable"
                except psycopg2.Error as ex:
                    sqlstate = ex.pgcode
                    observed = False
                    c.rollback()
            same_base = r.kind == "v" and f"optionm_all.{r.relation}" in str(
                r.view_definition
            )
            row = dict(
                schema=r.schema,
                relation=r.relation,
                kind=r.kind,
                schema_usage=r.schema_usage,
                table_select=r.rel_select,
                actual_select=sqlstate,
                nonempty_sample=observed,
                alias_of_canonical=same_base,
            )
            if r.schema == "optionm_all" or same_base:
                row.update(canonical[r.relation])
            source_rows.append(row)
    pd.DataFrame(source_rows).to_csv(
        HERE / "us_calendar_source_entitlements.csv", index=False
    )
    late = []
    for s in starts(2025):
        if s < "2025-08-25":
            continue
        d, _ = dates_for(s)
        p, m = opening(s)
        draw = draws(s, p)
        for n, ids in draw.items():
            cap = pd.read_csv(HERE / "us_long_2025_capacity.csv").query(
                "start==@s and names==@n and size_rule=='oi_10pct'"
            )
            assert len(cap) == 1
            late.append(
                dict(
                    start=s,
                    terminal=d[-1],
                    names=n,
                    formation_status=cap.status.item(),
                    raw_eligible=m["raw_eligible"],
                    prior_oi_match=m["prior_matching_oi"],
                    adv20_and_oi=m["eligible_adv_and_oi"],
                    fixed_members=0 if ids is None else len(ids),
                    option_days=sum(counts["opprcd2025"][day] for day in d),
                    underlying_days=sum(counts["secprd2025"][day] for day in d),
                    missing_option_dates="|".join(
                        day for day in d if not counts["opprcd2025"][day]
                    ),
                    horizons_required=len(d),
                    spy_sep_dec_sessions=int(stock.sessions.item()),
                )
            )
    pd.DataFrame(late).to_csv(HERE / "us_calendar_source_late2025.csv", index=False)
    for r in source_rows:
        print(r, flush=True)
    print(
        "late",
        len(late),
        pd.DataFrame(late)
        .groupby(["formation_status", "option_days", "underlying_days"])
        .size(),
        flush=True,
    )


if __name__ == "__main__":
    inventory()
