"""Check every dividend/capitalization event in the two sessions beyond the daily factor archive."""

import pandas as pd
from bulk import request
from sources import CACHE, END, roster

if __name__ == "__main__":
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    params = {
        "reportName": "RPT_SHAREBONUS_DET",
        "columns": "SECUCODE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB,BONUS_IT_RATIO,IMPL_PLAN_PROFILE",
        "filter": "(EX_DIVIDEND_DATE>='2026-11-23')(EX_DIVIDEND_DATE<='2026-11-24')",
        "pageSize": 500,
    }
    reply = request(url, params=params).json()["result"]
    assert reply["pages"] == 1
    dist = pd.DataFrame(reply["data"])
    dist["date"] = dist.EX_DIVIDEND_DATE.str[:10]
    dist = dist[dist.SECUCODE.isin({c + ".SZ" for c in roster()})].set_index(["SECUCODE", "date"])
    rows = []
    for c in roster():
        acts = pd.read_parquet(CACHE / "actions" / (c + ".parquet")).sort_values("d")
        acts["f"] = acts.f.astype(float)
        acts["ratio"] = acts.f / acts.f.shift()
        for a in acts[
            (acts.d > "2026-11-20") & (acts.d <= END) & (acts.ratio.sub(1).abs() > 1e-9)
        ].itertuples():
            daily = (
                pd.read_parquet(CACHE / "raw_daily" / (c + ".parquet")).set_index("date").sort_index()
            )
            prev = float(daily.loc[daily.index < a.d, "close"].iloc[-1])
            e = dist.loc[(c + ".SZ", a.d)]
            cash = float(e.PRETAX_BONUS_RMB) / 10
            shares = 0 if pd.isna(e.BONUS_IT_RATIO) else float(e.BONUS_IT_RATIO) / 10
            # Per-share cash for ex-price pricing includes the issuer's repurchased shares
            # in the denominator. Issuer notices 2026-031 and 2026-129 give these amounts.
            effective = {"301267": 0.0991038, "301308": 2.1683782}.get(c, cash)
            ex_ref = (prev - effective) / (1 + shares)
            assert abs(prev / a.ratio - ex_ref) < 0.00001, (c, prev, a.ratio, ex_ref)
            rows.append((c + ".SZ", a.d, prev, cash, effective, shares, a.ratio, ex_ref))
    assert set(dist.index) == {(r[0], r[1]) for r in rows}
    out = pd.DataFrame(
        rows,
        columns=[
            "code",
            "ex_date",
            "previous_close",
            "declared_cash",
            "cash_for_ex_price",
            "bonus_shares_per_share",
            "factor_ratio",
            "reference_ex_price",
        ],
    )
    out.to_csv(CACHE / "recent_actions_checked.csv", index=False)
    print(out.to_string(index=False))
