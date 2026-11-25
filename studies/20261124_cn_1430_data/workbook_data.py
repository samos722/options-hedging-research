"""Generate small display tables from the validated parquet for the local Excel filter view."""

import json

import numpy as np
import pandas as pd
from sources import CACHE, OUT

if __name__ == "__main__":
    d = pd.read_parquet(
        OUT / "prices_963_qfq.parquet",
        columns=[
            "code",
            "name",
            "date",
            "session_status",
            "market_closed_before_1430",
            "price_1430_raw",
            "mid_min_raw",
            "mid_max_raw",
            "price_kind",
            "last_active_bar_end",
            "mid_source",
            "needs_close",
            "needs_1430",
        ],
    )
    d["year"] = d.date.dt.year
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    d["code"] = d.code + ".SZ"

    def selected(mask, cols):
        return d.loc[mask, cols].values.tolist()

    diff = (10000 * (d.mid_max_raw - d.mid_min_raw) / d.price_1430_raw).round(2)
    d["diff"] = diff
    d["reason"] = np.where(d.market_closed_before_1430, "市场提前收盘", "个股盘中停牌")
    y = pd.read_csv(OUT / "years.csv")
    y["earlier_trade"] = (
        y.year.map(
            d[d.price_kind.isin(["last_traded_mark", "one_price_witness"])].groupby("year").size()
        )
        .fillna(0)
        .astype(int)
    )
    arr = y[
        [
            "year",
            "eligible",
            "paired",
            "missing_1430",
            "missing_close",
            "partial_halt",
            "earlier_trade",
            "bar_label_disagree",
            "added_pairs",
        ]
    ].values.tolist()
    payload = {
        "annual": arr,
        "halts": selected(d.session_status.eq("partial_halt_1430"), ["code", "name", "date", "reason"]),
        "wide": selected(
            diff.gt(100),
            [
                "code",
                "name",
                "date",
                "price_1430_raw",
                "mid_min_raw",
                "mid_max_raw",
                "diff",
                "mid_source",
            ],
        ),
        "marks": selected(
            d.price_kind.isin(["last_traded_mark", "one_price_witness"]),
            ["code", "name", "date", "price_1430_raw", "last_active_bar_end", "mid_source"],
        ),
    }
    with open(CACHE / "workbook_views.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
