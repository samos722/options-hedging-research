"""Independently verify the delivered file's grain, masks, identities and stock-year rollups."""

import hashlib
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sources import CACHE, DATA, END, OUT, roster


def verify():
    names = roster()
    prices = OUT / "prices_963_qfq.parquet"
    pf = pq.ParquetFile(prices)
    calendar = pd.read_parquet(CACHE / "calendar.parquet")
    days = pd.DatetimeIndex(
        pd.to_datetime(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"])
    )
    assert pf.num_row_groups == len(names) and pf.metadata.num_rows == len(names) * len(days)
    coverage = pd.read_csv(OUT / "stock_years.csv", dtype={"code": str}).set_index(["code", "year"])
    seen = set()
    totals = Counter()
    counts = Counter()
    stats = []
    exports = {}
    for i in range(pf.num_row_groups):
        d = pf.read_row_group(i).to_pandas()
        c = d.code.iat[0]
        assert c not in seen and d.code.eq(c).all() and d.name.eq(names[c]).all()
        seen.add(c)
        assert pd.DatetimeIndex(d.date).equals(days)
        exempt = d.session_status.isin(["pre_listing", "suspended"])
        partial = d.session_status.eq("partial_halt_1430")
        assert d.loc[exempt, ["price_1430_qfq", "close_qfq", "qfq_multiplier"]].isna().all().all()
        assert d.loc[partial, "price_1430_qfq"].isna().all()
        assert ((d.price_1430_qfq.isna() & ~exempt & ~partial) == d.needs_1430).all()
        assert ((d.close_qfq.isna() & ~exempt) == d.needs_close).all()
        assert ((d.qfq_multiplier.isna() & ~exempt) == d.needs_factor).all()
        for col1, col2 in [("price_1430_raw", "price_1430_qfq"), ("close_raw", "close_qfq")]:
            a = d[col1] * d.qfq_multiplier
            assert np.allclose(a, d[col2], equal_nan=True, rtol=1e-14, atol=1e-14)
            assert d[col2].dropna().gt(0).all()
        last = d[d.date == END].iloc[0]
        if pd.notna(last.close_raw):
            assert last.qfq_multiplier == 1 and last.close_qfq == last.close_raw
        old = any(
            (DATA / k / (c + ext)).is_file()
            for k, ext in [
                ("minute30_hf", ".parquet"),
                ("minute30_bs", ".csv"),
                ("minute30", ".csv"),
                ("minute5", ".csv"),
            ]
        )
        pair = d.close_qfq.notna() & d.price_1430_qfq.notna()
        dif = d.mid_check.eq("bar_sources_differ")
        gap = d.needs_1430 | d.needs_close | d.needs_factor
        group = "old" if old else "new"
        for key, total in {
            "stocks": 1,
            "pairs": pair.sum(),
            "added": (pair & ~d.legacy_pair).sum(),
            "missing": gap.sum(),
        }.items():
            totals[group + "_" + key] += int(total)
        delta = (d.mid_max_raw - d.mid_min_raw).round(2)
        spread_bp = 10000 * delta / d.price_1430_raw
        for label, m in {
            "over10bp": spread_bp.gt(10),
            "over50bp": spread_bp.gt(50),
            "over100bp": spread_bp.gt(100),
            "positive_bar": d.price_kind.eq("positive_label_bar"),
            "prior_mark": d.price_kind.isin(["last_traded_mark", "one_price_witness"]),
            "early": d.market_closed_before_1430,
            "single": d.mid_check.eq("one_label"),
        }.items():
            totals[label] += int(m.sum())
        counts.update(d.mid_source[d.price_1430_raw.notna()])
        annual = (
            pd.DataFrame(
                {
                    "paired": pair,
                    "missing_either": gap,
                    "missing_1430": d.needs_1430,
                    "missing_close": d.needs_close,
                    "bar_label_disagree": dif,
                    "eligible": ~exempt,
                }
            )
            .groupby(d.date.dt.year)
            .sum()
        )
        ref = coverage.loc[c, annual.columns]
        assert np.array_equal(annual.values, ref.values), c
        for y, g in d.groupby(d.date.dt.year):
            h = coverage.loc[(c, y)]
            stats.append(
                [
                    c + ".SZ",
                    names[c],
                    y,
                    "原有895只" if old else "原缺68只",
                    int(h.eligible),
                    int(h.paired),
                    int(h.missing_1430),
                    int(h.missing_close),
                    int(h.partial_halt),
                    int(h.bar_label_disagree),
                    int(h.added_pairs),
                ]
            )
            cols = [
                "code",
                "name",
                "trading_code",
                "date",
                "price_1430_qfq",
                "close_qfq",
                "price_kind",
                "last_active_bar_end",
                "session_status",
                "mid_check",
                "mid_source",
                "close_source",
                "price_1430_raw",
                "close_raw",
                "qfq_multiplier",
                "mid_min_raw",
                "mid_max_raw",
            ]
            g = g.loc[~exempt[g.index], cols].copy()
            if g.empty:
                continue
            g.code = g.code + ".SZ"
            g.trading_code = g.trading_code + ".SZ"
            exports.setdefault(int(y), []).append(g)
    assert seen == set(names) and totals["new_stocks"] == 68 and totals["old_stocks"] == 895
    dest = OUT / "年度行情"
    dest.mkdir(exist_ok=True)
    for year, parts in exports.items():
        d = pd.concat(parts, ignore_index=True).sort_values(["date", "code"])
        d.columns = [
            "股票代码",
            "清单名称",
            "当日交易代码",
            "交易日",
            "14时30前复权价",
            "收盘前复权价",
            "盘中价格类型",
            "最后有成交的行情区间结束时间",
            "交易状态",
            "盘中交叉核验",
            "盘中来源",
            "收盘来源",
            "14时30原价",
            "收盘原价",
            "前复权乘数",
            "同标签最低原价",
            "同标签最高原价",
        ]
        path = dest / f"{year}.csv"
        tmp = path.with_suffix(".tmp")
        d.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.12g")
        os.replace(tmp, path)
    pd.DataFrame(
        stats,
        columns=[
            "code",
            "name",
            "year",
            "group",
            "eligible",
            "pairs",
            "miss_1430",
            "miss_close",
            "halt",
            "conflict",
            "added",
        ],
    ).to_json(CACHE / "stock_years_workbook.json", orient="values", force_ascii=False)
    info = {
        "rows": pf.metadata.num_rows,
        "sessions": len(days),
        "first": str(days[0].date()),
        "end": END,
        "sha256": hashlib.sha256(prices.read_bytes()).hexdigest(),
        "source_rows": dict(counts),
        **dict(totals),
    }
    (CACHE / "checks.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    verify()
