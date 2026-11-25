"""Count distinct available stocks per issuance month with the approved fixed CNI sectors."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261124_cn_shenwan"))
from classify import quote_dates, read_quotes

SECTORS = {"C03": "工业", "C08": "信息技术", "C02": "原材料", "C04": "可选消费", "C06": "医药卫生"}
SELECTED = {"C03", "C08", "C02", "C04"}
DATE = "2026-11-24"


def load_membership():
    cache = ROOT / "outputs" / HERE.name
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / f"companies_{DATE}.json.gz"
    if not file.exists():
        response = requests.post(
            "https://www.cnindex.com.cn/queryStockSylDetail",
            data=dict(plateCode=0, category="008200", industry="", dateStr=DATE, pageNo=1, pageSize=3000),
            timeout=45,
        )
        response.raise_for_status()
        data = response.json()["data"]
        assert len(data["rows"]) == data["total"] and all(r["tradeDate"] == DATE for r in data["rows"])
        pairs = sorted((r["stockCode"], r["industryCode1"], r["industryName1"]) for r in data["rows"]
                       if r["stockCode"] and r["stockCode"].startswith(("0", "3")))
        with gzip.open(file, "wt", encoding="utf-8") as f:
            json.dump({"date": DATE, "total": data["total"], "companies": pairs}, f, ensure_ascii=False)
    with gzip.open(file, "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == (HERE / "snapshot.sha256").read_text().strip()
    data = json.loads(raw)
    assert data["date"] == DATE
    df = pd.DataFrame(data["companies"], columns=["security", "sector", "industry"])
    df["code"] = df.security + ".SZ"
    return df.set_index("code", verify_integrity=True)


def main():
    dates = quote_dates()
    roster = pd.read_csv(HERE.parent / "20261124_cn_1430_data/stock_listings.csv",
                         usecols=["code", "name", "ipo"], parse_dates=["ipo"]).set_index("code", verify_integrity=True)
    roster = roster.join(load_membership()[["sector", "industry"]])
    assert len(roster) == 963 and roster.sector.notna().all()
    june = pd.read_csv(ROOT / "data/cn_963_shenwan/963只国证一级_202606.csv", dtype=str)
    june = june.set_index("股票代码", verify_integrity=True).reindex(roster.index)
    assert roster.sector.eq(june["一级行业编码"]).all()
    d = read_quotes(dates).merge(roster.reset_index(), on="code", validate="many_to_one")
    d["listed"] = d.ipo.le(d.date)
    assert not (d.has_close & ~d.listed).any()
    d = d.loc[d.sector.isin(SECTORS)].copy()
    assert d.industry.eq(d.sector.map(SECTORS)).all()
    counts = d.groupby(["date", "sector", "industry"])[["listed", "has_close", "has_both"]].sum().reset_index()
    counts["selected"] = counts.sector.isin(SELECTED)
    assert len(counts) == 155 * 5 and counts.loc[counts.selected, "has_close"].ge(50).all()
    counts.columns = ["起息日", "行业代码", "国证一级行业", "已上市", "起息日有收盘价", "起息日同时有两价", "纳入行业组合"]
    counts.to_csv(HERE / "monthly.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    path = ROOT / "data/cn_963_shenwan/国证四行业_20261124.csv"
    roster.loc[roster.sector.isin(SELECTED), ["name", "sector", "industry"]].to_csv(
        path, encoding="utf-8-sig", lineterminator="\n")


if __name__ == "__main__":
    main()
