"""补充数据（2026-11-02，用户要求"去找有用的数据"）。全部按文件缓存，已下载的不重抓；CSV 存成 UTF-8 带 BOM（Excel 直接打开）。

  margin_detail   深交所个股两融明细，逐日（融资买入额、融资余额、融券卖出量、融券余量…）→ data/margin_detail_sz/YYYYMMDD.csv
  margin_list     深交所两融标的名单，每月第一个交易日一份 → data/margin_underlying_sz/YYYYMMDD.csv
  release         限售股解禁明细（东方财富，沪深全部），按月拉 → data/restricted_release.csv
  names           深交所证券简称变更（用来定 ST / *ST 的起止日期）→ data/name_change_sz.csv

试过但拿不到足够历史的（不下载）：涨停 / 炸板股池（东方财富只给最近 30 个交易日）、个股资金流（只有最近 120 天）、
国证指数历史样本（接口只返回最新一天）、新浪曾用名（没有日期）。

python -m src.fetch_extra names | release | margin_list | margin_detail
"""
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
import akshare as ak  # noqa: E402

from .config import DATA_DIR  # noqa: E402

START, END = "2016-01-01", "2026-10-30"


def _retry(fn, n=6, wait=3.0):
    for k in range(n):
        try:
            return fn()
        except Exception as e:                       # 深交所偶尔 connection reset，退避后重试
            if k == n - 1:
                raise
            time.sleep(wait * (k + 1))
            last = e
    raise last


def trading_days():
    days = set()
    for f in sorted((DATA_DIR / "stocks_raw").glob("*.csv"))[:60]:
        days |= set(pd.read_csv(f, usecols=["date"]).date)
    d = pd.DatetimeIndex(sorted(days))
    return d[(d >= START) & (d <= END)]


def names():
    d = _retry(lambda: ak.stock_info_sz_change_name(symbol="简称变更"))
    d.to_csv(DATA_DIR / "name_change_sz.csv", index=False, encoding="utf-8-sig")
    print(len(d), "条简称变更", d["变更日期"].min(), d["变更日期"].max())


def release():
    path = DATA_DIR / "restricted_release.csv"
    have = pd.read_csv(path, dtype={"股票代码": str}) if path.exists() else pd.DataFrame()
    done = set(pd.to_datetime(have["解禁时间"]).dt.strftime("%Y%m")) if len(have) else set()
    out = [have] if len(have) else []
    for m in pd.period_range(START, END, freq="M"):
        if m.strftime("%Y%m") in done:
            continue
        s, e = m.start_time.strftime("%Y%m%d"), m.end_time.strftime("%Y%m%d")
        d = _retry(lambda: ak.stock_restricted_release_detail_em(start_date=s, end_date=e))
        if d is not None and len(d):
            out.append(d)
        print(m, 0 if d is None else len(d), flush=True)
        time.sleep(0.5)
    d = pd.concat(out, ignore_index=True).drop_duplicates(subset=["股票代码", "解禁时间", "限售股类型", "解禁数量"])
    d.to_csv(path, index=False, encoding="utf-8-sig")
    print(len(d), "条解禁记录")


def margin_list():
    out = DATA_DIR / "margin_underlying_sz"
    out.mkdir(exist_ok=True)
    td = trading_days()
    firsts = pd.Series(td, index=td).groupby([td.year, td.month]).min()
    for t in firsts:
        f = out / f"{t:%Y%m%d}.csv"
        if f.exists():
            continue
        d = _retry(lambda: ak.stock_margin_underlying_info_szse(date=f"{t:%Y%m%d}"))
        d.to_csv(f, index=False, encoding="utf-8-sig")
        print(t.date(), len(d), flush=True)
        time.sleep(0.5)


def margin_detail():
    out = DATA_DIR / "margin_detail_sz"
    out.mkdir(exist_ok=True)
    td = trading_days()
    n_new = 0
    for t in td:
        f = out / f"{t:%Y%m%d}.csv"
        if f.exists():
            continue
        d = _retry(lambda: ak.stock_margin_detail_szse(date=f"{t:%Y%m%d}"))
        d.to_csv(f, index=False, encoding="utf-8-sig")            # 空表也存（表头），下次不再重抓
        n_new += 1
        if n_new % 50 == 0:
            print(t.date(), len(d), "已新下", n_new, flush=True)
        time.sleep(0.4)
    print("完成，新下", n_new, "天；共", len(list(out.glob("*.csv"))), "天")


if __name__ == "__main__":
    {"names": names, "release": release, "margin_list": margin_list, "margin_detail": margin_detail}[sys.argv[1]]()
