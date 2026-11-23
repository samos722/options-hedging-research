"""幸存者偏差检验：2019 年以来深市退市股票，用同一套核心规则回测，与在册清单对比。

退市前的崩盘年往往不满一年 —— 若沿用"窗口 ≥200 天"会恰好丢掉它（这本身就是幸存者偏差），
这里放宽到 ≥60 天（合约在最后一个交易日按盯市价计）。
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, summarize, option_path, trailing_vr, windows
from .data import blended_hv
from . import stock_pipeline as P

DDIR = C.DATA_DIR / "stocks_delisted"
LIST = C.DATA_DIR / "delisted_sz.csv"


def fetch():
    import akshare as ak
    d = ak.stock_info_sz_delist(symbol="终止上市公司")
    d.columns = ["code", "name", "list_date", "delist_date"]
    d["code"] = d.code.astype(str).str.zfill(6)
    d["delist_date"] = pd.to_datetime(d.delist_date, errors="coerce")
    d = d[d.delist_date >= "2019-01-01"]
    d.to_csv(LIST, index=False)
    DDIR.mkdir(parents=True, exist_ok=True)

    def one(code):
        path = DDIR / f"{code}.csv"
        if path.exists():
            return code, True
        for i in range(3):
            try:
                # 新浪不提供退市股；腾讯接口保留退市股历史（含退市整理期）
                h = ak.stock_zh_a_hist_tx(symbol=f"sz{code}", start_date="20160101", end_date="20261030", adjust="hfq")
                if len(h) == 0:
                    return code, False
                h[["date", "close", "amount", "turnover"]].to_csv(path, index=False)
                return code, True
            except Exception:
                time.sleep(1.5 * (i + 1))
        return code, False

    ok = 0
    with ThreadPoolExecutor(4) as ex:
        for f in as_completed([ex.submit(one, c) for c in d.code]):
            ok += f.result()[1]
    print(f"delisted since 2019: {len(d)}, fetched {ok}")


RAW_DIR = C.DATA_DIR / "stocks_delisted_raw"


def fetch_raw():
    """腾讯不复权日线。腾讯的"后复权"不是乘法复权（收益率被压缩 / 放大，如 000550 收益比值 0.55），
    退市股又没有新浪数据，所以改用不复权价重建收益（见 fix_from_raw）。"""
    import akshare as ak
    lst = pd.read_csv(LIST, dtype={"code": str})
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    def one(code):
        path = RAW_DIR / f"{code}.csv"
        if path.exists():
            return True
        for i in range(3):
            try:
                h = ak.stock_zh_a_hist_tx(symbol=f"sz{code}", start_date="20160101", end_date="20261030", adjust="")
                if len(h) == 0:
                    return False
                h[["date", "close", "amount"]].to_csv(path, index=False)
                return True
            except Exception:
                time.sleep(1.5 * (i + 1))
        return False
    with ThreadPoolExecutor(4) as ex:
        ok = sum(f.result() for f in as_completed([ex.submit(one, c) for c in lst.code]))
    print("raw fetched", ok)


def fix_from_raw():
    """用不复权收盘价重建收益：超出涨跌停 +1% 的单日变动视为除权（送转 / 大额分红），收益记 0。
    退市前的困境公司很少分红送转，所以这一近似的误差很小；被当作除权处理的天数写入 delisted_exdates.csv。"""
    rows = []
    for f in sorted(RAW_DIR.glob("*.csv")):
        code = f.stem
        raw = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        raw = raw[raw.close > 0]
        r = raw.close.pct_change()
        gem = code.startswith(("300", "301", "302"))
        lim = np.where(gem & (raw.index >= "2020-08-24"), 0.20, 0.10) + 0.01
        ex = r.abs() > lim
        r = r.where(~ex, 0.0).fillna(0.0)
        old = pd.read_csv(DDIR / f"{code}.csv", parse_dates=["date"]).set_index("date")
        out = pd.DataFrame({"close": 100 * (1 + r).cumprod()}).join(old[["amount", "turnover"]], how="left")
        out.rename_axis("date").reset_index().assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d")).to_csv(
            DDIR / f"{code}.csv", index=False)
        rows += [(code, d, float(x)) for d, x in raw.close.pct_change()[ex].items()]
    pd.DataFrame(rows, columns=["code", "date", "raw_ret"]).to_csv(C.DATA_DIR / "delisted_exdates.csv", index=False)
    print("rebuilt", len(list(RAW_DIR.glob('*.csv'))), "ex-dates", len(rows))


RULES = [Rule("daily")]   # 与帕累托前沿同一批核心规则
RULES += [Rule(f"band_{b:.0%}_edge", kind="band", band=b) for b in (0.01, 0.02, 0.03, 0.05, 0.08)]
RULES += [Rule(f"ww_g{g}", kind="ww", gamma_ra=g) for g in (30, 100, 300, 1000, 3000)]
for g in (30, 100, 300, 1000):
    for lim in (0.025, 0.05, 0.075, 0.10, 0.15):
        RULES.append(Rule(f"ww_g{g}+上限{lim:.1%}", kind="ww", gamma_ra=g, risk_limit=lim))


def _load(code, d):
    df = pd.read_csv(d / f"{code}.csv", parse_dates=["date"]).set_index("date")
    df = df[df.close > 0]
    return df.close.astype(float), df.amount.astype(float)


def process(args):
    code, d, min_days = args
    try:
        close, amount = _load(code, d)
    except Exception:
        return None
    if len(close) < 120:
        return None
    vol, vr = blended_hv(close), trailing_vr(close)
    r = np.log(close).diff().dropna()
    out = []
    for w, widx in windows(close.index, min_days=min_days).items():
        if len(widx) < min_days or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        v0 = float(vol.loc[widx[0]])
        for st in ("snowball", "call"):
            for side in (1, -1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                p["limit_dir"] = P._limit_dir(code, p.ret)
                base = run_rule(p, Rule("daily"), C.COST_BASE)
                bs = summarize(p, base)
                for rule in RULES:
                    res = base if rule.name == "daily" else run_rule(p, rule, C.COST_BASE, vr)
                    s = summarize(p, res)
                    diff = res.gross_pnl - base.gross_pnl
                    out.append((code, w, st, side, rule.name, s["pnl"], s["cost"], s["p99_abs_net_delta"],
                                s["n_trades"], bs["cost"], bs["pnl"], diff.std() * np.sqrt(C.DAYS), v0, len(widx),
                                float(p.S.iloc[-1] / p.S.iloc[0] - 1)))
    return out


COLS = ["code", "window", "structure", "side", "rule", "pnl", "cost", "p99_net", "n_trades", "daily_cost",
        "daily_pnl", "te", "vol_issue", "n_days", "window_ret"]


def run(processes=12):
    lst = pd.read_csv(LIST, dtype={"code": str})
    jobs = [(c, DDIR, 60) for c in lst.code if (DDIR / f"{c}.csv").exists()]
    # 对照组：在册清单随机 240 只，同样 ≥60 天口径
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    rng = np.random.default_rng(0)
    ctrl = rng.choice([c for c in info.code if (P.STOCK_DIR / f"{c}.csv").exists()], 240, replace=False)
    jobs += [(c, P.STOCK_DIR, 60) for c in ctrl]
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for n, res in enumerate(pool.imap_unordered(process, jobs)):
            if res:
                rows += res
    df = pd.DataFrame(rows, columns=COLS)
    df["universe"] = np.where(df.code.isin(set(lst.code)), "退市股", "在册股(对照)")
    df.to_parquet(P.OUT / "runs_delisted.parquet")
    print("done", len(df), df.groupby("universe").code.nunique().to_dict())


if __name__ == "__main__":
    import sys
    if "fetch" in sys.argv:
        fetch()
    else:
        run()
