"""行情获取（akshare）+ 本地缓存 + 混合历史波动率。"""
import numpy as np
import pandas as pd

from .config import DATA_DIR, UNDERLYINGS, HV_WEIGHTS, DAYS


def load_close(code: str, refresh: bool = False) -> pd.Series:
    path = DATA_DIR / "prices" / f"{code}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        import akshare as ak
        df = ak.stock_zh_index_daily(symbol=code)
        df["date"] = pd.to_datetime(df["date"])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df.set_index("date")["close"].astype(float).rename(code)


def load_all(refresh: bool = False) -> pd.DataFrame:
    return pd.concat([load_close(c, refresh) for c in UNDERLYINGS], axis=1)


def blended_hv(close: pd.Series, weights: dict = HV_WEIGHTS) -> pd.Series:
    """σ_t = Σ w_n · HV_n(t)，HV_n 为最近 n 日对数收益年化标准差。

    只用 t 及之前的数据（收盘后可得），不偷看未来。
    样本不足 n 日时，按已有权重重新归一。
    """
    r = np.log(close).diff()
    parts, wsum = 0.0, 0.0
    for n, w in weights.items():
        hv = r.rolling(n, min_periods=n).std() * np.sqrt(DAYS)
        parts = parts + hv.fillna(0.0) * w
        wsum = wsum + hv.notna() * w
    return (parts / wsum.replace(0, np.nan)).rename("vol")
