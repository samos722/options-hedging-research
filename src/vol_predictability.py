"""波动率到底有多可预测？711 只股票，逐年（2018–2025 + 近 1 年），只用日频后复权收盘价。

与规则无关的面板统计，回答"波动 vs 方向，哪个能事先知道"。四组检验，方向作对照：

1. 波动聚集：窗口内 r² 的 Ljung–Box(10) 检验（显著股票占比）、|r| 的 1/5/10/20 阶自相关。
   对照：r 本身的 Ljung–Box(10)（无可预测性时约 5% 显著）。
2. 时序预测：t 日收盘的定价 vol（blended_hv，与回测一致）预测未来 h 日实现波动
   RV_h(t) = √(252 · mean(r²_{t+1..t+h}))，h = 1 / 5 / 20。
   - 逐只股票：OLS + Newey–West(lag = h) t 值，R²。
   - 面板：每个窗口把 711 只放在一起、去掉每只股票自己的均值（只看时序部分），
     Driscoll–Kraay 标准误（同一天所有股票的相关 + 重叠目标的序列相关都考虑了）。
   对照：过去 5 日收益预测未来 h 日收益。
3. 截面持续性：窗口起点（= 合约起息日）的定价 vol 排名 vs 窗口内实现波动排名（Spearman）。
4. 预测期曲线：定价 vol 与未来 h 日实现波动的相关，h = 1 … 250。

逐年看；"显著"同时给逐只股票的占比和以窗口为样本的保守口径（9 个窗口里几个显著）。

python -m src.vol_predictability
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data import blended_hv

STOCK_DIR = C.DATA_DIR / "stocks"
CODES_FILE = C.OUT_DIR / "stocks" / "grid711" / "codes.csv"
OUT = C.OUT_DIR / "vol_pred"
YEARS = [str(y) for y in C.YEARS] + ["last1y"]
YEAR_LABEL = {**{str(y): str(y) for y in C.YEARS}, "last1y": "近1年"}
H_TS = (1, 5, 20)
H_CURVE = (1, 2, 5, 10, 20, 40, 60, 120, 250)
AD = np.sqrt(C.DAYS)


# ───────────────────────── 工具 ─────────────────────────
def _load(code):
    df = pd.read_csv(STOCK_DIR / f"{code}.csv", parse_dates=["date"]).set_index("date")
    return df.close[df.close > 0].astype(float)


def _windows(index, min_days=200):
    out = {}
    for y in C.YEARS:
        m = index.year == y
        if m.sum() > min_days:
            out[str(y)] = index[m]
    a, b = pd.Timestamp(C.LAST_1Y[0]), pd.Timestamp(C.LAST_1Y[1])
    out["last1y"] = index[(index >= a) & (index <= b)]
    return out


def _nw_var(s, lag):
    """序列 s（已去均值的得分）的 Newey–West 长期方差 Σ。"""
    n = len(s)
    v = np.dot(s, s)
    for L in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - L / (lag + 1)) * np.dot(s[L:], s[:-L])
    return v


def ols_nw(x, y, lag):
    """y = a + b·x；返回 (b, NW t(b), R²)。"""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 60 or np.std(x) == 0:
        return np.nan, np.nan, np.nan
    xd, yd = x - x.mean(), y - y.mean()
    sxx = np.dot(xd, xd)
    b = np.dot(xd, yd) / sxx
    e = yd - b * xd
    se = np.sqrt(_nw_var(xd * e, lag)) / sxx
    r2 = 1 - np.dot(e, e) / np.dot(yd, yd)
    return b, b / se, r2


def ljung_box_p(x, lags=10):
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 60:
        return np.nan
    x = x - x.mean()
    d = np.dot(x, x)
    q = sum((np.dot(x[k:], x[:-k]) / d) ** 2 / (n - k) for k in range(1, lags + 1)) * n * (n + 2)
    return 1 - stats.chi2.cdf(q, lags)


def acf(x, lag):
    m = np.isfinite(x[lag:]) & np.isfinite(x[:-lag])
    return np.corrcoef(x[lag:][m], x[:-lag][m])[0, 1] if m.sum() > 30 else np.nan


def fwd_rv(r, h):
    """RV_h(t) = √(252·mean(r²_{t+1..t+h}))，按位置对齐到 t。"""
    s = pd.Series(r ** 2).rolling(h).mean().shift(-h).values
    return np.sqrt(s * C.DAYS)


def fwd_sum(r, h):
    return pd.Series(r).rolling(h).sum().shift(-h).values


# ───────────────────────── 每只股票 ─────────────────────────
def per_stock(code):
    close = _load(code)
    r_s = np.log(close).diff()
    r = r_s.values
    idx = close.index
    pred = {"定价vol(混合HV)": blended_hv(close).values,
            "HV20": (r_s.rolling(20, min_periods=20).std() * AD).values,
            "HV250": (r_s.rolling(250, min_periods=250).std() * AD).values}
    rv = {h: fwd_rv(r, h) for h in set(H_TS) | set(H_CURVE)}
    p5 = pd.Series(r).rolling(5).sum().values
    fs = {h: fwd_sum(r, h) for h in H_TS}
    rows, panel = [], []
    for w, widx in _windows(idx).items():
        pos = idx.get_indexer(widx)
        rw = r[pos]
        row = dict(code=code, window=w, n=len(pos))
        row["LB_r2_p"] = ljung_box_p(rw ** 2)
        row["LB_r_p"] = ljung_box_p(rw)
        for L in (1, 5, 10, 20):
            row[f"acf|r|_{L}"] = acf(np.abs(rw), L)
        for pn, pv in pred.items():
            for h in H_TS:
                b, t, r2 = ols_nw(pv[pos], rv[h][pos], h)
                row[f"{pn}|h{h}|b"], row[f"{pn}|h{h}|t"], row[f"{pn}|h{h}|R2"] = b, t, r2
        for h in H_TS:
            b, t, r2 = ols_nw(p5[pos], fs[h][pos], h)
            row[f"方向|h{h}|b"], row[f"方向|h{h}|t"], row[f"方向|h{h}|R2"] = b, t, r2
        # 截面：起息日定价 vol vs 窗口内实现波动
        row["vol_issue"] = pred["定价vol(混合HV)"][pos[0]]
        row["rv_window"] = np.sqrt(np.nanmean(rw[1:] ** 2) * C.DAYS)
        rows.append(row)
        d = dict(window=w, date=widx, x=pred["定价vol(混合HV)"][pos], p5=p5[pos],
                 hv20=pred["HV20"][pos], hv250=pred["HV250"][pos])
        for h in set(H_TS) | set(H_CURVE):
            d[f"rv{h}"] = rv[h][pos]
        for h in H_TS:
            d[f"fs{h}"] = fs[h][pos]
        panel.append(pd.DataFrame(d).assign(code=code))
    return rows, pd.concat(panel)


# ───────────────────────── 面板（Driscoll–Kraay） ─────────────────────────
def within_dk(df, xcol, ycol, lag):
    """去掉每只股票的均值后 y = b·x，Driscoll–Kraay t；返回 (b, t, within R²)。"""
    d = df[["code", "date", xcol, ycol]].dropna()
    g = d.groupby("code")
    xd = d[xcol] - g[xcol].transform("mean")
    yd = d[ycol] - g[ycol].transform("mean")
    sxx = np.dot(xd, xd)
    b = np.dot(xd, yd) / sxx
    e = yd - b * xd
    s = (xd * e).groupby(d["date"]).sum().sort_index().values      # 每天一个得分
    se = np.sqrt(_nw_var(s - s.mean(), lag)) / sxx
    r2 = 1 - np.dot(e, e) / np.dot(yd, yd)
    return b, b / se, r2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    codes = pd.read_csv(CODES_FILE, dtype={"code": str}).code.tolist()
    rows, panels = [], []
    for i, c in enumerate(codes):
        a, p = per_stock(c)
        rows += a
        panels.append(p)
        if i % 100 == 0:
            print(i, len(codes))
    S = pd.DataFrame(rows)
    Pn = pd.concat(panels)
    S.to_csv(OUT / "per_stock_window.csv", index=False)

    # ---- 1+2：逐窗口汇总 ----
    out = []
    for w in YEARS:
        s = S[S.window == w]
        pw = Pn[Pn.window == w]
        o = {"窗口": YEAR_LABEL[w], "股票数": len(s)}
        o["波动聚集：r² LB(10) p<5% 占比"] = (s.LB_r2_p < 0.05).mean()
        o["|r| 1阶自相关(中位)"] = s["acf|r|_1"].median()
        o["|r| 20阶自相关(中位)"] = s["acf|r|_20"].median()
        o["对照·方向：r LB(10) p<5% 占比"] = (s.LB_r_p < 0.05).mean()
        for h in H_TS:
            k = f"定价vol(混合HV)|h{h}"
            o[f"h={h}：逐只 R²(中位)"] = s[f"{k}|R2"].median()
            o[f"h={h}：逐只 NW t>1.96 占比"] = (s[f"{k}|t"] > 1.96).mean()
            b, t, r2 = within_dk(pw, "x", f"rv{h}", h)
            o[f"h={h}：面板(去个股均值) R²"] = r2
            o[f"h={h}：面板 DK t"] = t
            o[f"对照·方向 h={h}：逐只 R²(中位)"] = s[f"方向|h{h}|R2"].median()
            o[f"对照·方向 h={h}：逐只 |t|>1.96 占比"] = (s[f"方向|h{h}|t"].abs() > 1.96).mean()
            bd, td, r2d = within_dk(pw, "p5", f"fs{h}", h)
            o[f"对照·方向 h={h}：面板 R²"] = r2d
            o[f"对照·方向 h={h}：面板 DK t"] = td
        # ---- 3：截面 ----
        m = s.vol_issue.notna() & s.rv_window.notna()
        rho, p = stats.spearmanr(s.vol_issue[m], s.rv_window[m])
        o["截面：起息vol vs 当年实现波动 Spearman"] = rho
        o["截面 p值"] = p
        lx, ly = np.log(s.vol_issue[m]), np.log(s.rv_window[m])
        o["截面：log 回归斜率"] = np.polyfit(lx, ly, 1)[0]
        o["截面 R²(log)"] = np.corrcoef(lx, ly)[0, 1] ** 2
        o["实现/定价 中位比"] = (s.rv_window[m] / s.vol_issue[m]).median()
        out.append(o)
    T = pd.DataFrame(out).set_index("窗口").T
    T.to_csv(OUT / "summary_by_window.csv")

    # 以窗口为样本的保守口径
    cons = []
    for h in H_TS:
        tt = T.loc[f"h={h}：面板 DK t"].astype(float)
        td = T.loc[f"对照·方向 h={h}：面板 DK t"].astype(float)
        cons.append({"h": h, "波动：DK t>1.96 的窗口数": int((tt > 1.96).sum()), "波动：DK t 最小": tt.min(),
                     "波动：面板R² 范围": f"{T.loc[f'h={h}：面板(去个股均值) R²'].astype(float).min():.3f}–"
                                        f"{T.loc[f'h={h}：面板(去个股均值) R²'].astype(float).max():.3f}",
                     "方向：|DK t|>1.96 的窗口数": int((td.abs() > 1.96).sum()),
                     "方向：DK t 符号(+/−)": f"{int((td > 0).sum())}/{int((td < 0).sum())}",
                     "方向：面板R² 最大": T.loc[f"对照·方向 h={h}：面板 R²"].astype(float).max()})
    cons = pd.DataFrame(cons)
    cons.to_csv(OUT / "conservative.csv", index=False)

    # 预测器对比（h=20，逐只 R² 中位，逐窗口）
    comp = pd.DataFrame({pn: S.groupby("window")[f"{pn}|h20|R2"].median()
                         for pn in ["定价vol(混合HV)", "HV20", "HV250"]}).reindex(YEARS)
    comp.index = [YEAR_LABEL[w] for w in comp.index]
    comp.to_csv(OUT / "predictor_compare_h20.csv")

    # ---- 4：预测期曲线（去个股-窗口均值后的相关，全部窗口合并） ----
    curve = []
    for h in H_CURVE:
        d = Pn[["code", "window", "x", f"rv{h}"]].dropna()
        g = d.groupby(["code", "window"])
        xd = d.x - g.x.transform("mean"); yd = d[f"rv{h}"] - g[f"rv{h}"].transform("mean")
        cw = np.corrcoef(xd, yd)[0, 1]
        cp = np.corrcoef(d.x, d[f"rv{h}"])[0, 1]
        curve.append({"h": h, "时序相关(去个股均值)": cw, "时序R²": cw ** 2, "合并相关(含截面)": cp, "合并R²": cp ** 2})
    curve = pd.DataFrame(curve)
    curve.to_csv(OUT / "horizon_curve.csv", index=False)

    # ---- 5：时序（相对个股自己的长期水平）：个股均值取 2018–2025 全样本，不在窗口内去均值 ----
    #   窗口内去均值会把"今年整体比往年高/低"这部分最可预测的变化去掉，且长预测期下有机械负相关
    yrs = Pn[Pn.window.isin([str(y) for y in C.YEARS])]
    fe = []
    for col in ["x", "hv20", "hv250"] + [f"rv{h}" for h in H_CURVE]:
        mu = yrs.groupby("code")[col].mean()
        Pn[col + "_d"] = Pn[col] - Pn.code.map(mu)
    pname = {"x": "定价vol(混合HV)", "hv20": "HV20", "hv250": "HV250"}
    for w in YEARS:
        pw = Pn[Pn.window == w]
        for pc, pn in pname.items():
            for h in (1, 5, 20, 60, 120, 250):
                d = pw[[pc + "_d", f"rv{h}_d", "date"]].dropna()
                xd = d[pc + "_d"] - d[pc + "_d"].mean(); yd = d[f"rv{h}_d"] - d[f"rv{h}_d"].mean()
                sxx = np.dot(xd, xd); b = np.dot(xd, yd) / sxx; e = yd - b * xd
                sc = (xd * e).groupby(d["date"]).sum().sort_index().values
                t = b / (np.sqrt(_nw_var(sc - sc.mean(), max(h, 5))) / sxx)
                fe.append({"窗口": YEAR_LABEL[w], "预测器": pn, "h": h, "斜率": b, "DK t": t,
                           "R²": 1 - np.dot(e, e) / np.dot(yd, yd)})
    fe = pd.DataFrame(fe)
    fe.to_csv(OUT / "ts_vs_own_norm.csv", index=False)
    fe_s = fe.pivot_table(index=["预测器", "h"], columns="窗口", values="R²")[[YEAR_LABEL[w] for w in YEARS]]
    fe_t = fe.groupby(["预测器", "h"])["DK t"].agg(["min", "median", lambda v: int((v > 1.96).sum())])
    fe_t.columns = ["DK t 最小", "DK t 中位", "t>1.96 窗口数(/9)"]

    # ---- 6：市场整体（711 只等权平均）的波动：时序预测 ----
    #   个股层面的日度噪声在平均后大部分抵消，看"整个市场明天/下个月波动高不高"能否预测
    yrs1 = Pn[Pn.window.isin([str(y) for y in C.YEARS])].drop_duplicates(["code", "date"])
    mk = yrs1.groupby("date")[["x", "hv20"] + [f"rv{h}" for h in (1, 5, 20, 60)]].mean().sort_index()
    mrow = []
    for pc, pn in [("x", "定价vol(混合HV)"), ("hv20", "HV20")]:
        for h in (1, 5, 20, 60):
            b, t, r2 = ols_nw(mk[pc].values, mk[f"rv{h}"].values, max(h, 5))
            mrow.append({"预测器": pn, "h": h, "斜率": b, "NW t": t, "R²": r2, "天数": len(mk)})
    mrow = pd.DataFrame(mrow)
    mrow.to_csv(OUT / "market_level.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 200)
    print(fe_s.to_string(float_format=lambda v: f"{v:.3f}"))
    print(fe_t.to_string(float_format=lambda v: f"{v:.2f}"))
    print(mrow.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(cons.to_string(index=False))
    print(comp.to_string(float_format=lambda v: f"{v:.3f}"))
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
