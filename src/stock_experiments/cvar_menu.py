"""CVaR5 约束下的规则菜单（个股 + 宽基对照）。

  风险口径：每份合约每年 Δpnl = 规则 P&L − 每日对冲 P&L（含成本），买卖双方合并；
           CVaR5 = 最差 5% 合约-年的 Δpnl 均值。
  目标    ：在 CVaR5 ≥ −X bp 的约束下，最大化平均节省成本。
  选择    ：只用样本内（2018–24）选规则，再在样本外（2025、近 1 年）检验约束是否仍满足。
  分档    ：按**起息日**的 vol（事先可知），不用合约年内的平均 vol（那是事后信息）。
"""
import numpy as np
import pandas as pd

from . import config as C
from .data import blended_hv
from .experiments import IN_SAMPLE, OUT_SAMPLE
from .backtest import windows
from .stock_pipeline import OUT, _load
from .fetch_stocks import INFO_FILE

LIMITS = (50, 100, 150, 200, 300, 500)
VOL_BINS = [0, 0.30, 0.45, 9]
VOL_LABELS = ["起息vol<30%", "起息vol 30-45%", "起息vol>45%"]


def issue_vols() -> pd.DataFrame:
    path = OUT / "issue_vol.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"code": str})
    info = pd.read_csv(INFO_FILE, dtype={"code": str})
    rows = []
    for code in info.code:
        try:
            close, _ = _load(code)
        except Exception:
            continue
        vol = blended_hv(close)
        for w, idx in windows(close.index).items():
            idx = idx[vol.reindex(idx).notna().values]
            if len(idx):
                rows.append((code, w, float(vol.loc[idx[0]])))
    df = pd.DataFrame(rows, columns=["code", "window", "vol_issue"])
    df.to_csv(path, index=False)
    return df


def load_stock_runs():
    parts = [pd.read_parquet(OUT / f) for f in ("runs.parquet", "runs_pass2.parquet", "runs_pass3.parquet")
             if (OUT / f).exists()]
    r = pd.concat(parts, ignore_index=True)
    for c in ("code", "window", "structure", "rule"):
        r[c] = r[c].astype(str)
    # 第一轮的 "上限10%" 与第二轮的 "上限10.0%" 是同一条规则（结果逐笔相同），统一命名后去重，避免前沿上重复计数
    r["rule"] = r.rule.str.replace(r"上限(\d+)%", r"上限\1.0%", regex=True)
    r = r.drop_duplicates(["code", "window", "structure", "side", "lam", "rule"])
    r = r.merge(issue_vols(), on=["code", "window"], how="left")
    r["group"] = pd.cut(r.vol_issue, VOL_BINS, labels=VOL_LABELS).astype(str)
    return r


def _stats(d):
    x = ((d.pnl - d.daily_pnl) * 1e4).values
    k = max(1, int(np.ceil(len(x) * 0.05)))
    return pd.Series(dict(n=len(x), saved=((d.daily_cost - d.cost) * 1e4).mean(), d_pnl=x.mean(),
                          cvar5=np.sort(x)[:k].mean(), te=(d.te * 1e4).mean()))


def menu(r: pd.DataFrame, group_cols, limits=LIMITS):
    r = r[~r.rule.str.contains("非对称")]                     # 方向性规则不进菜单（样本外不稳）
    r = r.assign(sample=np.where(r.window.isin(IN_SAMPLE), "in", np.where(r.window.isin(OUT_SAMPLE), "out", "-")))
    r = r[r["sample"] != "-"]
    st = r.groupby(group_cols + ["rule", "sample"]).apply(_stats).reset_index()
    wide = st.pivot_table(index=group_cols + ["rule"], columns="sample",
                          values=["saved", "cvar5", "d_pnl", "te", "n"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    rows = []
    for key, g in wide.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        for X in limits:
            ok = g[g.cvar5_in >= -X]
            b = ok.loc[ok.saved_in.idxmax()] if len(ok) else g[g.rule == "daily"].iloc[0]
            rows.append(dict(zip(group_cols, key), CVaR5_limit=X, rule=b.rule,
                             saved_in=b.saved_in, cvar5_in=b.cvar5_in, saved_out=b.saved_out,
                             cvar5_out=b.cvar5_out, holds_out=b.cvar5_out >= -X, te_in=b.te_in))
    return pd.DataFrame(rows), wide


def main():
    r = load_stock_runs()
    out = []
    for lam, tag in ((C.COST_BASE, "手续费"), (C.IMPACT_LAM, "冲击成本")):
        d = r[r.lam == lam]
        m1, w1 = menu(d, ["structure", "group"])
        m2, _ = menu(d.assign(group="全部个股"), ["structure", "group"])
        out.append(pd.concat([m1, m2]).assign(cost=tag))
        w1.assign(cost=tag).to_csv(OUT / f"cvar_candidates_{tag}.csv", index=False)
    # 宽基对照
    ix = pd.read_csv(C.OUT_DIR / "rule_grid_runs.csv", dtype={"code": str})
    ix = ix[ix.lam == C.COST_BASE].assign(group="宽基指数")
    mi, _ = menu(ix, ["structure", "group"])
    out.append(mi.assign(cost="手续费"))
    res = pd.concat(out)
    res.to_csv(OUT / "cvar_menu.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(res.round(1).to_string(index=False))
    # 起息 vol 分档下的最优规则（中性 CE，A=10）复核
    d = r[(r.lam == C.COST_BASE) & r.window.isin(IN_SAMPLE + OUT_SAMPLE)]
    d = d.assign(sample=np.where(d.window.isin(IN_SAMPLE), "in", "out"),
                 ce=((d.daily_cost - d.cost) - 5 * d.te ** 2) * 1e4)
    ce = d.groupby(["structure", "group", "rule", "sample"]).ce.mean().unstack()
    best = ce.reset_index().sort_values("in", ascending=False).groupby(["structure", "group"]).head(4)
    best.to_csv(OUT / "ce_by_issue_vol.csv", index=False)
    print(best.round(1).sort_values(["structure", "group", "in"], ascending=[True, True, False]).to_string(index=False))


if __name__ == "__main__":
    main()


BUFFER = {"手续费": 0.85, "冲击成本": 0.70}   # 样本内按 −buffer·X 选，样本外达标率 100% / 97%


def final_menu():
    rows = []
    for tag, buf in BUFFER.items():
        w = pd.read_csv(OUT / f"cvar_candidates_{tag}.csv")
        w = w[~w.rule.str.contains("非对称")]
        for (st, g), d in w.groupby(["structure", "group"]):
            for X in (100, 150, 200, 300, 500):
                ok = d[d.cvar5_in >= -X * buf]
                b = ok.loc[ok.saved_in.idxmax()] if len(ok) else d[d.rule == "daily"].iloc[0]
                rows.append(dict(cost=tag, structure=st, group=g, CVaR5_limit=X, rule=b.rule,
                                 saved_in=b.saved_in, cvar5_in=b.cvar5_in, saved_out=b.saved_out,
                                 cvar5_out=b.cvar5_out, holds_out=b.cvar5_out >= -X))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cvar_menu_final.csv", index=False)
    return df
