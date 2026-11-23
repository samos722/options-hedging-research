"""第 128 步（诊断）：第 126、127 步 12 个 a = 5 网络在整本账上（每批等权、逐日）比每日局部波动 delta、48c。

S122_MODEL=lv python -m src.p3_step128
整本账口径同第 55 步补充：每天 = 当天还在的合约损益之和 / 该批份数（bp / 份）。
"""
import numpy as np
import pandas as pd

from .p3 import OUTD
from . import p3_step122 as M

assert M.MODEL == "lv", "第 128 步要 S122_MODEL=lv"
OUT = OUTD / "step128"
GROUPS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份"), ("711", "2016–2017")]


def book_rows():
    rows = []
    for name, (keys, n, alive, book) in M.BOOK.items():
        chk = np.abs(book["_daily_dl9"] - book[M.BASE]).max() / n.min()
        print(name, "整本账对照：p3_dl9 每日 vs 这里每日，最大差 %.2e bp / 份" % chk, flush=True)
        for (smp, knd), g in keys.groupby(["sample", "kind"]):
            ii = g.index.values
            on = alive[ii] > 0
            for h, B in book.items():
                if h == "_daily_dl9":
                    continue
                b = B[ii] / n[ii, None]              # 批 × 天，bp / 份
                days = b[on]
                k = max(1, int(round(0.01 * len(days))))
                dd = [float((np.cumsum(x) - np.maximum.accumulate(np.cumsum(x))).min()) for x in b]
                rows.append(dict(set=name, sample=str(smp), kind=knd, rule=h, batches=len(ii), days=len(days),
                                 day_sd=days.std(), worst_day=days.min(), worst1pct=np.sort(days)[:k].mean(),
                                 maxdd_mean=np.mean(dd), maxdd_worst=np.min(dd), total=b.sum(1).mean(),
                                 batch_sd=[x[o].std() for x, o in zip(b, on)]))
    R = pd.DataFrame(rows)
    out = []
    for (s, kd), g in R.groupby(["sample", "kind"]):
        bd = np.array(g[g.rule == M.BASE].batch_sd.iloc[0]); b8 = np.array(g[g.rule.str.startswith("48c")].batch_sd.iloc[0])
        for _, r in g.iterrows():
            x = np.array(r.batch_sd)
            out.append({**r.drop("batch_sd").to_dict(), "sd_lower_vs_daily": f"{int((x < bd).sum())}/{len(x)}", "sd_lower_vs_48c": f"{int((x < b8).sum())}/{len(x)}"})
    return pd.DataFrame(out)


def summarize(T):
    T = T.assign(net=np.where(T.rule.str.startswith("ffn"), "前馈 a = 5", np.where(T.rule.str.startswith("ntb"), "不交易带 a = 5", T.rule)))
    cols = ["day_sd", "worst_day", "worst1pct", "maxdd_mean", "maxdd_worst", "total"]
    A = T.groupby(["net", "sample", "kind"])[cols].mean()
    rows = []
    for net in ["前馈 a = 5", "不交易带 a = 5", "48c（只算手续费）"]:
        d = A.loc[net].loc[GROUPS] - A.loc[M.BASE].loc[GROUPS]
        rows.append(dict(net=net, **{c: " ".join(f"{v:+.2f}" for v in d[c]) for c in cols}))
    base = A.loc[M.BASE].loc[GROUPS]
    rows.append(dict(net=M.BASE + "（水平）", **{c: " ".join(f"{v:.2f}" for v in base[c]) for c in cols}))
    return pd.DataFrame(rows)


def mkt_exposure():
    """事后的解释检查（没有事先定）：整本账上（网络 − 每日 delta）的逐日差，对该批当天的等权股票涨跌回归。"""
    import statsmodels.api as sm
    from . import p3_dl9 as D9
    rows = []
    for name, (keys, n, alive, book) in M.BOOK.items():
        D, meta = D9._load(name)
        S, m = np.asarray(D["S"], float), np.asarray(D["mask"], float)
        ok = (m[:, 1:] > 0) & (m[:, :-1] > 0)
        r = np.where(ok, S[:, 1:] / np.where(ok, S[:, :-1], 1.0) - 1, 0.0)
        gid = meta.groupby(["sample", "kind", "window"], sort=True).ngroup().values
        G = len(keys)
        num = np.zeros((G, r.shape[1])); den = np.zeros((G, r.shape[1]))
        np.add.at(num, gid, r); np.add.at(den, gid, ok)
        mk = np.zeros_like(alive); mk[:, 1:] = np.where(den > 0, num / np.maximum(den, 1), 0.0)
        D9._D.clear()
        for (smp, knd), g in keys.groupby(["sample", "kind"]):
            ii = g.index.values
            on = alive[ii] > 0
            x = mk[ii][on]
            base = (book[M.BASE][ii] / n[ii, None])[on]
            for h, B in book.items():
                if h in ("_daily_dl9", M.BASE):
                    continue
                y = (B[ii] / n[ii, None])[on] - base
                f = sm.OLS(y, sm.add_constant(x)).fit()
                rows.append(dict(set=name, sample=str(smp), kind=knd, rule=h, beta=f.params[1], r2=f.rsquared, diff_sd=y.std(), resid_sd=np.sqrt(f.mse_resid)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    models = M._models(M.OUTD / "step126", "*_ki0_s[01]_a5_e1000.pt")
    models.update(M._models(M.OUTD / "step127", "*_e1000.pt"))
    M.eval_real(models)
    T = book_rows()
    T.to_csv(OUT / "step128_book.csv", index=False, encoding="utf-8-sig")
    S = summarize(T)
    S.to_csv(OUT / "step128_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 80)
    print(T.round(2).to_string(index=False))
    print(S.to_string(index=False))
    E = mkt_exposure()
    E.to_csv(OUT / "step128_mkt.csv", index=False, encoding="utf-8-sig")
    E = E.assign(net=np.where(E.rule.str.startswith("ffn"), "前馈 a = 5", np.where(E.rule.str.startswith("ntb"), "不交易带 a = 5", E.rule)))
    print(E.groupby(["net", "sample", "kind"])[["beta", "r2", "diff_sd", "resid_sd"]].mean().round(3).to_string())
