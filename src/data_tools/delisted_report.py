"""幸存者偏差检验的汇总（读 runs_delisted.parquet）。"""
import numpy as np
import pandas as pd

from .pareto import pareto_mask, knee
from .stock_pipeline import OUT

KEEP = ["band_1%_edge", "band_3%_edge", "ww_g1000+上限5.0%", "ww_g300+上限2.5%", "ww_g100+上限5.0%",
        "ww_g30+上限5.0%", "ww_g30+上限7.5%", "ww_g30+上限10.0%", "ww_g30", "ww_g100", "ww_g300"]


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[:max(1, int(np.ceil(len(x) * q)))].mean()


def main():
    d = pd.read_parquet(OUT / "runs_delisted.parquet")
    d["partial"] = np.where(d.n_days < 200, "退市前残年(<200天)", "完整年")
    dd = d[d.rule == "daily"]
    absolute = dd.groupby(["universe", "structure", "side"]).apply(lambda g: pd.Series(dict(
        n=len(g), daily_pnl_mean=g.daily_pnl.mean() * 1e4, daily_pnl_cvar5=cvar(g.daily_pnl) * 1e4,
        daily_cost=g.daily_cost.mean() * 1e4, ret_p5=g.window_ret.quantile(.05) * 100,
        partial_share=(g.n_days < 200).mean()))).reset_index()
    rel = d.groupby(["universe", "structure", "rule"]).apply(lambda g: pd.Series(dict(
        saved=((g.daily_cost - g.cost) * 1e4).mean(), cvar5=cvar((g.pnl - g.daily_pnl) * 1e4)))).reset_index()
    fr = []
    for st in ("snowball", "call"):
        ga = rel[(rel.structure == st) & (rel.universe == "在册股(对照)")].set_index("rule")
        gb = rel[(rel.structure == st) & (rel.universe == "退市股")].set_index("rule")
        fa, fb = set(ga[pareto_mask(ga)].index), set(gb[pareto_mask(gb)].index)
        fr.append(dict(structure=st, front_ctrl=len(fa), front_delisted=len(fb), overlap=len(fa & fb) / len(fa),
                       knee_ctrl=knee(ga[pareto_mask(ga)].reset_index()),
                       knee_delisted=knee(gb[pareto_mask(gb)].reset_index())))
    absolute.to_csv(OUT / "delisted_absolute.csv", index=False)
    rel.to_csv(OUT / "delisted_relative.csv", index=False)
    pd.DataFrame(fr).to_csv(OUT / "delisted_front.csv", index=False)
    return absolute, rel, pd.DataFrame(fr)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    a, r, f = main()
    print(a.round(1).to_string(index=False))
    print(r[r.rule.isin(KEEP)].pivot_table(index=["structure", "rule"], columns="universe",
                                           values=["saved", "cvar5"]).round(1).to_string())
    print(f.round(2).to_string(index=False))
