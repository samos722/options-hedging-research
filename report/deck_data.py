"""从 outputs/stocks 导出 PPT 用的数据（deck_data.json）。在仓库根目录运行：python report/deck_data.py"""
import json
import pandas as pd

O = "outputs/stocks/"
D = {}
D["daily_cost"] = pd.read_csv(O + "daily_cost_summary.csv").round(0).to_dict("records")
fr = pd.read_csv(O + "pareto_front_手续费万2万7.csv")
for st in ("snowball", "call"):
    f = fr[(fr.structure == st) & (fr.group == "全部个股")].sort_values("cvar5_in", ascending=False)
    D[f"front_{st}"] = dict(x=(-f.cvar5_in).round(1).tolist(), y=f.saved_in.round(1).tolist(),
                            xo=(-f.cvar5_out).round(1).tolist(), yo=f.saved_out.round(1).tolist(),
                            knee=f[f.knee].rule.tolist(), kx=(-f[f.knee].cvar5_in).round(1).tolist(),
                            ky=f[f.knee].saved_in.round(1).tolist())
lc = pd.read_csv(O + "limit_close_engine.csv")
k = lc[(lc.cost_tag == "手续费") & (lc.structure == "snowball") & (lc.side == -1) & (lc.variant == "(守上限,非系统性≤10%,封板)")]
yr = k[~k["sample"].isin(["in", "out"])]
order = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "last1y"]
for b, key in (("ww_g100+上限5.0%", "g100"), ("ww_g300+上限10.0%", "g300")):
    h = yr[yr.base == b].set_index("sample").reindex(order)
    D[f"limit_year_{key}"] = dict(mean=h.d_mean.round(1).tolist(), cvar=h.d_cvar5.round(1).tolist())
oos = k[k["sample"] == "out"].set_index("base")
D["limit_oos"] = {b: [round(oos.loc[b, "d_mean"], 1), round(oos.loc[b, "d_cvar5"], 1)] for b in oos.index}
e = pd.read_csv(O + "limit_exec_by_side_seal.csv")
D["seal"] = e[(e.structure == "snowball") & (e.side == -1)][["seal", "n", "mean", "p5", "neg"]].round(2).to_dict("records")
m = pd.read_csv(O + "menu2.csv")
m = m[(m.group == "全部个股") & (m["view"] == "卖方") & (m.buffer == 0.7) & (m.cost_tag == "手续费")]
D["menu"] = m[["structure", "CVaR5_limit", "rule", "value_out", "cvar5_out", "years_held", "rule_no_overlay",
               "value_out_no_overlay"]].round(1).to_dict("records")
D["last1y"] = pd.read_csv(O + "last1y_summary.csv").round(0).to_dict("records")
sd = pd.read_csv(O + "skip_days.csv")
D["skip"] = sd[sd.combo == "gamma_size×vol_level"][["structure", "bucket", "days_B10_worst_year", "days_B25_worst_year",
                                                     "days_B50_worst_year"]].to_dict("records")
sc, bm = pd.read_csv(O + "sector_crash_pairs.csv"), pd.read_csv(O + "bigmove_pairs.csv")
D["sector"] = sc[(sc.structure == "call") & (sc.side == -1) & sc["sample"].isin(["in", "out"]) &
                 (sc.variant == "行业跌停≥10%推迟")].round(1).to_dict("records")
D["bigmove"] = bm[(bm.structure == "call") & (bm.side == -1) & bm["sample"].isin(["in", "out"]) &
                  (bm.th == "7%")].round(1).to_dict("records")
json.dump(D, open("report/deck_data.json", "w"), ensure_ascii=False, indent=1)
