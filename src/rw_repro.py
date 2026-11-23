"""第 148a 步：复现 Ruf & Wang 2022 在线附录 A（BS 模拟，表 6）。研究日志第 148 步。

用官方代码 external/Hedging_Neural_Networks（https://github.com/weiguanwang/Hedging_Neural_Networks）的 library/ 函数，
notebook 的流程（Simulation/1_Generate_Data、Generate_Data_aux、Load_Clean_aux、2_Regression_Generate、4_Network、5_Diagnostic）照抄成函数。
只为在现在的环境（pandas 2、没有 TensorFlow）跑起来做的改动，见 _patch() 和 HedgeNet 的注释；算法不改。

python -m src.rw_repro gen CONFIG              # CONFIG 1 = μ 10%（表 6），4 = μ 0；→ outputs/stocks/grid711/final/rw_repro/CONFIG=*/
python -m src.rw_repro reg CONFIG FREQ         # FREQ = 1D / 2D：不对冲、BS delta、13 个回归 → pnl
python -m src.rw_repro net CONFIG FREQ FS [EPOCHS] [ALPHA]   # FS = normal_feature / delta_vega / delta_vega_vanna
python -m src.rw_repro table CONFIG            # 表 6 的格式：100 × MSHE、相对 BS delta 的变化（%）
"""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

REPO = Path(__file__).resolve().parents[1] / "external" / "Hedging_Neural_Networks"
sys.path.insert(0, str(REPO))
from library import bs, simulation as sim, cleaner_aux as caux, loader_aux as laux, regression_aux as raux, common as cm  # noqa: E402

from .p3 import OUTD  # noqa: E402

OUT = OUTD.parent / "final" / "rw_repro"

# ─────────────── Simulation/setup.py（BS 部分原样） ───────────────
START = pd.Timestamp("2018/07/01")
DATE_BREAK = START + pd.Timedelta("360D")
N_TEST_DAYS = pd.Timedelta("90D")
UNDERLYING = {
    "1": {"s0": 2000., "volatility": 0.2, "mu": 0.1, "start_date": START, "end_date": START + pd.Timedelta("450D")},
    "4": {"s0": 2000., "volatility": 0.2, "mu": 0, "start_date": START, "end_date": START + pd.Timedelta("450D")},
}
OPTIONPARAS = {"threshold": 1, "step_K": 5}
OTHERPARAS = {"short_rate": 0., "norm_factor": 100.}
OFFSET_DICT = {"1D": [BDay(1), "_1D"], "2D": [BDay(2), "_2D"], "5D": [BDay(5), "_5D"]}
THRESHOLD_REMOVE_DATA = 0.01
DT = {"1D": 1 / 253., "2D": 2 / 253., "5D": 5 / 253.}
NUM_TEST = 20
HALF_MONEY, MIN_M, MAX_M = "otm", 0.8, 1.5
RANDOM_SEED = 200                                   # 1_Generate_Data.ipynb
FEATURES = {"normal_feature": ["M0", "tau0_implvol0"],
            "delta_vega": ["delta_bs", "1_over_sqrt_tau", "vega_n"],
            "delta_vega_vanna": ["delta_bs", "1_over_sqrt_tau", "vega_n", "vanna_n"]}
ALPHA_TABLE8 = {"1D": {"normal_feature": 1e-4, "delta_vega": 1e-4, "delta_vega_vanna": 1e-4},     # 论文在线附录 B 表 8，Black–Scholes 列
                "2D": {"normal_feature": 1e-4, "delta_vega": 1e-3, "delta_vega_vanna": 1e-3}}
REGRESSIONS = [  # 2_Regression_Generate.ipynb：(名字, 特征, delta_coeff_1)
    ("Delta_only", ["delta_bs"], False), ("Gamma_only", ["gamma_n"], True), ("Vega_only", ["vega_n"], True), ("Vanna_only", ["vanna_n"], True),
    ("Delta_Gamma", ["delta_bs", "gamma_n"], False), ("Delta_Vega", ["delta_bs", "vega_n"], False), ("Delta_Vanna", ["delta_bs", "vanna_n"], False),
    ("Delta_Vega_Gamma", ["delta_bs", "vega_n", "gamma_n"], False), ("Delta_Vega_Vanna", ["delta_bs", "vega_n", "vanna_n"], False),
    ("Delta_Gamma_Vanna", ["delta_bs", "gamma_n", "vanna_n"], False), ("Delta_Vega_Gamma_Vanna", ["delta_bs", "vega_n", "gamma_n", "vanna_n"], False),
    ("Hull_White", ["vega_s", "delta_vega_s", "delta2_vega_s"], True), ("Hull_White_relaxed", ["delta_bs", "vega_s", "delta_vega_s", "delta2_vega_s"], False),
]


def _patch():
    """必要的兼容改动（pandas 2）：
    1. normalize_prices：Series 不再支持 [:, np.newaxis]，换成 .values[:, None]；
    2. get_hedge_df：循环里一次次 concat 改成最后 concat 一次（逐行结果相同，只是快）；
    3. rolling_lin_reg：pandas 2 按长度为 1 的列表分组时，组名变成元组 (0,)，改回标量，跟 groups.keys() 一致。"""
    def normalize_prices(df, s_divisor, norm_factor, cols):
        cols_after = [name + "_n" for name in cols]
        df = df.reindex(columns=df.columns.tolist() + cols_after)
        df[cols_after] = df[cols].values / (np.asarray(s_divisor) / norm_factor)[:, None]
        return df

    def get_hedge_df(options, interest_rate, display=True):
        parts, optionID_counter = [], 1
        for name, op in options.items():
            if op.op_start_date > op.op_end_date:
                continue
            df_add = op.underlying_price.copy()
            df_add.loc[:, "K"] = op.strike
            df_add.loc[:, "tau0"] = caux.get_time2maturity(df_add.index, [op.maturity])
            df_add["optionid"] = optionID_counter
            optionID_counter += 1
            parts.append(df_add)
        df = pd.concat(parts)
        df["short_rate"] = interest_rate
        df["M0"] = df["S0"] / df["K"]
        df = df.reset_index()
        df.rename(columns={"index": "date"}, inplace=True)
        return df

    def rolling_lin_reg(df, features, end_period, agg_side=None, delta_coeff_1=False, leverage=False, bucket=None):
        deltas = pd.Series(np.nan, index=df.index)
        grouped = df.groupby(by="cp_int")
        groupnames = [str(x) for x in grouped.groups.keys()]
        tmp = pd.MultiIndex.from_product([groupnames, features], names=["Group", "Coef"])
        df_coef, df_fit_std = [pd.DataFrame(index=range(end_period + 1), columns=tmp, dtype=float) for _ in range(2)]
        for i in range(0, end_period + 1):
            for name, group in grouped:
                bl_train = (group[f"period{i}"] == 0) | (group[f"period{i}"] == 1)
                bl_test = (group[f"period{i}"] == 2)
                regs = raux.fit_lin_core(group.loc[bl_train].copy(), features, delta_coeff_1)
                df_coef.loc[i, str(name)] = regs["regr"].coef_
                df_fit_std.loc[i, str(name)] = regs["std"]
                df_test = group.loc[bl_test]
                deltas.loc[df_test.index] = regs["regr"].predict(df_test.loc[:, features])
        return {"delta": deltas, "df_coef": df_coef, "df_leve": None, "df_fit_std": df_fit_std}

    caux.normalize_prices = normalize_prices
    sim.get_hedge_df = get_hedge_df
    raux.rolling_lin_reg = rolling_lin_reg


_patch()

WOM = os.environ.get("RW_WOM", "3")       # 诊断：论文正文写"第四个星期五"，官方代码是第三个（'WOM-3FRI'）；RW_WOM=4 时换成第四个，结果放 CONFIG=*_wom4
if WOM != "3":
    import inspect
    exec(inspect.getsource(sim.find_option_seq_jan_cycle).replace("WOM-3FRI", f"WOM-{WOM}FRI"), sim.__dict__)


def _dir(config):
    return OUT / (f"CONFIG={config}" + ("" if WOM == "3" else f"_wom{WOM}"))


# ─────────────── Generate_Data_aux.ipynb：createCleanData（BS 分支原样） ───────────────
def createCleanData(strike_per_maturity=None, underlying_paras=None, option_paras=None, offset_dict=None, other_paras=None):
    path = bs.simulate_geometric_bm(underlying_paras)
    options, strike_per_maturity = sim.find_option_seq_jan_cycle(path, strike_per_maturity=strike_per_maturity,
                                                                 step_K=option_paras["step_K"], threshold=option_paras["threshold"])
    print("Number of options: {}".format(len(options)), flush=True)
    df_call = sim.get_hedge_df(options, interest_rate=other_paras["short_rate"], display=False)
    df_call["r"] = df_call["short_rate"].values
    df_call["implvol0"] = underlying_paras["volatility"]
    df_call["V0"] = caux.bs_call_price(vol=df_call["implvol0"], S=df_call["S0"], K=df_call["K"], tau=df_call["tau0"], r=df_call["r"])
    df_call["cp_int"] = 0
    df_put = df_call.copy()
    df_put["cp_int"] = 1
    df_put["V0"] = df_call["V0"] - df_call["S0"] + df_call["K"] * np.exp(-1 * df_call["short_rate"] * df_call["tau0"])
    for key, value in offset_dict.items():
        df_call = caux.add_tomorrow(df_call, offset_bday=value[0], offset_key=value[1])
        df_put = caux.add_tomorrow(df_put, offset_bday=value[0], offset_key=value[1])
    cols_to_normalize = ["S" + v[1] for v in offset_dict.values()] + ["V" + v[1] for v in offset_dict.values()]
    df_call = caux.normalize_prices(df_call, s_divisor=df_call["S0"], norm_factor=other_paras["norm_factor"], cols=["S0", "V0", "K"] + cols_to_normalize)
    df_put = caux.normalize_prices(df_put, s_divisor=df_put["S0"], norm_factor=other_paras["norm_factor"], cols=["S0", "V0", "K"] + cols_to_normalize)
    df_call["delta_bs"] = caux.bs_call_delta(vol=df_call["implvol0"], S=df_call["S0_n"], K=df_call["K_n"], tau=df_call["tau0"], r=df_call["r"])
    df_put["delta_bs"] = caux.bs_put_delta(vol=df_put["implvol0"], S=df_put["S0_n"], K=df_put["K_n"], tau=df_put["tau0"], r=df_put["r"])
    for d in (df_call, df_put):
        d["vega_n"] = caux.bs_vega(vol=d["implvol0"], S=d["S0_n"], K=d["K_n"], tau=d["tau0"], r=d["r"])
        d["gamma_n"] = caux.bs_gamma(vol=d["implvol0"], S=d["S0_n"], K=d["K_n"], tau=d["tau0"], r=d["r"])
        d["vanna_n"] = caux.bs_vanna(vol=d["implvol0"], S=d["S0_n"], K=d["K_n"], tau=d["tau0"], r=d["r"])
    return {"call": df_call, "put": df_put, "path": path, "strike_per_maturity": strike_per_maturity}


def gen(config):
    """1_Generate_Data.ipynb + Generate_Data_aux.ipynb。样本外不加 1 个月平值期权那一列（只给 Heston 的两资产基准用，不消耗随机数）。"""
    out = _dir(config)
    (out / "MC").mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    paras = {"underlying_paras": copy.deepcopy(UNDERLYING[config]), "option_paras": OPTIONPARAS, "offset_dict": OFFSET_DICT, "other_paras": OTHERPARAS}
    t0 = time.time()
    res = createCleanData(strike_per_maturity=None, **paras)
    df_call, df_put = res["call"], res["put"]
    df_call["Is_In_Some_Test"], df_put["Is_In_Some_Test"] = False, False
    path, spm = res["path"], res["strike_per_maturity"]
    total = df_call.shape[0] + df_put.shape[0]
    df_call = df_call.loc[df_call["V0"] > THRESHOLD_REMOVE_DATA]
    df_put = df_put.loc[df_put["V0"] > THRESHOLD_REMOVE_DATA]
    pd.concat([df_call, df_put], ignore_index=True).to_pickle(out / "train_val_sim.pkl")
    path.to_pickle(out / "path.pkl")
    print("样本内", total, "→", df_call.shape[0] + df_put.shape[0], "；路径", path.S0.iloc[0], "→", round(path.S0.iloc[-1], 2), round(time.time() - t0), "秒", flush=True)
    paras["underlying_paras"]["start_date"] = UNDERLYING[config]["end_date"]
    paras["underlying_paras"]["end_date"] = UNDERLYING[config]["end_date"] + N_TEST_DAYS
    paras["underlying_paras"]["s0"] = path.iloc[-1]["S0"]
    np.random.seed(2 * RANDOM_SEED)
    for i in range(NUM_TEST):
        r = createCleanData(strike_per_maturity=spm, **paras)
        c, p = r["call"], r["put"]
        c["Is_In_Some_Test"], p["Is_In_Some_Test"] = True, True
        c, p = c.loc[c["V0"] > THRESHOLD_REMOVE_DATA], p.loc[p["V0"] > THRESHOLD_REMOVE_DATA]
        pd.concat([c, p], ignore_index=True).to_pickle(out / "MC" / f"mc{i}.pkl")
        r["path"].to_pickle(out / "MC" / f"path{i}.pkl")
    print("样本外 20 组完成", round(time.time() - t0), "秒", flush=True)


# ─────────────── Load_Clean_aux.py（normal） ───────────────
def load(config, freq):
    out = _dir(config)
    up = UNDERLYING[config]
    df = pd.read_pickle(out / "train_val_sim.pkl")
    ori = df.shape[0]
    laux.remove_cols_rename(df, OFFSET_DICT, freq)
    df["on_ret"] = np.exp(df["short_rate"] * DT[freq])
    laux.tag_data(df, tag=0, period=0, offset=OFFSET_DICT[freq][0], start_date=up["start_date"], end_date=DATE_BREAK)
    laux.tag_data(df, tag=1, period=0, offset=OFFSET_DICT[freq][0], start_date=DATE_BREAK, end_date=up["end_date"])
    df = laux.choose_half_shrink_moneyness(df, ori, HALF_MONEY, MIN_M, MAX_M)
    df_train = laux.make_features(df.loc[df["V1"].notna()])
    mc = []
    for i in range(NUM_TEST):
        d = pd.read_pickle(out / "MC" / f"mc{i}.pkl")
        laux.remove_cols_rename(d, OFFSET_DICT, freq)
        d["on_ret"] = np.exp(d["short_rate"] * DT[freq])
        laux.tag_data(d, tag=2, period=0, offset=OFFSET_DICT[freq][0], start_date=d["date"].min(), end_date=d["date"].max())
        d = laux.choose_half_shrink_moneyness(d, d.shape[0], HALF_MONEY, MIN_M, MAX_M)
        mc.append(laux.make_features(d.loc[d["V1"].notna()]))
    return df_train, mc


# ─────────────── 2_Regression_Generate.ipynb ───────────────
def reg(config, freq):
    df_train, mc = load(config, freq)
    print("样本内（训练 + 验证）", len(df_train), "看涨", int((df_train.cp_int == 0).sum()), "看跌", int((df_train.cp_int == 1).sum()), flush=True)
    rdir = _dir(config) / f"FREQ={freq}" / "Regression"
    for name, delta_of in (("No_Hedge", lambda d: pd.Series(0., index=d.index)), ("BS_Benchmark", lambda d: d["delta_bs"].copy())):
        (rdir / name / "pnl").mkdir(parents=True, exist_ok=True)
        for i in range(NUM_TEST):
            d = pd.concat([df_train, mc[i]], ignore_index=True)       # 官方 df_train.append(df_test) 行号会重复；pandas 2 按重复行号赋值会报错，重新编号（只影响行号）
            cm.store_pnl(d, delta_of(d), pnl_path=str(rdir / name / "pnl" / f"pnl{i}.csv"))
    for name, feats, c1 in REGRESSIONS:
        sub = rdir / name
        for i in range(NUM_TEST):
            d = pd.concat([df_train, mc[i]], ignore_index=True)       # 官方 df_train.append(df_test) 行号会重复；pandas 2 按重复行号赋值会报错，重新编号（只影响行号）
            res = raux.run_store_lin(features=list(feats), max_period=0, sub_res=str(sub / "pnl") + "/", pnl_path=str(sub / "pnl" / f"pnl{i}.csv"),
                                     df=d, delta_coeff_1=c1, agg_side=False)
        res["df_coef"].to_csv(sub / "coef.csv")
        res["df_fit_std"].to_csv(sub / "std.csv")
        print(name, "完成", flush=True)


# ─────────────── network.py（HedgeNet）逐层改写成 PyTorch ───────────────
def net(config, freq, fs, epochs=300, alpha=None, seed=666):
    """官方 Keras：Dense(30, relu, l2(α)) → Dense(30, relu, l2(α)) → Dense(1, 线性)；delta = 输出 − cp_int；
    V1_hat = (V0 − delta·S0)·on_ret + delta·S1；损失 mse；Adam(lr)；批 64；每轮打乱；ModelCheckpoint 存验证 mse 最小的一轮。
    改写：Xavier 均匀初始化、偏置 0（Keras Dense 默认）；L2 = α·Σw²（Keras l2，只在两个隐藏层的权重上）；Adam ε = 1e-7（Keras 2.2.4 默认）。"""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    alpha = ALPHA_TABLE8[freq][fs] if alpha is None else alpha
    df_train, mc = load(config, freq)
    df_val = df_train.loc[df_train["period0"] == 1]
    df_tr = df_train.loc[df_train["period0"] == 0]
    ori = FEATURES[fs]
    mu, sd = df_tr[ori].mean().values, df_tr[ori].std(ddof=0).values           # sklearn StandardScaler（总体标准差）

    def tens(d):
        X = np.column_stack([(d[ori].values - mu) / sd, d["cp_int"].values]).astype(np.float32)
        aux = d[["cp_int", "V0_n", "S0_n", "S1_n", "on_ret", "V1_n"]].values.astype(np.float32)
        return torch.from_numpy(X), torch.from_numpy(aux)

    Xtr, Atr = tens(df_tr)
    Xva, Ava = tens(df_val)
    nf = Xtr.shape[1]
    h1, h2, o = torch.nn.Linear(nf, 30), torch.nn.Linear(30, 30), torch.nn.Linear(30, 1)
    for lay in (h1, h2, o):
        torch.nn.init.xavier_uniform_(lay.weight)
        torch.nn.init.zeros_(lay.bias)
    model = torch.nn.Sequential(h1, torch.nn.ReLU(), h2, torch.nn.ReLU(), o)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-7)

    def v1hat(X, A):
        delta = model(X)[:, 0] - A[:, 0]
        return (A[:, 1] - delta * A[:, 2]) * A[:, 4] + delta * A[:, 3], delta

    best, best_ep, hist = np.inf, -1, []
    best_state = None
    n = len(Xtr)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, 64):
            b = perm[k:k + 64]
            pred, _ = v1hat(Xtr[b], Atr[b])
            mse = ((pred - Atr[b, 5]) ** 2).mean()
            loss = mse + alpha * (h1.weight.pow(2).sum() + h2.weight.pow(2).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(mse) * len(b)
        with torch.no_grad():
            pv, _ = v1hat(Xva, Ava)
            vm = float(((pv - Ava[:, 5]) ** 2).mean())
        hist.append((ep + 1, tot / n, vm))
        if vm < best:
            best, best_ep = vm, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 25 == 0:
            print(f"{fs} 第 {ep + 1} 轮 训练 {tot / n:.5f} 验证 {vm:.5f}（最好 {best:.5f}，第 {best_ep} 轮）{time.time() - t0:.0f} 秒", flush=True)
    model.load_state_dict(best_state)
    sub = _dir(config) / f"FREQ={freq}" / "Network" / fs
    (sub / "pnl").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist, columns=["epoch", "train_mse", "val_mse"]).to_csv(sub / "history.csv", index=False)
    with torch.no_grad():
        for i in range(NUM_TEST):
            X, A = tens(mc[i])
            _, delta = v1hat(X, A)
            cm.store_pnl(mc[i], pd.Series(delta.numpy().astype(float), index=mc[i].index), pnl_path=str(sub / "pnl" / f"pnl{i}.csv"))
    print(fs, "完成：最好第", best_ep, "轮，验证 mse", round(best, 6), flush=True)


# ─────────────── 5_Diagnostic.ipynb（Inspector.evalPnls：每个 pnl 文件算 MSE，20 个平均；Absolute = 100 × MSE） ───────────────
def table(config):
    rows = ["No_Hedge", "BS_Benchmark"] + [r[0] for r in REGRESSIONS]
    nets = list(FEATURES)
    out = []
    for freq in ("1D", "2D"):
        base = _dir(config) / f"FREQ={freq}"
        for kind, names in (("Regression", rows), ("Network", nets)):
            for nm in names:
                d = base / kind / nm / "pnl"
                if not d.exists():
                    continue
                files = sorted(d.glob("pnl*.csv"))
                for op, sel in (("call", 0), ("put", 1), ("both", None)):
                    v = []
                    for f in files:
                        p = pd.read_csv(f, index_col=0)
                        x = p["PNL"] if sel is None else p.loc[p.cp_int == sel, "PNL"]
                        v.append((x ** 2).mean())
                    out.append(dict(freq=freq, model=nm, op=op, mse100=100 * np.mean(v), n_files=len(files)))
    T = pd.DataFrame(out)
    bsv = T[T.model == "BS_Benchmark"].set_index(["freq", "op"]).mse100
    T["pct_vs_bs"] = [(r.mse100 - bsv[(r.freq, r.op)]) / bsv[(r.freq, r.op)] * 100 for r in T.itertuples()]
    T.to_csv(_dir(config) / "table.csv", index=False)
    W = T.pivot_table(index="model", columns=["freq", "op"], values="pct_vs_bs").reindex(rows + nets)
    A = T[T.model.isin(["No_Hedge", "BS_Benchmark"])].pivot_table(index="model", columns=["freq", "op"], values="mse100")
    pd.set_option("display.width", 200)
    print(A.round(3).to_string())
    print(W.round(2).to_string())


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "gen":
        gen(a[0])
    elif cmd == "reg":
        reg(a[0], a[1])
    elif cmd == "net":
        net(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 300, float(a[4]) if len(a) > 4 else None)
    elif cmd == "table":
        table(a[0])
