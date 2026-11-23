"""第 80 步：局部波动下的 deep hedging / LSTM（见 docs/第三阶段_研究日志.md）。

数据：第 72 步同样的真实路径和起息日，用局部波动表（src/p3_lv.py，initw_lv）重建：票息、逐日估值、delta、gamma 都按局部波动。
模拟器、网络、训练、检验都用 src/p3_dl11.py（第 77 步），只换数据集和输出名。

python -m src.p3_dl12 build
python -m src.p3_dl12 check
python -m src.p3_dl12 train
python -m src.p3_dl12 eval
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import grid711 as G
from . import p3_dl9 as D9
from . import p3_dl10 as D10
from . import p3_dl11 as M
from .p3 import OUTD
from .p3_lv import initw_lv


def _patch():
    M.TRAIN_FMT, M.TEST_SRC, M.OUT_TAG = "sb_LV{fold}_train", "sb_lvreal_{nm}", "step80"
    M.JD = OUTD / "dl12_jobs"


def build():
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    t0 = time.time()
    with Pool(8, initializer=initw_lv) as pool:
        recs = [r for rr in pool.imap_unordered(D10._one, main, chunksize=4) for r in rr]
        print("训练合约", len(recs), round(time.time() - t0), "秒", flush=True)
        for f, cfg in D10.FOLDS.items():
            keep = set(D10._months(cfg["train"]) + D10._months(cfg["val"]))
            D9._save([r for r in recs if r["window"] in keep], f"sb_LV{f}_train")
        del recs
        for name, jobs in D9._jobs("sb", "real").items():
            t0 = time.time()
            D9._save([r for rr in pool.imap_unordered(D9._one, jobs, chunksize=4) for r in rr], f"sb_lvreal_{name}")
            print("  ", name, round(time.time() - t0), "秒", flush=True)


def check():
    """局部波动数据集跟 BS 数据集：同一批合约、同样的股价路径，票息和 delta 不同。"""
    Da, ma = D9._load("sb_lvreal_fresh")
    Db, mb = D9._load("sb_real_fresh")
    ka = pd.Series(np.arange(len(ma)), index=pd.MultiIndex.from_frame(ma[["code", "window"]]))
    kb = pd.Series(np.arange(len(mb)), index=pd.MultiIndex.from_frame(mb[["code", "window"]]))
    assert len(ka) == len(kb) and ka.index.sort_values().equals(kb.index.sort_values())
    jb = kb.loc[ka.index].values
    Db = {k: v[jb] for k, v in Db.items()}
    m = Da["mask"] > 0
    print("合约数", len(ma), " 股价路径最大 |差|", float(np.abs(Da["S"] - Db["S"]).max()),
          " 平均 delta：局部波动", round(float(Da["delta"][m].mean()), 4), "BS", round(float(Db["delta"][m].mean()), 4),
          " 整份期权损益平均（卖方 %）：局部波动", round(float((Da["opt"] * Da["mask"]).sum(1).mean() * 100), 3), "BS", round(float((Db["opt"] * Db["mask"]).sum(1).mean() * 100), 3))


def _train_save(job):
    _patch()
    return M._train_save(job)


def train(jobs=None):
    jobs = [f"{j}:s{s}" for j in (jobs or M.JOBS) for s in M.SEEDS]
    with Pool(min(M.WORKERS, len(jobs))) as pool:
        for j in pool.imap_unordered(_train_save, jobs):
            print("done", j, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "check":
        check()
    elif cmd == "train":
        train(sys.argv[2:] or None)
    elif cmd == "eval":
        _patch()
        M.eval_all()
