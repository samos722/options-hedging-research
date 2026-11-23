"""第 84 步：局部波动下以尾部为目标的网络（J = 成本 + γ·ES5；见 docs/第三阶段_研究日志.md）。

python -m src.p3_dl13 train
python -m src.p3_dl13 eval
"""
import os
import sys
from multiprocessing import Pool

from . import p3_dl11 as M
from .p3 import OUTD

GAMMAS = ("0.05", "0.2", "1")


def _patch():
    M.TRAIN_FMT, M.TEST_SRC, M.OUT_TAG, M.OBJ = "sb_LV{fold}_train", "sb_lvreal_{nm}", "step84", "cvar"
    M.JD = OUTD / "dl13_jobs"
    M.GAMMAS = GAMMAS
    M.JOBS = [f"{f}:{n}:{g}" for f in "AB" for n in M.NETS for g in GAMMAS]
    M.SEEDS = tuple(int(x) for x in os.environ.get("DL13_SEEDS", "0").split(","))   # 05:40 起只跑种子 0（见研究日志第 84 步的更正）
    M.WORKERS = int(os.environ.get("DL13_WORKERS", "6"))
    M.THREADS = int(os.environ.get("DL13_THREADS", "1"))


def _train_save(job):
    _patch()
    return M._train_save(job)


def train():
    _patch()
    jobs = [f"{j}:s{s}" for j in M.JOBS for s in M.SEEDS]
    with Pool(min(M.WORKERS, len(jobs))) as pool:
        for j in pool.imap_unordered(_train_save, jobs):
            print("done", j, flush=True)


if __name__ == "__main__":
    _patch()
    {"train": train, "eval": M.eval_all}[sys.argv[1]]()
