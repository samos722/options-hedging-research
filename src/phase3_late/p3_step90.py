"""第 90 步：只在高波动股票上用局部波动 delta（滚动曲面），其余用 BS（见 docs/第三阶段_研究日志.md）。
读第 86 步的逐份结果，按起息日 BS 公允票息分组拼出"混合"，再用第 74 步的汇总。
python -m src.p3_step90
"""
import json

import pandas as pd

from . import p3_step74 as S74
from . import p3_step86 as S86
from .p3 import OUTD


def main():
    th = json.load(open(OUTD / "step90_threshold.json"))["threshold"]
    d = pd.read_parquet(OUTD / "step86_contracts.parquet")
    hi = d.coupon_bs >= th
    bs = d[d.target == S86.BS]
    lv = d[d.target == S86.LVR]
    key = ["sample", "kind", "code", "window", "scenario", "hedger"]
    mix = pd.concat([lv[lv.coupon_bs >= th], bs[bs.coupon_bs < th]]).assign(target="混合（高波动用局部波动）")
    mix["rule"] = mix.target + " | " + mix.hedger
    out = pd.concat([bs, mix], ignore_index=True)
    print("高波动（用局部波动）的合约占比", round(float(hi[d.target == S86.BS].mean()), 3))
    out.to_parquet(OUTD / "step90_contracts.parquet")
    S74.summ("step90")


if __name__ == "__main__":
    main()
