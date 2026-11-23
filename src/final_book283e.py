# -*- coding: utf-8 -*-
"""第 283e 步（研究日志"第 283e 步登记"）：第二十一轮核对第 1 条——检查日把到期平仓 / 起息当天的合约偏离算进了整本账风险（这些仓位当天收盘无论如何都调到目标，往后不带风险），
会让 A / G 无故全调；第 6 条——数据截断的合约最后一列多算了大盘那几块。改法在 final_book283d.EXCL（默认 False，第 283d 步的输出不变），这里设成 True、输出到 p3/final_book283/e/，其余同第 283d 步。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book283e run <part> <nb> <G|A|band>
    同上 -m src.final_book283e summary
    同上 -m src.final_book283e cv
"""
import sys

from . import final_book283d as D
from .final_book283 import OUT as O283

D.EXCL = True
D.OUT = O283 / "e"

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        D.run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "summary":
        D.summary()
    else:
        D.cv()
