# 11 · 组合风险触发与累计 Gamma

[事前登记](protocol.md) · [结果与归因](results.md) · [十类附录 PDF](../../deliverables/11_cn_book_triggers.pdf) · [逐年账](annual.csv) · [完整比较与重抽](summary.csv) · [逐年重抽区间](bootstrap_annual.csv)

## 逐本复算

在含 `research.py` 的仓库根目录，用项目 Python 3.12 和本地原始行情、08 与 10 号逐本缓存运行。

```text
python studies/20261124_cn_book_trigger/replay_trigger.py
python studies/20261124_cn_book_trigger/score_trigger.py --check
python studies/20261124_cn_book_trigger/verify_trigger.py
python studies/20261124_cn_book_trigger/publish_trigger.py
```

首次生成汇总时运行第二条命令并省略 `--check`。现金和手续费逐本缓存位于 `outputs/20261124_cn_book_trigger/YYYYMM.npz`。净损益含权利金、到期赔付、对冲持仓损益、融资及成交费用。分解中“节费”含佣费与冲击；其余为不同持仓与其融资的净差。相对每日与相对 10 号的增量分别计算。分母为每本合约总名义。全期平均年度尾部按当年本数加权。

## 分支移植的来源和边界

分支快照 `016f22ab` 的 [312x 调度代码](https://github.com/victorji2002/options-hedging-research/blob/016f22ab11f89350bd87698f94c724fbfd8ea683/studies/20261124_cn_twelve_book_types/code/final_book312x.py) 区分 `final` 与 `G025`。分支方案一处将 G 描述为累计 γ。归档标签 `pre-prune-20261124` 中的 [最终规则说明](https://github.com/victorji2002/options-hedging-research/blob/pre-prune-20261124/docs/最终规则_摘要.md)、[调用顺序](https://github.com/victorji2002/options-hedging-research/blob/pre-prune-20261124/src/final_book319.py) 和 [按正贡献逐批选择](https://github.com/victorji2002/options-hedging-research/blob/pre-prune-20261124/src/portfolio_books/final_book309.py) 给出了组合偏离风险的定义。此处移植规则机制并对齐主线成交约束。

- 用归档的日历收益矩阵估计 60 日样本协方差（分母 59）。晚于收益矩阵截止日的少量日期使用同一主线归一化复权价格的简单日收益。停牌日零收益，复牌累计变动落在复牌日。风险以昨收已知量计算，达阈值后每轮取最多向上取整的 10% 正贡献股票。
- 除随机 50 用 50 股阈值外，其余均沿用分支分组账的 100 股阈值。使用公布的波动率切点及顺序月份的固定相位；执行时沿用主线的下一收盘、整手、真实涨跌停可成交方向和到期清算。分支原表的组员、时钟及统计口径与本次存在差别。
- 单独的累计 Gamma 用平值模型期权的逐日 Gamma 数值。对最近一次实际成交到当前可见收盘的价格路径逐段计算。成交后第一段开始于该次成交收盘，未成交的订单保留累积值。分支原规则没有给这一定义，0.075 是为这次字面对照冻结的阈值。
- 每月所有使用合约的每日、周末 0.05 带均与原整手账对账，并按组比较原逐本缓存。独立复算用显式样本协方差矩阵、直接 Black–Scholes Gamma 公式与逐笔现金账，覆盖三个起息月、三类、每类两本、三条规则；每个组合年度另显式展开三次整月重抽核对尾部。
