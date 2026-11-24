# 保留的四个模块

这里原是美股和十日窗口研究，2026-11-24 清理时移出工作区，完整内容在标签 `pre-prune-20261124`。

留下的是 A 股年度研究的引擎实际导入的四个模块，路径保持不变：

| 模块 | 被用到的部分 |
|---|---|
| `portfolio_methods/anniversary.py` | `date_table`：报价日期与周年日的对照表 |
| `portfolio_methods/calendar_risk.py` | `month_number`：起息批次编号到年月 |
| `portfolio_methods/sector_policy.py` | 行业分组的抽样和本地归档路径 |
| `split_policy.py` | 被上面三个模块导入 |

这些模块里的其余函数属于已移出的研究，没有再核对。
