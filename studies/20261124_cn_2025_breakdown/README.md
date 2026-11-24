# 2025 年起息的账为什么失效

年度报告里，周末固定带相对每日对冲的净增在 2025 年起息的账上降到 8–26 bp。这里把两条规则的持仓差逐日归到日历日期，检查短期反转是否消失、行情结构是否变化，以及能否事前识别。[结果](results.md) · [事前方案](protocol.md)

## 复算

在仓库根目录建好 `.venv` 后，在本目录依次运行：

```text
python diagnose.py
python analyze.py
```

- `diagnose.py` 用年度报告的输入和引擎，逐日回放每日规则和周末固定带的持股，逐合约与既有引擎对账，把逐日、逐合约和个股收益三张中间表写到本地 `outputs/20261124_cn_2025_breakdown/`，不入库。需要归档月度文件和 2025 年输入。
- `analyze.py` 读中间表，写出[日历月结果](calendar_months.csv)、[逐年自相关](dependence_by_year.csv)、[路径效率分档](efficiency_buckets.csv)、[逐起息月](issuance_months.csv)、[信号汇总](signals.csv)和[逐月信号](signal_months.csv)。
