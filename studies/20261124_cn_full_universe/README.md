# 全部存续深市股票上的 A 股年度比较

年度报告的规则都在 711 只股票上选出。这里把同一套引擎和规则原样用到起息日当时在交易、存续至今的全部深市股票上，分名册内和名册外报告。不处理退市股票。[事前方案](protocol.md) · [结果](results.md)

## 复算

在仓库根目录建好 `.venv` 后，在本目录依次运行：

```text
python replay.py
python summarize.py
```

- `replay.py` 读 `outputs/data_validation_20261123/china_historical_universe/` 的 CSMAR 全深市日行情，逐月构建输入并回放 10 条规则。首次运行会生成约 160 MB 的面板缓存。逐合约账本写到本地 `outputs/20261124_cn_full_universe/`，不入库。它同时写出[逐月覆盖](coverage.csv)和[与归档输入的逐合约对比](input_comparison.csv)。
- `summarize.py` 在三个股票池里各抽 500 本，写出[逐年结果](annual.csv)、[配对诊断](paired_tail.csv)、[汇总](summary.csv)、[名册内外的逐合约对比](contracts_by_month.csv)和[名册内版本与年度报告的对账](roster_reconciliation.csv)。

引擎、费用和规则实现全部从[年度报告研究](../20261123_cn_book_risk/README.md)导入，没有复制或改写。
