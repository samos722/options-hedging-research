# A 股股指与 ETF 期权历史数据

从深市 50 股账原有的 15 个估值日出发，复查已有的中金所和深交所原表，再补取上交所的风险指标，并用逐合约日线核验八个 ETF 品种。日期与取样规则见[核查口径](protocol.md)，品种、使用限制与个股场外数据缺口见[结果](results.md)。

在完整桌面项目的 Git 根目录运行以下命令。脚本读取已有的交易所日表，将新增的原始响应、来源链接和 SHA-256 存在本地 `outputs/20261123_cn_option_sources/`。再次运行会核对文件摘要并复算下列两张表。

```sh
uv run studies/20261123_cn_option_sources/coverage.py
```

[逐日品种覆盖](coverage.csv)每行是一种标的在一天的合约数量。`traded_with_prices` 是收盘价、结算价和成交量都为正的合约数；`numeric_delta` 是有数字 Delta 的合约数；`positive_iv` 是公布正隐含波动率的合约数。空白表示该来源未核该字段。[日线样本](price_samples.csv)列出八份合约的来源及价格检查结果；价格原值保存在本地响应中。
