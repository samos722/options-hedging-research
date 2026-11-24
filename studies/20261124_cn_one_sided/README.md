# 只放慢一个方向的对冲

五条慢规则分别只用于卖出、只用于买入、两边都用，共 15 条，看只放慢一边能否守住尾部界限。入选的是每日检查的 0.03 带、只放慢卖出，一年省约 4 bp。[结果](results.md) · [事前方案](protocol.md)

## 复算

在仓库根目录建好 `.venv` 后，在本目录依次运行：

```text
python one_sided.py
python choose.py
```

- `one_sided.py` 需要先跑完[频率曲线研究](../20261124_cn_frequency_frontier/README.md)的 `frontier.py`，它读那里的逐合约账本做对账，并沿用同一套样本、打乱和组合抽样。逐合约账本写到本地 `outputs/20261124_cn_one_sided/`，不入库。
- `choose.py` 写出[逐段结果](paired.csv)、[逐年年度口径](annual.csv)、[按方案的选择](selection.csv)、[各样本汇总](frontier.csv)和[按涨跌分档的逐合约结果](by_move.csv)。
