# 共同部分用指数对冲、个股部分放慢

慢对冲相对每日对冲的偏差大部分是各股票共同的。这里给三条慢规则各配一个指数头寸，每天对冲整本账的 beta 加权缺口，看能否守住同一尾部界限并留下节费。结论是不能。[结果](results.md) · [事前方案](protocol.md)

## 复算

在仓库根目录建好 `.venv` 后，在本目录依次运行：

```text
python overlay.py
python choose.py
```

- `overlay.py` 需要先跑完[频率曲线研究](../20261124_cn_frequency_frontier/README.md)的 `frontier.py`，它读那里的逐合约账本做对账，并沿用同一套样本、打乱和组合抽样。逐本结果写到本地 `outputs/20261124_cn_index_overlay/`，不入库。中证 500 和沪深 300 指数来自 `data/prices/`。
- `choose.py` 写出[逐段结果](paired.csv)、[逐年年度口径](annual.csv)、[按方案的选择](selection.csv)、[各样本汇总](frontier.csv)和[指数费率敏感性](fee_sensitivity.csv)。
