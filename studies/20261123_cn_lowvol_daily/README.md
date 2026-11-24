# A 股低波动组合的每日调仓替代

以原 100 股固定名册对照每日逐股 Delta 对冲，检查更窄的带宽、微小交易及剩余期限更新。[预设候选与判据](protocol.md)

2013–2024 年八个新增候选均有年度未过线。小额半调过十年，在另行复核的 2012 年也过线。[结果与逐年金额](results.md) · [动态轮换及 2025 年扩展](../20261123_cn_lowvol_rotation/README.md)

在本目录使用 Python 3.12、NumPy、pandas、SciPy 和 Numba，先执行 `python recheck.py fit`，再执行 `python recheck.py holdout`。第一步使用原研究的本地 `months/` 和 `books/`，并写出冻结选择。第二步使用本地 `outputs/stocks/grid711/p3/final_pre313/`、`dl9_callH12_real_meta.csv` 以及旧行业标签恢复 2012 名册。两步均检查账内去重、结算和 300 本排序。
