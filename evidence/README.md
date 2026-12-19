# 数据字典和恢复步骤

[项目首页](../README.md) · [答辩对照](review.md) · [复核方法](checks.md) · [原研究文件索引](inventory.csv) · [下载数据附件](https://github.com/samos722/options-hedging-research/releases/tag/research-75a0650-v1)

## 怎么从结论查回账本

以 [61 号](../studies/20261126_cn_check_to_delta/results.md) 的 C2 为例。在 [summary.csv](summary.csv) 查看十组等权均值，在 [full.csv](full.csv) 筛选 `study=61, rule=C2`，再到 [annual.csv](annual.csv) 加上 `pass=0`。例如高成交额 100 在 2024 年净增 63.98 bp，策略自身最差 5% 比每日的最差 5% 低 7.69 bp，所以这一年没有通过。用 [monthly.csv](monthly.csv) 筛选 `group=large` 和该年月份能继续定位起息批次。年度尾部需要重新排序该年所有账本，不能直接平均每月尾部。

要查原始金额，下载全部 04 分包。以 2024 年 1 月为例，读取 `outputs/20261126_cn_check_to_delta/202401.npz` 中 `large` 的第四个设置，并在 `outputs/20261126_cn_tail_protection/202401.npz` 中按相同下标取 `large_daily` 和 `large_premium`。前四个现金字段依次是线性费税、冲击、融资、股票损益。净损益等于期权净现金流加股票损益，减融资、费税和冲击。50 只组合 1 bp 为 15,000 元，100 只为 30,000 元。

| 字段 | 含义 |
|---|---|
| period, group, portfolio, study, rule | 起息期、组代码、组名、研究编号、策略设置。跨表连接时保留研究编号 |
| books | 本组本期账本数。13 年内剔除 201601 和 202512，154 个起息月 × 每月 500 本 × 10 组，共 770,000 组内账本。策略共用同批账，持有期重叠 |
| daily_mean_bp, strategy_mean_bp | 每日基准与策略各自的平均净损益 |
| gain_bp, saved_bp | 策略减每日的平均净损益、每日减策略的平均费税及冲击。前者已包含后者 |
| daily_tail_bp, strategy_tail_bp, tail_margin_bp | 各自排序取最差 5% 均值，尾差为策略减每日 |
| paired_tail_bp | 每本先算策略减每日，再取最差 5% 均值。数值越负，同账落后越多 |
| pass, years_passed | 年度净增 ≥ 0 且各自排序的尾差 > 0 记 1。全期统计 13 年通过次数 |
| passed_group_years, groups_passing_all_13, weakest_annual_tail_margin_bp | 130 个组年中通过数、全部通过的组数、130 个组年中的最小尾差 |

### 策略编号

- [52 号](../studies/20261126_cn_tail_protection/guard52.py)在错峰排期上加保护。N 无额外保护，W 周末查 WW 带，R 按组合方差排单，B 净 beta 限额，L 涨跌停后处理，G 大偏离，M 大盘状态，WL 合并 W 与 L。
- [54 号](../studies/20261126_cn_protection_dial/dial54.py)的 `2x0.5` 表示每周查两次、带宽为 WW 的一半。52 的 W 与 54 的 1x1 是重复对照。
- [61 号](../studies/20261126_cn_check_to_delta/protocol.md)的 D 有分组错峰排期，C 无排期，1 为周末全回 Delta，2 增加周三全回。W、W2 复用 54 号 1x1、2x1。
- [62 号](../studies/20261126_cn_interval_placebo/protocol.md)的数字是统一错峰间隔的报价日数，周三和周末仍全回。无排期复用 C2。因此表内 28 个研究设置不能视为 28 项独立试验。
- [答辩表](defense.csv)单独转录[原件](../deliverables/defense_call_snowball_1205.pptx)的第 17、32 页，保留展示精度。rule 与 base 分别指最终方案与页内对照，两列收益和节费都相对每日。saved_pct_daily 为每日费用的百分数，min 是 13 年中对应指标最小值。不得将其拼入 14:30 的账本表。

## 附件怎么选

[逐包字节数和 SHA-256](assets.csv) · [包内路径、字节数和 SHA-256](files.csv)。共 25 个 ZIP，压缩后 10,752,969,964 字节，内含 12,346 个文件，展开后 13,464,718,361 字节。每份 ZIP 可单独解压。需要某类完整数据时，请下载该前缀的所有文件。

| 前缀 | 内容 | 还原位置 |
|---|---|---|
| 01 | 963 只股票，修正前后 Parquet、逐年行情及核验 | data/cn_963_1430_close |
| 02 | 25 号修正面板及留存的早期输出 | outputs |
| 03 | 其他股票、ETF、指数及盘中行情等本地输入 | data |
| 04 | 52、54、61、62 号的 616 份月账及相关输出 | outputs |
| 05 | 随机 100 周末 Gamma、25 只上限与 beta 对照 | supplement |
| 06 | 扩展行情和历史输入 | data_ext、data_ext2、data_ext3 |
| 07 | Call 和雪球定价与 Greeks 查表数据 | data/tables |
| 08 | 早期报告、演示文稿和历史归档 | report、archive |

## 最短复算路径

可在发布页直接下载 ZIP，放到仓库根目录下的 downloads 文件夹，跳过 gh 命令。也可以登录 GitHub CLI 后从仓库根目录执行以下命令。建议 Python 3.12，恢复仅使用标准库，汇总只依赖 NumPy。目标文件系统需支持硬链接，例如 NTFS。若已有同名文件且内容不同，程序会保留原件并报错。

```powershell
gh release download research-75a0650-v1 -R samos722/options-hedging-research -p "04-*.zip" -D downloads
python evidence/restore.py downloads --prefix 04-
python -m pip install numpy
python evidence/rebuild.py --dest downloads/rebuilt
```

[rebuild.py](rebuild.py) 对四份原 metrics.csv 的全期 310 行核对净增、节费、同账最差 5%、最弱年尾差和通过年数，再生成四份 CSV。原始三时段 930 行的工作区复核见[记录](checks.md)。这是从结算现金账重算，不覆盖全部行情重放和成交模拟。

如需恢复全部附件，可从干净克隆运行以下命令。已有部分下载时跳过已下载的包，校验失败时重新下载相应文件。

```powershell
gh release download research-75a0650-v1 -R samos722/options-hedging-research -p "*.zip" -D downloads --skip-existing
python evidence/restore.py downloads --verify-only
python evidence/restore.py downloads
```

## 保存范围

- 研究版基点为 `75a0650`。保留 [Windows 说明](../maintenance/WINDOWS.md)、[历史依赖记录](venv_freeze_20261126.txt)、[外层报告导航](reports.md)及[较早的一页摘要](brief.md)。原有手册中的 cms 指本仓库根目录。两个外层实验移至 [supplement](../supplement)，其中 Gamma 脚本已适配目录层级。
- [行情缺失日期](missing_dates.csv)、[缺失股票年](missing_stock_years.csv)、[时间戳样例](clock_sample.csv)可直接查看。历史输出缓存有缺口，不能保证所有早期研究都可直接重跑。
- [历史报告与文献](library.md)保留书目。第三方书籍和论文全文、[五个外部仓库](external.csv)的副本、环境目录、重复下载及运行日志未再打包。行情与附件供有权访问的项目成员按原数据许可使用，未核实公开再分发权。
