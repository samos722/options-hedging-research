# 导入一份已有的美股卖出 call 持仓

从同一个实际期初账户出发，每个收盘分别模拟逐股每日、隔日、0.02／0.05／0.10 固定 delta 带，以及个股与两只 ETF 的联合交易。输入可以包含任意 50–100 个不同股票标的，每个标的一种固定的标准上市 call、任意正整数张数。两只 ETF 可为宽基或行业基金，股票和 ETF 对冲均为整股多头。全部运算在本地完成。[回放入口](../../us_fixed_book.py) [逐日独立复算](../../us_fixed_book_checks.py)

## 先跑一个 75 只股票的例子

在本研究目录依次运行。例子的行情、持仓和合约为可重复生成的模拟数据，适合检查格式和执行账。第二条命令产生的 CSV 可直接用表格软件打开。传入自己的文件夹时使用同一个入口，输出选择一个新目录。

```sh
workdir=$(mktemp -d)
python us_fixed_book_checks.py --example "$workdir/book"
python us_fixed_book.py "$workdir/book" "$workdir/result"
python us_fixed_book_checks.py
```

## 直接运行通过早期检验的 0.02 中心带

`python us_fixed_book.py "$workdir/book" "$workdir/center" --center-band` 只比较逐股每日与 0.02 越界回中心。该模式接受 **50–100 只股票和 0–2 只 ETF**。已有 ETF 库存时两账按容量向零调，纯个股账可直接省略 ETF，也可省略收盘 gamma。两账使用同一实际期初持仓、现金及应收，成交单列佣金、半点差、滑点及冲击，负现金逐日计息。默认冲击系数 `impact_coefficient=0.2`，可在 book.json 改为实际估计。资金压力、拒单及持仓差可从逐日导出复算。程序也接受其他名册，独立效果证据的适用范围见50股高成交额、档内相对较大市值的检验。单本回放只能给已实现盈亏与压力，真实 ES 需要多窗口。为比较真实账户费率，可在新的输出目录分别使用原费率与账户费率运行。[独立检验](us_band_confirm_results.md) · [成交与成本敏感性](us_center_execution_results.md)

若已核实的整倍正向拆股将行权价四舍五入至美分，或特别现金分派导致标准合约行权价等额下调，在生效日该股票的 tape.csv 行填 `strike_adjustment_source`（如具体 OCC 通告编号），并记录原条款可用时点。特别现金分派还须在 dividends.csv 的同日同资产给出一笔 `distype=SD` 且金额等于行权价降幅。名册中的合约身份、交付、到期与逐日条款须一致；该检查核对提供的凭据与字段，来源真实性由输入提供者另核。普通等价拆股维持原输入格式。`python -m us_bands.us_center_bundle_checks` 校验示例；有三年授权缓存时附 `--licensed` 可将 69 本逐一导出为纯股票输入、移除 gamma，再通过同一程序重建全部费用、净值及订单数。

用 `python us_fixed_book.py "$workdir/book" "$workdir/etf" --persistent-etf SPY --valuation-check`，可在本地重放每日、两种买卖带（0.02/0.02 与 0.04/0.02）各自纯股票与加 ETF 的五条路径。将 SPY 换成持仓表中指定的 ETF 标识即可试验其他基金。ETF 每日最多按容量增减，正常决策时以初始名义 10% 为长仓上限，次日现金利息进入实账。模型根据逐股偏离与指定基金的 120 日同步收益下单；如有其他 ETF 期初库存，各账均按容量向零收回。输出中的 `band02_etf` 等为研究候选。若缺完整历史或该基金尾盘价则向零收回。两种股票规则的纯股票和 ETF 版本都从同一个已持账户开始。[美国实证及数学说明](us_persistent_etf_results.md)

## 输入

研究用命令 `python us_fixed_book.py "$workdir/book" "$workdir/renewal" --renewal-bands --valuation-check` 会并排回放每日、固定 0.02 和在 2013 年冻结的逐股成本带。输入 `close_gamma` 为供应商在各个收盘给出的每股期权 gamma，决策按前一收盘和已生效拆股更新。缺 gamma 的名字在该次调仓向每日目标靠拢。额外的 `renewal_widths.csv` 逐日列出有资格的股票数、公共风险价格及相对带宽的第 10、50、90 百分位。所有费用按导入的费表重算。[数学模型和跨期检验](us_renewal_results.md)

将该命令的 `--renewal-bands` 换为 `--daily-clock-bands`，可在同一本实际持仓上另跑三种仅在每个决策时点观察一次的模型带宽。每个交易日使用当前账户费表计算候选的最低佣金、点差、滑点及冲击，`daily_clock_widths.csv` 报告可定标范围和选择网格端点的股票数。零额外尾险训练预算选择固定 0.02（`band02`）；+1 和 +5 bp 的训练预算选择较宽的 `grid_quarter`。回放同时输出各候选的实现损益，额度是否通过须用多个独立窗口的整账风险判断。[每日时钟模型及实证](us_discrete_results.md)

若要检查期权估值如何影响整账亏损，可在任一回放命令附上 `--valuation-check`。新增的 `option_valuations.csv` 给出每个策略在五种日终口径下的实际窗口损失（正值为亏损，单位为期初名义的 bp）：两端中价、期初中价且期末 bid 或 ask、两端均 bid 或均 ask。期权张数按两个端点分别读取，包含已核实的拆股调整。每种口径沿用原来的股票交易、费用和现金。多窗串联时可按共同口径分别计算每日与候选的损失 ES，再相减；单窗只能计算损失。逐合约报价变化的压力范围另见[美国报价检验](us_iv_proxy_results.md)。

| 文件 | 内容 |
|---|---|
| `book.json` | `opening_cash_usd` 为起始收盘后可用现金，负数为融资；`opening_receivables` 可列多笔已赚取应收，每笔含 `pay_date` 和 `usd`。在 `sources` 下分别提供 `equities`、`options`、`signals` 的来源与版本。 |
| `positions.csv` | 每行一个资产，列为 `asset,kind,option_id,short_calls,opening_shares,expiry`。股票的 `kind` 为 `stock`，ETF 为 `etf`、张数为零、期权字段为空。代码按字符串保留。期末须在每个合约到期前，研究假设窗内没有提前行权、平仓或换约。 |
| `sessions.csv` | 日期顺序的 `date,decision_at,close_at,clock`，首行为期初收盘，其余为模拟交易日。`clock=preclose` 使用截至报单时的观察值，`prior` 使用前一收盘资料。时间戳必须含 UTC 偏移量，交易日按纽约当地日期校验。请提供含提前收市的真实交易日历。 |
| `history.csv` | 截至期初收盘的 120 个交易日，每个资产每天一行，列为 `date,asset,total_return,dollar_volume`。收益为单日简单总回报，成交额用美元。最后一天与行情文件的第一天相同。 |
| `tape.csv` | 期初至期末各交易日和每个资产的完整网格。列和时钟见下文。 |
| `dividends.csv` | 可选，窗内除息的现金分配。`asset,ex_date,pay_date,amount`，金额为每股美元。已在期初前除息的部分记入期初应收。 |

`book.json` 的可选参数包括 `max_adv_fraction`（默认 0.01）、`joint_es_allowance_bp`（默认 0），以及 `equity_costs` 下的 `per_share`（每股 0.005 美元）、`minimum`（每笔至少 0.35 美元）、`slippage_rate`（额外 0.0001）、`annual_funding`（负现金年率 0.05）。这些是模拟参数。入账按实际日历天数单利逐日扣款，正余额零息；同一份费率进入买卖费用、情景选单和实际回放。期初属于已有存量，期初权利金已包含在提供的现金和净值中。

**行情列。** 每行包含 `date,asset,option_id`。所有资产提供 `close_bid,close_ask,close_mark,can_fill,dollar_volume,total_return`。允许成交时按收盘买一／卖一模拟，收盘标记必须等于中价。无法成交时填 `can_fill=0` 并提供有来源的有效标记，买卖报价可空。拒单不会修改持仓。期初每项须有有效盘口用于估计按量成本。盘中可提供 `cutoff_mid`、股票的 `cutoff_delta`；如有其中一项，`signal_known_at` 必须记录两项输入可用时间的较晚者，且早于或等于订单截止点。缺项沿用已有的前收盘资料，原始价差、停牌及报价新鲜度由数据提供方核实。

**期权列。** 股票对应的每条资产日记录提供 `option_right=C,option_expiry,premium_multiplier=100,deliverable_shares=100,strike,contract_factor,terms_known_at`，以及 `underlying_close,option_bid,option_ask,close_delta,close_iv,close_greeks_known_at`。ETF 的期权字段留空。期权价格为每股美元，IV 为年化小数。程序逐日核对合约身份、到期、报价与交付口径；正向整倍拆股用逐日累计张数比表示，实际持股按比率转换，行权价保持经济等价。非标准交付、现金并购、期内指派及其他权利变化需另核条款。提供者分别记录条款、决策输入及收盘 Greeks 可用的时间。收盘 Greeks 须在下一次报单前可得。程序可检出时间字段的矛盾，数据本身的来源仍须核验。[OCC 美股期权合约规格](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications)

## 输出和判断

- `orders.csv` 逐资产输出股票 delta、逐股每日目标、可报数量、请求与实得股数、收盘估值、成交价、手续费／点差／滑点和实际库存。保留零订单和拒单行。
- `sessions.csv` 为各策略的逐日整账净值变化、现金、应收、风险超限与是否有可行订单。`summary.csv` 分列期末绝对净 P&L、相对基准净差、各项节费、持仓偏离、债务占用、压力损失及工作量。`run.json` 记录起始净值、来源和所用参数。
- `impact.csv` 保持委托和实得数量，按系数 0、0.2、0.5 重算平方根冲击与随后的融资。波动率或历史成交额不足时标明覆盖。
- 联合策略从保持、部分调仓、逐股调仓和两只 ETF 覆盖等有限订单中，按下一交易日情景下的卖方整账 ES95 额度筛选，再最大化预测净财富。资金、股票、期权中价负债和已产生的应收款都进入财富。当已知付款落在预测区间，按每一个可能余额重算到账后的借款利息。没有可行订单时，选择菜单内预测 ES 最低的订单并标记。历史风险资料不完整时退回逐股调仓。机械窄带按各股票实际股数触发，接受相同成交限制。
- 单份输入得到一条已实现路径。判断能否取代每日对冲，仍须在多批事先锁定的日期上分别计算两账的期末绝对 ES，并核验净收益及尾部的联合不确定性。日内情景检查和期末验收具有不同期限。[基准和验收](../../../../deliverables/portfolio_decisions.md)

## 真行情复核

运行 `python us_fixed_book_checks.py --licensed` 可在有权使用 WRDS 数据或已有核验缓存的环境中复查。2021 年 1 月 4 日的 100 只账、3 月 3 日含拆股和盘口拒单的 100 只账、3 月 17 日的 50 只账，逐股每日、隔日、三条带宽及联合策略均与原引擎核对。五条机械规则另与已发布的逐窗账比较。逐日现金、应收、整股成交、费用和期末期权负债另行独立核算。历史回放沿用前一收盘供应商 Greeks 可在下一报单前使用的约定，供应商文件实际送达账户的时间仍取决于订阅。

同一份 1 月 4 日固定的 75 只真实合约测试另设一个假想期初库存。每股原对冲仓位约五分之一改持 SPY，剩余现金补差，使期初净值相同。由此初始持有 1,001 股 SPY，该期每日账成交 733 笔，窄带成交 587 笔，后者净增 1.0872 bp、节费 0.2140 bp。该数用于检验导入后每个策略确实承接同一份自定义库存。客户持仓、成交回执及实际费用尚待取得。A 股的税费、整手、卖出和结算限制使用国内研究引擎。[美股 50／75／100 只规模实验](us_nested_results.md) [深市执行账](../china/china_band_results.md)

## 用自己的存量账比较越界后的调仓量

使用同一套输入，加上 `python us_fixed_book.py "$workdir/book" "$workdir/reset" --reset-depths`，可运行每日、0.02 越界后回中心／半程／边界、仅股票动态深度、允许股票与两只 ETF 的零额外 ES 规则和 5／10／25 bp 敏感性。其他非负 `joint_es_allowance_bp` 会另增一条该额度的规则。每只股票的 `tape.csv` 加 `close_gamma`，单位为每 1 美元股价变动的 delta 变化，沿用同一份收盘 Greeks 可用时间。单个 gamma 缺失时保留空值；这种股票不能增加相对每日账的待对冲偏离。

`dividends.csv` 可加纽约本地日期 `declared_date`；只有在下单日前已宣告的金额进入预测，已赚应收继续按付款日计息。已核准的整数拆股仍按有效日作用于实际持仓，次日条款变化如在报单日前披露则追随每日。默认 `impact_coefficient=0.2`，可在 `book.json` 修改。每种策略把平方根冲击和随后产生的额外融资直接计入选单和现金，逐笔金额见 `orders.csv` 的 `impact_usd`，期末总额见 `summary.csv`。示例包含合成 gamma 和已知的股息公告日期。运行 `python -m us_risk.us_reset_bundle_checks` 核验自定义费率、开账余额和两日容量；加 `--licensed` 可复算 2021 年各一份 50 股、100 股历史账的九条规则。[数学模型](../../protocols/us/us_reset_protocol.md) · [逐日现金与登记结果复算](../../us_risk/us_reset_bundle_checks.py)

### 按卖方整账尾险决定是否采用 ETF 提案

在同一文件夹增加 `market_iv.csv`，再运行：

```sh
python us_fixed_book.py "$workdir/book" "$workdir/tail" --tail-etf SPY --valuation-check
```

`market_iv.csv` 有 `date,close,known_at` 三列。按日期升序给出 121 行，即 120 个历史交易日开始前的紧邻前收盘，加上与 `history.csv` 一一对应的 120 个历史收盘。每个指数值为同一单位的正数，`known_at` 指该条数据实际可用的带时区时刻，须早于或等于首次报单时间。注明其来源并把缺失水平留空。数据不足时，双模型规则向可达最低 ETF 仓位收回；平隐波和原跟踪规则仍按各自输入运行。`book.json` 可指定非负 `market_iv_loading`，默认为单位传导。对照使用同一名称的 ETF、同一已持股票账、相同成交成本；`gate_flat` 检查平隐波，`gate_both` 同时检查平隐波和市场隐波传导。输出每个可提案日的原模型尾部收益、尾部换位成本和模型准入结果。开账中若有另一只未能立即卖完的 ETF，其剩余头寸也参与整账排序。美国主实验和发生零成交的条件见[整账尾险检验](us_fund_tail_results.md)。

## 按十日尾险预算比较四条股票带

同一批开账日分别导出逐股每日、对称 0.02、对称 0.03、买 0.04／卖 0.02 和买 0.02／卖 0.04。输入沿用上面的真实条款、报单时已知的行情及账户费用。每份输入覆盖同一组合开账至第十个交易日收盘。以下示例假定各期输入放在 `books/`，以开账日期命名。

```sh
for book in books/*/; do
  python us_fixed_book.py "$book" "exports/$(basename "$book")" --directional-bands
done
python -m us_risk.us_paired_budget exports/*/ --train-through 2013-12-31 --radius 0.01 --allowance-bp 0
```

用实际的训练终止日替换示例日期。报告按股票数分组，只用截至该日已结束的账选择规则，再对该日之后开账的样本整组评价。跨界窗口数、同组费率配置数、缺训练或测试窗口的状态均会列出。同组请传入同一类可比持仓、相同执行约定；不同账户可分别运行。每个开账日两本账使用相同的权重。JSON 给出观察均值、不利重配下的费后均值和中价／始末 ask 的整账 ES 差。样本外抽样把握和未观察危机需另行检验。[已知数据的验证和失效距离](us_paired_tv_results.md) · [逐笔测试](../../us_risk/us_paired_budget_checks.py)
