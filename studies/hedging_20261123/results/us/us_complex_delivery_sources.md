# 美国五个复杂交付窗口的来源审计

五本均保留原来的 50 名、张数和十日时钟。**KMR 的在途股份和原期权均能核明。GOOG 的可交易股票与原期权报价齐全，同一股票现金尾数在两账抵消；精确绝对损失仍取决于窗末未知的现金权益。** NYX、PPL、MAS 需要对后继股票制定交易规则；其中 NYX 还缺一日真实原系列估值。这里没有计算策略收益。原 69 本的三年主检验保持独立。[补充登记](../../protocols/us/us_complex_delivery_protocol.md) · [五本逐窗覆盖与签名](../../us_complex_delivery_coverage.csv)

| 窗口、原固定系列 | 合约有效双边 | 生效后有可用当日收盘 delta/gamma | 除权前股票仓位，每日 / 0.02带 | 来源可支持的补充 |
|---|---:|---:|---:|---|
|2013-10-17 KMR，7张|11/11|3/3|576 / 584|原系列仍为标准 100 股。新增同股应收 10.143360 / 10.284240 股，到账在本窗之后。|
|2013-10-31 NYX，9张|10/11|0/2|683 / 683|原 optionid 转 ICE1；11-13 缺价，11-14 有真实双边。需指定 ICE 的目标及可用份额。|
|2015-04-15 GOOG，2张|11/11|0/3|157 / 157|每账同获 0.4310435 股对应的尾数现金；4-29 窗末仍未付。配对差可按指定信号坐标计算。|
|2015-05-28 PPL，37张|11/11|0/8|1,530 / 1,537|TLN 股东权益分别为 191 股加 0.106180 股尾数、191 股加 0.980522 股尾数。两账尾数不同。|
|2015-06-25 MAS，1张|11/11|0/7|33 / 33|各获 3 股 BLD 加 2/3 股的现金替代；两个交易维度需要补充决策规则。|

所有数量从各自原始库存出发，按真实 15:45 信号、前日成交额和波动可得性、整股及收盘成交标记逐日核对至最后含权日。表中收益敏感性所用的日终 Greeks 只有在下一交易日才可作为报单输入。私有缓存同时保存五个固定期权序列、两库分配资料和涉及的股票日价。[来源接口](../../us_bands/us_complex_delivery_source.py)

## KMR 的在途股与单一标准期权

发行人披露当季 KMP 每单位现金为 1.35 美元，KMR 以 10 月 15–28 日十个交易日的均价 76.659 美元折成 KMR 自身股票。原始 CRSP 收盘独立复算了该均价。每原股取得 0.017610 股，登记于 10-31，11-14 支付。CRSP 的变动因子为 0.017611，IvyDB 也给出 1.017611；权益计算采用发行人六位向下取整的数字。发行人说明，存管人或券商为受益持有人记载尾股，累计至整股才可上所卖出。此前的申报也列出同形式按季度派股。OCC 当时的普通季度股票分派规则须满足不超过 10% 等条件；本次同一 optionid、根、执行价、100 股、普通系列标志、合约调整因子和全部日价实际一致。[发行人当季 10-Q](https://www.sec.gov/Archives/edgar/data/1135017/000113501713000048/kmr-2013930x10q.htm) · [受益持有人及六位尾数](https://www.sec.gov/Archives/edgar/data/54502/000095012905010249/h29362b3e424b3.htm) · [OCC 当年规则文本，第 9–10 页](https://www.cftc.gov/stellent/groups/public/%40rulesandproducts/documents/ifdocs/rul051513occ001.pdf)

`z,lots,r=load_kmr()` 返回原始 11×50 窗口及独立权益。标的列 7、PERMNO 88989。`r["entitlement"](h)` 根据每一独立账户的最后含权收盘整股总数返回六位 Decimal；`ex/record/pay` 是 10-29/10-31/11-14。全部 11 日股票及期权可估，股票收盘可成交；10 个报单日均有可靠盘中股票价。整个窗口额外股份仍在途，11-14 以前可用现金和可出售库存均不增加。在途股票按同股中价估值属于研究的盯市口径，实际可处置时点在窗外。将待到账股份计入股票 delta 暴露和只按已到账库存报单是两种可明确回放的规则；原始 `z` 仍保留其严格标记。[原始买卖及金额单位核验](../../us_bands/us_complex_delivery_source.py)

## GOOG 的付现日和可确定的配对差

4-02 是登记日。Nasdaq 将首个除权交易日定在 4-27；DTC 对 CUSIP 38259P706 的 0775-15 号通知明确列出 4-03 至 4-29 的临时权益记账期、4-29 的 due-bill 结算，并按受益持有人层级处理尾数。因此正常结算下，4-24 最后含权收盘时的 157 股在两账取得相同的 0.4310435 股等价尾数。DTC 接受付现指示从 4-30 至 5-01，预计 5-04 分配，4-29 窗末应收未进可用现金。发行人的后续申报仅列总体付款；未查到能证明 4-29 当时受益人在账内可确认的每股付现价格。DTC 官网原网址现直连返回404，已取得并保存其历史公开 PDF，原文件 SHA-256 为 `7aeb4a98d4b47a04cb189a4cab7f0cb7c2aa4c93e85519001332a0763a22ffcc`。[Nasdaq 公告](https://www.nasdaqtrader.com/TraderNews.aspx?id=ETA2015-52) · [DTC 原件固定归档](https://web.archive.org/web/20201127201455id_/https://www.dtcc.com/-/media/Files/pdf/2015/4/27/0775-15.pdf) · [发行人 10-Q](https://www.sec.gov/Archives/edgar/data/1288776/000128877615000046/goog10-qq32015.htm)

GOOG1 每张交割 100 股加 0.27455 股尾数对应的现金，原张数、执行价和每报价单位 100 美元的乘数不变。IvyDB 上原 optionid 11 日皆有真实双边，调整后三个收盘的供应商 Greeks 皆缺。这里用调整系列双边盯市，不能再把期权行权时的尾数额加进期权市值。OCC 4-24 公告规定，在尾数折现金额确定前，调整系列的临时标的是 1.0027455 倍 GOOG 现货。[OCC 36629](https://www.miaxglobal.com/sites/default/files/alert-files/GOOG_Distribution_36629.pdf)

`load_goog(coordinate)` 返回 `z,lots,r`，股票列 48。三种源信号都只用报单前已知输入。`original_stock` 完整保留原机械股票价差公式，4-27/28/29 每日库存 153/169/169 股。`occ_basket` 在除权日把股票转换为 OCC 临时标的价，再按原 100 股单位换算，下单库存为 155/169/169。`occ_chain` 另乘临时标的对股票的导数，随后以前次有效 delta 按同样单位回退，下单库存为 156/169/169。后两种是明示的坐标敏感性，后者还假设临时浮动定价适用于该决定时点；三种情形下带宽账均为157/169/169股。对每一套给定的订单定义，两本同额且未入现金的股票应收不改变配对净差或窗内融资。若共同的期末应收为非负的未知数 C，每本的正确终值应给零权益账加 C；零权益账给出损失上界。单本绝对损失、跨本 ES 和把坐标敏感性当作真实新供应商 Greeks 均不能从此推出。

## 两个标的、股票选举及缺报

- **NYX。** 原固定 optionid 在 11-14 转到 ICE 的新 secid，变为 ICE1。每张标准对价由17股 ICE、1,127美元和 0.03 股 ICE 的现金替代组成。OCC 在 11-14 仍声明尾数定价待定，实际标准股东选举为每股0.1703股 ICE 及11.27美元。CRSP 的每股11.15442美元对应另一种经比例配授的 *stock election*；与期权标准交割不同。按原 optionid、精确 OSI 系列及原证券同到期、同方向和执行价，11-13 的 IvyDB 查询均零行，11-14 可见同系列。Cboe Hanweck 的2013物理表和别名均实读被拒（42501）。ICE 两日有实际正常收盘双边，但首次交易日盘中身份未通过原三源核对，次日通过。即使选定不作特别股东选举，仍缺 11-13 的期权逐日估值，以及原 NYX 库存改用 ICE 股数后的单股带宽坐标。[OCC 33569](https://infomemo.theocc.com/infomemos?number=33569) · [发行方列出的三种实际选举](https://s2.q4cdn.com/154085107/files/doc_downloads/corporate_actions/nyse-euronext-form-8937-report-of-organizational-actions-affecting-basis-of-securities-signed-12-6-13.pdf)
- **PPL。** 每张 PPL1 保留100股 PPL，并获12股 TLN 和其余尾数的现金替代。OCC 5-18 只列约 0.125 的分配比；发行人随后报实际为每股0.124906，故每张潜在零股为0.4906。股东的尾数按账户合并及净出售所得分摊。CRSP 记入每股2.3432的非现金证券分拆金额，不能记作交易现金。TLN 的8个日终股票双边及8个严格15:45中价均已取齐。原 PPL1 8个窗内日终均无供应商 Greeks；现有股票规则未定义怎样同时交易 PPL/TLN 来匹配复杂期权的两个价格敏感度。没有确认受益持有人实际尾数单位售价与到账日。[OCC 36769](https://www.miaxglobal.com/sites/default/files/alert-files/PPL_Distribution_36769.pdf) · [发行人 Form 8937](https://web.archive.org/web/20150919020030id_/http://www.pplweb.com/wp-content/uploads/2015/06/PPL-Form-8397-Signed-v6-Talen-website-addition-2015-06-04.pdf)
- **MAS。** 每张 MAS1 保留100股 MAS，外加11股 BLD 及 1/9 股 BLD 的现金替代。每9股 MAS 派1股 BLD。Masco 于7-10签发的股东说明给出尾数实际净售价每 BLD 股27.50美元；两账各33股时分别获3整股、另有 2/3 股尾数，对应约18.33美元。说明书的签发时间无法证明各受益人实际可用现金进账日。CRSP 每原股3.00的证券分拆价值也不能记作现金。BLD 全7个窗内日终双边及7个15:45价均已实核，原 MAS1 全7日均无供应商 Greeks。用何种股票与份数来覆盖第二种标的仍需新规则。[OCC 36919](https://www.miaxglobal.com/sites/default/files/alert-files/MAS_Distribution_36919.pdf) · [Masco 7-10 股东说明固定归档](https://web.archive.org/web/20200921145825id_/https://s1.q4cdn.com/387119661/files/doc_downloads/spin_off_tax/TopBuild-Tax-Basis-Instructions.pdf)

`source(start)` 返回原 `z,listing,lots,meta` 和逐次证据，`child_tape(start)` 给出 ICE、TLN、BLD 自实际生效日起的经签名 15:45 观测及缺口。运行 `python -m us_bands.us_complex_delivery_source` 从私有缓存离线核查五本和三份后继股票快照，重建派生覆盖 CSV。`--fetch` 仅取上述窄范围证据，按证券分批、串行访问 WRDS。`python -m us_bands.us_complex_delivery_documents` 验证8份已保存的发行人、OCC和DTC原件。官方资料有法律和会计意义，实际卖空负债及库存的报价均来自授权的交易数据。[原件来源与摘要校验](../../us_bands/us_complex_delivery_documents.py)
