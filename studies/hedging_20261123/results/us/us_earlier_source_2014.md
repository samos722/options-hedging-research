# 2014 年美国 50 股期权簿来源核验

25 个预定日期全部核完，24 本形成，全部可在相同名册上估值。严格通过 18 本，现金调价恢复 4 本，整倍向前拆股再恢复 2 本。9 月 19 日原始筛选 216 名，有前日同合约 OI 及 20 日 ADV 的 189 名；高成交额五档的较大市值半区各只有 9 名，均未达每档 10 名的规定。1 月 2 日首簿 830 张、名义 5,015,254 美元，OI 用 2013-12-31 的同系列。全年名义区间为 4,962,353–5,069,467 美元。[来源登记](../../protocols/us/us_earlier_source_2014_protocol.md) · [逐窗覆盖](../../us_earlier_source_2014_coverage.csv)

全年 247 个正常决策日，其中 237 日有固定簿。12,324 个股票／基金格中 11,956 格通过同期身份核对，11,953 格有合格真实 15:45 NBBO，股票 11,479/11,850 格，基金 474/474 格。最长报价年龄 59.963 秒，无末时标冲突。11,387 个股票格可作线性更新，463 格采用此前有效 delta；三个半日的 150 个股票格另用此前有效 delta。6 本有股票历史不足120个已完成日收益，最少48个，按登记保留容量和协方差输入的缺失标记。[逐窗来源签名](../../us_earlier_source_2014_snapshots.csv)

| 建仓日 | 标的与有效日 | 条款及处理 |
|---|---|---|
|01-31|MWV，02-04|原股标准合约执行价 35→34，特别股息 1.00 与普通股息 0.25 均在 03-03 应付。|
|03-03|HOT，03-07|执行价 80→79.35，特别股息 0.65 与普通股息 0.35 于 03-28 应付。|
|05-28|AAPL，06-09|每张原合约转七张标准合约，持股乘七。OCC 对本系列公布 625→89.29，七张行权总额比原一张高 3 美元。使用公告列出的 89.29 和原系列实价。|
|08-21 / 11-14|HFC，08-25 / 11-25|两次特别股息均为 0.50。原系列执行价分别为 49.50→49、43→42.50；实际应付日为 09-15 和 12-17。|
|09-05|CLR，09-11|每张原合约转两张 100 股标准合约，执行价 160→80。公告的登记日/寄发日为 09-03/09-10；CRSP 两栏均记为 09-11。发行人、OCC、CRSP、IvyDB 的首次除权交易日均为 09-11，此日开盘前转换库存，无零股或现金待分配。|

公告可查 [MWV 期权交易所备忘](https://boxoptions.com/assets/BOXOnnMemo203280.pdf)、[HOT 的 OCC 34207](https://www.miaxglobal.com/sites/default/files/alert-files/HOT_Cash_Distribution_34207.pdf)、[AAPL 的 OCC 34520](https://infomemo.theocc.com/infomemos?number=34520)、[AAPL 有效前的 OCC 最终调整表 34698](https://www.miaxglobal.com/sites/default/files/alert-files/AAPL_Split_Update_34698.pdf)、[HFC 的 OCC 35095](https://www.miaxglobal.com/sites/default/files/alert-files/HFC_Distribution_35095.pdf)、[HFC 的 OCC 35629](https://www.miaxglobal.com/sites/default/files/alert-files/HFC_Distribution_35629.pdf)及 [CLR 的 OCC 35172](https://www.miaxglobal.com/sites/default/files/alert-files/CLR_Split_35172.pdf)。

原始固定条款检查将改变执行价及标的拆股因子的行标缺，早年加载器最初仅接入现金调价。三年主协议已登记正向拆股，现沿用既有回放的 `contract_counts` 和 `strike_path`，均为 11×50。每个生效日只用当时的标的报价，在上日股票单位下计算 `ratio × spot_1545 − spot_prev_close`；真实行权价舍入保留在法律条款和收盘价格中。前收 delta 和其他日期不变。库存和标准合约依公告倍数换算，每张仍为 100 股。无许可或未验证身份不能借此恢复。[拆股核验与转换](../../us_market_data/us_legacy_source_splits.py) · [原同钟持仓接口](../../us_joint_hedge.py)

`us_earlier_source.stream(2014)` 返回 `(start,50,z,lots,meta)`。对有签名的 9 月 19 日，`z` 和 `lots` 为空，原因在 `meta["status"]`。全部 25 个来源签名、合约、历史输入和 15:45 时间档均可在授权缓存上运行 `python -m us_market_data.us_earlier_source 2014` 离线复验。[加载器](../../us_market_data/us_earlier_source.py)
