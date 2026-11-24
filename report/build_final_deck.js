// 卖出雪球的对冲方法比较：汇报幻灯片初稿（数据 report/final_deck_data.json，由 report/final_deck_data.py 从 final/ 生成）。
// NODE_PATH=<装了 pptxgenjs 的 node_modules> node report/build_final_deck.js
// 内容同 report/build_final_report.py（PDF 初稿）；只放不押方向的方法（方案第六节第 5 条）。图表都是 PowerPoint 原生图表。
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require("/Users/yrx/Library/Application Support/Claude/local-agent-mode-sessions/skills-plugin/d11063db-c603-46c7-ad3e-94b5887f4fbf/a667cfe3-6ff0-434f-8a47-0059555436a6/skills/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "final_deck_data.json"), "utf8"));
const H = D.head;
const OUTFILE = path.join(__dirname, "exports", "雪球对冲方法比较_汇报初稿.pptx");

const THEME = {
  name: "Ink and Vermilion",
  headFontFace: "PingFang SC",
  bodyFontFace: "PingFang SC",
  colors: {
    dk1: "1B2A3A", lt1: "FFFFFF", dk2: "2E4057", lt2: "F1F4F7",
    accent1: "C8102E", accent2: "0F7B6C", accent3: "B8860B", accent4: "5B6B7A",
    accent5: "8C1C2B", accent6: "7FA7A0", hlink: "0F7B6C", folHlink: "5B6B7A",
  },
};
const HEX = THEME.colors;
// 图表配色（Okabe–Ito 2008，色盲友好），跟 PDF 的图一致
const OI = { orange: "E69F00", sky: "56B4E9", green: "009E73", blue: "0072B2", verm: "D55E00", purple: "CC79A7", grey: "8C8C8C" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.33 x 7.5
pres.title = "卖出雪球的对冲方法比较";
pres.author = "Claude";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ───────── 版式 ─────────
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.5, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 1.6, fontSize: 18,
      color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.7, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true,
      color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "卖出雪球的对冲方法比较（汇报初稿）· 711 只深市个股 · 主口径 · 2026-11", options: { x: 0.6, y: 6.95, w: 9, h: 0.3,
      fontSize: 10, color: HEX.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent4 },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 0.9, fontSize: 34, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

// ───────── 小工具（同 report/build_deck.js） ─────────
const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
const num = (s, x, y, n, fill) => {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: fill || C.accent1 }, line: { color: fill || C.accent1 }, objectName: `circle ${n}` });
  s.addText(String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
};
const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 14 }, o));
const bullets = (items, extra) => items.flatMap((t, i) => {
  const parts = Array.isArray(t) ? t : [t], last = i === items.length - 1;
  return parts.map((p, j) => ({ text: p, options: j === 0
    ? Object.assign({ bullet: true, breakLine: parts.length === 1 && !last, paraSpaceAfter: 6 }, extra || {})
    : { softBreakBefore: true, breakLine: j === parts.length - 1 && !last } }));
});
const chartBase = () => ({
  catAxisLabelColor: "5B6B7A", valAxisLabelColor: "5B6B7A", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", valGridLine: { color: "E2E7EC", size: 0.5 }, catGridLine: { style: "none" },
  dataLabelFontSize: 10, dataLabelColor: "1B2A3A", legendFontSize: 11, titleFontSize: 13, titleColor: "1B2A3A",
});
const tableOpts = (o) => Object.assign({ fontSize: 12, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DCE3" },
  valign: "middle", margin: [0.04, 0.08, 0.04, 0.08] }, o);
const head = (cells) => cells.map(t => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 } } }));
const sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);

// ═════════ 1. 题目 ═════════
pres.addSection({ title: "开篇" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "开篇" });
s.addText("卖出雪球，用股票对冲：哪种方法更好？", { placeholder: "title" });
s.addText([
  { text: `${H.n_methods} 个方法过同一个评价脚本 · 711 只深市个股 · 1 年期雪球（敲入 75%、敲出 100%）`, options: { breakLine: true } },
  { text: "主口径：手续费买万 2 / 卖万 7 + 冲击 Y = 0.2 + 收盘涨跌停不能交易 · 2 倍 delta 上限 · 最多 7 天不对冲", options: { color: "8FA3B8", fontSize: 15 } },
], { placeholder: "body" });
s.addNotes("题目：卖方用标的股票对冲 1 年期雪球，比较按时间调仓、条带、换对冲目标（回归）、机器学习、宏观五类方法，基准是每天调到局部波动 delta。");

// ═════════ 2. 结论 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "开篇" });
s.addText("结论：带的好处小但确定；网络得分高但带不合理", { placeholder: "title" });
const stats = [
  [`+${H.ens.toFixed(1)}bp`, "不交易带网络 5 种子集成\n得分高，但学出来的带\n不合理，不推荐", C.accent2],
  [`t = ${H.t_ens.toFixed(2)}`, `多重检验（${H.n_mt} 个方法）下\n临界值 ${H.crit.toFixed(2)}，集成不显著`, C.accent1],
  [`+${H.lmkw.toFixed(0)} ~ +${H.ww.toFixed(0)}bp`, "LMKW、对称 WW 带\n小但多重检验下显著\n四组判定没全过", C.accent3],
  [`≤ −${H.ddpg.toLocaleString()}bp`, "强化学习（DDPG）\n照官方代码搬过来\n4 个配置都没学会", C.accent5],
];
stats.forEach(([big, small, col], i) => {
  const x = 0.6 + i * 3.08;
  card(s, x, 1.55, 2.85, 2.8, C.background2, `stat card ${i + 1}`);
  txt(s, big, { x: x + 0.25, y: 1.8, w: 2.45, h: 0.85, fontSize: 30, bold: true, color: col, valign: "middle" });
  txt(s, small, { x: x + 0.25, y: 2.8, w: 2.45, h: 1.45, fontSize: 14, color: C.text2 });
});
card(s, 0.6, 4.6, 12.1, 1.85, C.background2, "takeaway");
txt(s, [
  { text: "得分 = 每份合约损益的均值 − 1.5 × 标准差（bp，占名义本金），比的都是减每日 delta 的差。", options: { breakLine: true, color: C.text2 } },
  { text: `集成的均值差偏向下跌的合约：下跌的只占 ${H.down_share_n.toFixed(0)}% 的份数，均值多 ${sg(H.ens_down)}，上涨的只多 ${sg(H.ens_up)}。`, options: { breakLine: true } },
  { text: "三个比较对象都没有让整本账的日波动比每日 delta 小；好处表现为总损益多，不是更稳。", options: {} },
], { x: 0.9, y: 4.6, w: 11.5, h: 1.85, fontSize: 15, valign: "middle", paraSpaceAfter: 6 });
s.addNotes(`样本：711 只、2021–2025 起息三组合起来 ${H.n.toLocaleString()} 份。每日 delta 自己的得分 ${H.base_score}，均值 ${H.base_mean}，标准差 ${H.base_sd}，成本 ${H.base_cost}bp / 份。`);

// ═════════ 3. 设定 ═════════
pres.addSection({ title: "设定" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "设定" });
s.addText("设定和怎么比", { placeholder: "title" });
const cols = [
  ["合约与数据", [["1 年期雪球：敲入 75% 每日观察", "敲出 100% 每月观察，不续作"], ["711 只深市个股（剔除退市）", "另外 249 只只用来检验"],
    ["每天的估值、delta、gamma", "来自局部波动曲面", "（Stutzer 倾斜）"], "波动用 blended HV"]],
  ["成本与约束", [["手续费买万 2、卖万 7"], ["冲击：Bucci 等 2019", "小单线性、大单平方根，Y = 0.2"], ["收盘涨停不能买、跌停不能卖"],
    ["2 倍 delta 上限，最多 7 天不对冲"], "名义本金 300 万，只在收盘交易"]],
  ["怎么比", [["得分 = 均值 − 1.5 × 标准差", "（c = 1.5，Cao 等 2021）"], ["判定 1：2021 年以后四组都赢"], ["判定 2：方向斜率的绝对值", "不比每日 delta 大"],
    ["多重检验：SPA、StepM、MCS", `${H.n_cfg_mt} 个配置 → ${H.n_mt} 个方法（含主表之后试的 ${H.n_later} 个），59 个起息月`]]],
];
cols.forEach(([h, items], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.55, 3.85, 4.85, C.background2, `setup card ${i + 1}`);
  num(s, x + 0.3, 1.8, i + 1, i === 0 ? C.accent1 : i === 1 ? C.accent2 : C.accent3);
  txt(s, h, { x: x + 0.95, y: 1.8, w: 2.7, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
  txt(s, bullets(items), { x: x + 0.3, y: 2.55, w: 3.3, h: 3.7, fontSize: 14, color: C.text2 });
});
s.addNotes("四组 = 711 只 1 月、7 月起息，另外 249 只 1 月起息，711 只其余月份 2021 年起息。从 2021 年开始，是因为有的方法用 2016–2020 年的行情训练或选参数。网络要两个种子都过（或 5 种子集成过）才算这个配置过。");

// ═════════ 4. 方法 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "设定" });
s.addText("比了五类方法：能对上原文的先对上，再搬到雪球", { placeholder: "title" });
const M = [
  ["A 按时间", "每日 delta（基准）、每 N 天、BS delta", "Boyle–Emanuel 1980*；Martellini–Priaulet 2002*", "N = 2 在 2016–2020 样本上选"],
  ["B 条带", "delta 容忍带、固定带宽、股价容忍带、Zakamouline", "Luoma 2010；Martellini–Priaulet 2002*；Zakamouline 2005、2006a*", "2016–2020 样本上选参数"],
  ["", "对称 WW 带、LMKW 带 + 有限速度", "Whalley–Wilmott 1997*；Liu–Muhle-Karbe–Weber 2017", "文献公式；γ = η = 1000 沿用以前的事先定值"],
  ["C 换目标", "5 个回归、HedgeNet 3 组特征", "Hull–White 2017；Ruf–Wang 2022（官方代码）", "滚动窗口，只用之前的数据"],
  ["D 机器学习", "前馈、不交易带、LSTM、集成、微调；DDPG", "Buehler 等 2019；Imaki 等 2021；Cao 等 2021", "训练（模拟器 / 去漂移的真实行情）"],
  ["E 宏观", "HAR 预测的波动查 delta（± WW 带）", "Corsi 2009", "2016–2020 估一次，不重新拟合"],
];
s.addTable([head(["族", "方法", "出处", "参数从哪来"])].concat(M.map((r, i) => r.map(c => ({ text: c, options: { fill: { color: i % 2 ? "FFFFFF" : "F1F4F7" } } })))),
  tableOpts({ x: 0.6, y: 1.5, w: 12.1, colW: [1.4, 3.6, 4.4, 2.7], fontSize: 13 }));
txt(s, "* 本地没有全文，据别的文献转述（见报告参考文献）", { x: 0.6, y: 4.75, w: 12.1, h: 0.3, fontSize: 11, color: C.text2 });
card(s, 0.6, 5.2, 12.1, 1.45, C.background2, "methods takeaway");
txt(s, [
  { text: "对上了原文数字或图的：", options: { bold: true } },
  { text: "Luoma 2010 附录 B 的四种规则（含 WW 带）、LMKW 图 2、Ruf–Wang 在线附录 A、Cao 等 2021 的 8 个场景；Buehler 等 2019 的 Heston 例子对上两项、99% CVaR 差 12%。", options: { breakLine: true } },
  { text: "没有对上原文数字的：", options: { bold: true } },
  { text: "Zakamouline 带只核对了公式；LSTM、集成、预训练 + 微调没有可对照的原文数字。只改搬到雪球必须改的。", options: {} },
], { x: 0.9, y: 5.25, w: 11.5, h: 1.35, fontSize: 13, color: C.text2, valign: "middle" });
s.addNotes("每个方法写清楚：假设、好处从哪来、路径依赖、参数从哪来、稳健性、代价（方案第五节）。Cao 等 2021、Ruf–Wang 2022 用的是官方代码。");

// ═════════ 5. 得分差 ═════════
pres.addSection({ title: "结果" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "结果" });
s.addText("得分差：网络 +16 到 +20bp，带 +2 到 +3bp，回归没赢", { placeholder: "title" });
const bar = D.bar.slice().reverse();
const isPass = bar.map(b => b.both);
s.addChart(pres.charts.BAR, [
  { name: "四组两个判定都过", labels: bar.map(b => b.name), values: bar.map((b, i) => isPass[i] ? b.v : null) },
  { name: "判定没全过", labels: bar.map(b => b.name), values: bar.map((b, i) => isPass[i] ? null : b.v) },
], Object.assign(chartBase(), {
  x: 0.6, y: 1.4, w: 8.4, h: 5.4, barDir: "bar", barGrouping: "clustered", barOverlapPct: 100, chartColors: [HEX.accent2, "9AA7B4"], barGapWidthPct: 45,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;−0.0;;", showLegend: true, legendPos: "b", catAxisLabelPos: "low",
  valAxisTitle: "得分差（bp / 份，减每日 delta）", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: "5B6B7A",
  catAxisLabelFontSize: 11, valAxisMinVal: -10, valAxisMaxVal: 25, valAxisMajorUnit: 5,
}));
card(s, 9.3, 1.5, 3.4, 5.2, C.background2, "bar notes");
txt(s, bullets([
  ["样本：711 只、2021–2025", `起息三组合起来 ${H.n.toLocaleString()} 份`],
  `判定都过的网络 ${H.n_nets} 个：${sg(H.nets_lo)} 到 ${sg(H.nets_hi)}，中位数 ${sg(H.nets_med)}`,
  ["图外更差的：", `每 2 天 ${sg(D.far.n2)}`, `HedgeNet-1 ${sg(D.far.hn1)}`, `DDPG 低 ${H.ddpg.toLocaleString()}bp 以上`],
  [`BS delta ${sg(H.bs)}：`, `最差 5% 差 ${Math.abs(H.bs_cvar).toFixed(0)}bp`],
]), { x: 9.55, y: 1.7, w: 3.0, h: 4.9, fontSize: 13, color: C.text2 });
s.addNotes("回归（Hull–White、Ruf–Wang）降了对冲误差（Gain 为正），但得分都没赢；HedgeNet-3 得分略高但判定 1 不过。HAR 得分高，但方向斜率四组都比每日 delta 大，判定都不过。");

// ═════════ 6. 前沿 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "结果" });
s.addText("前沿：多数带族贴着等值线走，网络在左上方", { placeholder: "title" });
const FR = D.frontier;
const famCol = [OI.sky, OI.green, OI.purple, OI.blue, OI.orange, OI.verm];
const lay = { x: 0.08, y: 0.05, w: 0.88, h: 0.83 };
const axes = { valAxisMinVal: -20, valAxisMaxVal: 30, valAxisMajorUnit: 10, catAxisMinVal: 580, catAxisMaxVal: 615, catAxisMajorUnit: 5,
  catAxisCrossesAt: 580, valAxisCrossesAt: -20 };
// 每条线各占自己的几行（按参数顺序），别的线在这几行留空；空点按 span 连起来，所以每条线按自己的参数顺序连
const blocks = FR.lines.map(l => ({ name: l.name, x: l.x, y: l.y }));
blocks.push({ name: "每日 delta 的等值线", x: [580, 615], y: [580, 615].map(x => FR.score + 1.5 * x) });
const allX = [].concat(...blocks.map(b => b.x));
const lineSeries = blocks.map((b, k) => {
  const off = blocks.slice(0, k).reduce((a, q) => a + q.x.length, 0);
  return { name: b.name, values: allX.map((_, i) => (i >= off && i < off + b.x.length) ? b.y[i - off] : null) };
});
s.addChart(pres.charts.SCATTER, [{ name: "X", values: allX }].concat(lineSeries), Object.assign(chartBase(), axes, {
  x: 0.6, y: 1.35, w: 8.4, h: 5.45, layout: lay, chartColors: famCol.concat(["5B6B7A"]), lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5,
  showLegend: false, valAxisTitle: "每份合约损益的均值（bp）", showValAxisTitle: true, catAxisTitle: "每份合约损益的标准差（bp）", showCatAxisTitle: true,
  valAxisTitleFontSize: 11, catAxisTitleFontSize: 11, valAxisTitleColor: "5B6B7A", catAxisTitleColor: "5B6B7A", displayBlanksAs: "span",
}));
// 点（网络、集成、回归、每日 delta）：同样的版面和坐标轴，叠在上面
const pts = [["判定都过的单个网络", FR.nets, "A0A0A0"], ["回归、HedgeNet", FR.regs, "6F8FAF"], ["5 种子集成", FR.ens, HEX.accent1], ["每日 delta", FR.base, "000000"]];
const px = [].concat(...pts.map(p => p[1].x));
const ptSeries = pts.map(([n, p], k) => {
  const off = pts.slice(0, k).reduce((a, q) => a + q[1].x.length, 0);
  return { name: n, values: px.map((_, i) => (i >= off && i < off + p.x.length) ? p.y[i - off] : null) };
});
s.addChart(pres.charts.SCATTER, [{ name: "X", values: px }].concat(ptSeries),
  Object.assign(chartBase(), axes, {
    x: 0.6, y: 1.35, w: 8.4, h: 5.45, layout: lay, chartColors: pts.map(p => p[2]), lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    showLegend: false, valGridLine: { style: "none" },
    valAxisHidden: false, catAxisHidden: false, showValAxisTitle: true, valAxisTitle: "每份合约损益的均值（bp）", showCatAxisTitle: true, catAxisTitle: "每份合约损益的标准差（bp）",
    valAxisTitleFontSize: 11, catAxisTitleFontSize: 11, valAxisTitleColor: "5B6B7A", catAxisTitleColor: "5B6B7A",
  }));
// 手做的图例
card(s, 9.3, 1.45, 3.4, 5.25, C.background2, "frontier legend");
const leg = FR.lines.map((l, i) => [l.name, famCol[i], "line"]).concat([["每日 delta 的等值线", "5B6B7A", "line"]], pts.map(p => [p[0], p[2], "dot"]));
leg.forEach(([n, col, kind], i) => {
  const y = 1.7 + i * 0.42;
  if (kind === "line") s.addShape(pres.shapes.LINE, { x: 9.55, y: y + 0.14, w: 0.45, h: 0, line: { color: col, width: 2 }, objectName: `legend line ${i}` });
  else s.addShape(pres.shapes.OVAL, { x: 9.68, y: y + 0.05, w: 0.18, h: 0.18, fill: { color: col }, line: { color: col }, objectName: `legend dot ${i}` });
  txt(s, n, { x: 10.1, y, w: 2.5, h: 0.32, fontSize: 12, color: C.text2, valign: "middle" });
});
txt(s, "等值线左上方得分更高", { x: 9.55, y: 6.3, w: 3.0, h: 0.3, fontSize: 11, color: C.text2 });
s.addNotes("只画了每日 delta 附近（标准差 580–615bp）；更宽的带、每 N 天、HedgeNet-1、DDPG 在图外。除 Zakamouline 以外，带族都从每日 delta 附近出发，带变宽时往右上走：窄到中等宽度时在等值线上方一点（各族最好的 +0.7 到 +3.5bp），再宽就落到下面；Zakamouline 六个参数都在等值线下面（−0.2 到 −11.0）。判定都过的网络都在左上方；回归多数在每日 delta 左下方。");

// ═════════ 7. 多重检验 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "结果" });
s.addText("多重检验：确定的是带的小好处；_v5 集成不显著", { placeholder: "title" });
const mt = [
  ["SPA", "p = 0.000", "三个块长（12 / 6 / 24）都拒绝\n“没有方法比每日 delta 好”", C.accent2],
  ["StepM", `${H.n_stepm} 个`, `${H.n_band} 个带（+${H.band_lo.toFixed(1)} 到 +${H.band_hi.toFixed(1)}bp）\n${H.n_seed} 个单种子网络、${H.n_ens_later} 个之后的集成、\n${H.n_ts} 个期限结构规则（都不推荐）\n_v5 集成不显著（t ${H.t_ens.toFixed(2)} / ${H.t_ens_f.toFixed(2)}）`, C.accent3],
  ["MCS", `${H.n_mcs} 个`, `跟最好的分不出来：${H.n_mcs_nets} 个网络\n+ ${H.n_mcs_rules} 个规则 + ${H.n_mcs_vol} 个换 vol 的\n每日 delta、LMKW + 有限速度不在\n（p = ${H.p_base.toFixed(3)}、${H.p_lmkw.toFixed(3)}）`, C.accent1],
];
mt.forEach(([h, big, small, col], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.85, 3.55, C.background2, `mt card ${i + 1}`);
  txt(s, h, { x: x + 0.3, y: 1.7, w: 3.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  txt(s, big, { x: x + 0.3, y: 2.15, w: 3.3, h: 0.75, fontSize: 32, bold: true, color: col, valign: "middle" });
  txt(s, small, { x: x + 0.3, y: 3.0, w: 3.3, h: 1.95, fontSize: 13, color: C.text2 });
});
card(s, 0.6, 5.25, 12.1, 1.45, C.background2, "mcs caveat");
txt(s, [
  { text: "“不在 MCS 里”不等于比留下的每个方法都显著差：", options: { bold: true, breakLine: true } },
  { text: `每日 delta 是跟几乎一样、59 个月里 57 个月略好的 LMKW η10000 比时被去掉的；留下的 ${H.n_mcs} 个里有 ${H.mcs_below} 个得分比每日 delta 还低。`, options: { breakLine: true } },
  { text: `换成统计量 T_max：留下 ${H.n_mcs_max} 个，每日 delta 在里面（p = ${H.p_base_max.toFixed(3)}）。`, options: {} },
], { x: 0.9, y: 5.3, w: 11.5, h: 1.35, fontSize: 13, color: C.text2, valign: "middle" });
s.addNotes(`第 152b 步（11-11）：${H.n_cfg_mt} 个配置、去重后 ${H.n_mt} 个方法（主表 ${H.n_methods} 个 + 之后试的 ${H.n_later} 个：第 166 步 _v6 网络、第 167 步 HWW、第 173 步期限结构规则、第 173b / 174 步网络集成）；时间单位起息月（59 个），平稳自助法块长 12，10,000 次。之后的不交易带集成 _v6、_v7、_v8r / _v8p / _v8g 显著（_v8pg、前馈 _v6 集成不显著），但学出来的带不合理；期限结构 + WW 带的好处是趋势暴露，都不推荐。敏感性：块长 6 时对称 WW 带 t = ${H.ww_t6.toFixed(2)}，刚好低于临界值 ${H.crit6.toFixed(2)}。块长 24 的线性化检查超了登记的 10%，那个块长的 StepM 换成直接对分数自助法；块长 12 也换的严格读法下是 ${H.strict12} 个，主表集成不显著的结论不变。检验力低：59 个月相当于 5 段左右独立行情。`);

// ═════════ 8. 好处从哪来 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "结果" });
s.addText("好处从哪来：带多半靠省成本；不交易带网络还靠均值，偏向下跌的合约", { placeholder: "title" });
const SP = D.split.slice().reverse();
s.addChart(pres.charts.BAR, [
  { name: "省下的成本", labels: SP.map(r => `${r.name}（${sg(r.tot)}）`), values: SP.map(r => r.sav) },
  { name: "不含成本的均值差", labels: SP.map(r => `${r.name}（${sg(r.tot)}）`), values: SP.map(r => r.gross) },
  { name: "−1.5 × 标准差差", labels: SP.map(r => `${r.name}（${sg(r.tot)}）`), values: SP.map(r => r.vol) },
], Object.assign(chartBase(), {
  x: 0.6, y: 1.4, w: 8.2, h: 5.4, barDir: "bar", barGrouping: "stacked", chartColors: [OI.blue, OI.orange, OI.green], barGapWidthPct: 45,
  showValue: false, showLegend: true, legendPos: "b", valAxisTitle: "相对每日 delta 的差（bp / 份）；括号里是得分差合计", showValAxisTitle: true,
  valAxisTitleFontSize: 11, valAxisTitleColor: "5B6B7A", catAxisLabelFontSize: 11, catAxisLabelPos: "low",
}));
card(s, 9.1, 1.5, 3.6, 5.2, C.background2, "split notes");
const ens = D.split.find(r => r.name === "不交易带集成");
txt(s, bullets([
  ["带：省成本占多出来的均值", "一半以上，标准差反而变大；", "上涨、下跌两边都赢"],
  ["不交易带集成：省成本 + 不含", `成本的均值高；下跌合约 ${sg(ens.down)}、`, `上涨合约 ${sg(ens.up)}`],
  ["前馈集成：不省成本，", "好处是标准差小"],
  ["回归：Gain 正，均值低，", "得分没赢"],
]), { x: 9.35, y: 1.7, w: 3.2, h: 4.9, fontSize: 13, color: C.text2 });
s.addNotes("得分差 = 省下的成本 + 不含成本的均值差 − 1.5 × 标准差差（恒等式）。集成的下跌合约里最差 5% 反而差 54–101bp（四组）；第 158 步按股价涨跌回归，截距（不涨不跌时）显著为正，不是靠碰上下跌赚的，但两个种子的做法、好处大小差一倍。");

// ═════════ 9. 稳健性、c、上限、整本账 ═════════
pres.addSection({ title: "稳健性" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "稳健性" });
s.addText("稳健性、c、2 倍上限、整本账（只列三个比较对象）", { placeholder: "title" });
s.addTable([head(["四组得分差（判定 1 / 2）", "vol × 0.9", "vol × 1.1", "只算手续费", "不加涨跌停"])].concat(D.robust.map(r => r.map(c => ({ text: c })))),
  tableOpts({ x: 0.6, y: 1.4, w: 12.1, colW: [2.5, 2.4, 2.4, 2.4, 2.4], fontSize: 11 }));
s.addTable([head(["方法", "整本账日波动比每日 delta（四组）", "整本账总损益差 bp（四组）", "四组都赢要求的 c"])].concat(D.book.map(r => r.map(c => ({ text: c })))),
  tableOpts({ x: 0.6, y: 2.55, w: 12.1, colW: [2.5, 3.6, 3.6, 2.4], fontSize: 11 }));
s.addTable([head(["上限（四组得分差，比 2 倍时的每日 delta）", "每日 delta", "对称 WW 带", "LMKW 带 + 有限速度"])].concat(D.cap.map(r => r.map(c => ({ text: c })))),
  tableOpts({ x: 0.6, y: 3.75, w: 12.1, colW: [3.4, 2.9, 2.9, 2.9], fontSize: 11 }));
txt(s, bullets([
  "vol 估高 10% 时集成仍四组都赢，但靠的是余量，不比成员对 vol 更稳；LMKW 在只算手续费时就是 WW 带（两行相同），它的好处要靠冲击成本和涨跌停规则",
  "整本账：三个比较对象都没有让日波动更小，剩下的是总损益多",
  "2 倍上限：收紧到 1.5 倍四组都更差；放宽好坏参半，挑不出 2 倍和 3 倍哪个更好（网络要重训，没放进表）",
]), { x: 0.6, y: 5.4, w: 12.1, h: 1.4, fontSize: 12, color: C.text2 });
s.addNotes("c：得分 = 均值 − c × 标准差，只重算不重训（第 163 步）。上限表都比 2 倍时的每日 delta（第 164 步）。");

// ═════════ 10. 机器学习 ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "稳健性" });
s.addText("机器学习：监督式能赢；强化学习照原样搬过来没学会", { placeholder: "title" });
const ml = [
  ["监督式深度对冲", ["Buehler 等 2019；Imaki 等 2021", ["模拟器上训的输", "（没有跳空、涨跌停少）"], ["去漂移的真实行情上训的", "不交易带两个判定都过"], [`判定都过的网络 ${H.n_nets} 个`, "单种子依赖种子，看集成"]]],
  ["HedgeNet", ["Ruf–Wang 2022，官方代码", "先复现在线附录 A", "雪球上 3 组特征都不过"]],
  ["强化学习（DDPG）", ["Cao 等 2021，官方代码和权重", "先复现原文 8 个场景，全对上", "同一环境里监督式 8 个场景都更好", "搬到雪球：4 个配置都不过"]],
];
ml.forEach(([h, items], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.85, 3.3, C.background2, `ml card ${i + 1}`);
  num(s, x + 0.3, 1.72, i + 1, i === 2 ? C.accent5 : i === 1 ? C.accent3 : C.accent2);
  txt(s, h, { x: x + 0.95, y: 1.72, w: 2.75, h: 0.5, fontSize: 18, bold: true, valign: "middle" });
  txt(s, bullets(items), { x: x + 0.3, y: 2.4, w: 3.3, h: 2.3, fontSize: 13, color: C.text2 });
});
s.addTable([head(["DDPG 配置", "选中的检查点", "验证集损失"])].concat(D.rl.map(r => [r.cfg, `第 ${r.ep.toLocaleString()} 回合`, r.loss.toFixed(3)])),
  tableOpts({ x: 0.6, y: 5.0, w: 6.2, colW: [2.0, 2.2, 2.0], fontSize: 11 }));
txt(s, bullets([
  "同一验证集上每日 delta 0.048（v2）/ 0.091（v5），DDPG 是它的 3–6 倍",
  "持仓跟 delta 只有部分相关，后期多数配置顶在 ±2",
  "照原样、只训一轮、不调参的结果；值函数类强化学习看了这个不做",
]), { x: 7.1, y: 5.0, w: 5.6, h: 1.75, fontSize: 12, color: C.text2 });
s.addNotes("v2 = 第 149 步的无漂移模拟器；v5 = 第 158 步去漂移的真实行情。验证集损失 = 成本均值 + 1.5 × 标准差（名义本金的比例）。");

// ═════════ 11. 推荐 ═════════
pres.addSection({ title: "推荐" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "推荐" });
s.addText("推荐（初稿，最后由带教定）：公式的带", { placeholder: "title" });
const E = D.cand["不交易带集成"], W = D.cand["对称 WW 带"], L = D.cand["LMKW 带 + 有限速度"];
const recs = [
  ["推荐（只用公式）", "对称 WW 带，或 LMKW 带 + 有限速度", [`WW ${sg(W.score)}（在 MCS 里），LMKW ${sg(L.score)}（离每日 delta 最近）`, "多重检验下显著好于每日 delta；形状按构造合理",
    "代价：四组判定没全过；c 要 < 1.23（WW）/ < 1.51（LMKW）", "公式来自文献，不训练"], C.accent3],
  ["对照，不推荐", "不交易带网络 5 种子集成", [`得分 ${sg(E.score)}（三个里最高），两个判定都过`, `但学出来的带不合理：成员 δ 在带里 ${H.nn_inband} 的天、种子分歧 ${H.nn_spread}`,
    "合理性是第一步：不合理，得分再高也不当方法用", "另外：多重检验下不显著；均值差偏向下跌的合约"], C.accent2],
];
recs.forEach(([tag, name, items, col], i) => {
  const x = 0.6 + i * 6.15;
  card(s, x, 1.5, 5.9, 3.9, C.background2, `rec card ${i + 1}`);
  txt(s, tag, { x: x + 0.3, y: 1.7, w: 5.3, h: 0.4, fontSize: 14, color: C.text2 });
  txt(s, name, { x: x + 0.3, y: 2.1, w: 5.3, h: 0.6, fontSize: 22, bold: true, color: col, valign: "middle" });
  txt(s, bullets(items), { x: x + 0.3, y: 2.85, w: 5.3, h: 2.45, fontSize: 13, color: C.text2 });
});
card(s, 0.6, 5.6, 12.1, 1.1, C.background2, "premises");
txt(s, [
  { text: "前提：", options: { bold: true } },
  { text: "delta 用局部波动曲面（BS delta 更差）；c = 1.5；2 倍上限；成本 = 手续费 + 冲击 Y = 0.2 + 涨跌停不能交易；样本只有存续的股票。集成和对称 WW 带都在 MCS 里，按 MCS 分不出谁更好（单独比一对，集成 t = 2.06，没按多重检验调整）。", options: {} },
], { x: 0.9, y: 5.65, w: 11.5, h: 1.0, fontSize: 13, color: C.text2, valign: "middle" });
s.addNotes("11-11 改：用户定\"合理性是第一步，没有合理性毫无意义\"，网络集成从推荐里拿掉、只作对照（学出来的带不围着 delta、宽度跟 gamma 无关、种子不一致；神经网络详细报告）。不推荐：神经网络、DDPG、HedgeNet-1、每 N 天、BS delta、HAR（方向斜率大）、回归（Gain 正但得分没赢）。更看重标准差（c 大）时，c ≥ 1.23 WW 就不再四组都赢，c ≥ 1.51 LMKW 也不再，集成任何 c 都赢（但不合理，不推荐）。");

// ═════════ 12. 局限和要带教定的 ═════════
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "推荐" });
s.addText("局限，和要带教定的事", { placeholder: "title" });
const lim = [
  ["局限", ["只有存续的股票，尾部偏乐观", "冲击模型没用 A 股数据校准", "没有期权市场价，估值都是模型估值", "去漂移去不干净；多重检验的检验力低（59 个月）"]],
  ["要带教定的", [["c 取多少：默认 1.5（Cao 等 2021）", "第 163 步给了换 c 时谁赢"], "2 倍上限：收紧更差，放宽挑不出好坏（第 164 步）", "网络还要不要做：现在学出来的带都不合理（神经网络详细报告）"]],
];
lim.forEach(([h, items], i) => {
  const x = 0.8 + i * 6.0;
  txt(s, h, { x, y: 1.8, w: 5.5, h: 0.5, fontSize: 20, bold: true, color: "FFFFFF" });
  txt(s, bullets(items), { x, y: 2.45, w: 5.5, h: 2.6, fontSize: 15, color: "CADCFC" });
});
txt(s, "下一步", { x: 0.8, y: 5.25, w: 11.7, h: 0.45, fontSize: 18, bold: true, color: "FFFFFF" });
txt(s, "按带教的决定定稿；另起子任务独立核对报告和幻灯片里的数字、引用；答辩准备。", { x: 0.8, y: 5.75, w: 11.7, h: 0.6, fontSize: 15, color: "CADCFC" });
s.addNotes("数字出处：研究日志第 147–164 步、M1–M3；报告 PDF 初稿 report/exports/雪球对冲方法比较_最终报告_初稿.pdf。");

pres.writeFile({ fileName: OUTFILE }).then(async () => {
  await applyTheme(OUTFILE, THEME);
  console.log("写到", OUTFILE);
});
