const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require("/Users/yrx/Library/Application Support/Claude/local-agent-mode-sessions/skills-plugin/d11063db-c603-46c7-ad3e-94b5887f4fbf/a667cfe3-6ff0-434f-8a47-0059555436a6/skills/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const OUTFILE = "/Users/yrx/GitHub/my_repo/cms/report/对冲规则研究.pptx";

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

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.33 x 7.5
pres.title = "对冲规则研究";
pres.author = "Claude";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ───────── layouts ─────────
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.5, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.85, w: 11.7, h: 1.4, fontSize: 18,
      color: "CADCFC", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.7, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true,
      color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "单合约 delta 对冲规则研究 · 深市 963 只个股 · 2026-10", options: { x: 0.6, y: 6.95, w: 9, h: 0.3,
      fontSize: 10, color: HEX.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.5, h: 0.3, fontSize: 10, color: HEX.accent4 },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 0.9, fontSize: 36, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

// ───────── helpers ─────────
const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
const num = (s, x, y, n, fill) => {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: fill || C.accent1 }, line: { color: fill || C.accent1 },
    objectName: `circle ${n}` });
  s.addText(String(n), { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, isTextBox: true });
};
const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 14 }, o));
// 每项可以是字符串，或字符串数组（同一条目内按给定位置软换行，避免中文词中间断行）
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
const fmt = (v) => (v > 0 ? "+" : "") + v.toFixed(0);
const ruleName = (r) => r.replace(/\+涨跌停不调\(守上限\)/, " + 涨跌停规则").replace("ww_g", "WW γ").replace("+上限", " + 上限 ")
  .replace("band_1%_edge", "1% 固定带").replace("daily", "每日对冲").replace(".0%", "%");

// ═════════ 1. title ═════════
pres.addSection({ title: "开篇" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "开篇" });
s.addText("什么时候“不对冲”比“对冲”更便宜？", { placeholder: "title" });
s.addText([
  { text: "单合约 delta 对冲规则研究：深市 963 只个股 · 一年期雪球与欧式 call · 2018–2026", options: { breakLine: true } },
  { text: "手续费买入万 2 / 卖出万 7 · 所有调仓在尾盘执行", options: { color: "8FA3B8", fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("题目：给定标的与持仓状态，是否存在事先可识别的条件，使不对冲的总预期成本（含风险）低于对冲（含交易摩擦）。");

// ═════════ 2. answer ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "开篇" });
s.addText("答案：存在，但条件很窄", { placeholder: "title" });
const stats = [
  ["10–25bp", "带宽规则每年为卖出雪球\n省下的手续费\ncall 为 6–13bp", C.text1],
  ["+10~+50bp", "涨跌停日推迟调仓，\n卖出雪球每年多赚\n2018 年以来每年为正", C.accent1],
  ["200–300bp", "压力情形：每份合约 1 亿元、\n冲击模型未校准时，\n带宽规则能省下的成本", C.accent2],
  ["−1250bp", "晚一个尾盘调仓的 CVaR5\n比各规则之间的差异\n大一个量级", C.accent5],
];
stats.forEach(([big, small, col], i) => {
  const x = 0.6 + i * 3.08;
  card(s, x, 1.6, 2.85, 2.75, C.background2, `stat card ${i + 1}`);
  txt(s, big, { x: x + 0.25, y: 1.9, w: 2.4, h: 0.8, fontSize: 30, bold: true, color: col, valign: "middle" });
  txt(s, small, { x: x + 0.25, y: 2.85, w: 2.4, h: 1.3, fontSize: 14, color: C.text2 });
});
card(s, 0.6, 4.65, 12.1, 1.75, C.background2, "answer takeaway");
txt(s, [
  { text: "只算手续费（现实基准）能省的很有限；决定尾部的是净 delta 上限和当日尾盘完成调仓。", options: { bold: true, breakLine: true } },
  { text: "对冲后的盈亏主要是“实现波动 vs 定价波动”（几百到几千 bp），对冲规则只改变几十 bp。", options: { color: C.text2 } },
], { x: 0.9, y: 4.65, w: 11.5, h: 1.75, fontSize: 16, valign: "middle", paraSpaceAfter: 8 });
s.addNotes("四个数字：手续费下带宽规则的节省很有限；涨跌停条件逐年稳定；冲击成本只是大单、小盘股的压力情形（每份 1 亿元、平方根模型未校准，带教判断实际主要是手续费）；执行时点决定尾部。");

// ═════════ 3. setup ═════════
pres.addSection({ title: "设定" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "设定" });
s.addText("研究设定", { placeholder: "title" });
const cols = [
  ["标的与合约", [["963 只深市个股", "其中 960 只数据足够"], "6 个宽基指数作对照",
    ["一年期雪球：KI 75% 每日观察", "KO 100% 每月观察", "敲出或到期后续作"], "一年期 100% 欧式 call", "单个合约对冲，不做组合"]],
  ["定价与参数", [["op 库 BS：雪球四条腿", "有限差分查表，call 用解析解"], ["只有 vol 每日更新：", "0.15·HV20 + 0.25·HV60", "+ 0.30·HV120 + 0.30·HV250"],
    ["障碍附近对冲目标", "cap 在 ±2 倍 delta"], "涨停买不进、跌停卖不出"]],
  ["评估方法", [["每份合约每年和每日对冲比：", "节省成本 vs CVaR5"], "CVaR5 = 最差 5% 的平均亏损",
    ["帕累托前沿，按 CVaR5 限额取点", "不设风险厌恶系数"], ["样本内 2018–24 选规则", "样本外 2025 + 近 1 年检验"], ["逐年、逐年滚动", "按股票 bootstrap"]]],
];
cols.forEach(([h, items], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.55, 3.85, 4.75, C.background2, `setup card ${i + 1}`);
  num(s, x + 0.3, 1.8, i + 1, i === 0 ? C.accent1 : i === 1 ? C.accent2 : C.accent3);
  txt(s, h, { x: x + 0.95, y: 1.8, w: 2.7, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
  txt(s, bullets(items), { x: x + 0.3, y: 2.55, w: 3.3, h: 3.55, fontSize: 14, color: C.text2 });
});

// ═════════ 4. decomposition + daily cost ═════════
pres.addSection({ title: "发现" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("不对冲 = 省下的成本 + 暴露风险", { placeholder: "title" });
num(s, 0.6, 1.65, 1, C.accent2);
txt(s, "节省的交易成本", { x: 1.25, y: 1.65, w: 4.6, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
txt(s, "买卖双方完全相同，逐年稳定，事先可知", { x: 1.25, y: 2.2, w: 4.6, h: 0.8, color: C.text2 });
num(s, 0.6, 3.15, 2, C.accent1);
txt(s, "暴露损益 Σ净delta·ΔS", { x: 1.25, y: 3.15, w: 4.6, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
txt(s, "买卖双方方向相反，本质是押注短期涨跌\n大部分样本外不可预测\n例外是涨跌停日（第 6–8 页）", { x: 1.25, y: 3.7, w: 4.6, h: 1.2, color: C.text2 });
card(s, 0.6, 5.2, 5.4, 1.2, C.background2, "decomposition takeaway");
txt(s, "只有手续费（现实基准）：每日对冲本来就不贵；\n按每份 1 亿元计冲击成本是压力情形，\n那时才贵一个量级。", { x: 0.85, y: 5.2, w: 5.0, h: 1.2,
  fontSize: 15, bold: true, valign: "middle" });
const dc = (cost) => D.daily_cost.filter(r => r.cost === cost);
[["只有手续费", "只有手续费", 6.4], ["压力情形：+ 冲击成本", "手续费+冲击", 9.6]].forEach(([t, cost, x]) => {
  const r = dc(cost);
  const sn = r.find(q => q.structure === "snowball"), ca = r.find(q => q.structure === "call");
  s.addChart(pres.charts.BAR, [
    { name: "样本内", labels: ["雪球", "call"], values: [sn["样本内"], ca["样本内"]] },
    { name: "样本外", labels: ["雪球", "call"], values: [sn["样本外"], ca["样本外"]] },
  ], Object.assign(chartBase(), { x, y: 1.5, w: 3.1, h: 4.75, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.dk1, "9AA5B1"],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "b",
    showTitle: true, title: `${t}\n每日对冲成本（bp/年）`, valAxisHidden: true, objectName: `daily cost ${cost}` }));
});
txt(s, "手续费买入万 2 / 卖出万 7；压力情形：每份合约名义 1 亿元、平方根冲击模型未校准", { x: 6.4, y: 6.35, w: 6.3, h: 0.35, fontSize: 11,
  color: C.text2, align: "center" });
s.addNotes("每份合约每年、占名义本金。");

// ═════════ 5. pareto ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("帕累托前沿：节省成本 vs 尾部风险", { placeholder: "title" });
[["snowball", "雪球（只有手续费，样本内前沿）", 0.6], ["call", "欧式 call（只有手续费，样本内前沿）", 6.75]].forEach(([st, t, x]) => {
  const f = D[`front_${st}`];
  s.addChart(pres.charts.SCATTER, [{ name: "|CVaR5|", values: f.x }, { name: "前沿", values: f.y }],
    Object.assign(chartBase(), { x, y: 1.45, w: 5.95, h: 3.9, chartColors: [HEX.dk1], lineSize: 2, lineDataSymbol: "circle",
      lineDataSymbolSize: 6, showLegend: false, showTitle: true, title: t,
      showValAxisTitle: true, valAxisTitle: "平均节省（bp/年）", valAxisTitleFontSize: 11, valAxisTitleColor: "5B6B7A",
      showCatAxisTitle: true, catAxisTitle: "尾部风险 |CVaR5|（bp/年）", catAxisTitleFontSize: 11, catAxisTitleColor: "5B6B7A",
      objectName: `pareto ${st}` }));
});
card(s, 0.6, 5.45, 12.1, 1.3, C.background2, "pareto takeaway");
txt(s, [
  { text: "拐点：", options: { bold: true } },
  { text: "雪球 WW γ30 + 上限 5%（省 20bp，CVaR5 −268bp）；call WW γ30 + 上限 15%（省 12bp，−174bp，上限几乎不触发）。", options: { breakLine: true } },
  { text: "“每 k 天对冲一次”从不在前沿上；前沿规则在样本外仍不被支配的比例：雪球 90%、call 83%。", options: { color: C.text2, breakLine: true } },
  { text: "拐点在相邻规则间移动，所以按 CVaR5 限额取点。", options: { color: C.text2 } },
], { x: 0.85, y: 5.45, w: 11.6, h: 1.3, fontSize: 14, valign: "middle" });

// ═════════ 6. limit rule ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("最强条件：尾盘封板的涨跌停日", { placeholder: "title" });
const steps = [
  ["判断", "标的尾盘封在涨停 / 跌停上\n主板 ±9.7%、创业板 ±19.7%；尾盘价 = 当日最高 / 最低"],
  ["过滤", "全市场同向涨跌停 ≤ 10%：个股事件才推迟，系统性事件照常调仓"],
  ["执行", "尾盘不做带内调仓，只把净 delta 拉回上限\n推迟的那笔留到下一个尾盘，仍封板就继续推迟"],
];
steps.forEach(([h, t], i) => {
  const y = 1.6 + i * 1.5;
  num(s, 0.6, y, i + 1, C.accent1);
  txt(s, h, { x: 1.3, y, w: 5.6, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
  txt(s, t, { x: 1.3, y: y + 0.52, w: 5.6, h: 0.9, color: C.text2 });
});
card(s, 7.3, 1.55, 5.4, 2.1, C.background2, "why card");
txt(s, "为什么成立", { x: 7.6, y: 1.75, w: 4.8, h: 0.45, fontSize: 18, bold: true });
txt(s, bullets(["涨停买不进、跌停卖不出；反方向仍能成交", "封板次日多沿原方向延续，推迟这一笔更划算",
  "受益的是 long γ 一侧：卖出雪球的交易台"]), { x: 7.6, y: 2.25, w: 4.85, h: 1.25, fontSize: 14, color: C.text2 });
const seal = D.seal;
const sealRow = (k, lab) => { const r = seal.find(q => q.seal === k); return [lab, String(r.n), fmt(r.mean), fmt(r.p5), (r.neg * 100).toFixed(0) + "%"]; };
s.addTable([head(["封板状态（卖出雪球）", "次数", "平均 bp", "5% 分位", "亏损比例"]),
  sealRow("一字板", "一字板（全天封死）"), sealRow("封板(盘中开过)", "尾盘封板、盘中开过"), sealRow("未封住", "尾盘没封住")],
  tableOpts({ x: 7.3, y: 3.95, w: 5.4, colW: [2.1, 0.75, 0.85, 0.85, 0.85], fontSize: 12, rowH: 0.45 }));
txt(s, "表中为推迟一个尾盘的收益（bp）。\n尾盘没封住的日子没有延续收益，所以只在封板时推迟。", { x: 7.3, y: 5.95, w: 5.4, h: 0.6,
  fontSize: 12, color: C.text2 });

// ═════════ 7. limit rule yearly ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("涨跌停规则：每一年都多赚", { placeholder: "title" });
const yrs = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "近 1 年"];
s.addChart(pres.charts.BAR, [
  { name: "WW γ100 + 上限 5%", labels: yrs, values: D.limit_year_g100.mean },
  { name: "WW γ300 + 上限 10%", labels: yrs, values: D.limit_year_g300.mean },
], Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 7.4, h: 5.2, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.accent2, HEX.dk1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "t",
  showTitle: true, title: "卖出雪球：叠加涨跌停规则后每年多赚（bp，尾盘执行）", valAxisHidden: true, objectName: "limit yearly" }));
const oo = D.limit_oos;
const oRow = (b, lab) => [lab, fmt(oo[b][0]), fmt(oo[b][1])];
s.addTable([head(["基础规则", "样本外增益", "CVaR5 变化"]),
  oRow("ww_g1000+上限2.5%", "WW γ1000 + 上限 2.5%"), oRow("ww_g100+上限5.0%", "WW γ100 + 上限 5%"),
  oRow("ww_g300+上限5.0%", "WW γ300 + 上限 5%"), oRow("ww_g300+上限10.0%", "WW γ300 + 上限 10%"), oRow("ww_g300+上限15.0%", "WW γ300 + 上限 15%")],
  tableOpts({ x: 8.35, y: 1.55, w: 4.35, colW: [2.15, 1.2, 1.0], fontSize: 12, rowH: 0.4 }));
txt(s, bullets([["上限越宽，可推迟的空间越大，增益越大，", "尾部代价也越大：上限回到 CVaR5 限额来定"],
  ["连续封板时继续推迟；", "最多只推迟 1 天的话，增益少约 1/4"]]),
  { x: 8.35, y: 4.15, w: 4.35, h: 2.5, fontSize: 13, color: C.text2 });

// ═════════ 8. systemic + splits ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("系统性日照常调仓；细分后每组都成立", { placeholder: "title" });
card(s, 0.6, 1.55, 5.6, 5.1, C.background2, "systemic card");
txt(s, "全市场 > 10% 同向涨跌停", { x: 0.9, y: 1.8, w: 5.0, h: 0.5, fontSize: 18, bold: true });
txt(s, "次日常反转（政策托底、情绪反转）\n推迟的平均收益为负，最差的几个日子都在这里：", { x: 0.9, y: 2.35, w: 5.0, h: 0.9, color: C.text2 });
txt(s, bullets(["2018-03-23、2019-05-06", "2020-02-03、2024-02-05", "2024-10-08、2025-04-07"]), { x: 0.9, y: 3.3, w: 5.0, h: 1.3, color: C.text2 });
txt(s, "−1023 → −600bp",{ x: 0.9, y: 4.75, w: 5.0, h: 0.7, fontSize: 30, bold: true, color: C.accent1 });
txt(s, "加上市场过滤后，“完全不调”版本的最差年份尾部减半", { x: 0.9, y: 5.5, w: 5.0, h: 0.8, fontSize: 13, color: C.text2 });
s.addTable([head(["细分（卖出雪球，推迟一个尾盘）", "这一组", "对照组"]),
  ["行业题材涨停（同行业 > 15% 涨停）", "+55bp", "个股独立 +39bp"], ["财报披露前后 3 天", "+47bp", "其他 +38 ~ +41bp"],
  ["小市值跌停", "+48bp", "大市值 +30bp"], ["成交额低", "+55bp", "成交额高 +33bp"]],
  tableOpts({ x: 6.6, y: 1.55, w: 6.1, colW: [3.2, 1.1, 1.8], fontSize: 13, rowH: 0.5 }));
card(s, 6.6, 4.35, 6.1, 2.3, C.background2, "splits takeaway");
txt(s, "89–100%", { x: 6.9, y: 4.6, w: 5.5, h: 0.7, fontSize: 30, bold: true, color: C.accent2 });
txt(s, bullets(["每一组为正的年份比例：不需要再加过滤条件", "题材、新闻、小市值和低成交额的延续更强"]),
  { x: 6.9, y: 5.4, w: 5.5, h: 1.05, fontSize: 14, color: C.text2 });

// ═════════ 9. short gamma ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("卖出 call：两个较弱的反转条件", { placeholder: "title" });
const sec = D.sector.filter(r => r.base === "ww_g30+上限5.0%"), big = D.bigmove.filter(r => r.base === "ww_g30+上限5.0%");
const pick = (a, smp, k) => a.find(r => r.sample === smp)[k];
[["行业跌停潮", "同行业 ≥ 10% 跌停，本股下跌但未跌停", "推迟卖出（次日常反弹）", sec, "尾部不变或略好", "6/9 年为正", 0.6],
 ["未封板的大涨大跌", "本股涨跌 ≥ 7%（创业板 ≥ 14%）但没封板", "推迟顺势那笔：涨后买、跌后卖", big, "尾部略差（−7 ~ −14bp）", "8/9 年为正", 6.75]]
  .forEach(([h, cond, act, arr, tail, yrsTxt, x], i) => {
    card(s, x, 1.55, 5.95, 3.85, C.background2, `short gamma card ${i + 1}`);
    num(s, x + 0.3, 1.8, i + 1, C.accent2);
    txt(s, h, { x: x + 0.95, y: 1.8, w: 4.7, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
    txt(s, [{ text: "条件：", options: { bold: true } }, { text: cond, options: { breakLine: true } },
      { text: "做法：", options: { bold: true } }, { text: act }], { x: x + 0.3, y: 2.5, w: 5.35, h: 0.8, color: C.text2 });
    txt(s, `+${pick(arr, "in", "d_mean").toFixed(1)} / +${pick(arr, "out", "d_mean").toFixed(1)}bp`, { x: x + 0.3, y: 3.45, w: 5.35, h: 0.75,
      fontSize: 30, bold: true, color: C.accent2 });
    txt(s, [{ text: "卖出 call（WW γ30 + 上限 5%）每年多赚（样本内 / 外）", options: { breakLine: true } }, { text: `${tail} · ${yrsTxt}` }],
      { x: x + 0.3, y: 4.3, w: 5.35, h: 0.85, fontSize: 13, color: C.text2 });
  });
card(s, 0.6, 5.65, 12.1, 1.0, C.background2, "short gamma caveat");
txt(s, [{ text: "两条都必须守净 delta 上限：", options: { bold: true } }, { text: "不守上限时尾部 −130bp 以上。", options: { breakLine: true } },
  { text: "放量（换手 > 2.5 倍）的未封板大跌次日继续跌，但排除它对结果影响 < 4bp。" }],
  { x: 0.9, y: 5.65, w: 11.5, h: 1.0, fontSize: 13, color: C.text2, valign: "middle" });

// ═════════ 10. menu ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("交易台菜单：按 CVaR5 限额取点", { placeholder: "title" });
const ms = D.menu.filter(r => r.structure === "snowball"), mc = D.menu.filter(r => r.structure === "call");
const lims = ms.map(r => `${r.CVaR5_limit}bp`);
s.addChart(pres.charts.BAR, [
  { name: "只用带宽规则", labels: lims, values: ms.map(r => r.value_out_no_overlay) },
  { name: "+ 涨跌停规则", labels: lims, values: ms.map(r => r.value_out) },
], Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 5.6, h: 5.2, barDir: "col", barGapWidthPct: 50, chartColors: ["9AA5B1", HEX.dk1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: true, legendPos: "t",
  showTitle: true, title: "卖出雪球：样本外价值（bp/年），按 CVaR5 限额", valAxisHidden: true, objectName: "menu chart" }));
const mrow = (i) => [`${ms[i].CVaR5_limit}bp`, ruleName(ms[i].rule), ruleName(mc[i].rule_no_overlay)];
s.addTable([head(["限额", "卖出雪球", "卖出 call"]), mrow(0), mrow(1), mrow(2), mrow(3), mrow(4)],
  tableOpts({ x: 6.55, y: 1.55, w: 6.15, colW: [0.9, 3.15, 2.1], fontSize: 12, rowH: 0.42 }));
txt(s, bullets([["价值 = 节省成本 + 涨跌停规则的增量（不含样本内的方向运气）", "CVaR5 取买卖两侧较差的一侧"],
  "样本外每一项守住限额，9 个单年都守住", ["逐年滚动（只用之前的年份选规则）：", "卖出雪球 97%、卖出 call 94% 守住"]]),
  { x: 6.55, y: 4.35, w: 6.15, h: 2.3, fontSize: 13, color: C.text2 });

// ═════════ 11. last 1y ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("最近 1 年：盈亏主要来自波动，不是规则", { placeholder: "title" });
const L = D.last1y.find(r => r.structure === "snowball" && r.side === -1 && r.rule === "daily");
const comp = [["delta 净额", L.delta_net], ["gamma", L.gamma], ["theta", L.theta], ["vega", L.vega], ["敲入 / 敲出", L.event_resid],
  ["交易成本", L.cost], ["合计", L.total]];
s.addChart(pres.charts.BAR, [{ name: "卖出雪球（每日对冲）", labels: comp.map(c => c[0]), values: comp.map(c => c[1]) }],
  Object.assign(chartBase(), { x: 0.6, y: 1.45, w: 7.4, h: 5.2, barDir: "col", barGapWidthPct: 45, chartColors: [HEX.accent2],
    invertedColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: false,
    showTitle: true, title: "卖出雪球 · 2025-10-30 → 2026-10-30 · greeks 拆解（bp，每份合约平均）", valAxisHidden: true,
    objectName: "last1y greek" }));
const tot = (st, sd, rule) => D.last1y.find(r => r.structure === st && r.side === sd && r.rule === rule).total;
s.addTable([head(["头寸（每日对冲）", "合计 bp"]), ["卖出雪球", fmt(tot("snowball", -1, "daily"))], ["买入雪球", fmt(tot("snowball", 1, "daily"))],
  ["卖出 call", fmt(tot("call", -1, "daily"))], ["买入 call", fmt(tot("call", 1, "daily"))]],
  tableOpts({ x: 8.35, y: 1.55, w: 4.35, colW: [2.6, 1.75], fontSize: 13, rowH: 0.45 }));
txt(s, bullets([["gamma、theta、敲入 / 敲出跳变：", "各自几百到几千 bp"], ["推荐规则比每日对冲多赚 +51bp", "其中涨跌停规则贡献 +22bp"],
  ["对冲规则只省成本、控尾部，", "不改变头寸本身的波动率盈亏"]]), { x: 8.35, y: 4.15, w: 4.35, h: 2.5, fontSize: 13, color: C.text2 });

// ═════════ 12. tolerance days ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("最多能容忍几天不对冲", { placeholder: "title" });
const sk = (st, b) => D.skip.find(r => r.structure === st && r.bucket === b);
const bucketLab = { "小Γ(<0.5bp) | vol<30%": "小 Γ · vol < 30%", "小Γ(<0.5bp) | vol 30-45%": "小 Γ · vol 30–45%",
  "小Γ(<0.5bp) | vol>45%": "小 Γ · vol > 45%", "中Γ(0.5-2bp) | vol<30%": "中 Γ · vol < 30%", "中Γ(0.5-2bp) | vol 30-45%": "中 Γ · vol 30–45%",
  "中Γ(0.5-2bp) | vol>45%": "中 Γ · vol > 45%", "大Γ(>2bp) | vol<30%": "大 Γ · vol < 30%", "大Γ(>2bp) | vol 30-45%": "大 Γ · vol 30–45%",
  "大Γ(>2bp) | vol>45%": "大 Γ · vol > 45%" };
const skRows = Object.keys(bucketLab).map(b => {
  const c = sk("call", b), w = sk("snowball", b);
  return [bucketLab[b], `${c.days_B10_worst_year} / ${c.days_B25_worst_year} / ${c.days_B50_worst_year}`,
    `${w.days_B10_worst_year} / ${w.days_B25_worst_year} / ${w.days_B50_worst_year}`];
});
s.addTable([head(["Γ 大小 × 标的 vol", "call：B = 10 / 25 / 50bp", "雪球：B = 10 / 25 / 50bp"]), ...skRows],
  tableOpts({ x: 0.6, y: 1.5, w: 7.6, colW: [2.6, 2.5, 2.5], fontSize: 13, rowH: 0.42 }));
card(s, 8.6, 1.5, 4.1, 5.15, C.background2, "tolerance takeaway");
txt(s, "0.0–0.3bp", { x: 8.9, y: 1.8, w: 3.6, h: 0.7, fontSize: 30, bold: true, color: C.accent1 });
txt(s, [{ text: "整天不调每次只省这么多：", options: { breakLine: true } }, { text: "按比例收费时，只有次日反向调仓才省钱" }],
  { x: 8.9, y: 2.55, w: 3.6, h: 0.95, fontSize: 13, color: C.text2 });
txt(s, "0.3–157bp", { x: 8.9, y: 3.7, w: 3.6, h: 0.7, fontSize: 30, bold: true, color: C.text1 });
txt(s, "而暴露有这么大（1 倍标准差）", { x: 8.9, y: 4.45, w: 3.6, h: 0.5, fontSize: 13, color: C.text2 });
txt(s, [{ text: "所以是风险预算问题：", options: { breakLine: true } }, { text: "按带宽，而不是按天数。" }],
  { x: 8.9, y: 5.35, w: 3.6, h: 0.9, fontSize: 15, bold: true });
txt(s, [{ text: "容忍天数 = 单次事件较差一侧的 5% 尾部不超过预算 B 的最大天数，逐年取最差年份。", options: { breakLine: true } },
  { text: "Γ 大小 = 一天 1σ 波动的 gamma 损益（小 < 0.5bp、中 0.5–2bp、大 > 2bp）。" }],
  { x: 0.6, y: 5.95, w: 7.6, h: 0.7, fontSize: 11, color: C.text2 });

// ═════════ 13. coverage ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "发现" });
s.addText("条件覆盖：微观与宏观", { placeholder: "title" });
const cov = [
  ["微观 · greeks", "gamma 大小", "核心条件，已进入 WW 带宽；高 vol 的“必须对冲”实为大 Γ 效应"],
  ["微观 · greeks", "theta、vega、delta", "theta 与 gamma 损益等价；vega 无额外信息；delta 障碍附近 cap 2 倍不变"],
  ["微观 · 价格位置", "近 KI / 近 KO / 已敲入；OTM / ATM / ITM", "被 Γ 吸收；近 KI 强制、KO 区收紧上限均无增益"],
  ["微观 · 合约", "存续时间、KO 观察日前", "选择效应，WW 已覆盖；KO 观察日前照常对冲"],
  ["微观 · 标的", "涨跌停、封板、当日涨跌幅", "封板涨跌停是最强条件；未封板大涨大跌反转（short γ）"],
  ["微观 · 标的", "成交量 / 换手、成交额", "进入冲击成本；放量大跌延续、缩量反弹；低成交额涨跌停延续更强"],
  ["宏观 · 行业", "行业分档、题材、行业跌停潮", "差异主要被 vol 解释；行业跌停潮次日反弹（short γ）"],
  ["宏观 · 市场", "大盘趋势、全市场涨跌停家数、大涨大跌日", "系统性涨跌停日照常调仓；大盘大跌反弹事件太少"],
  ["宏观 · 资金 / 新闻", "北向资金、财报披露日、> 2.5σ 变动", "北向 2024-08 后无数据；财报前强制对冲无增益"],
  ["宏观 · 日历", "长假前", "暴露约 2 倍，但强制调到位效果随方向而异"],
];
s.addTable([head(["层面", "条件", "结论"]), ...cov],
  tableOpts({ x: 0.6, y: 1.45, w: 12.1, colW: [2.0, 3.9, 6.2], fontSize: 13, rowH: 0.47 }));

// ═════════ 14. robustness ═════════
pres.addSection({ title: "稳健性" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "稳健性" });
s.addText("稳健性与数据修正", { placeholder: "title" });
const rob = [
  ["131 只", "原先用了加法复权（收益被压缩或放大）的股票\n已换成乘法后复权并全部重跑\n合并结论变化 < 1bp、CVaR5 < 1%"],
  ["97%", "逐年滚动选规则（只用之前的年份）时\n卖出雪球菜单守住 CVaR5 限额的“年份 × 限额”比例"],
  ["89–100%", "换 4 种波动率估计后，前沿与基准的重合度\n换 3 种票息假设时为 73%；拐点只在相邻规则间移动"],
];
rob.forEach(([big, small], i) => {
  const x = 0.6 + i * 4.1, y = 1.55;
  card(s, x, y, 3.85, 4.75, C.background2, `robust card ${i + 1}`);
  txt(s, big, { x: x + 0.3, y: y + 0.35, w: 3.25, h: 0.85, fontSize: 32, bold: true, color: i === 0 ? C.accent1 : C.text1 });
  txt(s, small, { x: x + 0.3, y: y + 1.4, w: 3.25, h: 3.0, fontSize: 14, color: C.text2, valign: "top" });
});

// ═════════ 15. rejected ═════════
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "稳健性" });
s.addText("检验后不采用的做法", { placeholder: "title" });
const rej = [
  ["每 k 天对冲一次", "任何分档、任何成本下都被带宽规则支配"],
  ["财报前 / 新闻强制对冲", "叠加在带宽规则上没有增益"],
  ["按个股历史动量调带宽", "样本内有效、样本外无效"],
  ["涨跌停日连上限也不守", "多赚约 180bp，但最差年份尾部 −430 ~ −600bp"],
  ["长假前强制调到位", "效果随方向而异，22–67% 的年份为正"],
  ["封死时用股指期货临时替代", "尾部只改善 4–12%，系统性跌停日更差"],
  ["带宽两侧等宽（去掉偏多）", "去掉 β，但尾部变差约 10%"],
  ["大盘大跌后推迟", "9 年只有 27 个大跌日，逐年不稳"],
];
rej.forEach(([h, t], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 1.32;
  card(s, x, y, 5.95, 1.15, C.background2, `rejected ${i + 1}`);
  txt(s, h, { x: x + 0.3, y: y + 0.15, w: 5.35, h: 0.42, fontSize: 16, bold: true });
  txt(s, t, { x: x + 0.3, y: y + 0.6, w: 5.35, h: 0.45, fontSize: 13, color: C.text2 });
});

// ═════════ 16. next steps ═════════
pres.addSection({ title: "下一步" });
s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "下一步" });
s.addText("下一步", { placeholder: "title" });
const nxt = [
  ["用真实成交数据校准滑点", "不同单量的成交价 vs 尾盘价：量出滑点的水平和随单量变化的形状，决定用带宽还是拆单、取菜单的哪一档"],
  ["公告类新闻事件", "目前新闻只用了财报日和大幅变动作代理；用公告分类检验“有消息延续、无消息反转”"],
  ["隐含波动率与 skew 下复核", "目前只用历史波动率和 BS；对冲后的盈亏主要由波动率决定，需要在定价口径下复核"],
];
nxt.forEach(([h, t], i) => {
  const y = 1.9 + i * 1.55;
  num(s, 0.8, y, i + 1, C.accent1);
  s.addText(h, { x: 1.55, y, w: 10.8, h: 0.5, fontSize: 22, bold: true, color: C.background1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(t, { x: 1.55, y: y + 0.55, w: 10.8, h: 0.8, fontSize: 15, color: "CADCFC", margin: 0, valign: "top", isTextBox: true });
});

(async () => {
  await pres.writeFile({ fileName: OUTFILE });
  await applyTheme(OUTFILE, THEME);
  console.log("written", OUTFILE);
})();
