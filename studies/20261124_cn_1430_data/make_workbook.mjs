import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const root = process.cwd();
const cache = path.join(root, 'outputs/20261124_cn_1430_data');
const output = path.join(root, 'data/cn_963_1430_close');
const read = async file => JSON.parse(await fs.readFile(path.join(cache,file),'utf8'));
const views = await read('workbook_views.json');
const stocks = await read('stock_years_workbook.json');
const wb = Workbook.create();

function view(name, id, title, caption, headers, widths, rows) {
  const sheet = wb.worksheets.add(name);
  sheet.showGridLines = false;
  const last = String.fromCharCode(64 + headers.length);
  for (const [row, value, size, bg, fg] of [[1,title,16,'#173342','#FFFFFF'],[2,caption,10,'#E7F1F0','#264855']]) {
    const area = sheet.getRange('A'+row+':'+last+row);
    area.merge();
    sheet.getRange('A'+row).values=[[value]];
    area.format.fill=bg;area.format.font={name:'Microsoft YaHei',size,color:fg,bold:row===1};
    area.format.rowHeight=row===1?34:27;
  }
  const end=4+rows.length;
  sheet.getRange('A4:'+last+end).values=[headers,...rows];
  const t=sheet.tables.add('A4:'+last+end,true,id);
  t.showFilterButton=true;
  t.style='TableStyleMedium2';
  for (let i=0;i<widths.length;i++) {
    const letter=String.fromCharCode(65+i);
    sheet.getRange(letter+'1:'+letter+end).format.columnWidth=widths[i];
  }
  sheet.freezePanes.freezeRows(4);
  return sheet;
}
view('年度核对','Annual','963 只深市股票 | 前复权行情核对','2013-01-04 至 2026-11-24。计数单位为股票交易日。可配对数含有凭据的前序成交估值。',['年份','应有收盘','两价齐备','盘中缺数','收盘缺数','14:30 停市或停牌','前序成交估值','同标签跨源存异','较原目录新增'],[12,16,16,14,14,24,20,22,22],views.annual);
view('股票与年份','StockYear','逐股逐年核对','筛选股票代码、清单来源或年份。上市前和全天停牌已扣除。每项计数均为该股票在该年的交易日数。',['股票代码','清单名称','年份','清单来源','应有收盘','两价齐备','盘中缺数','收盘缺数','14:30 停市或停牌','同标签跨源存异','较原目录新增'],[16,18,12,18,15,15,15,15,24,21,20],stocks);
view('无盘中交易时点','HaltDates','14:30 停市或停牌','这些交易日可以有收盘价；当时无法在场内交易，对应盘中价格留空。',['股票代码','清单名称','交易日','原因'],[21,22,23,37],views.halts);
view('前序成交估值','PriorMarks','14:30 采用此前成交价的记录','区间末是最后一个有成交的行情区间结束时间；时间精度取决于分钟线频率。价格单位为未复权元。',['股票代码','清单名称','交易日','盘中原价','最近有成交的区间末','核验行情源'],[16,19,18,18,30,28],views.marks);
view('价差超过1%','LargeSpreads','同标签跨源价差超过 1%','价差为（最高原价减最低原价）÷ 主表盘中原价。100 bp 等于 1%。完整记录和来源见 Parquet。',['股票代码','清单名称','交易日','主表盘中原价','最低原价','最高原价','价差（bp）','主表来源'],[16,19,18,20,18,18,19,23],views.wide);
const file=await SpreadsheetFile.exportXlsx(wb);
const staged=path.join(cache,'workbook_build','963只股票逐年核对.xlsx');
await file.save(staged);
await fs.copyFile(staged,path.join(output,'963只股票逐年核对.xlsx'));
const preview=await wb.render({sheetName:'年度核对',range:'A1:I18',scale:1,format:'png'});
await fs.writeFile(path.join(cache,'workbook_preview.png'),new Uint8Array(await preview.arrayBuffer()));
