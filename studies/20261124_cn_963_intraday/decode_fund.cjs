// Sina stores each day as a compressed record. The first 121 timestamps span
// 09:30â€“11:30 and the next 121 span 13:00â€“15:00, inclusive.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const [decoder, folder] = process.argv.slice(2);
const decode = vm.runInNewContext(fs.readFileSync(decoder, "utf8") + "\nd");
console.log("date,mid,close,minute_volume,volume_through_1430,points");
for (const file of fs.readdirSync(folder).filter(f => f.endsWith(".json")).sort()) {
    for (const record of JSON.parse(fs.readFileSync(path.join(folder, file)))) {
        const day = decode(record);
        if (!Array.isArray(day) || !day[0]?.date) continue;
        const iso = day[0].date.toISOString().slice(0, 10);
        if (iso.slice(0, 7) !== file.slice(0, 7)) continue;
        const mid = day[211];
        const volume = day.slice(0, 212).reduce((s, bar) => s + (bar.volume || 0), 0);
        console.log([iso, mid?.price, day[241]?.price, mid?.volume, volume, day.length].join(","));
    }
}
