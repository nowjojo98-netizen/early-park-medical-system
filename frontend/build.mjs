import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const dist = path.join(root, 'dist');
const apiBase = (process.env.PD_API_BASE || 'https://early-park-production.up.railway.app').replace(/\/+$/, '');
if (!/^https?:\/\//.test(apiBase)) throw new Error('PD_API_BASE must be an absolute http(s) URL');
if (/^(https?:\/\/)?(localhost|127\.0\.0\.1|0\.0\.0\.0)(:|\/|$)/.test(apiBase)) {
  throw new Error('PD_API_BASE must not point to localhost in production');
}

fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(dist, { recursive: true });
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const marker = '<script src="/chart.umd.min.js"';
if (!html.includes(marker)) throw new Error('chart script tag not found');
const builtHtml = html.replace(marker, '<script src="/config.js"></script>\n  ' + marker);
fs.writeFileSync(path.join(dist, 'index.html'), builtHtml);
for (const f of ['logo.png', 'chart.umd.min.js']) fs.copyFileSync(path.join(root, f), path.join(dist, f));
fs.writeFileSync(path.join(dist, 'config.js'), `window.PD_API_BASE = ${JSON.stringify(apiBase)};\n`);
console.log(`Built frontend -> ${dist} (PD_API_BASE=${apiBase})`);
