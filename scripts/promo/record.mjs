// Records the EasyImageProcessing promo video frames.
//
// Usage: node record.mjs <frames-dir> <camera.y4m> [stage-url]
//
// Serve a directory holding the built playground at image/ and this folder's
// stage.html and qr.png at promo/ (make_promo.sh does all of this), then run
// this script. Chromium's fake camera plays <camera.y4m>, the stage page shows
// the playground inside a phone frame, and the scripted taps below drive it.
// Frames come from the DevTools screencast; <frames-dir>/list.txt is an ffmpeg
// concat list that keeps each frame's real on-screen duration.
import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';
const { chromium } = createRequire(import.meta.url)('playwright');
const [OUT_ARG, CAMERA, STAGE_URL = 'http://localhost:8765/promo/stage.html'] = process.argv.slice(2);
if (!OUT_ARG || !CAMERA) {
  console.error('usage: node record.mjs <frames-dir> <camera.y4m> [stage-url]');
  process.exit(2);
}
const OUT = path.resolve(OUT_ARG);
fs.rmSync(OUT, { recursive: true, force: true }); fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ args: [
  '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  `--use-file-for-fake-video-capture=${path.resolve(CAMERA)}`] });
const ctx = await browser.newContext({ viewport: { width: 1080, height: 1920 }, permissions: ['camera'] });
const page = await ctx.newPage();
page.on('pageerror', e => console.log('pageerror', e.message));
await page.goto(STAGE_URL);
const frame = page.frames().find(f => f.url().includes('/image/'));
await frame.waitForFunction(() => document.querySelector('#stats dd'));
await frame.evaluate(() => window.scrollTo(0, 0));

const frames = [];
const cdp = await ctx.newCDPSession(page);
let n = 0;
cdp.on('Page.screencastFrame', async ({ data, metadata, sessionId }) => {
  const file = `${OUT}/f${String(n++).padStart(5, '0')}.jpg`;
  fs.writeFileSync(file, Buffer.from(data, 'base64'));
  frames.push({ file, t: metadata.timestamp });
  await cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
});
const wait = ms => page.waitForTimeout(ms);
const stage = (fn, ...args) => page.evaluate(([fn, args]) => window.stage[fn](...args), [fn, args]);
const toStage = (p) => page.evaluate(({ x, y }) => window.stage.toStage(x, y), p);

async function center(selector) {
  const r = await frame.evaluate(sel => { const b = document.querySelector(sel).getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; }, selector);
  return toStage(r);
}
async function tap(selector) {
  const p = await center(selector);
  await stage('tap', p.x, p.y);
  await wait(220);
  await page.mouse.click(p.x, p.y);
}
async function op(group, id, name, desc, hold = 2000) {
  const sel = `#groups button[data-group="${group}"]`;
  const selected = await frame.evaluate(s => document.querySelector(s).getAttribute('aria-selected') === 'true', sel);
  if (!selected) {
    await frame.evaluate(s => document.querySelector(s).scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' }), sel);
    await wait(350);
    await tap(sel);
    await wait(350);
  }
  await tap(`#chips button[data-op=${id}]`);
  await stage('caption', name, desc);
  await wait(hold);
}
async function rangeAt(selector, f) {
  const s = await frame.evaluate(sel => { const b = document.querySelector(sel).getBoundingClientRect(); return { l: b.left, r: b.right, y: b.top + b.height / 2 }; }, selector);
  return toStage({ x: s.l + (s.r - s.l) * f, y: s.y });
}

await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, everyNthFrame: 1 });
await stage('show', 'title');
await wait(3400);
await stage('show', 'demo');
await wait(1300);
await tap('#live');
await stage('caption', 'リアルタイム処理', 'LIVE をタップするだけ');
await wait(1700);
await op('エッジ', 'canny', 'Canny エッジ検出', '輪郭だけを取り出す', 1100);
// Drag the before/after divider across the image.
const [a, b, c] = [await rangeAt('#view', 0.5), await rangeAt('#view', 0.12), await rangeAt('#view', 0.88)];
await stage('caption', '処理前 ⇔ 処理後', 'ドラッグで見比べ');
await stage('tap', a.x, a.y);
await page.mouse.move(a.x, a.y); await page.mouse.down();
for (const [p, q] of [[a, b], [b, c], [c, a]]) for (let i = 1; i <= 24; i++) { await page.mouse.move(p.x + (q.x - p.x) * i / 24, p.y); await wait(28); }
await page.mouse.up();
await wait(300);
await op('エフェクト', 'cartoon', 'イラスト風', '色を段階化して輪郭線を重ねる');
await op('エフェクト', 'pixelate', 'モザイク', 'ブロックごとの平均色');
await op('基本・色', 'hue', '色相マップ', '色の違いを鮮やかに');
await op('ぼかし・鮮鋭化', 'gaussian', 'ガウシアンぼかし', 'スライダーで強さを調整', 600);
const s0 = await rangeAt('#params input[type=range]', 0.14);
const s1 = await rangeAt('#params input[type=range]', 0.55);
await stage('tap', s0.x, s0.y);
await page.mouse.move(s0.x, s0.y); await page.mouse.down();
for (let i = 1; i <= 30; i++) { await page.mouse.move(s0.x + (s1.x - s0.x) * i / 30, s0.y); await wait(40); }
await page.mouse.up();
await wait(800);
await op('二値化・解析', 'components', 'ラベリング', 'つながった領域を塗り分け');
await op('二値化・解析', 'distance', '距離変換', '背景までの距離を色で表示');
await op('特徴点', 'orb', 'ORB 特徴点', '向きつきの特徴点', 2200);
await op('動き（リアルタイム）', 'motion', '動き検出', '動いた所を赤く表示');
await op('動き（リアルタイム）', 'flow', 'オプティカルフロー', '動きの向きを色と矢印で', 2600);
await stage('caption', '');
await stage('show', 'outro');
await wait(4800);
const stopAt = Date.now() / 1000;
await cdp.send('Page.stopScreencast');
await wait(200);
// ffmpeg concat list with per-frame durations from the screencast timestamps.
const lines = [];
for (let i = 0; i < frames.length; i++) {
  const d = i + 1 < frames.length ? frames[i + 1].t - frames[i].t : stopAt - frames[i].t;
  lines.push(`file '${frames[i].file}'`, `duration ${Math.max(0.001, d).toFixed(4)}`);
}
lines.push(`file '${frames.at(-1).file}'`);
fs.writeFileSync(`${OUT}/list.txt`, lines.join('\n'));
console.log('frames', frames.length, 'seconds', (stopAt - frames[0].t).toFixed(1));
await browser.close();
