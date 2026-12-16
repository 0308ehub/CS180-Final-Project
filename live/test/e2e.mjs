import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { chromium } from 'playwright';

const root = fileURLToPath(new URL('../dist', import.meta.url));
const vercel = JSON.parse(readFileSync(new URL('../vercel.json', import.meta.url)));
const mime = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.mp4': 'video/mp4', '.jpg': 'image/jpeg',
};

function headersFor(pathname) {
  const contentType = pathname === '/' ? 'text/html' : mime[extname(pathname)];
  const headers = { 'content-type': contentType || 'application/octet-stream', 'accept-ranges': 'bytes' };
  for (const rule of vercel.headers) {
    const pattern = new RegExp(`^${rule.source.replace('(.*)', '.*')}$`);
    if (pattern.test(pathname)) {
      for (const header of rule.headers) headers[header.key.toLowerCase()] = header.value;
    }
  }
  return headers;
}

const server = createServer(async (request, response) => {
  const pathname = decodeURIComponent(request.url.split('?')[0]);
  const file = join(root, pathname === '/' ? 'index.html' : pathname);
  try {
    const data = await readFile(file);
    const headers = headersFor(pathname);
    const range = /bytes=(\d+)-(\d*)/.exec(request.headers.range || '');
    if (!range) {
      response.writeHead(200, { ...headers, 'content-length': data.length });
      response.end(data);
      return;
    }
    const start = Number(range[1]);
    const end = range[2] ? Math.min(Number(range[2]), data.length - 1) : data.length - 1;
    response.writeHead(206, {
      ...headers,
      'content-range': `bytes ${start}-${end}/${data.length}`,
      'content-length': end - start + 1,
    });
    response.end(data.subarray(start, end + 1));
  } catch {
    response.writeHead(404);
    response.end();
  }
});

await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const address = server.address();
const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on('pageerror', error => errors.push(`page: ${error.message}`));
page.on('console', message => {
  const text = message.text();
  if (message.type() === 'error' || /Content-Security-Policy|violat/i.test(text)) errors.push(`console: ${text}`);
});

await page.addInitScript(() => {
  const original = navigator.mediaDevices?.getUserMedia?.bind(navigator.mediaDevices);
  window.__blank = false;
  window.__denyCamera = false;
  window.__cameraTrack = null;
  navigator.mediaDevices ??= {};
  navigator.mediaDevices.getUserMedia = async constraints => {
    if (window.__denyCamera) throw Object.assign(new Error('denied'), { name: 'NotAllowedError' });
    const source = document.createElement('video');
    source.src = 'samples/poses_control.mp4';
    source.muted = true;
    source.loop = true;
    source.playsInline = true;
    source.style.display = 'none';
    document.documentElement.append(source);
    await source.play();
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 360;
    const context = canvas.getContext('2d');
    const paint = () => {
      if (window.__blank) {
        context.fillStyle = '#888';
        context.fillRect(0, 0, canvas.width, canvas.height);
      } else {
        context.drawImage(source, 0, 0, canvas.width, canvas.height);
      }
      requestAnimationFrame(paint);
    };
    paint();
    const stream = canvas.captureStream(10);
    window.__cameraTrack = stream.getVideoTracks()[0];
    return stream;
  };
  void original;
});

// DEMO_URL runs the same checks against a deployed site.
const url = process.env.DEMO_URL || `http://127.0.0.1:${address.port}/`;
await page.goto(url);

async function waitForRank() {
  await page.waitForFunction(() => window.__demo.lastRank.length > 0, null, { timeout: 120000 });
}

await page.getByRole('button', { name: 'View a sample clip' }).click();
await waitForRank();
await page.screenshot({ path: join(fileURLToPath(new URL('..', import.meta.url)), '.cache/running-1440.png'), fullPage: false });

// A frozen pose can be compared across datasets without restarting.
const snapshot = () => page.evaluate(() => ({
  size: window.__demo.lastRank.length,
  query: window.__demo.lastQuery.join(''),
  winner: document.getElementById('winner').textContent,
  first: window.__demo.lastRank[0].animal.species,
}));
await page.getByRole('button', { name: 'Freeze' }).click();
await page.waitForTimeout(300);
const onOriginal = await snapshot();
await page.getByRole('button', { name: /^Clean/ }).click();
await page.waitForFunction(() => window.__demo.lastRank.length === 50, null, { timeout: 20000 });
const onClean = await snapshot();
if (onOriginal.size !== 1550) throw new Error(`original set has ${onOriginal.size} animals`);
if (onClean.query !== onOriginal.query) throw new Error('switching dataset changed the frozen pose');
if (onClean.winner !== onClean.first) throw new Error('winner did not update with the dataset');
await page.getByRole('button', { name: /^Hand-picked/ }).click();
await page.waitForFunction(() => window.__demo.lastRank.length === 3, null, { timeout: 20000 });
const onPicked = await snapshot();
if (onPicked.query !== onOriginal.query) throw new Error('hand-picked set changed the frozen pose');
if (onPicked.winner !== onPicked.first) throw new Error('winner did not update with the hand-picked set');
await page.getByRole('button', { name: /^Original/ }).click();
await page.waitForFunction(() => window.__demo.lastRank.length === 1550, null, { timeout: 20000 });
await page.getByRole('button', { name: 'Hands' }).click();
await waitForRank();
if (await page.evaluate(() => window.__demo.lastRank.length) !== 1550) throw new Error('mode switch dropped the chosen dataset');
const masksContext = {};
vm.createContext(masksContext);
const library = vm.runInContext(`${readFileSync(new URL('../../docs/lab/masks.js', import.meta.url), 'utf8')}; library`, masksContext);
const handIoU = await page.evaluate(async queries => {
  const videoElement = document.getElementById('video');
  const values = [];
  for (let i = 0; i < 150; i += 3) {
    videoElement.currentTime = (i + 0.5) / 10;
    await new Promise(resolve => setTimeout(resolve, 180));
    const query = window.__demo.lastQuery;
    const referenceText = queries[i];
    if (!query || !referenceText) continue;
    const reference = Uint8Array.from(atob(referenceText), character => character.charCodeAt(0));
    let intersection = 0;
    let union = 0;
    for (let pixel = 0; pixel < query.length; pixel += 1) {
      const referenceBit = reference[pixel >> 3] & (128 >> (pixel & 7)) ? 1 : 0;
      intersection += query[pixel] && referenceBit;
      union += query[pixel] || referenceBit;
    }
    if (union) values.push(intersection / union);
  }
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}, library.queries);
console.log('hand mean IoU:', Number.isFinite(handIoU) ? handIoU.toFixed(3) : 'n/a');

await page.getByRole('button', { name: 'Stop' }).click();
await page.getByRole('button', { name: 'Whole body' }).click();
await page.getByRole('button', { name: 'Start camera' }).click();
await waitForRank();
await page.evaluate(() => { window.__blank = true; });
await page.waitForFunction(() => window.__demo.lastRank.length === 0 && /Hold a hand|Step back/.test(document.getElementById('hint').textContent), null, { timeout: 30000 });
await page.evaluate(() => { window.__blank = false; });
await waitForRank();

await page.getByRole('button', { name: 'Stop' }).click();
const beforeStop = await page.evaluate(() => window.__demo.frames);
await page.waitForFunction(() => window.__cameraTrack?.readyState === 'ended');
await new Promise(resolve => setTimeout(resolve, 1000));
const afterStop = await page.evaluate(() => window.__demo.frames);
if (afterStop !== beforeStop) throw new Error('inference continued after stop');

for (let index = 0; index < 3; index += 1) {
  await page.getByRole('button', { name: 'View a sample clip' }).click();
  await waitForRank();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('button', { name: 'Hands' }).click();
  await page.getByRole('button', { name: 'View a sample clip' }).click();
  await waitForRank();
  await page.getByRole('button', { name: 'Stop' }).click();
}
await page.getByRole('button', { name: 'View a sample clip' }).click();
await waitForRank();
const frameStart = await page.evaluate(() => window.__demo.frames);
await new Promise(resolve => setTimeout(resolve, 1000));
const frameDelta = (await page.evaluate(() => window.__demo.frames)) - frameStart;
if (frameDelta > 14) throw new Error(`too many active loops: ${frameDelta}`);
await page.getByRole('button', { name: 'Stop' }).click();

await page.evaluate(() => { window.__denyCamera = true; });
await page.getByRole('button', { name: 'Start camera' }).click();
await page.waitForFunction(() => /permission was denied/i.test(document.getElementById('status').textContent));
if (await page.getByRole('button', { name: 'Start camera' }).textContent() !== 'Start camera') throw new Error('start did not recover after permission error');

// Cancelling while the permission prompt is open must release the late stream.
await page.evaluate(() => {
  window.__denyCamera = false;
  const open = navigator.mediaDevices.getUserMedia;
  navigator.mediaDevices.getUserMedia = async constraints => {
    await new Promise(resolve => { window.__grant = resolve; });
    const stream = await open(constraints);
    window.__lateTrack = stream.getVideoTracks()[0];
    navigator.mediaDevices.getUserMedia = open;
    return stream;
  };
});
await page.getByRole('button', { name: 'Start camera' }).click();
await page.getByRole('button', { name: 'Cancel' }).click();
await page.evaluate(() => window.__grant());
await page.waitForFunction(() => window.__lateTrack?.readyState === 'ended', null, { timeout: 10000 });

// Choosing the sample while the camera runs switches source and releases the camera.
await page.getByRole('button', { name: 'Start camera' }).click();
await waitForRank();
await page.getByRole('button', { name: 'View a sample clip' }).click();
await page.waitForFunction(() => window.__cameraTrack.readyState === 'ended');
await waitForRank();
await page.getByRole('button', { name: 'Stop' }).click();

for (const width of [320, 375, 768, 1440]) {
  await page.setViewportSize({ width, height: 900 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  if (overflow) throw new Error(`horizontal overflow at ${width}px`);
}
await page.setViewportSize({ width: 375, height: 812 });
await page.evaluate(() => { window.__denyCamera = false; });
await page.getByRole('button', { name: 'View a sample clip' }).click();
await waitForRank();
await page.screenshot({ path: join(fileURLToPath(new URL('..', import.meta.url)), '.cache/running-375.png'), fullPage: false });

if (errors.length) throw new Error(errors.join('\n'));
await browser.close();
await new Promise(resolve => server.close(resolve));
