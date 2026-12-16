import test from 'node:test';
import assert from 'node:assert/strict';
import { largestComponent, normalizeMask, handMask } from '../public/silhouette.js';

test('largestComponent keeps only the largest 4-connected island', () => {
  const m = Uint8Array.from([1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0]);
  assert.deepEqual([...largestComponent(m, 4, 3)], [0,0,0,0,0,1,0,0,0,1,1,0]);
});

test('normalizeMask pads, centers, and resizes an island', () => {
  const m = new Uint8Array(6 * 4);
  m[1 * 6 + 2] = m[1 * 6 + 3] = m[2 * 6 + 2] = m[2 * 6 + 3] = 1;
  const out = normalizeMask(m, 6, 4);
  assert.equal(out.length, 128 * 128);
  assert.equal(out.reduce((a, b) => a + b), 1849);
  assert.equal(out[64 * 128 + 64], 1);
});

test('handMask uses skin category, falls back to any foreground, and trims behind wrist', () => {
  const w = 20, h = 20, cat = new Uint8Array(w * h);
  for (let y = 5; y < 15; y++) for (let x = 5; x < 15; x++) cat[y*w+x] = 2;
  const landmarks = Array.from({length: 21}, (_, i) => ({x: .5, y: .5}));
  landmarks[0] = {x: .5, y: .75}; landmarks[9] = {x: .5, y: .5};
  const out = handMask(cat, [landmarks], w, h);
  assert.equal(out[15 * w + 10], 0);
  assert.equal(out[10 * w + 10], 1);
});

test('normalizeMask keeps both hands of a split two-handed puppet', () => {
  const w = 20, h = 10, m = new Uint8Array(w * h);
  for (let y = 2; y < 8; y++) for (const x of [2, 3, 4, 5, 14, 15, 16]) m[y * w + x] = 1;
  const sides = out => [0, 64].map(x0 => out.some((v, i) => v && i % 128 >= x0 && i % 128 < x0 + 64));
  const both = normalizeMask(m, w, h, { minShare: 0.3 });
  assert.deepEqual(sides(both), [true, true]);
  assert.equal(both[64 * 128 + 64], 0);
  assert.equal(normalizeMask(m, w, h)[64 * 128 + 64], 1);
});

test('handMask keeps mislabelled foreground only along the hand bones', () => {
  const w = 40, h = 40, cat = new Uint8Array(w * h).fill(4);
  for (let y = 20; y < 30; y++) for (let x = 15; x < 25; x++) cat[y * w + x] = 2;
  const landmarks = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5 }));
  landmarks[0] = { x: 0.5, y: 0.75 };
  landmarks[8] = { x: 0.5, y: 0.2 };
  landmarks[20] = { x: 0.8, y: 0.5 };
  const out = handMask(cat, [landmarks], w, h);
  assert.equal(out[12 * w + 20], 1);
  assert.equal(out[10 * w + 30], 0);
});
