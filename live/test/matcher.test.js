import test from 'node:test';
import assert from 'node:assert/strict';
import { packBits, unpackBits, flip, iou, rank, createDamper } from '../public/matcher.js';

test('pack and unpack use high-to-low bit order', () => {
  const bits = Uint8Array.from([1,0,0,0,0,0,0,1, 1,1,0,0,0,0,0,0]);
  assert.deepEqual([...unpackBits(packBits(bits))].slice(0, bits.length), [...bits]);
});

test('flip mirrors each 128-pixel row', () => {
  const bits = new Uint8Array(128 * 128); bits[3] = 1; bits[127 + 128] = 1;
  const flipped = unpackBits(flip(packBits(bits)));
  assert.equal(flipped[124], 1); assert.equal(flipped[128 + 0], 1);
});

test('iou and rank compare both orientations', () => {
  const queryBits = new Uint8Array(128 * 128); queryBits[3] = 1;
  const q = packBits(queryBits);
  const animalBits = new Uint8Array(128 * 128); animalBits[124] = 1;
  const a = {id:'a', bits: packBits(animalBits)};
  assert.equal(iou(q, a.bits), 0); assert.equal(rank(q, [a])[0].mirror, true);
});

test('damper preserves a close previous leader only in top three', () => {
  const d = createDamper();
  const first = [{animal:{id:'a'}, score:.50}, {animal:{id:'b'},score:.49}];
  assert.equal(d(first)[0].animal.id, 'a');
  const next = [{animal:{id:'b'}, score:.51}, {animal:{id:'a'},score:.50}];
  assert.equal(d(next)[0].animal.id, 'a');
  const far = [{animal:{id:'b'}, score:.60}, {animal:{id:'a'},score:.50}];
  assert.equal(d(far)[0].animal.id, 'b');
});
