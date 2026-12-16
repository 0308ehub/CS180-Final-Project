import { cp, mkdir, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const dist = join(root, 'dist');
const cache = join(root, '.cache');

async function ensure(path) {
  await mkdir(path, { recursive: true });
}

async function copy(source, destination) {
  await ensure(dirname(destination));
  await cp(source, destination);
}

async function download(url, target) {
  try {
    await stat(target);
    return;
  } catch {
    // The cache is optional; fetch the file below.
  }
  await ensure(dirname(target));
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Download failed with HTTP ${response.status}: ${url}`);
  }
  await writeFile(target, Buffer.from(await response.arrayBuffer()));
}

await rm(dist, { recursive: true, force: true });
await ensure(dist);
await cp(join(root, 'public'), dist, { recursive: true });

for (const file of [
  'vision_wasm_internal.js',
  'vision_wasm_internal.wasm',
]) {
  await copy(
    join(root, 'node_modules/@mediapipe/tasks-vision/wasm', file),
    join(dist, 'wasm', file),
  );
}
await copy(
  join(root, 'node_modules/@mediapipe/tasks-vision/vision_bundle.mjs'),
  join(dist, 'wasm/vision_bundle.mjs'),
);

for (const file of ['hands.mp4', 'poses_control.mp4']) {
  await copy(join(root, '../control', file), join(dist, 'samples', file));
}
for (const dataset of ['picked', 'clean', 'original']) {
  await copy(join(root, 'library', `${dataset}.json`), join(dist, 'library', `${dataset}.json`));
}
await cp(join(root, 'library/photos'), join(dist, 'animals'), { recursive: true });

await download(
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
  join(cache, 'selfie_multiclass_256x256.tflite'),
);
await download(
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
  join(cache, 'hand_landmarker.task'),
);
await copy(
  join(cache, 'selfie_multiclass_256x256.tflite'),
  join(dist, 'models/selfie_multiclass_256x256.tflite'),
);
await copy(
  join(cache, 'hand_landmarker.task'),
  join(dist, 'models/hand_landmarker.task'),
);
