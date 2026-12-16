import { unpackBits } from './matcher.js';

const elements = Object.fromEntries(
  ['video', 'mask', 'overlap', 'animal', 'winner', 'source', 'score', 'runners', 'hint', 'status', 'start', 'sample', 'freeze']
    .map(id => [id, document.getElementById(id)]),
);
const maskContext = elements.mask.getContext('2d');
const overlapContext = elements.overlap.getContext('2d');

export const video = elements.video;
export const sourceCanvas = document.createElement('canvas');
export const sourceContext = sourceCanvas.getContext('2d', { willReadFrequently: true });

function announce(id, text) {
  if (elements[id].textContent !== text) elements[id].textContent = text;
}

export function setStatus(text) {
  announce('status', text);
}

export function setHint(text) {
  announce('hint', text);
}

export function setError(text) {
  document.documentElement.dataset.state = 'error';
  setHint(text);
  setStatus(text);
}

export function setButtons({ running, loading, frozen }) {
  elements.start.textContent = loading ? 'Cancel' : running ? 'Stop' : 'Start camera';
  elements.freeze.textContent = frozen ? 'Resume' : 'Freeze';
  elements.freeze.setAttribute('aria-pressed', String(frozen));
  elements.freeze.disabled = !running;
}

export function setMode(mode) {
  document.querySelectorAll('[data-mode]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
  });
}

export function setDataset(dataset) {
  document.querySelectorAll('[data-dataset]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.dataset === dataset));
  });
}

export function resizeCanvases(width, height) {
  const ratio = width / height || 16 / 9;
  sourceCanvas.width = 640;
  sourceCanvas.height = Math.round(640 / ratio);
  elements.mask.width = sourceCanvas.width;
  elements.mask.height = sourceCanvas.height;
}

export function drawRaw(mirrored) {
  sourceContext.clearRect(0, 0, sourceCanvas.width, sourceCanvas.height);
  sourceContext.save();
  if (mirrored) {
    sourceContext.translate(sourceCanvas.width, 0);
    sourceContext.scale(-1, 1);
  }
  sourceContext.drawImage(video, 0, 0, sourceCanvas.width, sourceCanvas.height);
  sourceContext.restore();
  maskContext.clearRect(0, 0, elements.mask.width, elements.mask.height);
  maskContext.drawImage(sourceCanvas, 0, 0);
}

export function tintMask(mask) {
  const image = sourceContext.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  for (let index = 0; index < mask.length; index += 1) {
    if (!mask[index]) continue;
    image.data[index * 4] = image.data[index * 4] * 0.45 + 255 * 0.55;
    image.data[index * 4 + 1] = image.data[index * 4 + 1] * 0.45 + 120 * 0.55;
    image.data[index * 4 + 2] = image.data[index * 4 + 2] * 0.45 + 72 * 0.55;
  }
  maskContext.putImageData(image, 0, 0);
}

function drawOverlap(query, animal, mirrored) {
  const match = unpackBits(mirrored ? animal.flipped : animal.packed);
  const image = overlapContext.createImageData(128, 128);
  for (let index = 0; index < match.length; index += 1) {
    const color = query[index] && match[index]
      ? [247, 244, 233, 255]
      : query[index]
        ? [255, 120, 72, 255]
        : match[index]
          ? [169, 224, 186, 255]
          : [0, 0, 0, 0];
    image.data.set(color, index * 4);
  }
  overlapContext.putImageData(image, 0, 0);
}

function runnerElement(result) {
  const item = document.createElement('div');
  const image = document.createElement('img');
  const name = document.createElement('strong');
  const percentage = document.createElement('small');
  item.className = 'runner';
  image.src = `animals/${result.animal.photo}`;
  image.alt = '';
  image.style.transform = result.mirror ? 'scaleX(-1)' : '';
  name.textContent = result.animal.species.replaceAll('|', ' / ');
  percentage.textContent = `${(result.score * 100).toFixed(1)}%`;
  item.append(image, name, percentage);
  return item;
}

let runnerIds = [];

function renderRunners(results) {
  const ids = results.slice(1, 4).map(result => `${result.animal.id}:${result.mirror}`);
  if (ids.join('|') !== runnerIds.join('|')) {
    elements.runners.replaceChildren(...results.slice(1, 4).map(runnerElement));
    runnerIds = ids;
  }
  results.slice(1, 4).forEach((result, index) => {
    const percentage = elements.runners.children[index]?.querySelector('small');
    if (percentage) percentage.textContent = `${(result.score * 100).toFixed(1)}%`;
  });
}

export function clearResult() {
  elements.score.textContent = '—';
  elements.winner.textContent = 'No match yet';
  elements.source.textContent = '—';
  elements.animal.hidden = true;
  elements.animal.removeAttribute('src');
  elements.animal.style.transform = '';
  elements.runners.replaceChildren();
  runnerIds = [];
  overlapContext.clearRect(0, 0, 128, 128);
  if (window.__demo) {
    window.__demo.lastQuery = null;
    window.__demo.lastRank = [];
  }
}

export function showRank(query, results) {
  const best = results[0];
  if (!best) return;
  const animal = best.animal;
  elements.score.textContent = `${(best.score * 100).toFixed(1)}%`;
  elements.winner.textContent = animal.species.replaceAll('|', ' / ');
  elements.source.textContent = animal.source;
  elements.animal.hidden = false;
  elements.animal.src = `animals/${animal.photo}`;
  elements.animal.alt = `${animal.species} from ${animal.source}`;
  elements.animal.style.transform = best.mirror ? 'scaleX(-1)' : '';
  drawOverlap(query, animal, best.mirror);
  renderRunners(results);
}

export function preloadAnimals(animals) {
  animals.forEach(animal => {
    const image = new Image();
    image.src = `animals/${animal.photo}`;
  });
}
