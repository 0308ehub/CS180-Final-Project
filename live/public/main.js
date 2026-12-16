import { createDamper } from './matcher.js';
import { createSession } from './session.js';
import {
  clearResult,
  preloadAnimals,
  setButtons,
  setDataset,
  setError,
  setHint,
  setMode,
  setStatus,
  video,
} from './view.js';

const startButton = document.getElementById('start');
const sampleButton = document.getElementById('sample');
const freezeButton = document.getElementById('freeze');

const DEFAULT_DATASET = { body: 'original', hands: 'clean' };

const state = {
  mode: 'body',
  source: null,
  stream: null,
  token: 0,
  running: false,
  loading: false,
  frozen: false,
  mirrored: false,
  sessionMode: 'body',
  damper: createDamper(),
  animals: [],
  dataset: 'original',
  datasetChosen: false,
  clearResult,
};

window.__demo = { lastQuery: null, lastRank: [], frames: 0 };
document.documentElement.dataset.state = 'idle';
setDataset(state.dataset);

function errorMessage(error) {
  return {
    NotAllowedError: 'Camera permission was denied. Allow camera access and try again.',
    NotFoundError: 'No camera was found on this device.',
    NotReadableError: 'The camera is busy in another app.',
    NoMedia: 'Camera access needs a secure browser page.',
  }[error.name] || 'Inference failed. Try restarting the demo.';
}

const session = createSession({
  state,
  onError(error) {
    state.running = false;
    state.loading = false;
    state.token += 1;
    session.cancelLoop();
    session.releaseTracks();
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    setButtons(state);
    setError(errorMessage(error));
  },
  onEnded(message) {
    stop(message);
  },
});

const libraries = {};

async function loadAnimals(dataset) {
  if (!libraries[dataset]) {
    const response = await fetch(`library/${dataset}.json`);
    if (!response.ok) throw new Error(`Animal library failed: ${response.status}`);
    libraries[dataset] = (await response.json()).animals;
    if (dataset !== 'original') preloadAnimals(libraries[dataset]);
  }
  return libraries[dataset];
}

// Loads the chosen dataset into the session. Returns false if a newer choice or session won.
async function applyDataset(token) {
  const { dataset } = state;
  const animals = await loadAnimals(dataset);
  if (token !== state.token || dataset !== state.dataset) return false;
  state.animals = animals;
  state.damper = createDamper();
  return true;
}

async function switchDataset(dataset) {
  state.datasetChosen = true;
  if (state.dataset === dataset) return;
  state.dataset = dataset;
  setDataset(dataset);
  if (!state.running) return;
  try {
    const applied = await applyDataset(state.token);
    // Re-match the pose on screen, so a frozen pose can be compared across datasets.
    if (applied && window.__demo.lastQuery) session.match(window.__demo.lastQuery);
  } catch (error) {
    session.reportError(error);
  }
}

async function start(kind) {
  stop();
  const token = ++state.token;
  state.source = kind;
  state.mirrored = kind === 'camera';
  state.frozen = false;
  state.loading = true;
  setButtons(state);
  setStatus('Starting up… this takes around 10 seconds.');
  setHint('Starting up… this takes around 10 seconds.');
  document.documentElement.dataset.state = 'loading';
  const opened = await session.open(kind, token, state.mode);
  if (!opened || token !== state.token) return;
  try {
    // Repeat if the visitor picks another dataset while the first one downloads.
    while (!(await applyDataset(token))) {
      if (token !== state.token) return;
    }
    state.loading = false;
    state.running = true;
    document.documentElement.dataset.state = 'running';
    setButtons(state);
    session.startLoop(token, state.mode);
  } catch (error) {
    if (token === state.token) session.reportError(error);
  }
}

function stop(message = 'Ready when you are.') {
  state.token += 1;
  state.running = false;
  state.loading = false;
  state.frozen = false;
  state.source = null;
  session.cancelLoop();
  session.releaseTracks();
  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  clearResult();
  setButtons(state);
  setHint('Start the camera or view a sample clip. It takes around 10 seconds to load.');
  setStatus(message);
  document.documentElement.dataset.state = 'idle';
}

async function switchMode(mode) {
  if (state.mode === mode) return;
  state.mode = mode;
  setMode(mode);
  // Hands start on the clean set and bodies on the original one, until the visitor chooses.
  if (!state.datasetChosen) {
    state.dataset = DEFAULT_DATASET[mode];
    setDataset(state.dataset);
  }
  if (state.source) {
    const source = state.source;
    stop();
    await start(source);
  }
}

startButton.addEventListener('click', () => {
  if (state.loading || state.running) stop();
  else void start('camera');
});
sampleButton.addEventListener('click', () => void start('sample'));
freezeButton.addEventListener('click', () => {
  if (!state.running) return;
  state.frozen = !state.frozen;
  setButtons(state);
});
document.querySelectorAll('[data-dataset]').forEach(button => {
  button.addEventListener('click', () => void switchDataset(button.dataset.dataset));
});
document.querySelectorAll('[data-mode]').forEach(button => {
  button.addEventListener('click', () => void switchMode(button.dataset.mode));
});
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !['INPUT', 'BUTTON', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) {
    event.preventDefault();
    freezeButton.click();
  }
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) video.pause();
  else if (state.running) video.play().catch(() => {});
});
