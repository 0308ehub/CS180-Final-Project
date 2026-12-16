import { createDamper } from './matcher.js';
import { createSession } from './session.js';
import {
  clearResult,
  preloadAnimals,
  setButtons,
  setError,
  setHint,
  setMode,
  setStatus,
  video,
} from './view.js';

const startButton = document.getElementById('start');
const sampleButton = document.getElementById('sample');
const freezeButton = document.getElementById('freeze');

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
  clearResult,
};

window.__demo = { lastQuery: null, lastRank: [], frames: 0 };
document.documentElement.dataset.state = 'idle';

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

// Hands match a few distinct puppet animals; whole bodies match the varied camera-trap set.
async function loadAnimals(mode) {
  if (!libraries[mode]) {
    const response = await fetch(`library/${mode}.json`);
    if (!response.ok) throw new Error(`Animal library failed: ${response.status}`);
    libraries[mode] = (await response.json()).animals;
    if (mode === 'hands') preloadAnimals(libraries[mode]);
  }
  return libraries[mode];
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
    const animals = await loadAnimals(state.mode);
    if (token !== state.token) return;
    state.animals = animals;
    state.damper = createDamper();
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
  setHint('Start the camera or try a sample clip. It takes around 10 seconds to load.');
  setStatus(message);
  document.documentElement.dataset.state = 'idle';
}

async function switchMode(mode) {
  if (state.mode === mode) return;
  state.mode = mode;
  setMode(mode);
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
