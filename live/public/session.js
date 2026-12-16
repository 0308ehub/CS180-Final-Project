import { closeResult, infer, setup } from './segmenter.js';
import { handMask, normalizeMask } from './silhouette.js';
import { packBits, rank } from './matcher.js';
import {
  drawRaw,
  resizeCanvases,
  setHint,
  setStatus,
  showRank,
  sourceCanvas,
  sourceContext,
  video,
  tintMask,
} from './view.js';

// A two-handed puppet can split into two pieces once the forearms are trimmed.
const TWO_HAND_SHARE = 0.3;

function area(mask) {
  let count = 0;
  for (const value of mask) count += value;
  return count / mask.length;
}

function resizeCategories(input, inputWidth, inputHeight, width, height) {
  const output = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      output[y * width + x] = input[((y * inputHeight / height) | 0) * inputWidth + ((x * inputWidth / width) | 0)];
    }
  }
  return output;
}

function masksFromResult(result, mode) {
  const width = sourceCanvas.width;
  const height = sourceCanvas.height;
  const raw = result.body.categoryMask.getAsUint8Array();
  const categories = raw.length === width * height
    ? raw
    : resizeCategories(raw, 256, 256, width, height);
  const source = mode === 'hands'
    ? handMask(categories, result.hands?.landmarks || [], width, height)
    : Uint8Array.from(categories, value => value ? 1 : 0);
  const normalized = normalizeMask(source, width, height, mode === 'hands' ? { minShare: TWO_HAND_SHARE } : {});
  return { source, normalized };
}

async function waitForVideo() {
  if (video.readyState >= 2) return;
  await new Promise(resolve => video.addEventListener('loadeddata', resolve, { once: true }));
}

export function createSession({ state, onError, onEnded }) {
  let animationFrame = 0;
  let lastFrame = 0;
  let inferenceBusy = false;

  function match(normalized) {
    const ranked = state.damper(rank(packBits(normalized), state.animals));
    window.__demo.lastQuery = normalized;
    window.__demo.lastRank = ranked;
    showRank(normalized, ranked);
  }

  function releaseTracks() {
    state.stream?.getTracks().forEach(track => track.stop());
    state.stream = null;
  }

  function cancelLoop() {
    if (animationFrame) cancelAnimationFrame(animationFrame);
    animationFrame = 0;
  }

  function onTrackEnded() {
    if (state.running) onEnded('Camera disconnected. Start the camera again.');
  }

  async function open(kind, token, mode) {
    try {
      if (kind === 'camera') {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw Object.assign(new Error('No camera API'), { name: 'NoMedia' });
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });
        if (token !== state.token) {
          // Cancelled while the permission prompt was open: do not leave the camera on.
          stream.getTracks().forEach(track => track.stop());
          return false;
        }
        state.stream = stream;
        state.stream.getVideoTracks().forEach(track => track.addEventListener('ended', onTrackEnded));
        video.srcObject = state.stream;
      } else {
        video.srcObject = null;
        video.removeAttribute('src');
        video.load();
        video.src = `samples/${mode === 'hands' ? 'hands.mp4' : 'poses_control.mp4'}`;
        video.loop = true;
        video.muted = true;
      }
      await video.play();
      await waitForVideo();
      if (token !== state.token) return false;
      resizeCanvases(video.videoWidth, video.videoHeight);
      await setup(mode);
      if (token !== state.token) return false;
      return true;
    } catch (error) {
      if (token === state.token) onError(error);
      return false;
    }
  }

  async function frame(now, token, mode, loop) {
    if (token !== state.token || !state.running) return;
    animationFrame = requestAnimationFrame(loop);
    if (state.frozen || document.hidden || inferenceBusy || now - lastFrame < 100) return;
    if (video.videoWidth && (sourceCanvas.width !== 640 || sourceCanvas.height !== Math.round(640 * video.videoHeight / video.videoWidth))) {
      resizeCanvases(video.videoWidth, video.videoHeight);
    }
    lastFrame = now;
    inferenceBusy = true;
    window.__demo.frames += 1;
    drawRaw(state.mirrored);
    let result;
    try {
      result = await infer(sourceCanvas, mode);
      const current = token === state.token && state.running;
      if (!current) return;
      const { source, normalized } = masksFromResult(result, mode);
      if (!normalized || area(source) < (mode === 'hands' ? 0.003 : 0.01)) {
        drawRaw(state.mirrored);
        setHint(mode === 'hands' ? 'Hold a hand up to the camera' : 'Step back until your whole body is in view');
        state.clearResult();
        return;
      }
      tintMask(source);
      match(normalized);
      setHint('Move to explore a different silhouette.');
    } catch (error) {
      if (token === state.token) onError(error);
    } finally {
      closeResult(result);
      inferenceBusy = false;
    }
  }

  return {
    match,
    cancelLoop,
    releaseTracks,
    open,
    reportError: onError,
    startLoop(token, mode) {
      state.sessionMode = mode;
      const loop = now => {
        void frame(now, token, mode, loop);
      };
      animationFrame = requestAnimationFrame(loop);
      setStatus(state.source === 'camera' ? 'Camera running.' : 'Sample clip running.');
    },
  };
}
