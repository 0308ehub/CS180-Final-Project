import {
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter,
} from '../wasm/vision_bundle.mjs';

let visionPromise;
let body;
let hands;
let bodyGpu = true;
let handGpu = true;
let lastTimestamp = 0;

function options(path, delegate) {
  return {
    baseOptions: { modelAssetPath: path, delegate },
    runningMode: 'VIDEO',
  };
}

function getFileset() {
  if (!visionPromise) {
    visionPromise = FilesetResolver.forVisionTasks('./wasm').catch(error => {
      visionPromise = null;
      throw error;
    });
  }
  return visionPromise;
}

async function createBody(delegate) {
  const fileset = await getFileset();
  return ImageSegmenter.createFromOptions(fileset, {
    ...options('./models/selfie_multiclass_256x256.tflite', delegate),
    outputCategoryMask: true,
    outputConfidenceMasks: false,
  });
}

async function createHands(delegate) {
  const fileset = await getFileset();
  return HandLandmarker.createFromOptions(fileset, {
    ...options('./models/hand_landmarker.task', delegate),
    numHands: 2,
    minHandDetectionConfidence: 0.3,
  });
}

async function makeBody() {
  try {
    return await createBody('GPU');
  } catch {
    bodyGpu = false;
    return createBody('CPU');
  }
}

async function makeHands() {
  try {
    return await createHands('GPU');
  } catch {
    handGpu = false;
    return createHands('CPU');
  }
}

let bodyPromise;
let handsPromise;

export async function setup(mode) {
  if (!body) {
    bodyPromise ||= makeBody().catch(error => {
      bodyPromise = null;
      throw error;
    });
    body = await bodyPromise;
  }
  if (mode === 'hands' && !hands) {
    handsPromise ||= makeHands().catch(error => {
      handsPromise = null;
      throw error;
    });
    hands = await handsPromise;
  }
  return { mode, gpu: bodyGpu && (mode === 'body' || handGpu) };
}

function nextTimestamp() {
  lastTimestamp = Math.max(lastTimestamp + 1, Math.round(performance.now()));
  return lastTimestamp;
}

export async function infer(source, mode) {
  const timestamp = nextTimestamp();
  let bodyResult;
  try {
    bodyResult = body.segmentForVideo(source, timestamp);
  } catch (error) {
    if (!bodyGpu) throw error;
    body?.close();
    body = null;
    bodyPromise = createBody('CPU').catch(error => {
      bodyPromise = null;
      throw error;
    });
    body = await bodyPromise;
    bodyGpu = false;
    bodyResult = body.segmentForVideo(source, timestamp);
  }

  let handResult = null;
  if (mode === 'hands') {
    try {
      handResult = hands.detectForVideo(source, timestamp);
    } catch (error) {
      if (!handGpu) throw error;
      hands?.close();
      hands = null;
      handsPromise = createHands('CPU').catch(error => {
        handsPromise = null;
        throw error;
      });
      hands = await handsPromise;
      handGpu = false;
      handResult = hands.detectForVideo(source, timestamp);
    }
  }
  return { timestamp, body: bodyResult, hands: handResult };
}

export function closeResult(result) {
  result?.body?.close?.();
  result?.hands?.close?.();
}
