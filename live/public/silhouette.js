const SIZE = 128;

// minShare also keeps components at least that fraction of the largest one (1 = largest only).
export function largestComponent(mask, width, height, minShare = 1) {
  const labels = new Int32Array(width * height), queue = new Int32Array(width * height);
  const sizes = [0];
  let label = 0, best = 0, bestLabel = 0;
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    label++; let head = 0, tail = 1; queue[0] = start; labels[start] = label;
    while (head < tail) {
      const p = queue[head++], x = p % width;
      for (const n of [x ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        if (n >= 0 && n < mask.length && mask[n] && !labels[n]) { labels[n] = label; queue[tail++] = n; }
      }
    }
    sizes.push(tail);
    if (tail > best) { best = tail; bestLabel = label; }
  }
  return Uint8Array.from(labels, value => value && (value === bestLabel || (minShare < 1 && sizes[value] >= best * minShare)) ? 1 : 0);
}

export function normalizeMask(mask, width, height, { size = SIZE, pad = 2, minShare = 1 } = {}) {
  const binary = largestComponent(mask, width, height, minShare);
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let i = 0; i < binary.length; i++) if (binary[i]) {
    const x = i % width, y = (i / width) | 0;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return null;
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad);
  x1 = Math.min(width, x1 + pad + 1); y1 = Math.min(height, y1 + pad + 1);
  const cw = x1 - x0, ch = y1 - y0, side = Math.max(cw, ch), ox = (side - cw) >> 1, oy = (side - ch) >> 1;
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const sx = ((x * side / size) | 0) - ox, sy = ((y * side / size) | 0) - oy;
    if (sx >= 0 && sy >= 0 && sx < cw && sy < ch) out[y * size + x] = binary[(sy + y0) * width + sx + x0];
  }
  return out;
}

// MediaPipe hand landmark pairs: five fingers and the palm.
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const BONE_REACH = 0.22;

function nearBone(x, y, xs, ys, reach) {
  return BONES.some(([from, to]) => {
    const dx = xs[to] - xs[from], dy = ys[to] - ys[from];
    const along = ((x - xs[from]) * dx + (y - ys[from]) * dy) / (dx * dx + dy * dy || 1);
    const t = Math.min(1, Math.max(0, along));
    return Math.hypot(x - xs[from] - t * dx, y - ys[from] - t * dy) <= reach;
  });
}

// Keeps skin inside each hand's box, minus the forearm. Foreground the model labelled as
// something else (gloves, odd lighting) still counts when it lies along the hand's bones.
export function handMask(categories, landmarks, width, height) {
  const out = new Uint8Array(width * height);
  for (const points of landmarks || []) {
    if (!points?.length) continue;
    const xs = points.map(p => p.x * width), ys = points.map(p => p.y * height);
    const minX = Math.max(0, Math.floor(Math.min(...xs))), maxX = Math.min(width - 1, Math.ceil(Math.max(...xs)));
    const minY = Math.max(0, Math.floor(Math.min(...ys))), maxY = Math.min(height - 1, Math.ceil(Math.max(...ys)));
    const gap = .15 * Math.max(maxX - minX, maxY - minY), x0 = Math.max(0, Math.floor(minX - gap)), x1 = Math.min(width - 1, Math.ceil(maxX + gap));
    const y0 = Math.max(0, Math.floor(minY - gap)), y1 = Math.min(height - 1, Math.ceil(maxY + gap));
    let skin = 0, box = 0;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { box++; if (categories[y*width+x] === 2) skin++; }
    const useSkin = skin >= box * .1, wx = points[0].x * width, wy = points[0].y * height;
    const ax = points[9].x * width - wx, ay = points[9].y * height - wy, length = Math.hypot(ax, ay) || 1;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const v = categories[y*width+x], projection = ((x-wx)*ax + (y-wy)*ay) / length;
      if (projection >= -.2 * length && (useSkin ? v === 2 || (v !== 0 && nearBone(x, y, xs, ys, BONE_REACH * length)) : v !== 0)) out[y*width+x] = 1;
    }
  }
  return out;
}
