/**
 * Layer 2: Physical Layer — 8-Color (3-Channel RGB) Grid Modem (phy-rgb-grid.js)
 *
 * Implements the pluggable PHY interface strictly over Uint8Array packet bytes:
 *   - encodeFrame(packetBytes, canvas, options?)
 *   - decodeFrame(imageData, options?) -> Uint8Array | null
 *   - detectFrame(imageData, options?) -> { packetBytes, corners, gridSize, centroids, decodeMs, confidence, profile } | null
 *
 * Because all framing, coding, and verification live in transport.js, this module
 * can later be swapped for a 2D FFT/OFDM modem (e.g. phy-ofdm-2d.js) exposing the
 * same interface without touching Layer 1.
 *
 * Grid geometry (N x N cells inside a 3-cell solid white quiet zone):
 *   - 4 corner finder patterns (7x7 outer ring + 1-cell white separator = 8x8 reserved per corner):
 *       TL, TR, BL: solid nested 1:1:3:1:1 (K ring, W ring, 3x3 K core)
 *       BR:         asymmetric hollow 1:5:1 (K ring, 5x5 W interior)
 *   - 8-color calibration strip along all 4 inner borders (between corner zones),
 *     2 contiguous cells per color in order [K, R, G, B, C, M, Y, W].
 *   - Remaining cells carry 3 bits/cell (R, G, B independent binary channels):
 *       safe     32x32 ->  704 data cells ->  264 bytes/frame
 *       balanced 48x48 -> 1920 data cells ->  720 bytes/frame (default)
 *       dense    64x64 -> 3648 data cells -> 1368 bytes/frame
 */

export const QUIET_ZONE_CELLS = 3;
export const FINDER_SIZE = 7;
export const CORNER_RESERVE = 8; // 7x7 finder + 1-cell white separator
const CALIB_SWATCH_WIDTH = 2;

// Color index = (bitR << 2) | (bitG << 1) | bitB
export const PALETTE_RGB = [
  [0, 0, 0],       // 0: K (000)
  [0, 0, 255],     // 1: B (001)
  [0, 255, 0],     // 2: G (010)
  [0, 255, 255],   // 3: C (011)
  [255, 0, 0],     // 4: R (100)
  [255, 0, 255],   // 5: M (101)
  [255, 255, 0],   // 6: Y (110)
  [255, 255, 255], // 7: W (111)
];

const PALETTE_CSS = PALETTE_RGB.map(([r, g, b]) => `rgb(${r},${g},${b})`);

// Calibration strip order requested: K, R, G, B, C, M, Y, W
export const CALIBRATION_ORDER = [0, 4, 2, 1, 3, 5, 6, 7];

export const PROFILES = {
  safe: {
    id: 'safe',
    label: 'Safe',
    gridSize: 32,
    dataCells: 704,
    packetSize: 264,
    description: '32×32 · max robustness',
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    gridSize: 48,
    dataCells: 1920,
    packetSize: 720,
    description: '48×48 · default',
  },
  dense: {
    id: 'dense',
    label: 'Dense',
    gridSize: 64,
    dataCells: 3648,
    packetSize: 1368,
    description: '64×64 · peak speed',
  },
};

export const PHY_INFO = {
  id: 'rgb-grid-8',
  name: '8-Color RGB Grid',
  bitsPerCell: 3,
  profiles: PROFILES,
  defaultProfile: 'balanced',
};

const PROFILE_BY_GRID = new Map([
  [32, PROFILES.safe],
  [48, PROFILES.balanced],
  [64, PROFILES.dense],
]);

// --- Precomputed Cell Layouts per Grid Size ---

const layoutCache = new Map();

function getProfileSpec(profileOrSize) {
  if (!profileOrSize) return PROFILES.balanced;
  if (typeof profileOrSize === 'string' && PROFILES[profileOrSize]) return PROFILES[profileOrSize];
  if (typeof profileOrSize === 'number' && PROFILE_BY_GRID.has(profileOrSize)) {
    return PROFILE_BY_GRID.get(profileOrSize);
  }
  if (typeof profileOrSize === 'object' && profileOrSize.gridSize && PROFILE_BY_GRID.has(profileOrSize.gridSize)) {
    return PROFILE_BY_GRID.get(profileOrSize.gridSize);
  }
  return PROFILES.balanced;
}

export function getPacketSize(profile = 'balanced') {
  return getProfileSpec(profile).packetSize;
}

function isCornerZone(x, y, n) {
  return (
    (x < CORNER_RESERVE && y < CORNER_RESERVE) ||
    (x >= n - CORNER_RESERVE && y < CORNER_RESERVE) ||
    (x < CORNER_RESERVE && y >= n - CORNER_RESERVE) ||
    (x >= n - CORNER_RESERVE && y >= n - CORNER_RESERVE)
  );
}

function getLayout(gridSize) {
  const cached = layoutCache.get(gridSize);
  if (cached) return cached;

  const dataCoords = [];
  const calibCells = []; // { x, y, code, edge }

  const spanStart = CORNER_RESERVE;
  const spanEnd = gridSize - CORNER_RESERVE - 1;
  const calibAt = (idx) => CALIBRATION_ORDER[Math.floor(idx / CALIB_SWATCH_WIDTH) % CALIBRATION_ORDER.length];

  for (let i = spanStart; i <= spanEnd; i++) {
    const code = calibAt(i - spanStart);
    calibCells.push({ x: i, y: 0, code, edge: 'top' });
    calibCells.push({ x: i, y: gridSize - 1, code, edge: 'bottom' });
    calibCells.push({ x: 0, y: i, code, edge: 'left' });
    calibCells.push({ x: gridSize - 1, y: i, code, edge: 'right' });
  }

  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      if (isCornerZone(x, y, gridSize)) continue;
      if (y === 0 || y === gridSize - 1 || x === 0 || x === gridSize - 1) continue;
      dataCoords.push(x, y);
    }
  }

  const layout = {
    gridSize,
    dataCells: dataCoords.length >>> 1,
    packetSize: ((dataCoords.length >>> 1) * 3) >>> 3,
    dataCoords: new Uint8Array(dataCoords),
    calibCells,
  };
  layoutCache.set(gridSize, layout);
  return layout;
}

// --- Encoder ---

function drawFinder(ctx, x0, y0, cellPx, isHollow) {
  // 7x7 outer black border
  ctx.fillStyle = PALETTE_CSS[0];
  ctx.fillRect(x0, y0, 7 * cellPx, 7 * cellPx);
  // 5x5 inner white cavity
  ctx.fillStyle = PALETTE_CSS[7];
  ctx.fillRect(x0 + cellPx, y0 + cellPx, 5 * cellPx, 5 * cellPx);
  // 3x3 black center on TL/TR/BL; BR stays hollow white (asymmetric orientation anchor)
  if (!isHollow) {
    ctx.fillStyle = PALETTE_CSS[0];
    ctx.fillRect(x0 + 2 * cellPx, y0 + 2 * cellPx, 3 * cellPx, 3 * cellPx);
  }
}

function chooseProfileForBytes(byteLength, requested) {
  if (requested) return getProfileSpec(requested);
  if (byteLength <= PROFILES.safe.packetSize) return PROFILES.safe;
  if (byteLength <= PROFILES.balanced.packetSize) return PROFILES.balanced;
  return PROFILES.dense;
}

function resolveCanvasSizing(canvas, gridSize, preferredSize) {
  const totalCells = gridSize + QUIET_ZONE_CELLS * 2;
  const target = preferredSize || Math.max(canvas.width || 0, canvas.height || 0, 648);
  const cellPx = Math.max(2, Math.floor(target / totalCells));
  const pixelSize = cellPx * totalCells;
  if (canvas.width !== pixelSize || canvas.height !== pixelSize) {
    canvas.width = pixelSize;
    canvas.height = pixelSize;
  }
  return { cellPx, pixelSize, origin: QUIET_ZONE_CELLS * cellPx };
}

function renderSymbolGrid(symbols, canvas, gridSize, preferredSize) {
  const layout = getLayout(gridSize);
  const ctx = canvas.getContext('2d', { alpha: false });
  const { cellPx, pixelSize, origin } = resolveCanvasSizing(canvas, gridSize, preferredSize);

  ctx.imageSmoothingEnabled = false;

  // Solid white quiet zone and corner separator background
  ctx.fillStyle = PALETTE_CSS[7];
  ctx.fillRect(0, 0, pixelSize, pixelSize);

  // 4 asymmetric high-contrast corner finder patterns
  const fOff = (gridSize - FINDER_SIZE) * cellPx;
  drawFinder(ctx, origin, origin, cellPx, false);               // TL
  drawFinder(ctx, origin + fOff, origin, cellPx, false);        // TR
  drawFinder(ctx, origin + fOff, origin + fOff, cellPx, true);  // BR (asymmetric hollow)
  drawFinder(ctx, origin, origin + fOff, cellPx, false);        // BL

  // 8-color calibration strips along all 4 inner borders
  for (let i = 0; i < layout.calibCells.length; i++) {
    const c = layout.calibCells[i];
    ctx.fillStyle = PALETTE_CSS[c.code];
    ctx.fillRect(origin + c.x * cellPx, origin + c.y * cellPx, cellPx, cellPx);
  }

  // Data cells grouped by color for fewer canvas fillStyle switches
  const buckets = [[], [], [], [], [], [], [], []];
  const coords = layout.dataCoords;
  for (let i = 0; i < layout.dataCells; i++) {
    const color = symbols[i] & 7;
    if (color === 7) continue; // background is already pure white
    buckets[color].push(coords[i * 2], coords[i * 2 + 1]);
  }
  for (let color = 0; color < 7; color++) {
    const list = buckets[color];
    if (list.length === 0) continue;
    ctx.fillStyle = PALETTE_CSS[color];
    for (let j = 0; j < list.length; j += 2) {
      ctx.fillRect(origin + list[j] * cellPx, origin + list[j + 1] * cellPx, cellPx, cellPx);
    }
  }
}

/**
 * Encodes raw packet bytes into an 8-color RGB grid rendered on the target canvas.
 * @param {Uint8Array} packetBytes Raw packet bytes (length <= profile.packetSize)
 * @param {HTMLCanvasElement|OffscreenCanvas} canvas Target canvas
 * @param {object} [options]
 * @param {'safe'|'balanced'|'dense'|number} [options.profile] Grid profile or cell size
 * @param {number} [options.canvasSize] Preferred canvas pixel width/height
 * @returns {{ gridSize: number, packetSize: number, cellPx: number, pixelSize: number }}
 */
export function encodeFrame(packetBytes, canvas, options = {}) {
  if (!(packetBytes instanceof Uint8Array)) {
    throw new TypeError('encodeFrame expects packetBytes to be a Uint8Array');
  }
  const spec = chooseProfileForBytes(packetBytes.length, options.profile ?? options.gridSize);
  if (packetBytes.length > spec.packetSize) {
    throw new RangeError(
      `Packet length ${packetBytes.length} exceeds ${spec.id} capacity (${spec.packetSize} bytes)`,
    );
  }

  const layout = getLayout(spec.gridSize);
  const padded = packetBytes.length === spec.packetSize ? packetBytes : (() => {
    const tmp = new Uint8Array(spec.packetSize);
    tmp.set(packetBytes);
    return tmp;
  })();

  const symbols = new Uint8Array(layout.dataCells);
  let bitPos = 0;
  for (let i = 0; i < layout.dataCells; i++) {
    let val = 0;
    for (let b = 0; b < 3; b++) {
      const byteIdx = bitPos >>> 3;
      const bitIdx = 7 - (bitPos & 7);
      val = (val << 1) | ((padded[byteIdx] >>> bitIdx) & 1);
      bitPos++;
    }
    symbols[i] = val;
  }

  renderSymbolGrid(symbols, canvas, spec.gridSize, options.canvasSize);
  const totalCells = spec.gridSize + QUIET_ZONE_CELLS * 2;
  return {
    gridSize: spec.gridSize,
    packetSize: spec.packetSize,
    cellPx: Math.floor(canvas.width / totalCells),
    pixelSize: canvas.width,
  };
}

/**
 * Renders a deterministic idle preview grid (valid fiducials + calibration strip)
 * before the user selects a file.
 * @param {HTMLCanvasElement} canvas
 * @param {'safe'|'balanced'|'dense'|number} [profile='balanced']
 * @param {number} [canvasSize]
 */
export function renderPreviewFrame(canvas, profile = 'balanced', canvasSize) {
  const spec = getProfileSpec(profile);
  const layout = getLayout(spec.gridSize);
  const symbols = new Uint8Array(layout.dataCells);
  const coords = layout.dataCoords;
  for (let i = 0; i < layout.dataCells; i++) {
    const x = coords[i * 2];
    const y = coords[i * 2 + 1];
    // Subtle structured diagonal color lattice showcasing the 8 RGB states
    symbols[i] = (x * 3 + y * 5 + ((x ^ y) & 3)) & 7;
  }
  renderSymbolGrid(symbols, canvas, spec.gridSize, canvasSize);
}

// --- Homography Math (8x8 DLT via Gaussian elimination with partial pivoting) ---

function solveLinear8(A, b) {
  const n = 8;
  const M = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) M[r * (n + 1) + c] = A[r * n + c];
    M[r * (n + 1) + n] = b[r];
  }

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let pivotVal = Math.abs(M[col * (n + 1) + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * (n + 1) + col]);
      if (v > pivotVal) {
        pivotVal = v;
        pivotRow = r;
      }
    }
    if (pivotVal < 1e-10) return null;

    if (pivotRow !== col) {
      for (let c = col; c <= n; c++) {
        const tmp = M[col * (n + 1) + c];
        M[col * (n + 1) + c] = M[pivotRow * (n + 1) + c];
        M[pivotRow * (n + 1) + c] = tmp;
      }
    }

    const diag = M[col * (n + 1) + col];
    for (let c = col; c <= n; c++) M[col * (n + 1) + c] /= diag;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r * (n + 1) + col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r * (n + 1) + c] -= factor * M[col * (n + 1) + c];
      }
    }
  }

  const x = new Float64Array(n);
  for (let r = 0; r < n; r++) x[r] = M[r * (n + 1) + n];
  return x;
}

/**
 * Computes projective homography H mapping 4 source points to 4 destination points.
 * @param {Array<{x:number,y:number}>} src
 * @param {Array<{x:number,y:number}>} dst
 * @returns {Float64Array|null} Row-major 3x3 matrix with H[8] = 1
 */
export function computeHomography(src, dst) {
  const A = new Float64Array(64);
  const b = new Float64Array(8);
  for (let i = 0; i < 4; i++) {
    const sx = src[i].x;
    const sy = src[i].y;
    const dx = dst[i].x;
    const dy = dst[i].y;
    const r0 = i * 2;
    const r1 = r0 + 1;

    A[r0 * 8 + 0] = sx;
    A[r0 * 8 + 1] = sy;
    A[r0 * 8 + 2] = 1;
    A[r0 * 8 + 6] = -dx * sx;
    A[r0 * 8 + 7] = -dx * sy;
    b[r0] = dx;

    A[r1 * 8 + 3] = sx;
    A[r1 * 8 + 4] = sy;
    A[r1 * 8 + 5] = 1;
    A[r1 * 8 + 6] = -dy * sx;
    A[r1 * 8 + 7] = -dy * sy;
    b[r1] = dy;
  }

  const h = solveLinear8(A, b);
  if (!h) return null;
  return new Float64Array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]);
}

function projectPoint(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-8) return null;
  return {
    x: (H[0] * x + H[1] * y + H[2]) / w,
    y: (H[3] * x + H[4] * y + H[5]) / w,
  };
}

// --- Decoder Scratch Buffers & Helpers ---

let scratchState = {
  dw: 0,
  dh: 0,
  gray: null,
  integral: null,
  binary: null,
  labels: null,
  queue: null,
};

function ensureScratch(dw, dh) {
  if (scratchState.dw === dw && scratchState.dh === dh) return scratchState;
  const size = dw * dh;
  scratchState = {
    dw,
    dh,
    gray: new Uint8Array(size),
    integral: new Int32Array((dw + 1) * (dh + 1)),
    binary: new Uint8Array(size),
    labels: new Int32Array(size),
    queue: new Int32Array(size),
  };
  return scratchState;
}

function buildGrayAndBinary(imageData, maxDim) {
  const { width: srcW, height: srcH, data } = imageData;
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const dw = Math.max(32, Math.round(srcW * scale));
  const dh = Math.max(32, Math.round(srcH * scale));
  const sx = srcW / dw;
  const sy = srcH / dh;

  const sc = ensureScratch(dw, dh);
  const { gray, integral, binary, labels } = sc;
  labels.fill(0);

  // Downscale grayscale using nearest/center pixel sampling (fast & sharp)
  const strideI = dw + 1;
  integral.fill(0, 0, strideI);

  for (let y = 0; y < dh; y++) {
    const srcY = Math.min(srcH - 1, Math.floor((y + 0.5) * sy));
    const rowOff = srcY * srcW;
    const gRow = y * dw;
    const iRow = (y + 1) * strideI;
    const iPrev = y * strideI;
    integral[iRow] = 0;
    let rowSum = 0;

    for (let x = 0; x < dw; x++) {
      const srcX = Math.min(srcW - 1, Math.floor((x + 0.5) * sx));
      const p = (rowOff + srcX) * 4;
      const lum = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >>> 8;
      gray[gRow + x] = lum;
      rowSum += lum;
      integral[iRow + x + 1] = integral[iPrev + x + 1] + rowSum;
    }
  }

  // Adaptive thresholding via integral image (handles shadows & uneven screen brightness)
  const rad = Math.max(12, Math.round(Math.min(dw, dh) / 11));
  for (let y = 0; y < dh; y++) {
    const y0 = Math.max(0, y - rad);
    const y1 = Math.min(dh - 1, y + rad);
    const r0 = y0 * strideI;
    const r1 = (y1 + 1) * strideI;
    const gRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(dw - 1, x + rad);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum = integral[r1 + x1 + 1] - integral[r0 + x1 + 1] - integral[r1 + x0] + integral[r0 + x0];
      const mean = sum / area;
      const v = gray[gRow + x];
      binary[gRow + x] = (mean - v > 14 && v < mean * 0.78) ? 1 : 0;
    }
  }

  return { dw, dh, sx, sy, gray, binary, labels, queue: sc.queue };
}

function sampleGrayBilinear(data, srcW, srcH, x, y) {
  if (x < 0 || y < 0 || x >= srcW - 1 || y >= srcH - 1) {
    const cx = Math.max(0, Math.min(srcW - 1, Math.round(x)));
    const cy = Math.max(0, Math.min(srcH - 1, Math.round(y)));
    const p = (cy * srcW + cx) * 4;
    return (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) / 256;
  }
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const p00 = (y0 * srcW + x0) * 4;
  const p10 = p00 + 4;
  const p01 = p00 + srcW * 4;
  const p11 = p01 + 4;

  const l00 = 0.299 * data[p00] + 0.587 * data[p00 + 1] + 0.114 * data[p00 + 2];
  const l10 = 0.299 * data[p10] + 0.587 * data[p10 + 1] + 0.114 * data[p10 + 2];
  const l01 = 0.299 * data[p01] + 0.587 * data[p01 + 1] + 0.114 * data[p01 + 2];
  const l11 = 0.299 * data[p11] + 0.587 * data[p11 + 1] + 0.114 * data[p11 + 2];
  return l00 * w00 + l10 * w10 + l01 * w01 + l11 * w11;
}

function sampleRgbBilinear(data, srcW, srcH, x, y, out) {
  if (x <= 0 || y <= 0 || x >= srcW - 1 || y >= srcH - 1) {
    const cx = Math.max(0, Math.min(srcW - 1, Math.round(x)));
    const cy = Math.max(0, Math.min(srcH - 1, Math.round(y)));
    const p = (cy * srcW + cx) * 4;
    out[0] = data[p];
    out[1] = data[p + 1];
    out[2] = data[p + 2];
    return;
  }
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const p00 = (y0 * srcW + x0) * 4;
  const p10 = p00 + 4;
  const p01 = p00 + srcW * 4;
  const p11 = p01 + 4;

  out[0] = data[p00] * w00 + data[p10] * w10 + data[p01] * w01 + data[p11] * w11;
  out[1] = data[p00 + 1] * w00 + data[p10 + 1] * w10 + data[p01 + 1] * w01 + data[p11 + 1] * w11;
  out[2] = data[p00 + 2] * w00 + data[p10 + 2] * w10 + data[p01 + 2] * w01 + data[p11 + 2] * w11;
}

// 8 unit ray directions for verifying closed hollow finder rings
const RAY_DIRS = [
  [1, 0], [0.7071, 0.7071], [0, 1], [-0.7071, 0.7071],
  [-1, 0], [-0.7071, -0.7071], [0, -1], [0.7071, -0.7071],
];

function findFinderCandidates(work) {
  const { dw, dh, gray, binary, labels, queue } = work;
  const components = [];
  let nextLabel = 1;

  const minSide = Math.max(8, Math.floor(Math.min(dw, dh) * 0.028));
  const maxSide = Math.floor(Math.min(dw, dh) * 0.44);

  // 8-connected BFS labeling of dark pixels
  for (let y = 0; y < dh; y++) {
    const rowOff = y * dw;
    for (let x = 0; x < dw; x++) {
      const start = rowOff + x;
      if (binary[start] !== 1 || labels[start] !== 0) continue;

      const labelId = nextLabel++;
      labels[start] = labelId;
      let head = 0;
      let tail = 0;
      queue[tail++] = start;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let sumX = 0;
      let sumY = 0;
      let sumGray = 0;

      while (head < tail) {
        const idx = queue[head++];
        const py = (idx / dw) | 0;
        const px = idx - py * dw;
        sumX += px;
        sumY += py;
        sumGray += gray[idx];
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;

        const y0 = py > 0 ? py - 1 : 0;
        const y1 = py < dh - 1 ? py + 1 : dh - 1;
        const x0 = px > 0 ? px - 1 : 0;
        const x1 = px < dw - 1 ? px + 1 : dw - 1;
        for (let ny = y0; ny <= y1; ny++) {
          const nRow = ny * dw;
          for (let nx = x0; nx <= x1; nx++) {
            const nIdx = nRow + nx;
            if (binary[nIdx] === 1 && labels[nIdx] === 0) {
              labels[nIdx] = labelId;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      const area = tail;
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      components.push({
        labelId,
        area,
        minX,
        maxX,
        minY,
        maxY,
        bw,
        bh,
        cx: sumX / area,
        cy: sumY / area,
        meanGray: sumGray / area,
      });
    }
  }

  const byLabel = components; // labelId = index + 1
  const candidates = [];

  for (let i = 0; i < components.length; i++) {
    const c = components[i];
    const minDim = Math.min(c.bw, c.bh);
    const maxDim = Math.max(c.bw, c.bh);
    if (minDim < minSide || maxDim > maxSide) continue;
    if (minDim / maxDim < 0.40) continue;

    const fillRatio = c.area / (c.bw * c.bh);
    if (fillRatio < 0.14 || fillRatio > 0.72) continue;

    // Bounding-box center and centroid should agree for a symmetric square ring
    const bbx = (c.minX + c.maxX) * 0.5;
    const bby = (c.minY + c.maxY) * 0.5;
    if (Math.hypot(c.cx - bbx, c.cy - bby) > maxDim * 0.14) continue;

    const icx = Math.round(c.cx);
    const icy = Math.round(c.cy);
    if (icx < 0 || icy < 0 || icx >= dw || icy >= dh) continue;
    const centerIdx = icy * dw + icx;
    const centerLabel = labels[centerIdx];

    // Ring must NOT cover its own center (otherwise it's a solid blob, not a finder ring)
    if (centerLabel === c.labelId) continue;

    // Verify enclosure: rays from center must cross bright cavity and hit this exact ring
    let enclosedRays = 0;
    let cavityGraySum = 0;
    let cavitySamples = 0;
    const maxRay = Math.ceil(maxDim * 0.9);

    for (let d = 0; d < RAY_DIRS.length; d++) {
      const dx = RAY_DIRS[d][0];
      const dy = RAY_DIRS[d][1];
      let sawWhite = false;
      let hitRing = false;

      for (let r = 1; r <= maxRay; r++) {
        const rx = Math.round(c.cx + dx * r);
        const ry = Math.round(c.cy + dy * r);
        if (rx < 0 || ry < 0 || rx >= dw || ry >= dh) break;
        const p = ry * dw + rx;
        if (labels[p] === c.labelId) {
          if (sawWhite) hitRing = true;
          break;
        }
        if (binary[p] === 0) {
          sawWhite = true;
          cavityGraySum += gray[p];
          cavitySamples++;
        }
      }
      if (hitRing) enclosedRays++;
    }

    if (enclosedRays < 7 || cavitySamples < 8) continue;
    const cavityGray = cavityGraySum / cavitySamples;
    const contrast = cavityGray - c.meanGray;
    if (contrast < 22) continue;

    // Classify solid (TL/TR/BL: dark 3x3 center) vs hollow (BR: solid white interior)
    let kind = null;
    if (centerLabel > 0) {
      const inner = byLabel[centerLabel - 1];
      const innerDist = Math.hypot(inner.cx - c.cx, inner.cy - c.cy);
      const areaRatio = inner.area / c.area;
      if (
        innerDist <= maxDim * 0.14 &&
        areaRatio >= 0.08 &&
        areaRatio <= 0.95 &&
        inner.minX > c.minX &&
        inner.maxX < c.maxX &&
        inner.minY > c.minY &&
        inner.maxY < c.maxY
      ) {
        kind = 'solid';
      }
    } else {
      // Confirm center region is genuinely bright (hollow BR finder)
      let brightCount = 0;
      let centerTotal = 0;
      let centerGraySum = 0;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const rx = icx + ox;
          const ry = icy + oy;
          if (rx < 0 || ry < 0 || rx >= dw || ry >= dh) continue;
          const p = ry * dw + rx;
          centerTotal++;
          centerGraySum += gray[p];
          if (binary[p] === 0) brightCount++;
        }
      }
      if (centerTotal > 0 && brightCount >= Math.ceil(centerTotal * 0.78) && (centerGraySum / centerTotal) - c.meanGray > 22) {
        kind = 'hollow';
      }
    }

    if (!kind) continue;

    candidates.push({
      cx: c.cx,
      cy: c.cy,
      size: Math.sqrt(c.area),
      bw: c.bw,
      bh: c.bh,
      area: c.area,
      contrast,
      kind,
      labelId: c.labelId,
    });
  }

  return candidates;
}

function cross(o, a, b) {
  return (a.cx - o.cx) * (b.cy - o.cy) - (a.cy - o.cy) * (b.cx - o.cx);
}

function polygonArea(pts) {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.cx * b.cy - b.cx * a.cy;
  }
  return Math.abs(sum) * 0.5;
}

function cornerAngleDeg(prev, curr, next) {
  const ax = prev.cx - curr.cx;
  const ay = prev.cy - curr.cy;
  const bx = next.cx - curr.cx;
  const by = next.cy - curr.cy;
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-4 || lb < 1e-4) return 0;
  const cos = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (la * lb)));
  return Math.acos(cos) * (180 / Math.PI);
}

function validateAndOrderQuad(four) {
  let minSize = Infinity;
  let maxSize = 0;
  let meanX = 0;
  let meanY = 0;
  let hollowCount = 0;

  for (let i = 0; i < 4; i++) {
    minSize = Math.min(minSize, four[i].size);
    maxSize = Math.max(maxSize, four[i].size);
    meanX += four[i].cx;
    meanY += four[i].cy;
    if (four[i].kind === 'hollow') hollowCount++;
  }
  if (hollowCount !== 1) return null;
  if (maxSize / Math.max(1e-3, minSize) > 2.4) return null;

  meanX *= 0.25;
  meanY *= 0.25;

  // Sort clockwise in screen space (y down -> ascending atan2)
  const ordered = four.slice().sort((a, b) => (
    Math.atan2(a.cy - meanY, a.cx - meanX) - Math.atan2(b.cy - meanY, b.cx - meanX)
  ));

  // Strictly convex & reasonable interior angles
  const sides = new Array(4);
  for (let i = 0; i < 4; i++) {
    const p0 = ordered[i];
    const p1 = ordered[(i + 1) % 4];
    const p2 = ordered[(i + 2) % 4];
    if (cross(p0, p1, p2) <= 0) return null;
    const ang = cornerAngleDeg(ordered[(i + 3) % 4], p0, p1);
    if (ang < 32 || ang > 148) return null;
    sides[i] = Math.hypot(p1.cx - p0.cx, p1.cy - p0.cy);
  }

  const minSideLen = Math.min(...sides);
  const maxSideLen = Math.max(...sides);
  if (minSideLen < maxSize * 1.8) return null;
  if (maxSideLen / minSideLen > 2.6) return null;

  const oppA = Math.max(sides[0], sides[2]) / Math.min(sides[0], sides[2]);
  const oppB = Math.max(sides[1], sides[3]) / Math.min(sides[1], sides[3]);
  if (oppA > 2.4 || oppB > 2.4) return null;

  // Rotate so BR is the hollow finder -> CW from BR is BL, TL, TR
  const brIdx = ordered.findIndex((p) => p.kind === 'hollow');
  const br = ordered[brIdx];
  const bl = ordered[(brIdx + 1) % 4];
  const tl = ordered[(brIdx + 2) % 4];
  const tr = ordered[(brIdx + 3) % 4];

  const area = polygonArea(ordered);
  const sizeConsistency = minSize / maxSize;
  const meanContrast = (tl.contrast + tr.contrast + br.contrast + bl.contrast) * 0.25;
  return {
    corners: [tl, tr, br, bl],
    score: area * sizeConsistency * (0.5 + Math.min(1.5, meanContrast / 120)),
  };
}

function tryPredictMissingHollow(solids, work) {
  if (solids.length < 3) return [];
  const { dw, dh, gray, binary } = work;
  const results = [];
  const limit = Math.min(solids.length, 6);

  for (let i = 0; i < limit; i++) {
    for (let j = i + 1; j < limit; j++) {
      for (let k = j + 1; k < limit; k++) {
        const tri = [solids[i], solids[j], solids[k]];
        const avgSize = (tri[0].size + tri[1].size + tri[2].size) / 3;
        const maxSize = Math.max(tri[0].size, tri[1].size, tri[2].size);
        const minSize = Math.min(tri[0].size, tri[1].size, tri[2].size);
        if (maxSize / minSize > 2.0) continue;

        // Corner closest to 90 deg is TL; its opposite diagonal connects TR and BL
        let bestTlIdx = -1;
        let bestDiff = Infinity;
        for (let t = 0; t < 3; t++) {
          const ang = cornerAngleDeg(tri[(t + 2) % 3], tri[t], tri[(t + 1) % 3]);
          const diff = Math.abs(ang - 90);
          if (diff < bestDiff) {
            bestDiff = diff;
            bestTlIdx = t;
          }
        }
        if (bestDiff > 45) continue;

        const tl = tri[bestTlIdx];
        const a = tri[(bestTlIdx + 1) % 3];
        const b = tri[(bestTlIdx + 2) % 3];
        const px = a.cx + b.cx - tl.cx;
        const py = a.cy + b.cy - tl.cy;
        if (px < 4 || py < 4 || px >= dw - 4 || py >= dh - 4) continue;

        // Verify bright center and surrounding dark edges around predicted BR
        const ix = Math.round(px);
        const iy = Math.round(py);
        if (binary[iy * dw + ix] !== 0) continue;
        const rEst = Math.max(4, Math.round(avgSize * 0.72));
        let hits = 0;
        for (let d = 0; d < 4; d++) {
          const dx = RAY_DIRS[d * 2][0];
          const dy = RAY_DIRS[d * 2][1];
          for (let r = Math.max(2, Math.round(rEst * 0.45)); r <= Math.ceil(rEst * 1.35); r++) {
            const rx = Math.round(px + dx * r);
            const ry = Math.round(py + dy * r);
            if (rx < 0 || ry < 0 || rx >= dw || ry >= dh) break;
            if (binary[ry * dw + rx] === 1 && gray[ry * dw + rx] < gray[iy * dw + ix] - 20) {
              hits++;
              break;
            }
          }
        }
        if (hits >= 3) {
          results.push({
            cx: px,
            cy: py,
            size: avgSize,
            bw: avgSize * 1.4,
            bh: avgSize * 1.4,
            area: avgSize * avgSize,
            contrast: 45,
            kind: 'hollow',
            predicted: true,
          });
        }
      }
    }
  }
  return results;
}

function selectBestQuad(candidates, work) {
  const solids = candidates
    .filter((c) => c.kind === 'solid')
    .sort((a, b) => b.area - a.area)
    .slice(0, 12);
  let hollows = candidates
    .filter((c) => c.kind === 'hollow')
    .sort((a, b) => b.area - a.area)
    .slice(0, 8);

  if (solids.length < 3) return null;

  let best = null;
  for (let h = 0; h < hollows.length; h++) {
    for (let i = 0; i < solids.length; i++) {
      for (let j = i + 1; j < solids.length; j++) {
        for (let k = j + 1; k < solids.length; k++) {
          const quad = validateAndOrderQuad([solids[i], solids[j], solids[k], hollows[h]]);
          if (quad && (!best || quad.score > best.score)) {
            best = quad;
          }
        }
      }
    }
  }

  // Fallback: predict BR if glare broke its outer dark ring
  if (!best) {
    hollows = tryPredictMissingHollow(solids, work);
    for (let h = 0; h < hollows.length; h++) {
      for (let i = 0; i < solids.length; i++) {
        for (let j = i + 1; j < solids.length; j++) {
          for (let k = j + 1; k < solids.length; k++) {
            const quad = validateAndOrderQuad([solids[i], solids[j], solids[k], hollows[h]]);
            if (quad && (!best || quad.score > best.score)) {
              best = quad;
            }
          }
        }
      }
    }
  }

  return best;
}

// --- Full-Resolution Finder Center Refinement & Auto Grid-Size Detection ---

function refineFinderCenter(data, srcW, srcH, cx, cy, approxOuterPx, isHollow, dirU, dirV) {
  let x = cx;
  let y = cy;
  const maxR = Math.max(8, approxOuterPx * 0.95);

  const traceOuterEdge = (dx, dy, thresh) => {
    let sawCavity = isHollow;
    let darkStart = null;
    for (let r = 0; r <= maxR; r += 0.5) {
      const lum = sampleGrayBilinear(data, srcW, srcH, x + dx * r, y + dy * r);
      if (!sawCavity) {
        if (lum >= thresh && r >= 0.5) sawCavity = true;
      } else if (darkStart === null) {
        if (lum < thresh) darkStart = r;
      } else if (lum >= thresh) {
        return { inner: darkStart, outer: r };
      }
    }
    return null;
  };

  for (let iter = 0; iter < 3; iter++) {
    // Sample local min/max luminance along the finder's two local axes
    let minLum = 255;
    let maxLum = 0;
    const scanMax = Math.max(6, approxOuterPx * 0.65);
    for (let s = -16; s <= 16; s++) {
      const d = (s / 16) * scanMax;
      const lu = sampleGrayBilinear(data, srcW, srcH, x + dirU.x * d, y + dirU.y * d);
      const lv = sampleGrayBilinear(data, srcW, srcH, x + dirV.x * d, y + dirV.y * d);
      if (lu < minLum) minLum = lu;
      if (lv < minLum) minLum = lv;
      if (lu > maxLum) maxLum = lu;
      if (lv > maxLum) maxLum = lv;
    }
    if (maxLum - minLum < 25) break;
    const thresh = (minLum + maxLum) * 0.5;

    const uNeg = traceOuterEdge(-dirU.x, -dirU.y, thresh);
    const uPos = traceOuterEdge(dirU.x, dirU.y, thresh);
    const vNeg = traceOuterEdge(-dirV.x, -dirV.y, thresh);
    const vPos = traceOuterEdge(dirV.x, dirV.y, thresh);

    let shiftU = 0;
    let shiftV = 0;
    if (uNeg && uPos && uNeg.outer + uPos.outer <= approxOuterPx * 1.6) {
      const midU = ((uPos.inner + uPos.outer) - (uNeg.inner + uNeg.outer)) * 0.25;
      if (Math.abs(midU) < approxOuterPx * 0.35) shiftU = midU;
    }
    if (vNeg && vPos && vNeg.outer + vPos.outer <= approxOuterPx * 1.6) {
      const midV = ((vPos.inner + vPos.outer) - (vNeg.inner + vNeg.outer)) * 0.25;
      if (Math.abs(midV) < approxOuterPx * 0.35) shiftV = midV;
    }

    x += dirU.x * shiftU + dirV.x * shiftV;
    y += dirU.y * shiftU + dirV.y * shiftV;
  }
  return { x, y };
}

function unitVec(ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy) || 1;
  return { x: dx / len, y: dy / len };
}

function measureFinderWidthNorm(Hunit, data, srcW, srcH) {
  // In normalized space where TL=(0,0), TR=(1,0), BR=(1,1), BL=(0,1),
  // every 7x7 finder has width EXACTLY 7 / (N - 7) regardless of perspective tilt.
  const rays = [
    { ox: 0, oy: 0, dx: 1, dy: 0 },
    { ox: 0, oy: 0, dx: 0, dy: 1 },
    { ox: 1, oy: 0, dx: -1, dy: 0 },
    { ox: 1, oy: 0, dx: 0, dy: 1 },
    { ox: 1, oy: 1, dx: -1, dy: 0 },
    { ox: 1, oy: 1, dx: 0, dy: -1 },
    { ox: 0, oy: 1, dx: 1, dy: 0 },
    { ox: 0, oy: 1, dx: 0, dy: -1 },
  ];

  const halfWidths = [];
  for (let r = 0; r < rays.length; r++) {
    const { ox, oy, dx, dy } = rays[r];
    let minLum = 255;
    let maxLum = 0;
    const samples = [];
    for (let t = 0; t <= 0.24; t += 0.0025) {
      const pt = projectPoint(Hunit, ox + dx * t, oy + dy * t);
      if (!pt) continue;
      const lum = sampleGrayBilinear(data, srcW, srcH, pt.x, pt.y);
      samples.push({ t, lum });
      if (lum < minLum) minLum = lum;
      if (lum > maxLum) maxLum = lum;
    }
    if (maxLum - minLum < 30 || samples.length < 20) continue;
    const thresh = (minLum + maxLum) * 0.5;

    let sawCavity = false;
    let darkStart = null;
    let darkEnd = null;
    for (let i = 0; i < samples.length; i++) {
      const { t, lum } = samples[i];
      if (!sawCavity) {
        if (lum >= thresh && t >= 0.005) sawCavity = true;
      } else if (darkStart === null) {
        if (lum < thresh) darkStart = t;
      } else if (lum >= thresh) {
        darkEnd = t;
        break;
      }
    }
    if (darkStart !== null && darkEnd !== null && darkEnd > darkStart) {
      halfWidths.push(darkEnd);
    }
  }

  if (halfWidths.length < 3) return null;
  halfWidths.sort((a, b) => a - b);
  const medianHalf = halfWidths[halfWidths.length >>> 1];
  return medianHalf * 2;
}

function inferGridSizeOrder(measuredFinderWidthNorm, requestedGridSize) {
  const sizes = [32, 48, 64];
  if (requestedGridSize && PROFILE_BY_GRID.has(requestedGridSize)) {
    return [requestedGridSize];
  }
  if (measuredFinderWidthNorm == null || measuredFinderWidthNorm <= 0.05 || measuredFinderWidthNorm >= 0.45) {
    return [48, 32, 64];
  }
  // Exact expected ratios: 32 -> 0.2800, 48 -> 0.1707, 64 -> 0.1228
  return sizes
    .map((n) => ({ n, err: Math.abs(measuredFinderWidthNorm - FINDER_SIZE / (n - FINDER_SIZE)) }))
    .sort((a, b) => a.err - b.err)
    .filter((entry) => entry.err < 0.065)
    .map((entry) => entry.n);
}

// --- Sampling, Dynamic 8-Color Calibration & Bit Unpacking ---

function medianOf(arr) {
  const sorted = arr.slice().sort((a, b) => a - b);
  const m = sorted.length >>> 1;
  return (sorted.length & 1) ? sorted[m] : (sorted[m - 1] + sorted[m]) * 0.5;
}

function trimmedMeanRgb(samples) {
  if (samples.length === 0) return [0, 0, 0];
  if (samples.length <= 2) {
    let r = 0; let g = 0; let b = 0;
    for (const s of samples) { r += s[0]; g += s[1]; b += s[2]; }
    return [r / samples.length, g / samples.length, b / samples.length];
  }
  const rs = samples.map((s) => s[0]).sort((a, b) => a - b);
  const gs = samples.map((s) => s[1]).sort((a, b) => a - b);
  const bs = samples.map((s) => s[2]).sort((a, b) => a - b);
  const trim = samples.length >= 6 ? 1 : 0;
  let r = 0; let g = 0; let b = 0; let count = 0;
  for (let i = trim; i < samples.length - trim; i++) {
    r += rs[i];
    g += gs[i];
    b += bs[i];
    count++;
  }
  return [r / count, g / count, b / count];
}

const CROSS_OFFSETS = [
  [0, 0],
  [0.14, 0],
  [-0.14, 0],
  [0, 0.14],
  [0, -0.14],
];

const tmpRgb = [0, 0, 0];
const rsBuf = new Array(5);
const gsBuf = new Array(5);
const bsBuf = new Array(5);

function sampleCellMedianRgb(H, data, srcW, srcH, gx, gy, multiSample, out) {
  if (!multiSample) {
    const pt = projectPoint(H, gx + 0.5, gy + 0.5);
    if (!pt) return false;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, out);
    return true;
  }
  for (let i = 0; i < 5; i++) {
    const pt = projectPoint(H, gx + 0.5 + CROSS_OFFSETS[i][0], gy + 0.5 + CROSS_OFFSETS[i][1]);
    if (!pt) return false;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, tmpRgb);
    rsBuf[i] = tmpRgb[0];
    gsBuf[i] = tmpRgb[1];
    bsBuf[i] = tmpRgb[2];
  }
  // Inline insertion sort of 5 elements is ~10x faster than slice+sort
  rsBuf.sort((a, b) => a - b);
  gsBuf.sort((a, b) => a - b);
  bsBuf.sort((a, b) => a - b);
  out[0] = rsBuf[2];
  out[1] = gsBuf[2];
  out[2] = bsBuf[2];
  return true;
}

function rgbDistSq(a, b) {
  const dr = a[0] - b[0];
  const dg = a[1] - b[1];
  const db = a[2] - b[2];
  return dr * dr + dg * dg + db * db;
}

function estimateLocalBW(edgeSamples, fallbackK, fallbackW) {
  const edges = ['top', 'bottom', 'left', 'right'];
  const kByEdge = {};
  const wByEdge = {};

  for (const edge of edges) {
    const ks = edgeSamples[edge].k;
    const ws = edgeSamples[edge].w;
    kByEdge[edge] = ks.length > 0 ? trimmedMeanRgb(ks) : fallbackK;
    wByEdge[edge] = ws.length > 0 ? trimmedMeanRgb(ws) : fallbackW;

    // Guard against specular glare corrupting one border strip
    if (Math.sqrt(rgbDistSq(wByEdge[edge], fallbackW)) > 70) wByEdge[edge] = fallbackW;
    if (Math.sqrt(rgbDistSq(kByEdge[edge], fallbackK)) > 70) kByEdge[edge] = fallbackK;
  }

  return function getBW(u, v, kOut, wOut) {
    // Inverse-distance weighting from the 4 border midpoints (handles smooth lighting gradients)
    const eps = 0.08;
    const wt = 1 / (v + eps);
    const wb = 1 / (1 - v + eps);
    const wl = 1 / (u + eps);
    const wr = 1 / (1 - u + eps);
    const wSum = wt + wb + wl + wr;

    for (let ch = 0; ch < 3; ch++) {
      kOut[ch] = (
        kByEdge.top[ch] * wt +
        kByEdge.bottom[ch] * wb +
        kByEdge.left[ch] * wl +
        kByEdge.right[ch] * wr
      ) / wSum;
      wOut[ch] = (
        wByEdge.top[ch] * wt +
        wByEdge.bottom[ch] * wb +
        wByEdge.left[ch] * wl +
        wByEdge.right[ch] * wr
      ) / wSum;
    }
  };
}

function decodeWithGridSize(Hunit, gridSize, imageData) {
  const { width: srcW, height: srcH, data } = imageData;
  const layout = getLayout(gridSize);

  // Map grid coordinates (gx, gy) in [0, N] to normalized finder-center space [0, 1]
  // where (3.5, 3.5) -> (0, 0) and (N-3.5, N-3.5) -> (1, 1)
  const span = gridSize - FINDER_SIZE;
  const halfF = FINDER_SIZE * 0.5;
  const cornersNorm = [
    { x: -halfF / span, y: -halfF / span },
    { x: (gridSize - halfF) / span, y: -halfF / span },
    { x: (gridSize - halfF) / span, y: (gridSize - halfF) / span },
    { x: -halfF / span, y: (gridSize - halfF) / span },
  ];
  const outerCorners = cornersNorm.map((p) => projectPoint(Hunit, p.x, p.y));
  if (outerCorners.some((p) => !p)) return null;

  const H = computeHomography(
    [
      { x: 0, y: 0 },
      { x: gridSize, y: 0 },
      { x: gridSize, y: gridSize },
      { x: 0, y: gridSize },
    ],
    outerCorners,
  );
  if (!H) return null;

  const approxSpanPx = Math.hypot(
    outerCorners[1].x - outerCorners[0].x,
    outerCorners[1].y - outerCorners[0].y,
  );
  const cellPx = approxSpanPx / gridSize;
  const multiSample = cellPx >= 4.0;

  // 1. Sample 8-color calibration strips along all 4 inner borders
  const colorSamples = [[], [], [], [], [], [], [], []];
  const calibRecords = [];
  const edgeSamples = {
    top: { k: [], w: [] },
    bottom: { k: [], w: [] },
    left: { k: [], w: [] },
    right: { k: [], w: [] },
  };

  for (let i = 0; i < layout.calibCells.length; i++) {
    const c = layout.calibCells[i];
    const rgb = [0, 0, 0];
    if (!sampleCellMedianRgb(H, data, srcW, srcH, c.x, c.y, multiSample, rgb)) return null;
    colorSamples[c.code].push(rgb);
    calibRecords.push({ x: c.x, y: c.y, code: c.code, rgb });
    if (c.code === 0) edgeSamples[c.edge].k.push(rgb);
    if (c.code === 7) edgeSamples[c.edge].w.push(rgb);
  }

  const rawCentroids = colorSamples.map((list) => trimmedMeanRgb(list));
  const whiteBlackDist = Math.sqrt(rgbDistSq(rawCentroids[7], rawCentroids[0]));
  if (whiteBlackDist < 42) return null;

  // Check pairwise separation of raw centroids
  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      if (Math.sqrt(rgbDistSq(rawCentroids[i], rawCentroids[j])) < 18) return null;
    }
  }

  // 2. Build local black/white gradient compensator + normalized 8-color centroids
  const getBW = estimateLocalBW(edgeSamples, rawCentroids[0], rawCentroids[7]);
  const normSamples = [[], [], [], [], [], [], [], []];
  const kLocal = [0, 0, 0];
  const wLocal = [0, 0, 0];

  for (let i = 0; i < calibRecords.length; i++) {
    const rec = calibRecords[i];
    getBW((rec.x + 0.5) / gridSize, (rec.y + 0.5) / gridSize, kLocal, wLocal);
    const nr = (rec.rgb[0] - kLocal[0]) / Math.max(15, wLocal[0] - kLocal[0]);
    const ng = (rec.rgb[1] - kLocal[1]) / Math.max(15, wLocal[1] - kLocal[1]);
    const nb = (rec.rgb[2] - kLocal[2]) / Math.max(15, wLocal[2] - kLocal[2]);
    normSamples[rec.code].push([nr, ng, nb]);
  }
  const normCentroids = normSamples.map((list) => trimmedMeanRgb(list));

  // Verify true RGB channel orientation (rejects wrong grid size / rotated false quads)
  const cR = normCentroids[4]; // R
  const cG = normCentroids[2]; // G
  const cB = normCentroids[1]; // B
  if (!(cR[0] > cR[1] + 0.14 && cR[0] > cR[2] + 0.14)) return null;
  if (!(cG[1] > cG[0] + 0.14 && cG[1] > cG[2] + 0.14)) return null;
  if (!(cB[2] > cB[0] + 0.14 && cB[2] > cB[1] + 0.14)) return null;

  // 3. Decode all data cells via nearest normalized 8-color centroid (3 bits/cell)
  const packetBytes = new Uint8Array(layout.packetSize);
  const coords = layout.dataCoords;
  const rgb = [0, 0, 0];
  const normRgb = [0, 0, 0];
  let bitPos = 0;
  let totalMargin = 0;

  for (let i = 0; i < layout.dataCells; i++) {
    const gx = coords[i * 2];
    const gy = coords[i * 2 + 1];
    if (!sampleCellMedianRgb(H, data, srcW, srcH, gx, gy, multiSample, rgb)) return null;

    getBW((gx + 0.5) / gridSize, (gy + 0.5) / gridSize, kLocal, wLocal);
    normRgb[0] = (rgb[0] - kLocal[0]) / Math.max(15, wLocal[0] - kLocal[0]);
    normRgb[1] = (rgb[1] - kLocal[1]) / Math.max(15, wLocal[1] - kLocal[1]);
    normRgb[2] = (rgb[2] - kLocal[2]) / Math.max(15, wLocal[2] - kLocal[2]);

    let bestCode = 0;
    let bestDist = Infinity;
    let secondDist = Infinity;
    for (let c = 0; c < 8; c++) {
      const cent = normCentroids[c];
      const dr = normRgb[0] - cent[0];
      const dg = normRgb[1] - cent[1];
      const db = normRgb[2] - cent[2];
      const d = dr * dr + dg * dg + db * db;
      if (d < bestDist) {
        secondDist = bestDist;
        bestDist = d;
        bestCode = c;
      } else if (d < secondDist) {
        secondDist = d;
      }
    }

    const d1 = Math.sqrt(bestDist);
    const d2 = Math.sqrt(secondDist);
    totalMargin += d2 > 1e-4 ? (d2 - d1) / d2 : 0;

    // Pack 3 bits MSB-first into packetBytes
    for (let b = 2; b >= 0; b--) {
      const bit = (bestCode >>> b) & 1;
      if (bit) {
        const byteIdx = bitPos >>> 3;
        const bitIdx = 7 - (bitPos & 7);
        packetBytes[byteIdx] |= (1 << bitIdx);
      }
      bitPos++;
    }
  }

  return {
    packetBytes,
    corners: outerCorners,
    gridSize,
    profile: PROFILE_BY_GRID.get(gridSize).id,
    centroids: rawCentroids.map(([r, g, b]) => [
      Math.max(0, Math.min(255, Math.round(r))),
      Math.max(0, Math.min(255, Math.round(g))),
      Math.max(0, Math.min(255, Math.round(b))),
    ]),
    confidence: totalMargin / layout.dataCells,
  };
}

/**
 * Full diagnostic detection returning decoded packet bytes plus geometry & calibration metadata.
 * Useful for live camera overlays and telemetry without coupling Layer 1 to visuals.
 * @param {ImageData} imageData
 * @param {object} [options]
 * @param {number} [options.maxDim=560] Downscale max dimension for fast fiducial search
 * @param {number} [options.gridSize] Optional hint to skip grid-size auto-detection
 * @returns {object|null}
 */
export function detectFrame(imageData, options = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  if (!imageData || !imageData.data || !imageData.width || !imageData.height) return null;

  const maxDim = options.maxDim ?? 560;
  const work = buildGrayAndBinary(imageData, maxDim);
  const candidates = findFinderCandidates(work);
  const quad = selectBestQuad(candidates, work);
  if (!quad) return null;

  const { width: srcW, height: srcH, data } = imageData;
  const fullPts = quad.corners.map((p) => ({
    x: (p.cx + 0.5) * work.sx,
    y: (p.cy + 0.5) * work.sy,
    approxOuterPx: p.size * (FINDER_SIZE / Math.sqrt(24)) * Math.max(work.sx, work.sy),
    isHollow: p.kind === 'hollow',
  }));
  const refinedCenters = fullPts.map((pt, i) => {
    const prev = fullPts[(i + 3) % 4];
    const next = fullPts[(i + 1) % 4];
    // For TL(0)/BR(2), next is along U/V; use horizontal-pair and vertical-pair edge vectors
    const dirU = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, next.x, next.y)
      : unitVec(pt.x, pt.y, prev.x, prev.y);
    const dirV = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, prev.x, prev.y)
      : unitVec(pt.x, pt.y, next.x, next.y);
    return refineFinderCenter(data, srcW, srcH, pt.x, pt.y, pt.approxOuterPx, pt.isHollow, dirU, dirV);
  });

  const Hunit = computeHomography(
    [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ],
    refinedCenters,
  );
  if (!Hunit) return null;

  const measuredFinderNorm = measureFinderWidthNorm(Hunit, data, srcW, srcH);
  const gridCandidates = inferGridSizeOrder(measuredFinderNorm, options.gridSize);

  for (let i = 0; i < gridCandidates.length; i++) {
    const decoded = decodeWithGridSize(Hunit, gridCandidates[i], imageData);
    if (decoded) {
      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      return { ...decoded, decodeMs: t1 - t0 };
    }
  }

  // Geometry was locked, even though calibration/color decode didn't succeed
  if (options.returnGeometryOnFail) {
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      packetBytes: null,
      corners: refinedCenters,
      gridSize: gridCandidates[0] ?? null,
      profile: null,
      centroids: null,
      confidence: 0,
      decodeMs: t1 - t0,
    };
  }
  return null;
}

/**
 * Clean pluggable Layer-2 decode interface.
 * @param {ImageData} imageData
 * @param {object} [options]
 * @returns {Uint8Array|null} Raw decoded packet bytes, or null if no valid frame found
 */
export function decodeFrame(imageData, options = {}) {
  const res = detectFrame(imageData, options);
  return res ? res.packetBytes : null;
}
