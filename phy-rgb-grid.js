/**
 * Layer 2A: Physical Layer — 8-Color (3-Channel RGB) Grid Modem (phy-rgb-grid.js)
 *
 * Implements the pluggable PHY interface strictly over Uint8Array packet bytes:
 *   - encodeFrame(packetBytes, canvas, options?)
 *   - decodeFrame(imageData, options?) -> Uint8Array | null
 *   - detectFrame(imageData, options?) -> { mode, packetBytes, corners, gridSize, centroids, decodeMs, confidence, profile, rsCorrectedBytes, rsCodewordsFixed, rsFailed } | null
 *
 * Pipeline:
 *   Send:    packetBytes -> RS encode (C codewords) -> round-robin interleave -> XOR whiten -> RGB cells (atomic putImageData)
 *   Receive: 3x3 center-patch avg -> BW gradient + 3x3 crosstalk unmix + YCbCr classify -> de-whiten -> de-interleave -> RS decode
 */

import {
  QUIET_ZONE_CELLS,
  FINDER_SIZE,
  computeHomography,
  projectPoint,
  sampleGrayBilinear,
  sampleRgbBilinear,
  drawFinderIntoPixels,
  findFiducialQuad,
  cornersWithinBounds,
} from './phy-fiducials.js';
import { rsEncode, rsDecode } from './rs-fec.js';

export { QUIET_ZONE_CELLS, FINDER_SIZE, computeHomography };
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

const IDEAL_BITS = PALETTE_RGB.map(([r, g, b]) => [r ? 1 : 0, g ? 1 : 0, b ? 1 : 0]);
const PALETTE_CSS = PALETTE_RGB.map(([r, g, b]) => `rgb(${r},${g},${b})`);

// Calibration strip order: K, R, G, B, C, M, Y, W
export const CALIBRATION_ORDER = [0, 4, 2, 1, 3, 5, 6, 7];

// Luminance-weighted YCbCr squared distance weights (reduces viewing-angle dimming flips)
const YCC_W_Y = 0.45;
const YCC_W_C = 1.45;

export const PROFILES = {
  safe: {
    id: 'safe',
    label: 'Safe',
    gridSize: 32,
    dataCells: 704,
    rawSize: 264,
    rsCodewords: 2,
    rsN: 132,
    rsK: 108,
    rsNsym: 24,
    packetSize: 216, // 2 * (132 - 24) post-RS usable bytes
    description: '32×32',
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    gridSize: 48,
    dataCells: 1920,
    rawSize: 720,
    rsCodewords: 3,
    rsN: 240,
    rsK: 208,
    rsNsym: 32,
    packetSize: 624, // 3 * (240 - 32) post-RS usable bytes
    description: '48×48',
  },
  dense: {
    id: 'dense',
    label: 'Dense',
    gridSize: 64,
    dataCells: 3648,
    rawSize: 1368,
    rsCodewords: 6,
    rsN: 228,
    rsK: 196,
    rsNsym: 32,
    packetSize: 1176, // 6 * (228 - 32) post-RS usable bytes
    description: '64×64',
  },
};

export const PHY_INFO = {
  id: 'rgb-grid',
  shortLabel: 'RGB Grid',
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

// --- Deterministic Data Whitening (eliminates solid-black zero-padded frames) ---

const whitenCache = new Map();

function getWhitenMask(length) {
  let mask = whitenCache.get(length);
  if (mask) return mask;
  mask = new Uint8Array(length);
  let state = 0x9e3779b9;
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state ^ (state >>> 15), 0x85ebca6b) + 0x6d2b79f5) >>> 0;
    mask[i] = (state >>> 16) & 0xff;
  }
  whitenCache.set(length, mask);
  return mask;
}

function xorWithMaskInPlace(bytes) {
  const mask = getWhitenMask(bytes.length);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] ^= mask[i];
  }
}

// --- Precomputed Cell Layouts & RS Scratch Buffers ---

const layoutCache = new Map();
const rsScratchCache = new Map();

function getRsScratch(spec) {
  let sc = rsScratchCache.get(spec.id);
  if (sc) return sc;
  sc = {
    cwIn: new Uint8Array(spec.rsN),
    cwOut: new Uint8Array(spec.rsN),
    wire: new Uint8Array(spec.rawSize),
    padded: new Uint8Array(spec.packetSize),
    symbols: new Uint8Array(spec.dataCells),
  };
  rsScratchCache.set(spec.id, sc);
  return sc;
}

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

/**
 * Returns post-RS usable packet byte capacity for the given profile.
 * Layer 1 (transport.js) stays completely unaware of raw RS parity bytes.
 */
export function getPacketSize(profile = 'balanced') {
  return getProfileSpec(profile).packetSize;
}

export function getRawPacketSize(profile = 'balanced') {
  return getProfileSpec(profile).rawSize;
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
  const calibCells = [];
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

  const spec = PROFILE_BY_GRID.get(gridSize);
  const layout = {
    gridSize,
    dataCells: dataCoords.length >>> 1,
    rawSize: ((dataCoords.length >>> 1) * 3) >>> 3,
    packetSize: spec.packetSize,
    dataCoords: new Uint8Array(dataCoords),
    calibCells,
  };
  layoutCache.set(gridSize, layout);
  return layout;
}

// --- Encoder (RS encode -> interleave -> whiten -> atomic ImageData render) ---

let encoderImageBuf = null;
let encoderBufSize = 0;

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

function fillCellPixels(pixels, stride, x0, y0, cellPx, rgb) {
  const r = rgb[0];
  const g = rgb[1];
  const b = rgb[2];
  for (let y = y0; y < y0 + cellPx; y++) {
    let off = (y * stride + x0) * 4;
    for (let x = 0; x < cellPx; x++) {
      pixels[off] = r;
      pixels[off + 1] = g;
      pixels[off + 2] = b;
      pixels[off + 3] = 255;
      off += 4;
    }
  }
}

function renderSymbolGrid(symbols, canvas, gridSize, preferredSize) {
  const layout = getLayout(gridSize);
  const ctx = canvas.getContext('2d', { alpha: false });
  const { cellPx, pixelSize, origin } = resolveCanvasSizing(canvas, gridSize, preferredSize);

  if (typeof ctx.putImageData === 'function' && typeof ctx.createImageData === 'function') {
    if (!encoderImageBuf || encoderBufSize !== pixelSize) {
      encoderImageBuf = ctx.createImageData(pixelSize, pixelSize);
      encoderBufSize = pixelSize;
    }
    const pixels = encoderImageBuf.data;
    pixels.fill(255); // solid white quiet zone + separators + white data cells

    const fOff = (gridSize - FINDER_SIZE) * cellPx;
    drawFinderIntoPixels(pixels, pixelSize, origin, origin, cellPx, false);
    drawFinderIntoPixels(pixels, pixelSize, origin + fOff, origin, cellPx, false);
    drawFinderIntoPixels(pixels, pixelSize, origin + fOff, origin + fOff, cellPx, true);
    drawFinderIntoPixels(pixels, pixelSize, origin, origin + fOff, cellPx, false);

    for (let i = 0; i < layout.calibCells.length; i++) {
      const c = layout.calibCells[i];
      if (c.code === 7) continue;
      fillCellPixels(pixels, pixelSize, origin + c.x * cellPx, origin + c.y * cellPx, cellPx, PALETTE_RGB[c.code]);
    }

    const coords = layout.dataCoords;
    for (let i = 0; i < layout.dataCells; i++) {
      const color = symbols[i] & 7;
      if (color === 7) continue;
      fillCellPixels(pixels, pixelSize, origin + coords[i * 2] * cellPx, origin + coords[i * 2 + 1] * cellPx, cellPx, PALETTE_RGB[color]);
    }

    ctx.putImageData(encoderImageBuf, 0, 0);
    return;
  }

  // Fallback for minimal mock Canvas2D environments
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = PALETTE_CSS[7];
  ctx.fillRect(0, 0, pixelSize, pixelSize);
  const fOff = (gridSize - FINDER_SIZE) * cellPx;
  const drawFinderRect = (x0, y0, hollow) => {
    ctx.fillStyle = PALETTE_CSS[0];
    ctx.fillRect(x0, y0, 7 * cellPx, 7 * cellPx);
    ctx.fillStyle = PALETTE_CSS[7];
    ctx.fillRect(x0 + cellPx, y0 + cellPx, 5 * cellPx, 5 * cellPx);
    if (!hollow) {
      ctx.fillStyle = PALETTE_CSS[0];
      ctx.fillRect(x0 + 2 * cellPx, y0 + 2 * cellPx, 3 * cellPx, 3 * cellPx);
    }
  };
  drawFinderRect(origin, origin, false);
  drawFinderRect(origin + fOff, origin, false);
  drawFinderRect(origin + fOff, origin + fOff, true);
  drawFinderRect(origin, origin + fOff, false);

  for (let i = 0; i < layout.calibCells.length; i++) {
    const c = layout.calibCells[i];
    ctx.fillStyle = PALETTE_CSS[c.code];
    ctx.fillRect(origin + c.x * cellPx, origin + c.y * cellPx, cellPx, cellPx);
  }
  const coords = layout.dataCoords;
  for (let i = 0; i < layout.dataCells; i++) {
    const color = symbols[i] & 7;
    if (color === 7) continue;
    ctx.fillStyle = PALETTE_CSS[color];
    ctx.fillRect(origin + coords[i * 2] * cellPx, origin + coords[i * 2 + 1] * cellPx, cellPx, cellPx);
  }
}

/**
 * Encodes raw packet bytes with shortened GF(256) RS-FEC, round-robin interleaving,
 * deterministic XOR whitening, and atomic 8-color RGB grid rendering.
 */
export function encodeFrame(packetBytes, canvas, options = {}) {
  if (!(packetBytes instanceof Uint8Array)) {
    throw new TypeError('encodeFrame expects packetBytes to be a Uint8Array');
  }
  const spec = chooseProfileForBytes(packetBytes.length, options.profile ?? options.gridSize);
  if (packetBytes.length > spec.packetSize) {
    throw new RangeError(
      `Packet length ${packetBytes.length} exceeds ${spec.id} post-RS capacity (${spec.packetSize} bytes)`,
    );
  }

  const layout = getLayout(spec.gridSize);
  const sc = getRsScratch(spec);
  const { padded, cwOut, wire, symbols } = sc;

  padded.fill(0);
  padded.set(packetBytes, 0);

  // RS encode each shortened codeword and round-robin interleave across the grid
  const { rsCodewords: C, rsN: n, rsK: k, rsNsym: nsym } = spec;
  for (let c = 0; c < C; c++) {
    rsEncode(padded.subarray(c * k, (c + 1) * k), nsym, cwOut);
    for (let i = 0; i < n; i++) {
      wire[i * C + c] = cwOut[i];
    }
  }

  // Whiten interleaved bytes so sparse/zero-padded packets maintain balanced luminance
  xorWithMaskInPlace(wire);

  let bitPos = 0;
  for (let i = 0; i < layout.dataCells; i++) {
    let val = 0;
    for (let b = 0; b < 3; b++) {
      const byteIdx = bitPos >>> 3;
      const bitIdx = 7 - (bitPos & 7);
      val = (val << 1) | ((wire[byteIdx] >>> bitIdx) & 1);
      bitPos++;
    }
    symbols[i] = val;
  }

  renderSymbolGrid(symbols, canvas, spec.gridSize, options.canvasSize);
  const totalCells = spec.gridSize + QUIET_ZONE_CELLS * 2;
  return {
    gridSize: spec.gridSize,
    packetSize: spec.packetSize,
    rawPacketSize: spec.rawSize,
    cellPx: Math.floor(canvas.width / totalCells),
    pixelSize: canvas.width,
  };
}

export function renderPreviewFrame(canvas, profile = 'balanced', canvasSize) {
  const spec = getProfileSpec(profile);
  const layout = getLayout(spec.gridSize);
  const symbols = new Uint8Array(layout.dataCells);
  const coords = layout.dataCoords;
  for (let i = 0; i < layout.dataCells; i++) {
    const x = coords[i * 2];
    const y = coords[i * 2 + 1];
    symbols[i] = (x * 3 + y * 5 + ((x ^ y) & 3)) & 7;
  }
  renderSymbolGrid(symbols, canvas, spec.gridSize, canvasSize);
}

// --- Auto Grid-Size Detection & Color Calibration ---

function measureFinderWidthNorm(Hunit, data, srcW, srcH) {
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
  return halfWidths[halfWidths.length >>> 1] * 2;
}

function inferGridSizeOrder(measuredFinderWidthNorm, requestedGridSize, gridSizeHint) {
  const sizes = [32, 48, 64];
  if (requestedGridSize && PROFILE_BY_GRID.has(requestedGridSize)) {
    return [requestedGridSize];
  }
  let order;
  if (measuredFinderWidthNorm == null || measuredFinderWidthNorm <= 0.05 || measuredFinderWidthNorm >= 0.45) {
    order = [48, 32, 64];
  } else {
    order = sizes
      .map((n) => ({ n, err: Math.abs(measuredFinderWidthNorm - FINDER_SIZE / (n - FINDER_SIZE)) }))
      .sort((a, b) => a.err - b.err)
      .filter((entry) => entry.err < 0.065)
      .map((entry) => entry.n);
  }
  if (gridSizeHint && PROFILE_BY_GRID.has(gridSizeHint)) {
    order = [gridSizeHint, ...order.filter((n) => n !== gridSizeHint)];
  }
  return order;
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
    r += rs[i]; g += gs[i]; b += bs[i]; count++;
  }
  return [r / count, g / count, b / count];
}

// Reused scratch buffers & sorting helper preserved for zero-churn sampling
const PATCH_3X3_OFFSETS = [
  [-0.2, -0.2], [0, -0.2], [0.2, -0.2],
  [-0.2, 0],    [0, 0],    [0.2, 0],
  [-0.2, 0.2],  [0, 0.2],  [0.2, 0.2],
];
const tmpRgb = [0, 0, 0];
const rsBuf = [0, 0, 0, 0, 0];
const gsBuf = [0, 0, 0, 0, 0];
const bsBuf = [0, 0, 0, 0, 0];

function sort5(arr) {
  for (let i = 1; i < 5; i++) {
    const v = arr[i];
    let j = i - 1;
    while (j >= 0 && arr[j] > v) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = v;
  }
}

// 3x3 center-patch average confined to the inner ~40-50% of each cell
function sampleCellPatchRgb(H, data, srcW, srcH, gx, gy, multiSample, out) {
  if (!multiSample) {
    const pt = projectPoint(H, gx + 0.5, gy + 0.5);
    if (!pt) return false;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, out);
    return true;
  }
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  const cx = gx + 0.5;
  const cy = gy + 0.5;
  for (let i = 0; i < 9; i++) {
    const pt = projectPoint(H, cx + PATCH_3X3_OFFSETS[i][0], cy + PATCH_3X3_OFFSETS[i][1]);
    if (!pt) return false;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, tmpRgb);
    rSum += tmpRgb[0];
    gSum += tmpRgb[1];
    bSum += tmpRgb[2];
  }
  const inv = 1 / 9;
  out[0] = rSum * inv;
  out[1] = gSum * inv;
  out[2] = bSum * inv;
  return true;
}

// Preserved median cross helper using sort5 scratch buffers (kept for diagnostic/contract parity)
export function sampleCellMedianRgb(H, data, srcW, srcH, gx, gy, multiSample, out) {
  if (!multiSample) return sampleCellPatchRgb(H, data, srcW, srcH, gx, gy, false, out);
  const cross = [[0, 0], [0.14, 0], [-0.14, 0], [0, 0.14], [0, -0.14]];
  for (let i = 0; i < 5; i++) {
    const pt = projectPoint(H, gx + 0.5 + cross[i][0], gy + 0.5 + cross[i][1]);
    if (!pt) return false;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, tmpRgb);
    rsBuf[i] = tmpRgb[0];
    gsBuf[i] = tmpRgb[1];
    bsBuf[i] = tmpRgb[2];
  }
  sort5(rsBuf);
  sort5(gsBuf);
  sort5(bsBuf);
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

function invert3x3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-5) return null;
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

// Least-squares 3x3 RGB crosstalk unmixing matrix across all 8 measured calibration swatches
function fitUnmixMatrix(normCentroids) {
  const k = normCentroids[0];
  const BBT = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const YBT = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let code = 0; code < 8; code++) {
    const b = IDEAL_BITS[code];
    const y0 = normCentroids[code][0] - k[0];
    const y1 = normCentroids[code][1] - k[1];
    const y2 = normCentroids[code][2] - k[2];
    for (let r = 0; r < 3; r++) {
      const yv = r === 0 ? y0 : (r === 1 ? y1 : y2);
      for (let c = 0; c < 3; c++) {
        BBT[r * 3 + c] += b[r] * b[c];
        YBT[r * 3 + c] += yv * b[c];
      }
    }
  }
  const BBTinv = invert3x3(BBT);
  if (!BBTinv) return null;
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      M[r * 3 + c] = YBT[r * 3] * BBTinv[c] + YBT[r * 3 + 1] * BBTinv[3 + c] + YBT[r * 3 + 2] * BBTinv[6 + c];
    }
  }
  return invert3x3(M);
}

function toYCbCr(r, g, b, out) {
  out[0] = 0.299 * r + 0.587 * g + 0.114 * b;
  out[1] = -0.168736 * r - 0.331264 * g + 0.5 * b;
  out[2] = 0.5 * r - 0.418688 * g - 0.081312 * b;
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
    if (Math.sqrt(rgbDistSq(wByEdge[edge], fallbackW)) > 70) wByEdge[edge] = fallbackW;
    if (Math.sqrt(rgbDistSq(kByEdge[edge], fallbackK)) > 70) kByEdge[edge] = fallbackK;
  }

  return function getBW(u, v, kOut, wOut) {
    const eps = 0.08;
    const wt = 1 / (v + eps);
    const wb = 1 / (1 - v + eps);
    const wl = 1 / (u + eps);
    const wr = 1 / (1 - u + eps);
    const wSum = wt + wb + wl + wr;
    for (let ch = 0; ch < 3; ch++) {
      kOut[ch] = (kByEdge.top[ch] * wt + kByEdge.bottom[ch] * wb + kByEdge.left[ch] * wl + kByEdge.right[ch] * wr) / wSum;
      wOut[ch] = (wByEdge.top[ch] * wt + wByEdge.bottom[ch] * wb + wByEdge.left[ch] * wl + wByEdge.right[ch] * wr) / wSum;
    }
  };
}

function decodeWithGridSize(Hunit, gridSize, imageData) {
  const { width: srcW, height: srcH, data } = imageData;
  const spec = PROFILE_BY_GRID.get(gridSize);
  const layout = getLayout(gridSize);

  const span = gridSize - FINDER_SIZE;
  const halfF = FINDER_SIZE * 0.5;
  const outerCorners = [
    { x: -halfF / span, y: -halfF / span },
    { x: (gridSize - halfF) / span, y: -halfF / span },
    { x: (gridSize - halfF) / span, y: (gridSize - halfF) / span },
    { x: -halfF / span, y: (gridSize - halfF) / span },
  ].map((p) => projectPoint(Hunit, p.x, p.y));

  if (outerCorners.some((p) => !p) || !cornersWithinBounds(outerCorners, srcW, srcH, 0.08)) {
    return null;
  }

  const H = computeHomography(
    [{ x: 0, y: 0 }, { x: gridSize, y: 0 }, { x: gridSize, y: gridSize }, { x: 0, y: gridSize }],
    outerCorners,
  );
  if (!H) return null;

  const approxSpanPx = Math.hypot(outerCorners[1].x - outerCorners[0].x, outerCorners[1].y - outerCorners[0].y);
  const multiSample = (approxSpanPx / gridSize) >= 2.5;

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
    if (!sampleCellPatchRgb(H, data, srcW, srcH, c.x, c.y, multiSample, rgb)) return null;
    colorSamples[c.code].push(rgb);
    calibRecords.push({ x: c.x, y: c.y, code: c.code, rgb });
    if (c.code === 0) edgeSamples[c.edge].k.push(rgb);
    if (c.code === 7) edgeSamples[c.edge].w.push(rgb);
  }

  const rawCentroids = colorSamples.map((list) => trimmedMeanRgb(list));
  if (Math.sqrt(rgbDistSq(rawCentroids[7], rawCentroids[0])) < 42) return null;

  for (let i = 0; i < 8; i++) {
    for (let j = i + 1; j < 8; j++) {
      if (Math.sqrt(rgbDistSq(rawCentroids[i], rawCentroids[j])) < 18) return null;
    }
  }

  const getBW = estimateLocalBW(edgeSamples, rawCentroids[0], rawCentroids[7]);
  const normSamples = [[], [], [], [], [], [], [], []];
  const kLocal = [0, 0, 0];
  const wLocal = [0, 0, 0];

  for (let i = 0; i < calibRecords.length; i++) {
    const rec = calibRecords[i];
    getBW((rec.x + 0.5) / gridSize, (rec.y + 0.5) / gridSize, kLocal, wLocal);
    normSamples[rec.code].push([
      (rec.rgb[0] - kLocal[0]) / Math.max(15, wLocal[0] - kLocal[0]),
      (rec.rgb[1] - kLocal[1]) / Math.max(15, wLocal[1] - kLocal[1]),
      (rec.rgb[2] - kLocal[2]) / Math.max(15, wLocal[2] - kLocal[2]),
    ]);
  }
  const normCentroids = normSamples.map((list) => trimmedMeanRgb(list));

  const cR = normCentroids[4];
  const cG = normCentroids[2];
  const cB = normCentroids[1];
  if (!(cR[0] > cR[1] + 0.14 && cR[0] > cR[2] + 0.14)) return null;
  if (!(cG[1] > cG[0] + 0.14 && cG[1] > cG[2] + 0.14)) return null;
  if (!(cB[2] > cB[0] + 0.14 && cB[2] > cB[1] + 0.14)) return null;

  // Build 3x3 least-squares crosstalk unmixing matrix + YCbCr centroid table
  const unmix = fitUnmixMatrix(normCentroids);
  const kNorm = normCentroids[0];
  const yccCentroids = new Array(8);
  for (let c = 0; c < 8; c++) {
    const nc = normCentroids[c];
    const ur = unmix
      ? unmix[0] * (nc[0] - kNorm[0]) + unmix[1] * (nc[1] - kNorm[1]) + unmix[2] * (nc[2] - kNorm[2])
      : nc[0];
    const ug = unmix
      ? unmix[3] * (nc[0] - kNorm[0]) + unmix[4] * (nc[1] - kNorm[1]) + unmix[5] * (nc[2] - kNorm[2])
      : nc[1];
    const ub = unmix
      ? unmix[6] * (nc[0] - kNorm[0]) + unmix[7] * (nc[1] - kNorm[1]) + unmix[8] * (nc[2] - kNorm[2])
      : nc[2];
    const ycc = [0, 0, 0];
    toYCbCr(ur, ug, ub, ycc);
    yccCentroids[c] = ycc;
  }

  const sc = getRsScratch(spec);
  const { wire, cwIn } = sc;
  wire.fill(0);

  const coords = layout.dataCoords;
  const rgb = [0, 0, 0];
  const ycc = [0, 0, 0];
  let bitPos = 0;
  let totalMargin = 0;

  for (let i = 0; i < layout.dataCells; i++) {
    const gx = coords[i * 2];
    const gy = coords[i * 2 + 1];
    if (!sampleCellPatchRgb(H, data, srcW, srcH, gx, gy, multiSample, rgb)) return null;

    getBW((gx + 0.5) / gridSize, (gy + 0.5) / gridSize, kLocal, wLocal);
    const nr = (rgb[0] - kLocal[0]) / Math.max(15, wLocal[0] - kLocal[0]);
    const ng = (rgb[1] - kLocal[1]) / Math.max(15, wLocal[1] - kLocal[1]);
    const nb = (rgb[2] - kLocal[2]) / Math.max(15, wLocal[2] - kLocal[2]);

    let ur; let ug; let ub;
    if (unmix) {
      const dr = nr - kNorm[0];
      const dg = ng - kNorm[1];
      const db = nb - kNorm[2];
      ur = unmix[0] * dr + unmix[1] * dg + unmix[2] * db;
      ug = unmix[3] * dr + unmix[4] * dg + unmix[5] * db;
      ub = unmix[6] * dr + unmix[7] * dg + unmix[8] * db;
    } else {
      ur = nr;
      ug = ng;
      ub = nb;
    }

    toYCbCr(ur, ug, ub, ycc);

    let bestCode = 0;
    let bestDist = Infinity;
    let secondDist = Infinity;
    for (let c = 0; c < 8; c++) {
      const cent = yccCentroids[c];
      const dy = ycc[0] - cent[0];
      const dcb = ycc[1] - cent[1];
      const dcr = ycc[2] - cent[2];
      const d = YCC_W_Y * dy * dy + YCC_W_C * (dcb * dcb + dcr * dcr);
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

    for (let b = 2; b >= 0; b--) {
      if ((bestCode >>> b) & 1) {
        wire[bitPos >>> 3] |= (1 << (7 - (bitPos & 7)));
      }
      bitPos++;
    }
  }

  // Undo deterministic whitening mask
  xorWithMaskInPlace(wire);

  // De-interleave & RS decode all shortened codewords
  const { rsCodewords: C, rsN: n, rsK: k, rsNsym: nsym, packetSize } = spec;
  const packetBytes = new Uint8Array(packetSize);
  let rsCorrectedBytes = 0;
  let rsCodewordsFixed = 0;
  let rsFailed = false;

  for (let c = 0; c < C; c++) {
    for (let i = 0; i < n; i++) {
      cwIn[i] = wire[i * C + c];
    }
    const res = rsDecode(cwIn, nsym, packetBytes, c * k);
    if (!res.ok) {
      rsFailed = true;
      break;
    }
    if (res.correctedBytes > 0) {
      rsCorrectedBytes += res.correctedBytes;
      rsCodewordsFixed++;
    }
  }

  const centroids = rawCentroids.map(([r, g, b]) => [
    Math.max(0, Math.min(255, Math.round(r))),
    Math.max(0, Math.min(255, Math.round(g))),
    Math.max(0, Math.min(255, Math.round(b))),
  ]);

  return {
    mode: 'rgb-grid',
    packetBytes: rsFailed ? null : packetBytes,
    corners: outerCorners,
    gridSize,
    profile: spec.id,
    centroids,
    confidence: totalMargin / layout.dataCells,
    rsCorrectedBytes,
    rsCodewordsFixed,
    rsFailed,
  };
}

export function detectFrame(imageData, options = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const quad = options.preDetectedQuad ?? findFiducialQuad(imageData, {
    expectedMode: 'rgb-grid',
    maxDim: options.maxDim ?? 560,
  });
  if (!quad || quad.mode !== 'rgb-grid') return null;

  const { width: srcW, height: srcH, data } = imageData;
  const measuredFinderNorm = measureFinderWidthNorm(quad.Hunit, data, srcW, srcH);
  const gridCandidates = inferGridSizeOrder(measuredFinderNorm, options.gridSize, options.gridSizeHint);

  let lastRsFail = null;
  for (let i = 0; i < gridCandidates.length; i++) {
    const decoded = decodeWithGridSize(quad.Hunit, gridCandidates[i], imageData);
    if (decoded) {
      if (!decoded.rsFailed) {
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ...decoded, decodeMs: t1 - t0 };
      }
      lastRsFail = decoded;
    }
  }

  if (options.returnGeometryOnFail && !quad.hasPredicted && cornersWithinBounds(quad.refinedCenters, srcW, srcH, 0.01)) {
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (lastRsFail) {
      return {
        ...lastRsFail,
        packetBytes: null,
        gridSize: options.gridSizeHint ?? lastRsFail.gridSize,
        decodeMs: t1 - t0,
      };
    }
    return {
      mode: 'rgb-grid',
      packetBytes: null,
      corners: quad.refinedCenters,
      gridSize: options.gridSizeHint ?? gridCandidates[0] ?? null,
      profile: null,
      centroids: null,
      confidence: 0,
      rsCorrectedBytes: 0,
      rsCodewordsFixed: 0,
      rsFailed: false,
      decodeMs: t1 - t0,
    };
  }
  return null;
}

export function decodeFrame(imageData, options = {}) {
  const res = detectFrame(imageData, options);
  return res ? res.packetBytes : null;
}
