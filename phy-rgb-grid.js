/**
 * Layer 2A: Physical Layer — 8-Color (3-Channel RGB) Grid Modem (phy-rgb-grid.js)
 *
 * Implements the pluggable PHY interface strictly over Uint8Array packet bytes:
 *   - encodeFrame(packetBytes, canvas, options?)
 *   - decodeFrame(imageData, options?) -> Uint8Array | null
 *   - detectFrame(imageData, options?) -> { mode, status, torn, duplicate, frameSeq, packetBytes, corners, cols, rows, gridSize, centroids, decodeMs, confidence, profile, rsCorrectedBytes, rsCodewordsFixed, rsFailed, fastPath } | null
 *
 * Pipeline:
 *   Send:    packetBytes -> RS encode (C codewords) -> round-robin interleave -> XOR whiten -> RGB cells + 2-bit dual-edge B/W tear-clock (atomic putImageData)
 *   Receive: border calibration -> tear-clock / dup early reject -> 3x3 center-patch avg -> BW gradient + 3x3 crosstalk unmix + YCbCr classify -> de-whiten -> de-interleave -> RS decode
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

// Auto-incremented mod-4 frame clock emitted in top and bottom borders outside RS/whitening
let txFrameSeq = 0;

export const PROFILES = {
  safe: {
    id: 'safe',
    label: 'Safe',
    cols: 32,
    rows: 32,
    gridSize: 32,
    dataCells: 704,
    rawSize: 264,
    rsWireSize: 264,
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
    cols: 48,
    rows: 48,
    gridSize: 48,
    dataCells: 1920,
    rawSize: 720,
    rsWireSize: 720,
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
    cols: 64,
    rows: 64,
    gridSize: 64,
    dataCells: 3648,
    rawSize: 1368,
    rsWireSize: 1368,
    rsCodewords: 6,
    rsN: 228,
    rsK: 196,
    rsNsym: 32,
    packetSize: 1176, // 6 * (228 - 32) post-RS usable bytes
    description: '64×64',
  },
  'tall-balanced': {
    id: 'tall-balanced',
    label: 'Tall Balanced',
    cols: 48,
    rows: 80,
    gridSize: 48,
    dataCells: 3392,
    rawSize: 1272,
    rsWireSize: 1272,
    rsCodewords: 6,
    rsN: 212,
    rsK: 180,
    rsNsym: 32,
    packetSize: 1080, // 6 * (212 - 32) post-RS usable bytes
    description: '48×80',
  },
  'tall-dense': {
    id: 'tall-dense',
    label: 'Tall Dense',
    cols: 64,
    rows: 104,
    gridSize: 64,
    dataCells: 6128,
    rawSize: 2298,
    rsWireSize: 2290, // 10 * 229 uniform codewords; 8 trailing raw bytes left zeroed
    rsCodewords: 10,
    rsN: 229,
    rsK: 197,
    rsNsym: 32,
    packetSize: 1970, // 10 * (229 - 32) post-RS usable bytes
    description: '64×104',
  },
};

const ALL_PROFILES = [
  PROFILES.safe,
  PROFILES.balanced,
  PROFILES.dense,
  PROFILES['tall-balanced'],
  PROFILES['tall-dense'],
];

export const PHY_INFO = {
  id: 'rgb-grid',
  shortLabel: 'RGB Grid',
  name: '8-Color RGB Grid',
  bitsPerCell: 3,
  profiles: PROFILES,
  defaultProfile: 'balanced',
};

const PROFILE_BY_DIM = new Map(ALL_PROFILES.map((p) => [`${p.cols}x${p.rows}`, p]));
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
  if (typeof profileOrSize === 'string') {
    if (PROFILES[profileOrSize]) return PROFILES[profileOrSize];
    if (PROFILE_BY_DIM.has(profileOrSize)) return PROFILE_BY_DIM.get(profileOrSize);
  }
  if (typeof profileOrSize === 'number' && PROFILE_BY_GRID.has(profileOrSize)) {
    return PROFILE_BY_GRID.get(profileOrSize);
  }
  if (typeof profileOrSize === 'object') {
    if (profileOrSize.id && PROFILES[profileOrSize.id]) return PROFILES[profileOrSize.id];
    if (profileOrSize.cols && profileOrSize.rows) {
      const key = `${profileOrSize.cols}x${profileOrSize.rows}`;
      if (PROFILE_BY_DIM.has(key)) return PROFILE_BY_DIM.get(key);
    }
    if (profileOrSize.gridSize && PROFILE_BY_GRID.has(profileOrSize.gridSize)) {
      return PROFILE_BY_GRID.get(profileOrSize.gridSize);
    }
  }
  return PROFILES.balanced;
}

function tryResolveProfileSpec(hint) {
  if (!hint) return null;
  if (typeof hint === 'string') {
    if (PROFILES[hint]) return PROFILES[hint];
    if (PROFILE_BY_DIM.has(hint)) return PROFILE_BY_DIM.get(hint);
    return null;
  }
  if (typeof hint === 'number') return PROFILE_BY_GRID.get(hint) || null;
  if (typeof hint === 'object') {
    if (hint.id && PROFILES[hint.id]) return PROFILES[hint.id];
    if (hint.cols && hint.rows) return PROFILE_BY_DIM.get(`${hint.cols}x${hint.rows}`) || null;
    if (hint.gridSize) return PROFILE_BY_GRID.get(hint.gridSize) || null;
  }
  return null;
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

function isCornerZone(x, y, cols, rows) {
  return (
    (x < CORNER_RESERVE && y < CORNER_RESERVE) ||
    (x >= cols - CORNER_RESERVE && y < CORNER_RESERVE) ||
    (x < CORNER_RESERVE && y >= rows - CORNER_RESERVE) ||
    (x >= cols - CORNER_RESERVE && y >= rows - CORNER_RESERVE)
  );
}

function getLayout(colsOrSpec, maybeRows) {
  const cols = typeof colsOrSpec === 'object' ? colsOrSpec.cols : colsOrSpec;
  const rows = typeof colsOrSpec === 'object' ? colsOrSpec.rows : (maybeRows ?? colsOrSpec);
  const key = `${cols}x${rows}`;
  const cached = layoutCache.get(key);
  if (cached) return cached;

  const dataCoords = [];
  const calibCells = [];
  const spanStart = CORNER_RESERVE;
  const spanEndX = cols - CORNER_RESERVE - 1;
  const spanEndY = rows - CORNER_RESERVE - 1;

  // Center 2-bit B/W tear-clock in top (y=0) and bottom (y=rows-1) borders, well clear of corner finders
  const clockX0 = (cols >>> 1) - 1;
  const clockX1 = cols >>> 1;
  const clockCellsTop = [
    { x: clockX0, y: 0, bit: 1 },
    { x: clockX1, y: 0, bit: 0 },
  ];
  const clockCellsBottom = [
    { x: clockX0, y: rows - 1, bit: 1 },
    { x: clockX1, y: rows - 1, bit: 0 },
  ];

  // Use swatch width 1 on 32-col top/bottom (14 calib cells) so both K and W remain present on every border
  const availTopBot = (cols - CORNER_RESERVE * 2) - 2;
  const topBotSwatchWidth = availTopBot >= 16 ? CALIB_SWATCH_WIDTH : 1;
  const calibAtTB = (idx) => CALIBRATION_ORDER[Math.floor(idx / topBotSwatchWidth) % CALIBRATION_ORDER.length];
  const calibAtLR = (idx) => CALIBRATION_ORDER[Math.floor(idx / CALIB_SWATCH_WIDTH) % CALIBRATION_ORDER.length];

  let tbIdx = 0;
  for (let x = spanStart; x <= spanEndX; x++) {
    if (x === clockX0 || x === clockX1) continue;
    const code = calibAtTB(tbIdx++);
    calibCells.push({ x, y: 0, code, edge: 'top' });
    calibCells.push({ x, y: rows - 1, code, edge: 'bottom' });
  }
  for (let y = spanStart; y <= spanEndY; y++) {
    const code = calibAtLR(y - spanStart);
    calibCells.push({ x: 0, y, code, edge: 'left' });
    calibCells.push({ x: cols - 1, y, code, edge: 'right' });
  }

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      if (isCornerZone(x, y, cols, rows)) continue;
      if (y === 0 || y === rows - 1 || x === 0 || x === cols - 1) continue;
      dataCoords.push(x, y);
    }
  }

  const spec = PROFILE_BY_DIM.get(key);
  const layout = {
    cols,
    rows,
    gridSize: cols,
    dataCells: dataCoords.length >>> 1,
    rawSize: ((dataCoords.length >>> 1) * 3) >>> 3,
    packetSize: spec.packetSize,
    dataCoords: new Uint8Array(dataCoords),
    calibCells,
    clockCellsTop,
    clockCellsBottom,
  };
  layoutCache.set(key, layout);
  return layout;
}

// --- Encoder (RS encode -> interleave -> whiten -> tear-clock -> atomic ImageData render) ---

let encoderImageBuf = null;
let encoderBufW = 0;
let encoderBufH = 0;

function chooseProfileForBytes(byteLength, requested) {
  if (requested) return getProfileSpec(requested);
  if (byteLength <= PROFILES.safe.packetSize) return PROFILES.safe;
  if (byteLength <= PROFILES.balanced.packetSize) return PROFILES.balanced;
  return PROFILES.dense;
}

function resolveCanvasSizing(canvas, cols, rows, preferredSize) {
  const totalCols = cols + QUIET_ZONE_CELLS * 2;
  const totalRows = rows + QUIET_ZONE_CELLS * 2;
  const maxTotal = Math.max(totalCols, totalRows);
  const defaultTarget = rows > cols ? 770 : 648;
  const target = preferredSize || defaultTarget;
  const cellPx = Math.max(2, Math.floor(target / maxTotal));
  const pixelWidth = cellPx * totalCols;
  const pixelHeight = cellPx * totalRows;
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  return { cellPx, pixelWidth, pixelHeight, origin: QUIET_ZONE_CELLS * cellPx };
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

function renderSymbolGrid(symbols, canvas, spec, preferredSize, frameSeq = 0) {
  const { cols, rows } = spec;
  const layout = getLayout(cols, rows);
  const ctx = canvas.getContext('2d', { alpha: false });
  const { cellPx, pixelWidth, pixelHeight, origin } = resolveCanvasSizing(canvas, cols, rows, preferredSize);
  const seq = frameSeq & 3;
  const bit1Color = (seq & 2) ? 7 : 0; // MSB
  const bit0Color = (seq & 1) ? 7 : 0; // LSB

  if (typeof ctx.putImageData === 'function' && typeof ctx.createImageData === 'function') {
    if (!encoderImageBuf || encoderBufW !== pixelWidth || encoderBufH !== pixelHeight) {
      encoderImageBuf = ctx.createImageData(pixelWidth, pixelHeight);
      encoderBufW = pixelWidth;
      encoderBufH = pixelHeight;
    }
    const pixels = encoderImageBuf.data;
    pixels.fill(255); // solid white quiet zone + separators + white data cells

    const fOffX = (cols - FINDER_SIZE) * cellPx;
    const fOffY = (rows - FINDER_SIZE) * cellPx;
    drawFinderIntoPixels(pixels, pixelWidth, origin, origin, cellPx, false);
    drawFinderIntoPixels(pixels, pixelWidth, origin + fOffX, origin, cellPx, false);
    drawFinderIntoPixels(pixels, pixelWidth, origin + fOffX, origin + fOffY, cellPx, true);
    drawFinderIntoPixels(pixels, pixelWidth, origin, origin + fOffY, cellPx, false);

    for (let i = 0; i < layout.calibCells.length; i++) {
      const c = layout.calibCells[i];
      if (c.code === 7) continue;
      fillCellPixels(pixels, pixelWidth, origin + c.x * cellPx, origin + c.y * cellPx, cellPx, PALETTE_RGB[c.code]);
    }

    // Dual-edge 2-bit B/W tear-clock (top & bottom borders, outside RS & whitening)
    const drawClock = (cells) => {
      for (let i = 0; i < 2; i++) {
        const cc = cells[i];
        const code = cc.bit === 1 ? bit1Color : bit0Color;
        if (code === 7) continue;
        fillCellPixels(pixels, pixelWidth, origin + cc.x * cellPx, origin + cc.y * cellPx, cellPx, PALETTE_RGB[code]);
      }
    };
    drawClock(layout.clockCellsTop);
    drawClock(layout.clockCellsBottom);

    const coords = layout.dataCoords;
    for (let i = 0; i < layout.dataCells; i++) {
      const color = symbols[i] & 7;
      if (color === 7) continue;
      fillCellPixels(pixels, pixelWidth, origin + coords[i * 2] * cellPx, origin + coords[i * 2 + 1] * cellPx, cellPx, PALETTE_RGB[color]);
    }

    ctx.putImageData(encoderImageBuf, 0, 0);
    return;
  }

  // Fallback for minimal mock Canvas2D environments
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = PALETTE_CSS[7];
  ctx.fillRect(0, 0, pixelWidth, pixelHeight);
  const fOffX = (cols - FINDER_SIZE) * cellPx;
  const fOffY = (rows - FINDER_SIZE) * cellPx;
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
  drawFinderRect(origin + fOffX, origin, false);
  drawFinderRect(origin + fOffX, origin + fOffY, true);
  drawFinderRect(origin, origin + fOffY, false);

  for (let i = 0; i < layout.calibCells.length; i++) {
    const c = layout.calibCells[i];
    ctx.fillStyle = PALETTE_CSS[c.code];
    ctx.fillRect(origin + c.x * cellPx, origin + c.y * cellPx, cellPx, cellPx);
  }
  const drawClockFallback = (cells) => {
    for (let i = 0; i < 2; i++) {
      const cc = cells[i];
      const code = cc.bit === 1 ? bit1Color : bit0Color;
      ctx.fillStyle = PALETTE_CSS[code];
      ctx.fillRect(origin + cc.x * cellPx, origin + cc.y * cellPx, cellPx, cellPx);
    }
  };
  drawClockFallback(layout.clockCellsTop);
  drawClockFallback(layout.clockCellsBottom);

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
 * deterministic XOR whitening, dual-edge 2-bit B/W tear-clock, and atomic 8-color rendering.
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

  const layout = getLayout(spec);
  const sc = getRsScratch(spec);
  const { padded, cwOut, wire, symbols } = sc;

  padded.fill(0);
  padded.set(packetBytes, 0);
  wire.fill(0);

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

  const frameSeq = options.frameSeq != null ? (options.frameSeq & 3) : (txFrameSeq & 3);
  if (options.frameSeq == null) {
    txFrameSeq = (txFrameSeq + 1) & 3;
  }

  renderSymbolGrid(symbols, canvas, spec, options.canvasSize, frameSeq);
  const totalCols = spec.cols + QUIET_ZONE_CELLS * 2;
  return {
    profile: spec.id,
    cols: spec.cols,
    rows: spec.rows,
    gridSize: spec.cols,
    packetSize: spec.packetSize,
    rawPacketSize: spec.rawSize,
    frameSeq,
    cellPx: Math.floor(canvas.width / totalCols),
    pixelWidth: canvas.width,
    pixelHeight: canvas.height,
    pixelSize: Math.max(canvas.width, canvas.height),
  };
}

export function renderPreviewFrame(canvas, profile = 'balanced', canvasSize) {
  const spec = getProfileSpec(profile);
  const layout = getLayout(spec);
  const symbols = new Uint8Array(layout.dataCells);
  const coords = layout.dataCoords;
  for (let i = 0; i < layout.dataCells; i++) {
    const x = coords[i * 2];
    const y = coords[i * 2 + 1];
    symbols[i] = (x * 3 + y * 5 + ((x ^ y) & 3)) & 7;
  }
  renderSymbolGrid(symbols, canvas, spec, canvasSize, 0);
}

// --- Auto Profile Detection (2D perspective-invariant U/V finder ratios) & Color Calibration ---

function measureAxisHalfWidth(ray, Hunit, data, srcW, srcH) {
  const { ox, oy, dx, dy } = ray;
  let minLum = 255;
  let maxLum = 0;
  const step = 0.0015;
  const samples = [];
  for (let t = 0; t <= 0.24; t += step) {
    const pt = projectPoint(Hunit, ox + dx * t, oy + dy * t);
    if (!pt) continue;
    const lum = sampleGrayBilinear(data, srcW, srcH, pt.x, pt.y);
    samples.push({ t, lum });
    if (lum < minLum) minLum = lum;
    if (lum > maxLum) maxLum = lum;
  }
  if (maxLum - minLum < 30 || samples.length < 24) return null;
  const thresh = (minLum + maxLum) * 0.5;

  let sawCavity = false;
  let darkStart = null;
  let darkEnd = null;
  for (let i = 1; i < samples.length; i++) {
    const { t, lum } = samples[i];
    const prev = samples[i - 1];
    if (!sawCavity) {
      if (lum >= thresh && t >= 0.005) sawCavity = true;
    } else if (darkStart === null) {
      if (lum < thresh) darkStart = t;
    } else if (lum >= thresh) {
      const denom = lum - prev.lum;
      darkEnd = Math.abs(denom) > 1e-4
        ? prev.t + (t - prev.t) * ((thresh - prev.lum) / denom)
        : t;
      break;
    }
  }
  if (darkStart !== null && darkEnd !== null && darkEnd > darkStart) {
    return darkEnd;
  }
  return null;
}

function measureFinderWidthsNorm(Hunit, data, srcW, srcH) {
  const uRays = [
    { ox: 0, oy: 0, dx: 1, dy: 0 },
    { ox: 1, oy: 0, dx: -1, dy: 0 },
    { ox: 1, oy: 1, dx: -1, dy: 0 },
    { ox: 0, oy: 1, dx: 1, dy: 0 },
  ];
  const vRays = [
    { ox: 0, oy: 0, dx: 0, dy: 1 },
    { ox: 1, oy: 0, dx: 0, dy: 1 },
    { ox: 1, oy: 1, dx: 0, dy: -1 },
    { ox: 0, oy: 1, dx: 0, dy: -1 },
  ];

  const uHalf = [];
  const vHalf = [];
  for (let i = 0; i < 4; i++) {
    const u = measureAxisHalfWidth(uRays[i], Hunit, data, srcW, srcH);
    if (u !== null) uHalf.push(u);
    const v = measureAxisHalfWidth(vRays[i], Hunit, data, srcW, srcH);
    if (v !== null) vHalf.push(v);
  }

  const median2 = (arr) => {
    if (arr.length < 2) return null;
    arr.sort((a, b) => a - b);
    return arr[arr.length >>> 1] * 2;
  };
  return {
    wNormU: median2(uHalf),
    wNormV: median2(vHalf),
  };
}

function inferProfileOrder(widths, requestedProfile, gridSizeHint) {
  const explicit = tryResolveProfileSpec(requestedProfile);
  if (explicit) return [explicit];

  const { wNormU, wNormV } = widths;
  const uValid = wNormU != null && wNormU > 0.04 && wNormU < 0.45;
  const vValid = wNormV != null && wNormV > 0.04 && wNormV < 0.45;

  let order;
  if (!uValid && !vValid) {
    order = [PROFILES.balanced, PROFILES.safe, PROFILES.dense, PROFILES['tall-balanced'], PROFILES['tall-dense']];
  } else {
    order = ALL_PROFILES
      .map((spec) => {
        const tu = FINDER_SIZE / (spec.cols - FINDER_SIZE);
        const tv = FINDER_SIZE / (spec.rows - FINDER_SIZE);
        const err = (uValid && vValid)
          ? Math.hypot(wNormU - tu, wNormV - tv)
          : Math.abs((uValid ? wNormU - tu : wNormV - tv));
        return { spec, err };
      })
      .sort((a, b) => a.err - b.err)
      .filter((entry) => entry.err < 0.085)
      .map((entry) => entry.spec);
  }

  const hintSpec = tryResolveProfileSpec(gridSizeHint);
  if (hintSpec) {
    order = [hintSpec, ...order.filter((p) => p.id !== hintSpec.id)];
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

function rgbLum(rgb) {
  return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
}

function readEdgeClockSeq(clockCells, edgeKW, globalK, globalW, H, data, srcW, srcH, multiSample) {
  const kLumLocal = edgeKW.k.length > 0 ? rgbLum(trimmedMeanRgb(edgeKW.k)) : rgbLum(globalK);
  const wLumLocal = edgeKW.w.length > 0 ? rgbLum(trimmedMeanRgb(edgeKW.w)) : rgbLum(globalW);
  const useLocal = (wLumLocal - kLumLocal) >= 25;
  const thresh = useLocal
    ? (kLumLocal + wLumLocal) * 0.5
    : (rgbLum(globalK) + rgbLum(globalW)) * 0.5;

  const rgb = [0, 0, 0];
  let seq = 0;
  for (let i = 0; i < 2; i++) {
    const cc = clockCells[i];
    if (!sampleCellPatchRgb(H, data, srcW, srcH, cc.x, cc.y, multiSample, rgb)) return null;
    if (rgbLum(rgb) >= thresh) seq |= (1 << cc.bit);
  }
  return seq;
}

function decodeWithProfile(Hunit, spec, imageData, options = {}) {
  const { width: srcW, height: srcH, data } = imageData;
  const { cols, rows } = spec;
  const layout = getLayout(spec);

  const spanX = cols - FINDER_SIZE;
  const spanY = rows - FINDER_SIZE;
  const halfF = FINDER_SIZE * 0.5;
  const outerCorners = [
    { x: -halfF / spanX, y: -halfF / spanY },
    { x: (cols - halfF) / spanX, y: -halfF / spanY },
    { x: (cols - halfF) / spanX, y: (rows - halfF) / spanY },
    { x: -halfF / spanX, y: (rows - halfF) / spanY },
  ].map((p) => projectPoint(Hunit, p.x, p.y));

  if (outerCorners.some((p) => !p) || !cornersWithinBounds(outerCorners, srcW, srcH, 0.08)) {
    return null;
  }

  const H = computeHomography(
    [{ x: 0, y: 0 }, { x: cols, y: 0 }, { x: cols, y: rows }, { x: 0, y: rows }],
    outerCorners,
  );
  if (!H) return null;

  const approxSpanX = Math.hypot(outerCorners[1].x - outerCorners[0].x, outerCorners[1].y - outerCorners[0].y);
  const approxSpanY = Math.hypot(outerCorners[3].x - outerCorners[0].x, outerCorners[3].y - outerCorners[0].y);
  const multiSample = Math.min(approxSpanX / cols, approxSpanY / rows) >= 2.5;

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

  const centroids = rawCentroids.map(([r, g, b]) => [
    Math.max(0, Math.min(255, Math.round(r))),
    Math.max(0, Math.min(255, Math.round(g))),
    Math.max(0, Math.min(255, Math.round(b))),
  ]);

  // Verify R/G/B dominance on calibration strip before accepting tear-clock or sampling data grid
  const getBW = estimateLocalBW(edgeSamples, rawCentroids[0], rawCentroids[7]);
  const normSamples = [[], [], [], [], [], [], [], []];
  const kLocal = [0, 0, 0];
  const wLocal = [0, 0, 0];

  for (let i = 0; i < calibRecords.length; i++) {
    const rec = calibRecords[i];
    getBW((rec.x + 0.5) / cols, (rec.y + 0.5) / rows, kLocal, wLocal);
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

  // Dual-edge 2-bit B/W tear-clock early reject BEFORE sampling data cells or running RS
  const topSeq = readEdgeClockSeq(
    layout.clockCellsTop, edgeSamples.top, rawCentroids[0], rawCentroids[7], H, data, srcW, srcH, multiSample,
  );
  const bottomSeq = readEdgeClockSeq(
    layout.clockCellsBottom, edgeSamples.bottom, rawCentroids[0], rawCentroids[7], H, data, srcW, srcH, multiSample,
  );
  if (topSeq === null || bottomSeq === null) return null;

  if (topSeq !== bottomSeq) {
    return {
      mode: 'rgb-grid',
      status: 'torn',
      torn: true,
      duplicate: false,
      topSeq,
      bottomSeq,
      frameSeq: null,
      packetBytes: null,
      corners: outerCorners,
      cols,
      rows,
      gridSize: cols,
      profile: spec.id,
      centroids,
      confidence: 0,
      rsCorrectedBytes: 0,
      rsCodewordsFixed: 0,
      rsFailed: false,
    };
  }

  const maxDupAgeMs = options.dupWindowMs ?? 250;
  if (
    !options.ignoreDuplicate &&
    options.lastSuccessSeq != null &&
    topSeq === (options.lastSuccessSeq & 3) &&
    (options.lastSuccessAgeMs ?? 0) < maxDupAgeMs
  ) {
    return {
      mode: 'rgb-grid',
      status: 'duplicate',
      torn: false,
      duplicate: true,
      topSeq,
      bottomSeq,
      frameSeq: topSeq,
      packetBytes: null,
      corners: outerCorners,
      cols,
      rows,
      gridSize: cols,
      profile: spec.id,
      centroids,
      confidence: 0,
      rsCorrectedBytes: 0,
      rsCodewordsFixed: 0,
      rsFailed: false,
    };
  }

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

    getBW((gx + 0.5) / cols, (gy + 0.5) / rows, kLocal, wLocal);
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

  // De-interleave & RS decode all shortened codewords (ignores trailing spare bytes on tall-dense)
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

  return {
    mode: 'rgb-grid',
    status: rsFailed ? 'rs_failed' : 'ok',
    torn: false,
    duplicate: false,
    topSeq,
    bottomSeq,
    frameSeq: topSeq,
    packetBytes: rsFailed ? null : packetBytes,
    corners: outerCorners,
    cols,
    rows,
    gridSize: cols,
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
    prevQuad: options.prevQuad ?? null,
  });
  if (!quad || quad.mode !== 'rgb-grid') return null;

  const { width: srcW, height: srcH, data } = imageData;
  const measuredWidths = measureFinderWidthsNorm(quad.Hunit, data, srcW, srcH);
  const candidates = inferProfileOrder(measuredWidths, options.profile ?? options.gridSize, options.gridSizeHint);

  let lastRsFail = null;
  for (let i = 0; i < candidates.length; i++) {
    const decoded = decodeWithProfile(quad.Hunit, candidates[i], imageData, options);
    if (decoded) {
      if (decoded.status === 'torn' || decoded.status === 'duplicate' || !decoded.rsFailed) {
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ...decoded, fastPath: Boolean(quad.fastPath), decodeMs: t1 - t0 };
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
        fastPath: Boolean(quad.fastPath),
        decodeMs: t1 - t0,
      };
    }
    const fallbackSpec = tryResolveProfileSpec(options.gridSizeHint) ?? candidates[0] ?? null;
    return {
      mode: 'rgb-grid',
      status: 'sync',
      torn: false,
      duplicate: false,
      topSeq: null,
      bottomSeq: null,
      frameSeq: null,
      packetBytes: null,
      corners: quad.refinedCenters,
      cols: fallbackSpec ? fallbackSpec.cols : null,
      rows: fallbackSpec ? fallbackSpec.rows : null,
      gridSize: fallbackSpec ? fallbackSpec.cols : null,
      profile: fallbackSpec ? fallbackSpec.id : null,
      centroids: null,
      confidence: 0,
      rsCorrectedBytes: 0,
      rsCodewordsFixed: 0,
      rsFailed: false,
      fastPath: Boolean(quad.fastPath),
      decodeMs: t1 - t0,
    };
  }
  return null;
}

export function decodeFrame(imageData, options = {}) {
  const res = detectFrame(imageData, options);
  return res ? res.packetBytes : null;
}
