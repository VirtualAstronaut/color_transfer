/**
 * Layer 2B: Physical Layer — 2D FFT / OFDM Optical Modem (phy-ofdm-2d.js)
 *
 * Implements the exact same pluggable Layer-2 interface as phy-rgb-grid.js:
 *   - encodeFrame(packetBytes, canvas, options?)
 *   - decodeFrame(imageData, options?) -> Uint8Array | null
 *   - detectFrame(imageData, options?) -> { mode, packetBytes, corners, gridSize, centroids, decodeMs, confidence, profile } | null
 *
 * Key properties:
 *   - True Hermitian-symmetric 64x64 2D IFFT / FFT on 3 independent RGB spatial channels
 *   - Mid-band frequency annulus (r in [3, 18]) rejects DC lighting drift and high-freq blur
 *   - QPSK modulation (2 bits/bin) across 448 data subcarriers/channel + 40 known pilot bins
 *     for per-frame phase/gain equalization -> 336 bytes/frame (327 B payload after 9B framing)
 *   - Asymmetric fiducials: 1 solid (TL) + 3 hollow (TR, BR, BL) so receivers auto-detect
 *     'ofdm-2d' vs 'rgb-grid' with zero manual switching
 *   - 8-color calibration strip along all 4 borders unmixes white balance & channel crosstalk
 *   - Spreads every bit across the entire 64x64 wave patch for natural resilience to small occlusions
 */

import {
  QUIET_ZONE_CELLS,
  FINDER_SIZE,
  computeHomography,
  projectPoint,
  sampleRgbBilinear,
  drawFinderIntoPixels,
  findFiducialQuad,
  cornersWithinBounds,
} from './phy-fiducials.js';

const FFT_N = 64;          // 64x64 spatial OFDM patch
const PATCH_OFFSET = 9;    // 7x7 finder + 1 sep + 1 white guard
const GRID_SIZE = FFT_N + PATCH_OFFSET * 2; // 82x82 outer logical grid
const TOTAL_UNITS = GRID_SIZE + QUIET_ZONE_CELLS * 2; // 88x88
const DATA_BINS_PER_CH = 448; // 448 * 2 bits = 896 bits = 112 B/ch -> 336 B/frame
const PACKET_SIZE = 336;
const INV_SQRT2 = 1 / Math.SQRT2;
const CLIP_SIGMA = 2.6;

export const CALIBRATION_ORDER = [0, 4, 2, 1, 3, 5, 6, 7];

const PALETTE_RGB = [
  [0, 0, 0],
  [0, 0, 255],
  [0, 255, 0],
  [0, 255, 255],
  [255, 0, 0],
  [255, 0, 255],
  [255, 255, 0],
  [255, 255, 255],
];

export const PROFILES = {
  standard: {
    id: 'standard',
    label: 'OFDM 64',
    gridSize: FFT_N,
    packetSize: PACKET_SIZE,
    description: '64×64 FFT · 336 B',
  },
};

export const PHY_INFO = {
  id: 'ofdm-2d',
  shortLabel: '2D FFT-OFDM',
  name: '2D FFT / OFDM',
  bitsPerBin: 2,
  profiles: PROFILES,
  defaultProfile: 'standard',
};

export function getPacketSize() {
  return PACKET_SIZE;
}

// --- Deterministic Data Whitening (keeps OFDM spectrum white & zero-mean) ---

const whitenCache = new Map();

function getWhitenMask(length) {
  let mask = whitenCache.get(length);
  if (mask) return mask;
  mask = new Uint8Array(length);
  let state = 0x51f2d9c3;
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state ^ (state >>> 15), 0xc2b2ae35) + 0x27d4eb2f) >>> 0;
    mask[i] = (state >>> 16) & 0xff;
  }
  whitenCache.set(length, mask);
  return mask;
}

// --- Radix-2 Cooley-Tukey 1D & 2D FFT (N = 64) ---

const BITREV_64 = new Uint8Array(FFT_N);
for (let i = 0; i < FFT_N; i++) {
  let x = i;
  let r = 0;
  for (let b = 0; b < 6; b++) {
    r = (r << 1) | (x & 1);
    x >>>= 1;
  }
  BITREV_64[i] = r;
}

function fft1d(re, im, invert) {
  for (let i = 0; i < FFT_N; i++) {
    const j = BITREV_64[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }

  const sign = invert ? 1 : -1;
  for (let len = 2; len <= FFT_N; len <<= 1) {
    const half = len >>> 1;
    const ang = (sign * 2 * Math.PI) / len;
    const wCos = Math.cos(ang);
    const wSin = Math.sin(ang);

    for (let i = 0; i < FFT_N; i += len) {
      let curR = 1;
      let curI = 0;
      for (let j = 0; j < half; j++) {
        const a = i + j;
        const b = a + half;
        const uR = re[a];
        const uI = im[a];
        const vR = re[b] * curR - im[b] * curI;
        const vI = re[b] * curI + im[b] * curR;
        re[a] = uR + vR;
        im[a] = uI + vI;
        re[b] = uR - vR;
        im[b] = uI - vI;
        const nextR = curR * wCos - curI * wSin;
        curI = curR * wSin + curI * wCos;
        curR = nextR;
      }
    }
  }

  if (invert) {
    for (let i = 0; i < FFT_N; i++) {
      re[i] /= FFT_N;
      im[i] /= FFT_N;
    }
  }
}

const rowRe = new Float64Array(FFT_N);
const rowIm = new Float64Array(FFT_N);

function fft2d(reGrid, imGrid, invert) {
  // Transform rows
  for (let y = 0; y < FFT_N; y++) {
    const off = y * FFT_N;
    for (let x = 0; x < FFT_N; x++) {
      rowRe[x] = reGrid[off + x];
      rowIm[x] = imGrid[off + x];
    }
    fft1d(rowRe, rowIm, invert);
    for (let x = 0; x < FFT_N; x++) {
      reGrid[off + x] = rowRe[x];
      imGrid[off + x] = rowIm[x];
    }
  }
  // Transform columns
  for (let x = 0; x < FFT_N; x++) {
    for (let y = 0; y < FFT_N; y++) {
      rowRe[y] = reGrid[y * FFT_N + x];
      rowIm[y] = imGrid[y * FFT_N + x];
    }
    fft1d(rowRe, rowIm, invert);
    for (let y = 0; y < FFT_N; y++) {
      reGrid[y * FFT_N + x] = rowRe[y];
      imGrid[y * FFT_N + x] = rowIm[y];
    }
  }
}

// --- Subcarrier Plan (Annulus r in [3, 18], Hermitian Half-Plane) ---

const SUBCARRIER_PLAN = (() => {
  const allBins = [];
  for (let su = 0; su <= 18; su++) {
    for (let sv = -18; sv <= 18; sv++) {
      // Strict half-plane so no bin collides with its complex conjugate
      if (su === 0 && sv <= 0) continue;
      const r = Math.hypot(su, sv);
      if (r < 3.0 || r > 18.0) continue;
      const u = (su + FFT_N) % FFT_N;
      const v = (sv + FFT_N) % FFT_N;
      const cu = (FFT_N - u) % FFT_N;
      const cv = (FFT_N - v) % FFT_N;
      allBins.push({
        u, v, cu, cv,
        su, sv, r,
        band: r < 8 ? 0 : (r < 13 ? 1 : 2),
      });
    }
  }

  // Spread bins deterministically by radius for uniform pilot coverage across all angles/radii
  allBins.sort((a, b) => (a.r - b.r) || (a.su - b.su) || (a.sv - b.sv));

  const pilots = [];
  const data = [];
  for (let i = 0; i < allBins.length; i++) {
    if (i % 12 === 0) {
      // Pseudo-random pilot sign keeps PAPR low
      const sign = ((i * 7 + 3) & 1) ? 1 : -1;
      pilots.push({ ...allBins[i], pRe: sign * INV_SQRT2, pIm: sign * INV_SQRT2 });
    } else if (data.length < DATA_BINS_PER_CH) {
      data.push(allBins[i]);
    }
  }

  return { pilots, data };
})();

// --- Border Calibration Cells (along row/col 0 and 81, spanning [9..72]) ---

const CALIB_CELLS = (() => {
  const cells = [];
  for (let i = 0; i < FFT_N; i++) {
    const code = CALIBRATION_ORDER[Math.floor(i / 2) % CALIBRATION_ORDER.length];
    const pos = PATCH_OFFSET + i;
    cells.push({ x: pos, y: 0, code });
    cells.push({ x: pos, y: GRID_SIZE - 1, code });
    cells.push({ x: 0, y: pos, code });
    cells.push({ x: GRID_SIZE - 1, y: pos, code });
  }
  return cells;
})();

// --- Synthesis (Encoder) ---

const synthRe = new Float64Array(FFT_N * FFT_N);
const synthIm = new Float64Array(FFT_N * FFT_N);
let ofdmImageBuf = null;
let ofdmBufSize = 0;

function synthesizeChannel(bytes, chByteOffset) {
  synthRe.fill(0);
  synthIm.fill(0);

  // Known reference pilot tones for equalization & gain calibration
  const { pilots, data } = SUBCARRIER_PLAN;
  for (let i = 0; i < pilots.length; i++) {
    const p = pilots[i];
    const idx = p.v * FFT_N + p.u;
    const cIdx = p.cv * FFT_N + p.cu;
    synthRe[idx] = p.pRe;
    synthIm[idx] = p.pIm;
    synthRe[cIdx] = p.pRe;
    synthIm[cIdx] = -p.pIm;
  }

  // QPSK data bins (2 bits/bin -> +-1/sqrt(2) on real & imag)
  let bitPos = chByteOffset * 8;
  for (let i = 0; i < data.length; i++) {
    const d = data[i];
    const b0 = (bytes[bitPos >>> 3] >>> (7 - (bitPos & 7))) & 1;
    bitPos++;
    const b1 = (bytes[bitPos >>> 3] >>> (7 - (bitPos & 7))) & 1;
    bitPos++;
    const sRe = b0 ? INV_SQRT2 : -INV_SQRT2;
    const sIm = b1 ? INV_SQRT2 : -INV_SQRT2;

    const idx = d.v * FFT_N + d.u;
    const cIdx = d.cv * FFT_N + d.cu;
    synthRe[idx] = sRe;
    synthIm[idx] = sIm;
    synthRe[cIdx] = sRe;
    synthIm[cIdx] = -sIm;
  }

  fft2d(synthRe, synthIm, true);

  // Normalize variance and clamp PAPR to [-CLIP_SIGMA, +CLIP_SIGMA] -> [0, 255]
  const total = FFT_N * FFT_N;
  let sum = 0;
  for (let i = 0; i < total; i++) sum += synthRe[i];
  const mean = sum / total;
  let sq = 0;
  for (let i = 0; i < total; i++) {
    const d = synthRe[i] - mean;
    sq += d * d;
  }
  const scale = 1 / (Math.max(1e-8, Math.sqrt(sq / total)) * CLIP_SIGMA);

  const out = new Uint8ClampedArray(total);
  for (let i = 0; i < total; i++) {
    const norm = Math.max(-1, Math.min(1, (synthRe[i] - mean) * scale));
    out[i] = Math.round(127.5 + 127.5 * norm);
  }
  return out;
}

function renderOfdmBytes(whitened, canvas, preferredSize) {
  const ctx = canvas.getContext('2d', { alpha: false });
  const target = preferredSize || Math.max(canvas.width || 0, canvas.height || 0, 616);
  const cellPx = Math.max(2, Math.floor(target / TOTAL_UNITS));
  const pixelSize = cellPx * TOTAL_UNITS;
  const origin = QUIET_ZONE_CELLS * cellPx;

  if (canvas.width !== pixelSize || canvas.height !== pixelSize) {
    canvas.width = pixelSize;
    canvas.height = pixelSize;
  }

  const chR = synthesizeChannel(whitened, 0);
  const chG = synthesizeChannel(whitened, 112);
  const chB = synthesizeChannel(whitened, 224);

  const fillBlock = (pixels, x0, y0, size, r, g, b) => {
    for (let y = y0; y < y0 + size; y++) {
      let off = (y * pixelSize + x0) * 4;
      for (let x = 0; x < size; x++) {
        pixels[off] = r;
        pixels[off + 1] = g;
        pixels[off + 2] = b;
        pixels[off + 3] = 255;
        off += 4;
      }
    }
  };

  if (typeof ctx.putImageData === 'function' && typeof ctx.createImageData === 'function') {
    if (!ofdmImageBuf || ofdmBufSize !== pixelSize) {
      ofdmImageBuf = ctx.createImageData(pixelSize, pixelSize);
      ofdmBufSize = pixelSize;
    }
    const pixels = ofdmImageBuf.data;
    pixels.fill(255);

    // 1 solid (TL) + 3 hollow (TR, BR, BL) -> unique OFDM-2D signature
    const fOff = (GRID_SIZE - FINDER_SIZE) * cellPx;
    drawFinderIntoPixels(pixels, pixelSize, origin, origin, cellPx, false);              // TL solid
    drawFinderIntoPixels(pixels, pixelSize, origin + fOff, origin, cellPx, true);        // TR hollow
    drawFinderIntoPixels(pixels, pixelSize, origin + fOff, origin + fOff, cellPx, true); // BR hollow
    drawFinderIntoPixels(pixels, pixelSize, origin, origin + fOff, cellPx, true);        // BL hollow

    for (let i = 0; i < CALIB_CELLS.length; i++) {
      const c = CALIB_CELLS[i];
      if (c.code === 7) continue;
      const rgb = PALETTE_RGB[c.code];
      fillBlock(pixels, origin + c.x * cellPx, origin + c.y * cellPx, cellPx, rgb[0], rgb[1], rgb[2]);
    }

    const patchPx0 = origin + PATCH_OFFSET * cellPx;
    for (let y = 0; y < FFT_N; y++) {
      const py = patchPx0 + y * cellPx;
      for (let x = 0; x < FFT_N; x++) {
        const idx = y * FFT_N + x;
        fillBlock(pixels, patchPx0 + x * cellPx, py, cellPx, chR[idx], chG[idx], chB[idx]);
      }
    }

    ctx.putImageData(ofdmImageBuf, 0, 0);
    return { cellPx, pixelSize };
  }

  // Fallback for minimal mock Canvas2D
  ctx.fillStyle = 'rgb(255,255,255)';
  ctx.fillRect(0, 0, pixelSize, pixelSize);
  const fOff = (GRID_SIZE - FINDER_SIZE) * cellPx;
  const drawFinderRect = (x0, y0, hollow) => {
    ctx.fillStyle = 'rgb(0,0,0)';
    ctx.fillRect(x0, y0, 7 * cellPx, 7 * cellPx);
    ctx.fillStyle = 'rgb(255,255,255)';
    ctx.fillRect(x0 + cellPx, y0 + cellPx, 5 * cellPx, 5 * cellPx);
    if (!hollow) {
      ctx.fillStyle = 'rgb(0,0,0)';
      ctx.fillRect(x0 + 2 * cellPx, y0 + 2 * cellPx, 3 * cellPx, 3 * cellPx);
    }
  };
  drawFinderRect(origin, origin, false);
  drawFinderRect(origin + fOff, origin, true);
  drawFinderRect(origin + fOff, origin + fOff, true);
  drawFinderRect(origin, origin + fOff, true);

  for (let i = 0; i < CALIB_CELLS.length; i++) {
    const c = CALIB_CELLS[i];
    const rgb = PALETTE_RGB[c.code];
    ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
    ctx.fillRect(origin + c.x * cellPx, origin + c.y * cellPx, cellPx, cellPx);
  }
  const patchPx0 = origin + PATCH_OFFSET * cellPx;
  for (let y = 0; y < FFT_N; y++) {
    for (let x = 0; x < FFT_N; x++) {
      const idx = y * FFT_N + x;
      ctx.fillStyle = `rgb(${chR[idx]},${chG[idx]},${chB[idx]})`;
      ctx.fillRect(patchPx0 + x * cellPx, patchPx0 + y * cellPx, cellPx, cellPx);
    }
  }
  return { cellPx, pixelSize };
}

export function encodeFrame(packetBytes, canvas, options = {}) {
  if (!(packetBytes instanceof Uint8Array)) {
    throw new TypeError('encodeFrame expects packetBytes to be a Uint8Array');
  }
  if (packetBytes.length > PACKET_SIZE) {
    throw new RangeError(`Packet length ${packetBytes.length} exceeds 2D-OFDM capacity (${PACKET_SIZE} bytes)`);
  }
  const mask = getWhitenMask(PACKET_SIZE);
  const whitened = new Uint8Array(PACKET_SIZE);
  whitened.set(packetBytes);
  for (let i = 0; i < PACKET_SIZE; i++) whitened[i] ^= mask[i];
  const { cellPx, pixelSize } = renderOfdmBytes(whitened, canvas, options.canvasSize);
  return { gridSize: FFT_N, packetSize: PACKET_SIZE, cellPx, pixelSize };
}

export function renderPreviewFrame(canvas, _profile = 'standard', canvasSize) {
  const demo = new Uint8Array(PACKET_SIZE);
  for (let i = 0; i < PACKET_SIZE; i++) demo[i] = (i * 97 + 31) & 0xff;
  renderOfdmBytes(demo, canvas, canvasSize);
}

// --- Linear 3x3 Matrix Inverse for RGB Crosstalk Unmixing ---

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
  if (Math.abs(det) < 1e-4) return null;
  const inv = 1 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

function trimmedMeanRgb(samples) {
  if (samples.length === 0) return [0, 0, 0];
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

const demodRe = new Float64Array(FFT_N * FFT_N);
const demodIm = new Float64Array(FFT_N * FFT_N);

function demodulateChannel(spatial, outBytes, chByteOffset) {
  const total = FFT_N * FFT_N;
  let sum = 0;
  for (let i = 0; i < total; i++) sum += spatial[i];
  const mean = sum / total;

  for (let i = 0; i < total; i++) {
    demodRe[i] = spatial[i] - mean;
    demodIm[i] = 0;
  }
  fft2d(demodRe, demodIm, false);

  // Measure pilot phase reference per radial band (checks polarity & equalizes mild blur)
  const { pilots, data } = SUBCARRIER_PLAN;
  let phaseR = 0;
  let phaseI = 0;
  for (let i = 0; i < pilots.length; i++) {
    const p = pilots[i];
    const idx = p.v * FFT_N + p.u;
    const yr = demodRe[idx];
    const yi = demodIm[idx];
    // Correlate Y * conj(P)
    phaseR += yr * p.pRe + yi * p.pIm;
    phaseI += yi * p.pRe - yr * p.pIm;
  }
  const pMag = Math.hypot(phaseR, phaseI);
  if (pMag < 1e-4) return 0;
  const derotR = phaseR / pMag;
  const derotI = -phaseI / pMag;

  let bitPos = chByteOffset * 8;
  let energy = 0;
  let margin = 0;

  for (let i = 0; i < data.length; i++) {
    const d = data[i];
    const idx = d.v * FFT_N + d.u;
    const yr = demodRe[idx];
    const yi = demodIm[idx];
    const eqR = yr * derotR - yi * derotI;
    const eqI = yr * derotI + yi * derotR;

    const b0 = eqR >= 0 ? 1 : 0;
    const b1 = eqI >= 0 ? 1 : 0;
    if (b0) outBytes[bitPos >>> 3] |= (1 << (7 - (bitPos & 7)));
    bitPos++;
    if (b1) outBytes[bitPos >>> 3] |= (1 << (7 - (bitPos & 7)));
    bitPos++;

    const amp = Math.hypot(eqR, eqI);
    energy += amp;
    margin += amp > 1e-6 ? Math.min(Math.abs(eqR), Math.abs(eqI)) / amp : 0;
  }
  return energy > 0 ? Math.min(1, (margin / data.length) * Math.SQRT2) : 0;
}

export function detectFrame(imageData, options = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const quad = options.preDetectedQuad ?? findFiducialQuad(imageData, {
    expectedMode: 'ofdm-2d',
    maxDim: options.maxDim ?? 560,
  });
  if (!quad || quad.mode !== 'ofdm-2d') return null;

  const { width: srcW, height: srcH, data } = imageData;
  const span = GRID_SIZE - FINDER_SIZE; // 75
  const halfF = FINDER_SIZE * 0.5;       // 3.5

  const outerCorners = [
    { x: -halfF / span, y: -halfF / span },
    { x: (GRID_SIZE - halfF) / span, y: -halfF / span },
    { x: (GRID_SIZE - halfF) / span, y: (GRID_SIZE - halfF) / span },
    { x: -halfF / span, y: (GRID_SIZE - halfF) / span },
  ].map((p) => projectPoint(quad.Hunit, p.x, p.y));

  if (outerCorners.some((p) => !p) || !cornersWithinBounds(outerCorners, srcW, srcH, 0.08)) {
    return null;
  }

  const H = computeHomography(
    [{ x: 0, y: 0 }, { x: GRID_SIZE, y: 0 }, { x: GRID_SIZE, y: GRID_SIZE }, { x: 0, y: GRID_SIZE }],
    outerCorners,
  );
  if (!H) return null;

  // Sample 8-color border strip to unmix RGB crosstalk & compensate WB/black lift
  const colorSamples = [[], [], [], [], [], [], [], []];
  const rgb = [0, 0, 0];
  for (let i = 0; i < CALIB_CELLS.length; i++) {
    const c = CALIB_CELLS[i];
    const pt = projectPoint(H, c.x + 0.5, c.y + 0.5);
    if (!pt) return null;
    sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, rgb);
    colorSamples[c.code].push([rgb[0], rgb[1], rgb[2]]);
  }

  const rawCentroids = colorSamples.map((list) => trimmedMeanRgb(list));
  const cK = rawCentroids[0];
  const cR = rawCentroids[4];
  const cG = rawCentroids[2];
  const cB = rawCentroids[1];
  const cW = rawCentroids[7];

  const wbDist = Math.hypot(cW[0] - cK[0], cW[1] - cK[1], cW[2] - cK[2]);
  if (wbDist < 42) {
    if (options.returnGeometryOnFail && !quad.hasPredicted && cornersWithinBounds(quad.refinedCenters, srcW, srcH, 0.01)) {
      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      return {
        mode: 'ofdm-2d',
        packetBytes: null,
        corners: quad.refinedCenters,
        gridSize: FFT_N,
        profile: null,
        centroids: null,
        confidence: 0,
        decodeMs: t1 - t0,
      };
    }
    return null;
  }

  // Build 3x3 crosstalk unmixing matrix from measured (R-K, G-K, B-K) basis
  const basisMat = [
    cR[0] - cK[0], cG[0] - cK[0], cB[0] - cK[0],
    cR[1] - cK[1], cG[1] - cK[1], cB[1] - cK[1],
    cR[2] - cK[2], cG[2] - cK[2], cB[2] - cK[2],
  ];
  const unmix = invert3x3(basisMat);

  // Sample the central 64x64 OFDM patch
  const total = FFT_N * FFT_N;
  const spR = new Float64Array(total);
  const spG = new Float64Array(total);
  const spB = new Float64Array(total);

  const scaleR = 1 / Math.max(15, cW[0] - cK[0]);
  const scaleG = 1 / Math.max(15, cW[1] - cK[1]);
  const scaleB = 1 / Math.max(15, cW[2] - cK[2]);

  for (let y = 0; y < FFT_N; y++) {
    const gy = PATCH_OFFSET + y + 0.5;
    for (let x = 0; x < FFT_N; x++) {
      const pt = projectPoint(H, PATCH_OFFSET + x + 0.5, gy);
      if (!pt) return null;
      sampleRgbBilinear(data, srcW, srcH, pt.x, pt.y, rgb);
      const dr = rgb[0] - cK[0];
      const dg = rgb[1] - cK[1];
      const db = rgb[2] - cK[2];
      const idx = y * FFT_N + x;
      if (unmix) {
        spR[idx] = unmix[0] * dr + unmix[1] * dg + unmix[2] * db;
        spG[idx] = unmix[3] * dr + unmix[4] * dg + unmix[5] * db;
        spB[idx] = unmix[6] * dr + unmix[7] * dg + unmix[8] * db;
      } else {
        spR[idx] = dr * scaleR;
        spG[idx] = dg * scaleG;
        spB[idx] = db * scaleB;
      }
    }
  }

  const packetBytes = new Uint8Array(PACKET_SIZE);
  const confR = demodulateChannel(spR, packetBytes, 0);
  const confG = demodulateChannel(spG, packetBytes, 112);
  const confB = demodulateChannel(spB, packetBytes, 224);

  const mask = getWhitenMask(PACKET_SIZE);
  for (let i = 0; i < PACKET_SIZE; i++) packetBytes[i] ^= mask[i];

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    mode: 'ofdm-2d',
    packetBytes,
    corners: outerCorners,
    gridSize: FFT_N,
    profile: 'standard',
    centroids: rawCentroids.map(([r, g, b]) => [
      Math.max(0, Math.min(255, Math.round(r))),
      Math.max(0, Math.min(255, Math.round(g))),
      Math.max(0, Math.min(255, Math.round(b))),
    ]),
    confidence: (confR + confG + confB) / 3,
    decodeMs: t1 - t0,
  };
}

export function decodeFrame(imageData, options = {}) {
  const res = detectFrame(imageData, options);
  return res ? res.packetBytes : null;
}
