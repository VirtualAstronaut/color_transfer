/**
 * Shared 4-point fiducial detection, homography, and sampling helpers (phy-fiducials.js)
 *
 * Used by both Layer-2 physical modems so a single fast camera pass can
 * automatically detect which modulation is on screen:
 *   - 'rgb-grid' : 3 solid (1:1:3:1:1) + 1 hollow (1:5:1) -> unique hollow is BR
 *   - 'ofdm-2d'  : 1 solid (1:1:3:1:1) + 3 hollow (1:5:1) -> unique solid  is TL
 */

export const QUIET_ZONE_CELLS = 3;
export const FINDER_SIZE = 7;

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

export function projectPoint(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-8) return null;
  return {
    x: (H[0] * x + H[1] * y + H[2]) / w,
    y: (H[3] * x + H[4] * y + H[5]) / w,
  };
}

// --- Bilinear Image Sampling ---

export function sampleGrayBilinear(data, srcW, srcH, x, y) {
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

export function sampleRgbBilinear(data, srcW, srcH, x, y, out) {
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

// --- Shared Finder Drawing ---

export function drawFinder(ctx, x0, y0, cellPx, isHollow) {
  ctx.fillStyle = 'rgb(0,0,0)';
  ctx.fillRect(x0, y0, 7 * cellPx, 7 * cellPx);
  ctx.fillStyle = 'rgb(255,255,255)';
  ctx.fillRect(x0 + cellPx, y0 + cellPx, 5 * cellPx, 5 * cellPx);
  if (!isHollow) {
    ctx.fillStyle = 'rgb(0,0,0)';
    ctx.fillRect(x0 + 2 * cellPx, y0 + 2 * cellPx, 3 * cellPx, 3 * cellPx);
  }
}

export function drawFinderIntoPixels(pixels, stride, x0, y0, cellPx, isHollow) {
  const fill = (px, py, w, h, v) => {
    for (let y = py; y < py + h; y++) {
      let off = (y * stride + px) * 4;
      for (let x = 0; x < w; x++) {
        pixels[off] = v;
        pixels[off + 1] = v;
        pixels[off + 2] = v;
        pixels[off + 3] = 255;
        off += 4;
      }
    }
  };
  fill(x0, y0, 7 * cellPx, 7 * cellPx, 0);
  fill(x0 + cellPx, y0 + cellPx, 5 * cellPx, 5 * cellPx, 255);
  if (!isHollow) {
    fill(x0 + 2 * cellPx, y0 + 2 * cellPx, 3 * cellPx, 3 * cellPx, 0);
  }
}

// --- Reusable Scratch Buffers ---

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
      components.push({
        labelId,
        area,
        minX,
        maxX,
        minY,
        maxY,
        bw: maxX - minX + 1,
        bh: maxY - minY + 1,
        cx: sumX / area,
        cy: sumY / area,
        meanGray: sumGray / area,
      });
    }
  }

  const candidates = [];

  for (let i = 0; i < components.length; i++) {
    const c = components[i];
    const minDim = Math.min(c.bw, c.bh);
    const maxDim = Math.max(c.bw, c.bh);
    if (minDim < minSide || maxDim > maxSide) continue;
    if (minDim / maxDim < 0.42) continue;

    const fillRatio = c.area / (c.bw * c.bh);
    if (fillRatio < 0.14 || fillRatio > 0.72) continue;

    const bbx = (c.minX + c.maxX) * 0.5;
    const bby = (c.minY + c.maxY) * 0.5;
    if (Math.hypot(c.cx - bbx, c.cy - bby) > maxDim * 0.14) continue;

    const icx = Math.round(c.cx);
    const icy = Math.round(c.cy);
    if (icx < 0 || icy < 0 || icx >= dw || icy >= dh) continue;
    const centerLabel = labels[icy * dw + icx];
    if (centerLabel === c.labelId) continue;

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
    const contrast = (cavityGraySum / cavitySamples) - c.meanGray;
    if (contrast < 24) continue;

    let kind = null;
    if (centerLabel > 0) {
      const inner = components[centerLabel - 1];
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
      if (centerTotal > 0 && brightCount >= Math.ceil(centerTotal * 0.78) && (centerGraySum / centerTotal) - c.meanGray > 24) {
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
      fillRatio,
      contrast,
      kind,
      predicted: false,
    });
  }

  return candidates;
}

function crossPts(o, a, b) {
  return (a.cx - o.cx) * (b.cy - o.cy) - (a.cy - o.cy) * (b.cx - o.cx);
}

function polygonAreaPts(pts) {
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

function validateAndOrderQuad(four, expectedMode, dw, dh) {
  let minSize = Infinity;
  let maxSize = 0;
  let meanX = 0;
  let meanY = 0;
  let hollowCount = 0;
  let hasPredicted = false;

  for (let i = 0; i < 4; i++) {
    const p = four[i];
    if (p.cx < 0 || p.cy < 0 || p.cx >= dw || p.cy >= dh) return null;
    minSize = Math.min(minSize, p.size);
    maxSize = Math.max(maxSize, p.size);
    meanX += p.cx;
    meanY += p.cy;
    if (p.kind === 'hollow') hollowCount++;
    if (p.predicted) hasPredicted = true;
  }

  let mode = null;
  if (hollowCount === 1 && (expectedMode === 'auto' || expectedMode === 'rgb-grid')) {
    mode = 'rgb-grid';
  } else if (hollowCount === 3 && (expectedMode === 'auto' || expectedMode === 'ofdm-2d')) {
    mode = 'ofdm-2d';
  } else {
    return null;
  }

  if (maxSize / Math.max(1e-3, minSize) > 2.2) return null;

  meanX *= 0.25;
  meanY *= 0.25;

  const ordered = four.slice().sort((a, b) => (
    Math.atan2(a.cy - meanY, a.cx - meanX) - Math.atan2(b.cy - meanY, b.cx - meanX)
  ));

  const sides = new Array(4);
  for (let i = 0; i < 4; i++) {
    const p0 = ordered[i];
    const p1 = ordered[(i + 1) % 4];
    const p2 = ordered[(i + 2) % 4];
    if (crossPts(p0, p1, p2) <= 0) return null;
    const ang = cornerAngleDeg(ordered[(i + 3) % 4], p0, p1);
    if (ang < 38 || ang > 142) return null;
    sides[i] = Math.hypot(p1.cx - p0.cx, p1.cy - p0.cy);
  }

  const minSideLen = Math.min(...sides);
  const maxSideLen = Math.max(...sides);
  if (minSideLen < maxSize * 1.8) return null;
  if (maxSideLen / minSideLen > 2.9) return null;

  const oppA = Math.max(sides[0], sides[2]) / Math.min(sides[0], sides[2]);
  const oppB = Math.max(sides[1], sides[3]) / Math.min(sides[1], sides[3]);
  if (oppA > 2.1 || oppB > 2.1) return null;

  let tl; let tr; let br; let bl;
  if (mode === 'rgb-grid') {
    const brIdx = ordered.findIndex((p) => p.kind === 'hollow');
    br = ordered[brIdx];
    bl = ordered[(brIdx + 1) % 4];
    tl = ordered[(brIdx + 2) % 4];
    tr = ordered[(brIdx + 3) % 4];
  } else {
    const tlIdx = ordered.findIndex((p) => p.kind === 'solid');
    tl = ordered[tlIdx];
    tr = ordered[(tlIdx + 1) % 4];
    br = ordered[(tlIdx + 2) % 4];
    bl = ordered[(tlIdx + 3) % 4];
  }

  const area = polygonAreaPts(ordered);
  const sizeConsistency = minSize / maxSize;
  const meanContrast = (tl.contrast + tr.contrast + br.contrast + bl.contrast) * 0.25;
  if (hasPredicted && meanContrast < 40) return null;

  return {
    mode,
    corners: [tl, tr, br, bl],
    hasPredicted,
    score: area * sizeConsistency * (0.5 + Math.min(1.5, meanContrast / 120)) * (hasPredicted ? 0.6 : 1.0),
  };
}

function tryPredictMissingCorner(anchors, missingKind, work) {
  if (anchors.length < 3) return [];
  const { dw, dh, gray, binary } = work;
  const results = [];
  const limit = Math.min(anchors.length, 6);

  for (let i = 0; i < limit; i++) {
    for (let j = i + 1; j < limit; j++) {
      for (let k = j + 1; k < limit; k++) {
        const tri = [anchors[i], anchors[j], anchors[k]];
        const avgSize = (tri[0].size + tri[1].size + tri[2].size) / 3;
        const maxSize = Math.max(tri[0].size, tri[1].size, tri[2].size);
        const minSize = Math.min(tri[0].size, tri[1].size, tri[2].size);
        if (maxSize / minSize > 1.8) continue;

        let bestCornerIdx = -1;
        let bestDiff = Infinity;
        for (let t = 0; t < 3; t++) {
          const ang = cornerAngleDeg(tri[(t + 2) % 3], tri[t], tri[(t + 1) % 3]);
          const diff = Math.abs(ang - 90);
          if (diff < bestDiff) {
            bestDiff = diff;
            bestCornerIdx = t;
          }
        }
        if (bestDiff > 35) continue;

        const pivot = tri[bestCornerIdx];
        const a = tri[(bestCornerIdx + 1) % 3];
        const b = tri[(bestCornerIdx + 2) % 3];
        const px = a.cx + b.cx - pivot.cx;
        const py = a.cy + b.cy - pivot.cy;
        // Strict margin inside frame to prevent off-screen bogus lines
        if (px < 8 || py < 8 || px >= dw - 8 || py >= dh - 8) continue;

        const ix = Math.round(px);
        const iy = Math.round(py);
        if (missingKind === 'hollow' && binary[iy * dw + ix] !== 0) continue;
        if (missingKind === 'solid' && binary[iy * dw + ix] !== 1) continue;

        const rEst = Math.max(4, Math.round(avgSize * 0.72));
        let hits = 0;
        for (let d = 0; d < 4; d++) {
          const dx = RAY_DIRS[d * 2][0];
          const dy = RAY_DIRS[d * 2][1];
          for (let r = Math.max(2, Math.round(rEst * 0.45)); r <= Math.ceil(rEst * 1.3); r++) {
            const rx = Math.round(px + dx * r);
            const ry = Math.round(py + dy * r);
            if (rx < 0 || ry < 0 || rx >= dw || ry >= dh) break;
            if (binary[ry * dw + rx] === 1 && gray[ry * dw + rx] < 130) {
              hits++;
              break;
            }
          }
        }
        if (hits === 4) {
          results.push({
            cx: px,
            cy: py,
            size: avgSize,
            bw: avgSize * 1.4,
            bh: avgSize * 1.4,
            area: avgSize * avgSize,
            contrast: 48,
            kind: missingKind,
            predicted: true,
          });
        }
      }
    }
  }
  return results;
}

function candidateRank(c) {
  const ringWeight = (c.fillRatio >= 0.34 && c.fillRatio <= 0.62) ? 1.25 : 0.75;
  return c.contrast * ringWeight;
}

function selectBestQuad(candidates, work, expectedMode) {
  const solids = candidates
    .filter((c) => c.kind === 'solid')
    .sort((a, b) => candidateRank(b) - candidateRank(a))
    .slice(0, 12);
  const hollows = candidates
    .filter((c) => c.kind === 'hollow')
    .sort((a, b) => candidateRank(b) - candidateRank(a))
    .slice(0, 12);

  let best = null;

  const evalSet = (list) => {
    const q = validateAndOrderQuad(list, expectedMode, work.dw, work.dh);
    if (q && (!best || q.score > best.score)) best = q;
  };

  // Exact 4-finder matches for RGB Grid (3 solid + 1 hollow)
  if (expectedMode === 'auto' || expectedMode === 'rgb-grid') {
    if (solids.length >= 3 && hollows.length >= 1) {
      for (let h = 0; h < hollows.length; h++) {
        for (let i = 0; i < solids.length; i++) {
          for (let j = i + 1; j < solids.length; j++) {
            for (let k = j + 1; k < solids.length; k++) {
              evalSet([solids[i], solids[j], solids[k], hollows[h]]);
            }
          }
        }
      }
    }
  }

  // Exact 4-finder matches for 2D OFDM (1 solid + 3 hollow)
  if (expectedMode === 'auto' || expectedMode === 'ofdm-2d') {
    if (hollows.length >= 3 && solids.length >= 1) {
      for (let s = 0; s < solids.length; s++) {
        for (let i = 0; i < hollows.length; i++) {
          for (let j = i + 1; j < hollows.length; j++) {
            for (let k = j + 1; k < hollows.length; k++) {
              evalSet([hollows[i], hollows[j], hollows[k], solids[s]]);
            }
          }
        }
      }
    }
  }

  // Glare fallback only if no exact 4-finder quad matched
  if (!best && (expectedMode === 'auto' || expectedMode === 'rgb-grid') && solids.length >= 3) {
    const predicted = tryPredictMissingCorner(solids, 'hollow', work);
    for (let h = 0; h < predicted.length; h++) {
      for (let i = 0; i < solids.length; i++) {
        for (let j = i + 1; j < solids.length; j++) {
          for (let k = j + 1; k < solids.length; k++) {
            evalSet([solids[i], solids[j], solids[k], predicted[h]]);
          }
        }
      }
    }
  }

  if (!best && (expectedMode === 'auto' || expectedMode === 'ofdm-2d') && hollows.length >= 3) {
    const predicted = tryPredictMissingCorner(hollows, 'solid', work);
    for (let s = 0; s < predicted.length; s++) {
      for (let i = 0; i < hollows.length; i++) {
        for (let j = i + 1; j < hollows.length; j++) {
          for (let k = j + 1; k < hollows.length; k++) {
            evalSet([hollows[i], hollows[j], hollows[k], predicted[s]]);
          }
        }
      }
    }
  }

  return best;
}

function unitVec(ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy) || 1;
  return { x: dx / len, y: dy / len };
}

function refineFinderCenter(data, srcW, srcH, cx, cy, approxOuterPx, isHollow, dirU, dirV, outMeta = null) {
  let x = cx;
  let y = cy;
  const maxR = Math.max(8, approxOuterPx * 0.95);
  const perpSpread = Math.max(0.75, approxOuterPx * 0.06);

  const traceOuterEdgeSingle = (ox, oy, dx, dy, thresh) => {
    let sawCavity = isHollow;
    let darkStart = null;
    let prevLum = sampleGrayBilinear(data, srcW, srcH, ox, oy);
    const step = 0.5;
    for (let r = step; r <= maxR; r += step) {
      const lum = sampleGrayBilinear(data, srcW, srcH, ox + dx * r, oy + dy * r);
      const denom = lum - prevLum;
      const interp = Math.abs(denom) > 1e-4
        ? (r - step) + step * ((thresh - prevLum) / denom)
        : r - step * 0.5;
      if (!sawCavity) {
        if (lum >= thresh) sawCavity = true;
      } else if (darkStart === null) {
        if (lum < thresh) darkStart = Math.max(0, interp);
      } else if (lum >= thresh) {
        return { inner: darkStart, outer: Math.max(darkStart, interp) };
      }
      prevLum = lum;
    }
    return null;
  };

  // Trace 3 parallel rays (offset -spread, 0, +spread along perpendicular axis) and average valid midpoints
  const traceOuterEdge = (dx, dy, px, py, thresh) => {
    let innerSum = 0;
    let outerSum = 0;
    let count = 0;
    for (let k = -1; k <= 1; k++) {
      const off = k * perpSpread;
      const res = traceOuterEdgeSingle(x + px * off, y + py * off, dx, dy, thresh);
      if (res) {
        innerSum += res.inner;
        outerSum += res.outer;
        count++;
      }
    }
    if (count === 0) return null;
    return { inner: innerSum / count, outer: outerSum / count };
  };

  let allEdgesValid = false;
  let measuredOuterPx = approxOuterPx;

  for (let iter = 0; iter < 3; iter++) {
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
    if (maxLum - minLum < 25) {
      allEdgesValid = false;
      break;
    }
    const thresh = (minLum + maxLum) * 0.5;

    const uNeg = traceOuterEdge(-dirU.x, -dirU.y, dirV.x, dirV.y, thresh);
    const uPos = traceOuterEdge(dirU.x, dirU.y, dirV.x, dirV.y, thresh);
    const vNeg = traceOuterEdge(-dirV.x, -dirV.y, dirU.x, dirU.y, thresh);
    const vPos = traceOuterEdge(dirV.x, dirV.y, dirU.x, dirU.y, thresh);

    const uOk = Boolean(uNeg && uPos && uNeg.outer + uPos.outer <= approxOuterPx * 1.6);
    const vOk = Boolean(vNeg && vPos && vNeg.outer + vPos.outer <= approxOuterPx * 1.6);
    allEdgesValid = uOk && vOk;
    if (allEdgesValid) {
      measuredOuterPx = ((uNeg.outer + uPos.outer) + (vNeg.outer + vPos.outer)) * 0.5;
    }

    let shiftU = 0;
    let shiftV = 0;
    if (uOk) {
      const midU = ((uPos.inner + uPos.outer) - (uNeg.inner + uNeg.outer)) * 0.25;
      if (Math.abs(midU) < approxOuterPx * 0.35) shiftU = midU;
    }
    if (vOk) {
      const midV = ((vPos.inner + vPos.outer) - (vNeg.inner + vNeg.outer)) * 0.25;
      if (Math.abs(midV) < approxOuterPx * 0.35) shiftV = midV;
    }

    x += dirU.x * shiftU + dirV.x * shiftV;
    y += dirU.y * shiftU + dirV.y * shiftV;
    if (Math.abs(shiftU) < 0.04 && Math.abs(shiftV) < 0.04) break;
  }

  if (outMeta) {
    outMeta.allEdgesValid = allEdgesValid;
    outMeta.outerPx = measuredOuterPx;
  }
  return { x, y };
}

// Fast dark-outer-ring / white-cavity / solid-or-hollow-center signature check in full-res pixels
const CAVITY_RING_OFFSETS = [
  [0.286, 0], [-0.286, 0], [0, 0.286], [0, -0.286],
  [0.25, 0.25], [-0.25, 0.25], [-0.25, -0.25], [0.25, -0.25],
];
const OUTER_RING_OFFSETS = [
  [0.429, 0], [-0.429, 0], [0, 0.429], [0, -0.429],
  [0.415, 0.415], [-0.415, 0.415], [-0.415, -0.415], [0.415, -0.415],
];
const CENTER_OFFSETS = [
  [0, 0], [0.07, 0], [-0.07, 0], [0, 0.07], [0, -0.07],
];

function verifyFinderSignature(data, srcW, srcH, cx, cy, outerPx, dirU, dirV, expectHollow) {
  let cavSum = 0;
  let outSum = 0;
  const cavLums = new Float32Array(8);
  const outLums = new Float32Array(8);

  for (let i = 0; i < 8; i++) {
    const cu = CAVITY_RING_OFFSETS[i][0] * outerPx;
    const cv = CAVITY_RING_OFFSETS[i][1] * outerPx;
    const lc = sampleGrayBilinear(data, srcW, srcH, cx + dirU.x * cu + dirV.x * cv, cy + dirU.y * cu + dirV.y * cv);
    cavLums[i] = lc;
    cavSum += lc;

    const ou = OUTER_RING_OFFSETS[i][0] * outerPx;
    const ov = OUTER_RING_OFFSETS[i][1] * outerPx;
    const lo = sampleGrayBilinear(data, srcW, srcH, cx + dirU.x * ou + dirV.x * ov, cy + dirU.y * ou + dirV.y * ov);
    outLums[i] = lo;
    outSum += lo;
  }

  const meanCav = cavSum * 0.125;
  const meanOut = outSum * 0.125;
  const ringContrast = meanCav - meanOut;
  if (ringContrast < 24) return false;

  let cavOk = 0;
  let outOk = 0;
  for (let i = 0; i < 8; i++) {
    if (cavLums[i] > meanOut + ringContrast * 0.35) cavOk++;
    if (outLums[i] < meanCav - ringContrast * 0.35) outOk++;
  }
  if (cavOk < 7 || outOk < 7) return false;

  let ctrSum = 0;
  for (let i = 0; i < 5; i++) {
    const su = CENTER_OFFSETS[i][0] * outerPx;
    const sv = CENTER_OFFSETS[i][1] * outerPx;
    ctrSum += sampleGrayBilinear(data, srcW, srcH, cx + dirU.x * su + dirV.x * sv, cy + dirU.y * su + dirV.y * sv);
  }
  const meanCtr = ctrSum * 0.2;

  if (expectHollow) {
    return (meanCtr - meanOut) > ringContrast * 0.48 && meanCtr > meanCav - ringContrast * 0.45;
  }
  return (meanCav - meanCtr) > ringContrast * 0.48;
}

function cornerAngleXY(prev, curr, next) {
  const ax = prev.x - curr.x;
  const ay = prev.y - curr.y;
  const bx = next.x - curr.x;
  const by = next.y - curr.y;
  const la = Math.hypot(ax, ay);
  const lb = Math.hypot(bx, by);
  if (la < 1e-4 || lb < 1e-4) return 0;
  const cos = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (la * lb)));
  return Math.acos(cos) * (180 / Math.PI);
}

function tryRelockPrevQuad(imageData, prevQuad, expectedMode) {
  if (!prevQuad || prevQuad.hasPredicted) return null;
  if (!Array.isArray(prevQuad.refinedCenters) || prevQuad.refinedCenters.length !== 4) return null;
  if (!Array.isArray(prevQuad.approxOuterPxs) || prevQuad.approxOuterPxs.length !== 4) return null;
  const { width: srcW, height: srcH, data } = imageData;
  if (prevQuad.srcW !== srcW || prevQuad.srcH !== srcH) return null;

  const mode = prevQuad.mode;
  if (mode !== 'rgb-grid' && mode !== 'ofdm-2d') return null;
  if (expectedMode !== 'auto' && expectedMode !== mode) return null;

  const isHollow = mode === 'rgb-grid'
    ? [false, false, true, false]
    : [false, true, true, true];

  const prevPts = prevQuad.refinedCenters;
  const refinedCenters = new Array(4);
  const nextOuterPxs = new Array(4);
  const meta = { allEdgesValid: false, outerPx: 0 };

  let minOuter = Infinity;
  let maxOuter = 0;

  for (let i = 0; i < 4; i++) {
    const pt = prevPts[i];
    const approxOuterPx = prevQuad.approxOuterPxs[i];
    if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y) || !Number.isFinite(approxOuterPx)) return null;
    if (approxOuterPx < 6 || approxOuterPx > Math.min(srcW, srcH) * 0.5) return null;

    const prev = prevPts[(i + 3) % 4];
    const next = prevPts[(i + 1) % 4];
    const dirU = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, next.x, next.y)
      : unitVec(pt.x, pt.y, prev.x, prev.y);
    const dirV = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, prev.x, prev.y)
      : unitVec(pt.x, pt.y, next.x, next.y);

    const refined = refineFinderCenter(data, srcW, srcH, pt.x, pt.y, approxOuterPx, isHollow[i], dirU, dirV, meta);
    if (!meta.allEdgesValid) return null;
    if (Math.hypot(refined.x - pt.x, refined.y - pt.y) > approxOuterPx * 0.9) return null;
    if (meta.outerPx < approxOuterPx * 0.65 || meta.outerPx > approxOuterPx * 1.35) return null;

    if (!verifyFinderSignature(data, srcW, srcH, refined.x, refined.y, meta.outerPx, dirU, dirV, isHollow[i])) {
      return null;
    }

    refinedCenters[i] = refined;
    // Blend outerPx gently so scale tracks smooth camera approach/retreat without jitter
    nextOuterPxs[i] = approxOuterPx * 0.5 + meta.outerPx * 0.5;
    if (meta.outerPx < minOuter) minOuter = meta.outerPx;
    if (meta.outerPx > maxOuter) maxOuter = meta.outerPx;
  }

  if (maxOuter / Math.max(1e-3, minOuter) > 2.2) return null;
  if (!cornersWithinBounds(refinedCenters, srcW, srcH, 0.01) || !isConvexRefinedQuad(refinedCenters)) {
    return null;
  }

  const sides = new Array(4);
  for (let i = 0; i < 4; i++) {
    const p0 = refinedCenters[i];
    const p1 = refinedCenters[(i + 1) % 4];
    const ang = cornerAngleXY(refinedCenters[(i + 3) % 4], p0, p1);
    if (ang < 38 || ang > 142) return null;
    sides[i] = Math.hypot(p1.x - p0.x, p1.y - p0.y);
  }
  const minSideLen = Math.min(...sides);
  const maxSideLen = Math.max(...sides);
  if (minSideLen < maxOuter * 1.25) return null;
  if (maxSideLen / minSideLen > 2.9) return null;
  const oppA = Math.max(sides[0], sides[2]) / Math.min(sides[0], sides[2]);
  const oppB = Math.max(sides[1], sides[3]) / Math.min(sides[1], sides[3]);
  if (oppA > 2.1 || oppB > 2.1) return null;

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

  return {
    mode,
    Hunit,
    refinedCenters,
    hasPredicted: false,
    approxOuterPxs: nextOuterPxs,
    srcW,
    srcH,
    fastPath: true,
  };
}

export function cornersWithinBounds(corners, srcW, srcH, marginFrac = 0.04) {
  if (!corners || corners.length !== 4) return false;
  const mx = srcW * marginFrac;
  const my = srcH * marginFrac;
  for (let i = 0; i < 4; i++) {
    const p = corners[i];
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
    if (p.x < -mx || p.x > srcW + mx || p.y < -my || p.y > srcH + my) return false;
  }
  return true;
}

function isConvexRefinedQuad(pts) {
  for (let i = 0; i < 4; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % 4];
    const p2 = pts[(i + 2) % 4];
    const c = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if (c <= 0) return false;
  }
  return true;
}

/**
 * Finds the best fiducial quad in an ImageData frame and computes its sub-pixel
 * unit homography mapping finder centers (0,0),(1,0),(1,1),(0,1) to image pixels.
 * @param {ImageData} imageData
 * @param {object} [options]
 * @param {'auto'|'rgb-grid'|'ofdm-2d'} [options.expectedMode='auto']
 * @param {number} [options.maxDim=560]
 * @param {object|null} [options.prevQuad=null]
 * @returns {{ mode: 'rgb-grid'|'ofdm-2d', Hunit: Float64Array, refinedCenters: Array<{x:number,y:number}>, hasPredicted: boolean, approxOuterPxs: number[], srcW: number, srcH: number, fastPath: boolean }|null}
 */
export function findFiducialQuad(imageData, options = {}) {
  if (!imageData || !imageData.data || !imageData.width || !imageData.height) return null;
  const expectedMode = options.expectedMode ?? 'auto';
  const maxDim = options.maxDim ?? 560;

  // Fast < 2 ms local re-lock path when a previous verified quad is supplied
  if (options.prevQuad) {
    const relocked = tryRelockPrevQuad(imageData, options.prevQuad, expectedMode);
    if (relocked) return relocked;
  }

  const work = buildGrayAndBinary(imageData, maxDim);
  const candidates = findFinderCandidates(work);
  const quad = selectBestQuad(candidates, work, expectedMode);
  if (!quad) return null;

  const { width: srcW, height: srcH, data } = imageData;
  const fullPts = quad.corners.map((p) => ({
    x: (p.cx + 0.5) * work.sx,
    y: (p.cy + 0.5) * work.sy,
    approxOuterPx: p.size * (FINDER_SIZE / Math.sqrt(24)) * Math.max(work.sx, work.sy),
    isHollow: p.kind === 'hollow',
  }));

  const approxOuterPxs = new Array(4);
  const meta = { allEdgesValid: false, outerPx: 0 };
  const refinedCenters = fullPts.map((pt, i) => {
    const prev = fullPts[(i + 3) % 4];
    const next = fullPts[(i + 1) % 4];
    const dirU = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, next.x, next.y)
      : unitVec(pt.x, pt.y, prev.x, prev.y);
    const dirV = (i === 0 || i === 2)
      ? unitVec(pt.x, pt.y, prev.x, prev.y)
      : unitVec(pt.x, pt.y, next.x, next.y);
    const r = refineFinderCenter(data, srcW, srcH, pt.x, pt.y, pt.approxOuterPx, pt.isHollow, dirU, dirV, meta);
    approxOuterPxs[i] = meta.allEdgesValid && meta.outerPx > 6 ? meta.outerPx : pt.approxOuterPx;
    return r;
  });

  if (!cornersWithinBounds(refinedCenters, srcW, srcH, 0.01) || !isConvexRefinedQuad(refinedCenters)) {
    return null;
  }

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

  return {
    mode: quad.mode,
    Hunit,
    refinedCenters,
    hasPredicted: quad.hasPredicted,
    approxOuterPxs,
    srcW,
    srcH,
    fastPath: false,
  };
}
