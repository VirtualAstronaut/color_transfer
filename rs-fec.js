/**
 * Shared GF(256) Shortened Reed-Solomon FEC Module (rs-fec.js)
 *
 * Primitive polynomial: 0x11D (x^8 + x^4 + x^3 + x^2 + 1), generator alpha = 2, FCR = 0.
 * Zero dependencies, precomputed log/exp tables, cached generator polynomials,
 * and preallocated scratch buffers for fast mobile-class decoding.
 *
 * Polynomial representation: highest degree first (cw[0] is x^(n-1), cw[n-1] is x^0).
 * Supports shortened RS(n, k) codewords with n = k + nsym <= 255.
 */

export const RS_MAX_CODEWORD = 255;

const PRIM_POLY = 0x11d;
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);

(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= PRIM_POLY;
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a, b) {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function gfDiv(a, b) {
  if (b === 0) throw new RangeError('GF(256) division by zero');
  if (a === 0) return 0;
  return GF_EXP[GF_LOG[a] + 255 - GF_LOG[b]];
}

const generatorCache = new Map();

function getGenerator(nsym) {
  let gen = generatorCache.get(nsym);
  if (gen) return gen;

  // g(x) = prod_{i=0}^{nsym-1} (x + alpha^i), stored high-degree first
  gen = new Uint8Array(nsym + 1);
  gen[0] = 1;
  let deg = 0;
  for (let i = 0; i < nsym; i++) {
    const root = GF_EXP[i];
    // Multiply gen by (x + root)
    for (let j = deg; j >= 0; j--) {
      if (gen[j] !== 0) {
        gen[j + 1] ^= gfMul(gen[j], root);
      }
    }
    deg++;
  }
  generatorCache.set(nsym, gen);
  return gen;
}

// Preallocated reusable scratch buffers (grown on demand if nsym > 64)
let scratchCap = 64;
let syndBuf = new Uint8Array(scratchCap);
let errLocBuf = new Uint8Array(scratchCap + 1);
let oldLocBuf = new Uint8Array(scratchCap + 1);
let tmpLocBuf = new Uint8Array(scratchCap + 1);
let omegaBuf = new Uint8Array(scratchCap);
let errPosIdx = new Uint8Array(scratchCap);
let errPosExp = new Uint8Array(scratchCap);
let remBuf = new Uint8Array(scratchCap);
let workCwBuf = new Uint8Array(RS_MAX_CODEWORD);

function ensureScratch(nsym) {
  if (nsym <= scratchCap) return;
  scratchCap = nsym;
  syndBuf = new Uint8Array(scratchCap);
  errLocBuf = new Uint8Array(scratchCap + 1);
  oldLocBuf = new Uint8Array(scratchCap + 1);
  tmpLocBuf = new Uint8Array(scratchCap + 1);
  omegaBuf = new Uint8Array(scratchCap);
  errPosIdx = new Uint8Array(scratchCap);
  errPosExp = new Uint8Array(scratchCap);
  remBuf = new Uint8Array(scratchCap);
}

/**
 * Computes systematic RS(n, k) codeword bytes into `out` (length k + nsym <= 255).
 * @param {Uint8Array} msg Message bytes (length k)
 * @param {number} nsym Number of parity bytes (even, >= 2)
 * @param {Uint8Array} [out] Optional destination buffer of length >= msg.length + nsym
 * @returns {Uint8Array} Encoded codeword (message followed by nsym parity bytes)
 */
export function rsEncode(msg, nsym, out) {
  const k = msg.length;
  const n = k + nsym;
  if (!Number.isInteger(nsym) || nsym < 2 || (nsym & 1) !== 0) {
    throw new RangeError(`nsym must be an even integer >= 2 (got ${nsym})`);
  }
  if (n > RS_MAX_CODEWORD) {
    throw new RangeError(`Codeword length ${n} exceeds RS GF(256) limit (${RS_MAX_CODEWORD})`);
  }

  ensureScratch(nsym);
  const gen = getGenerator(nsym);
  const dst = out || new Uint8Array(n);
  dst.set(msg, 0);

  remBuf.fill(0, 0, nsym);
  for (let i = 0; i < k; i++) {
    const coef = msg[i] ^ remBuf[0];
    // Shift remainder left by 1 byte
    for (let j = 0; j < nsym - 1; j++) {
      remBuf[j] = remBuf[j + 1];
    }
    remBuf[nsym - 1] = 0;
    if (coef !== 0) {
      const logCoef = GF_LOG[coef];
      for (let j = 0; j < nsym; j++) {
        const gj = gen[j + 1];
        if (gj !== 0) {
          remBuf[j] ^= GF_EXP[logCoef + GF_LOG[gj]];
        }
      }
    }
  }

  for (let j = 0; j < nsym; j++) {
    dst[k + j] = remBuf[j];
  }
  return dst;
}

function computeSyndromes(cw, n, nsym, out) {
  let hasError = 0;
  for (let i = 0; i < nsym; i++) {
    const root = GF_EXP[i];
    const logRoot = i;
    let val = cw[0];
    for (let j = 1; j < n; j++) {
      val = (val === 0 ? 0 : GF_EXP[GF_LOG[val] + logRoot]) ^ cw[j];
    }
    out[i] = val;
    hasError |= val;
  }
  return hasError !== 0;
}

/**
 * Decodes a shortened RS(n, k) codeword in-place into `outMsg` (if provided).
 * Uses Berlekamp-Massey + Chien search + Forney correction (FCR = 0) with post-syndrome check.
 *
 * @param {Uint8Array} codeword Received codeword of length n <= 255
 * @param {number} nsym Number of parity bytes (even, >= 2)
 * @param {Uint8Array} [outMsg] Optional message output buffer of length k = n - nsym
 * @param {number} [outOffset=0] Starting offset inside outMsg
 * @returns {{ ok: boolean, correctedBytes: number, msg?: Uint8Array }}
 */
export function rsDecode(codeword, nsym, outMsg = null, outOffset = 0) {
  const n = codeword.length;
  const k = n - nsym;
  if (k < 0 || n > RS_MAX_CODEWORD || nsym < 2 || (nsym & 1) !== 0) {
    return { ok: false, correctedBytes: 0 };
  }

  ensureScratch(nsym);
  const t = nsym >>> 1;

  // Step 1: Syndromes (fast path when codeword is error-free)
  if (!computeSyndromes(codeword, n, nsym, syndBuf)) {
    if (outMsg) {
      outMsg.set(codeword.subarray(0, k), outOffset);
      return { ok: true, correctedBytes: 0 };
    }
    return { ok: true, correctedBytes: 0, msg: codeword.slice(0, k) };
  }

  // Step 2: Berlekamp-Massey -> error locator Lambda(x) ascending degree
  errLocBuf.fill(0, 0, nsym + 1);
  oldLocBuf.fill(0, 0, nsym + 1);
  errLocBuf[0] = 1;
  oldLocBuf[0] = 1;
  let degC = 0;
  let degB = 0;
  let L = 0;
  let m = 1;
  let b = 1;

  for (let step = 0; step < nsym; step++) {
    let d = syndBuf[step];
    for (let i = 1; i <= L; i++) {
      const ci = errLocBuf[i];
      const si = syndBuf[step - i];
      if (ci !== 0 && si !== 0) {
        d ^= GF_EXP[GF_LOG[ci] + GF_LOG[si]];
      }
    }

    if (d === 0) {
      m++;
      continue;
    }

    // Save current Lambda into tmp
    for (let i = 0; i <= degC; i++) tmpLocBuf[i] = errLocBuf[i];
    const prevDegC = degC;

    const coef = gfDiv(d, b);
    const logCoef = GF_LOG[coef];
    const limit = degB + m;
    if (limit > nsym) return { ok: false, correctedBytes: 0 };
    for (let i = 0; i <= degB; i++) {
      const bi = oldLocBuf[i];
      if (bi !== 0) {
        errLocBuf[i + m] ^= GF_EXP[logCoef + GF_LOG[bi]];
      }
    }
    if (limit > degC) degC = limit;
    while (degC > 0 && errLocBuf[degC] === 0) degC--;

    if (2 * L <= step) {
      L = step + 1 - L;
      for (let i = 0; i <= prevDegC; i++) oldLocBuf[i] = tmpLocBuf[i];
      degB = prevDegC;
      b = d;
      m = 1;
    } else {
      m++;
    }
  }

  if (L === 0 || L > t || degC !== L) {
    return { ok: false, correctedBytes: 0 };
  }

  // Step 3: Chien search for roots alpha^(-p) of Lambda(x), p in [0, n-1]
  let errCount = 0;
  for (let p = 0; p < n; p++) {
    const xInvExp = (255 - p) % 255;
    let sum = errLocBuf[0];
    for (let i = 1; i <= L; i++) {
      const ci = errLocBuf[i];
      if (ci !== 0) {
        sum ^= GF_EXP[GF_LOG[ci] + ((xInvExp * i) % 255)];
      }
    }
    if (sum === 0) {
      if (errCount >= L) return { ok: false, correctedBytes: 0 };
      errPosExp[errCount] = p;
      errPosIdx[errCount] = n - 1 - p;
      errCount++;
    }
  }

  if (errCount !== L) {
    return { ok: false, correctedBytes: 0 };
  }

  // Step 4: Error evaluator Omega(x) = S(x) * Lambda(x) mod x^nsym
  for (let i = 0; i < nsym; i++) {
    let val = 0;
    const maxJ = i < L ? i : L;
    for (let j = 0; j <= maxJ; j++) {
      const cj = errLocBuf[j];
      const sj = syndBuf[i - j];
      if (cj !== 0 && sj !== 0) {
        val ^= GF_EXP[GF_LOG[cj] + GF_LOG[sj]];
      }
    }
    omegaBuf[i] = val;
  }

  // Step 5: Forney algorithm (FCR = 0 -> Y_j = X_j * Omega(X_j^-1) / Lambda'(X_j^-1))
  workCwBuf.set(codeword, 0);
  let corrected = 0;

  for (let j = 0; j < errCount; j++) {
    const p = errPosExp[j];
    const xInvExp = (255 - p) % 255;

    let num = omegaBuf[0];
    for (let i = 1; i < nsym; i++) {
      const oi = omegaBuf[i];
      if (oi !== 0) {
        num ^= GF_EXP[GF_LOG[oi] + ((xInvExp * i) % 255)];
      }
    }

    let den = 0;
    for (let i = 1; i <= L; i += 2) {
      const ci = errLocBuf[i];
      if (ci !== 0) {
        den ^= GF_EXP[GF_LOG[ci] + ((xInvExp * (i - 1)) % 255)];
      }
    }

    if (den === 0) return { ok: false, correctedBytes: 0 };

    const mag = num === 0 ? 0 : gfMul(GF_EXP[p], gfDiv(num, den));
    if (mag !== 0) {
      workCwBuf[errPosIdx[j]] ^= mag;
      corrected++;
    }
  }

  // Step 6: Verify all syndromes vanish after correction
  if (computeSyndromes(workCwBuf, n, nsym, syndBuf)) {
    return { ok: false, correctedBytes: 0 };
  }

  if (outMsg) {
    outMsg.set(workCwBuf.subarray(0, k), outOffset);
    return { ok: true, correctedBytes: corrected };
  }
  return { ok: true, correctedBytes: corrected, msg: workCwBuf.slice(0, k) };
}
