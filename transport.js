/**
 * Layer 1: Transport & LT Fountain Coding Engine (transport.js)
 *
 * Completely independent of pixels, canvases, cameras, or modulation schemes.
 * Exchanges strictly binary Uint8Array packets with any Layer-2 PHY module.
 *
 * Packet format v2 (fixed length = 10 + N bytes):
 *   [transferId: 2B][verFlags: 1B][idField: 2B][degree: 1B][payload: N bytes][crc32: 4B]
 *
 * verFlags = (PROTOCOL_VERSION << 4) | packetType:
 *   0x20 (PKT_TYPE_META):       idField = (metaChunkIndex << 8) | metaChunkCount, degree = 0
 *   0x21 (PKT_TYPE_SYSTEMATIC): idField = blockIndex (0..K-1), degree = 1
 *   0x22 (PKT_TYPE_REPAIR):     idField = seed (uint16), degree = 1..255
 */

export const PROTOCOL_VERSION = 2;
export const PKT_TYPE_META = 0;
export const PKT_TYPE_SYSTEMATIC = 1;
export const PKT_TYPE_REPAIR = 2;

export const PACKET_HEADER_SIZE = 6;
export const PACKET_TRAILER_SIZE = 4;
export const PACKET_OVERHEAD = PACKET_HEADER_SIZE + PACKET_TRAILER_SIZE; // 10 bytes

const METADATA_MAGIC_0 = 0x4f; // 'O'
const METADATA_MAGIC_1 = 0x54; // 'T'
const METADATA_VERSION = 2;
const FLAG_GZIP = 0x01;
const METADATA_FIXED_SIZE = 54;
const MAX_DEGREE = 255;
const MAX_PRE_META_DROPLETS = 16384;
const MAX_TRANSFER_HISTORY = 4;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

// --- CRC-32 (IEEE 802.3) ---

const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  }
  CRC32_TABLE[i] = c >>> 0;
}

/**
 * Computes IEEE 802.3 CRC-32 over a slice of a Uint8Array.
 * @param {Uint8Array} bytes
 * @param {number} [offset=0]
 * @param {number} [length=bytes.length - offset]
 * @returns {number} Unsigned 32-bit CRC value
 */
export function crc32(bytes, offset = 0, length = bytes.length - offset) {
  let crc = 0xffffffff;
  const end = offset + length;
  for (let i = offset; i < end; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

// --- SHA-256 (crypto.subtle primary, compact pure-JS fallback) ---

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function sha256Fallback(bytes) {
  const len = bytes.length;
  const bitLenHi = Math.floor((len * 8) / 0x100000000);
  const bitLenLo = (len * 8) >>> 0;
  const paddedLen = Math.ceil((len + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[len] = 0x80;
  const dv = new DataView(padded.buffer);
  dv.setUint32(paddedLen - 8, bitLenHi, false);
  dv.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = dv.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const outDv = new DataView(out.buffer);
  outDv.setUint32(0, h0, false);
  outDv.setUint32(4, h1, false);
  outDv.setUint32(8, h2, false);
  outDv.setUint32(12, h3, false);
  outDv.setUint32(16, h4, false);
  outDv.setUint32(20, h5, false);
  outDv.setUint32(24, h6, false);
  outDv.setUint32(28, h7, false);
  return out;
}

/**
 * Computes SHA-256 digest using Web Crypto API when available, with pure-JS fallback.
 * @param {Uint8Array} bytes
 * @returns {Promise<Uint8Array>}
 */
export async function sha256(bytes) {
  if (globalThis.crypto && globalThis.crypto.subtle && typeof globalThis.crypto.subtle.digest === 'function') {
    const buf = await globalThis.crypto.subtle.digest('SHA-256', bytes);
    return new Uint8Array(buf);
  }
  return sha256Fallback(bytes);
}

/**
 * Converts a byte array into a lowercase hexadecimal string.
 * @param {Uint8Array} bytes
 * @returns {string}
 */
export function bytesToHex(bytes) {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

function bytesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

// --- Native gzip Compression / Decompression ---

export function supportsGzip() {
  return typeof globalThis.CompressionStream === 'function' && typeof globalThis.DecompressionStream === 'function';
}

async function pipeStream(bytes, stream) {
  const writer = stream.writable.getWriter();
  const writePromise = writer.write(bytes).then(() => writer.close());
  const reader = stream.readable.getReader();
  const chunks = [];
  let total = 0;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  await writePromise;

  const result = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return result;
}

export async function gzipCompress(bytes) {
  if (!supportsGzip()) {
    throw new Error('CompressionStream gzip is not supported in this runtime');
  }
  return pipeStream(bytes, new globalThis.CompressionStream('gzip'));
}

export async function gzipDecompress(bytes) {
  if (!supportsGzip()) {
    throw new Error('DecompressionStream gzip is not supported in this runtime');
  }
  return pipeStream(bytes, new globalThis.DecompressionStream('gzip'));
}

// --- Deterministic PRNG & Robust Soliton-like Degree Distribution ---

/**
 * Mulberry32 deterministic PRNG seeded with a 32-bit integer (handles seed 0 cleanly).
 * @param {number} seed
 * @returns {() => number} Returns uniform float in [0, 1)
 */
export function createRng(seed) {
  let state = ((seed >>> 0) ^ 0x9e3779b9) >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const cdfCache = new Map();

function getSolitonCdf(k) {
  const maxD = Math.min(k, MAX_DEGREE);
  const cached = cdfCache.get(k);
  if (cached) return cached;

  const weights = new Float64Array(maxD);

  if (k <= 1) {
    weights[0] = 1;
  } else if (k === 2) {
    weights[0] = 0.45;
    weights[1] = 0.55;
  } else if (k <= 8) {
    weights[0] = 0.30;
    weights[1] = 0.42;
    let tailSum = 0;
    for (let d = 3; d <= maxD; d++) {
      tailSum += 1 / (d * (d - 1));
    }
    const remaining = 0.28;
    for (let d = 3; d <= maxD; d++) {
      weights[d - 1] = (remaining * (1 / (d * (d - 1)))) / tailSum;
    }
  } else {
    // Robust Soliton distribution tuned for small-to-large optical block counts K
    const c = 0.08;
    const delta = 0.15;
    const R = c * Math.log(k / delta) * Math.sqrt(k);
    const spike = Math.max(2, Math.min(maxD, Math.round(k / R)));

    for (let d = 1; d <= maxD; d++) {
      const rho = d === 1 ? 1 / k : 1 / (d * (d - 1));
      let tau = 0;
      if (d < spike) {
        tau = R / (d * k);
      } else if (d === spike) {
        tau = (R * Math.log(R / delta)) / k;
      }
      weights[d - 1] = rho + tau;
    }

    // Guarantee a modest degree-1 ripple floor for fast startup without feedback
    let sum = 0;
    for (let i = 0; i < maxD; i++) sum += weights[i];
    const minDeg1 = 0.06 * sum;
    if (weights[0] < minDeg1) weights[0] = minDeg1;
  }

  let total = 0;
  for (let i = 0; i < maxD; i++) total += weights[i];

  const cdf = new Float64Array(maxD);
  let acc = 0;
  for (let i = 0; i < maxD; i++) {
    acc += weights[i] / total;
    cdf[i] = acc;
  }
  cdf[maxD - 1] = 1.0;

  if (cdfCache.size > 64) cdfCache.clear();
  cdfCache.set(k, cdf);
  return cdf;
}

/**
 * Samples a droplet degree in [1, min(k, 255)] from a Robust Soliton-like CDF.
 * @param {() => number} rng
 * @param {number} k
 * @returns {number}
 */
export function sampleDegree(rng, k) {
  if (k <= 1) return 1;
  const cdf = getSolitonCdf(k);
  const u = rng();
  let lo = 0;
  let hi = cdf.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (u <= cdf[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo + 1;
}

/**
 * Deterministically picks `degree` distinct source block indices in [0, k).
 * Uses a domain-separated PRNG seed so degree and block indices stay decoupled.
 * @param {number} seed
 * @param {number} degree
 * @param {number} k
 * @returns {number[]}
 */
export function selectBlockIndices(seed, degree, k) {
  if (k <= 0 || degree <= 0) return [];
  const d = Math.min(degree, k);
  if (d === k) {
    const all = new Array(k);
    for (let i = 0; i < k; i++) all[i] = i;
    return all;
  }

  const rng = createRng((seed ^ 0x5a5a5a5a) >>> 0);
  if (d === 1) {
    return [Math.floor(rng() * k)];
  }

  if (d <= k / 3) {
    const picked = new Set();
    const out = new Array(d);
    let count = 0;
    while (count < d) {
      const idx = Math.floor(rng() * k);
      if (!picked.has(idx)) {
        picked.add(idx);
        out[count++] = idx;
      }
    }
    return out;
  }

  // Sparse Fisher-Yates for high degree relative to K
  const swaps = new Map();
  const out = new Array(d);
  for (let i = 0; i < d; i++) {
    const j = i + Math.floor(rng() * (k - i));
    const valJ = swaps.has(j) ? swaps.get(j) : j;
    const valI = swaps.has(i) ? swaps.get(i) : i;
    out[i] = valJ;
    swaps.set(j, valI);
  }
  return out;
}

// --- Metadata Serialization ---

function serializeMetadata(meta) {
  const filenameBytes = textEncoder.encode(meta.filename);
  const mimeBytes = textEncoder.encode(meta.mimeType);
  const totalLen = METADATA_FIXED_SIZE + filenameBytes.length + mimeBytes.length;
  if (totalLen > 65535) {
    throw new Error('Metadata exceeds maximum serialized length (65535 bytes)');
  }

  const buf = new Uint8Array(totalLen);
  const dv = new DataView(buf.buffer);
  dv.setUint8(0, METADATA_MAGIC_0);
  dv.setUint8(1, METADATA_MAGIC_1);
  dv.setUint8(2, METADATA_VERSION);
  dv.setUint8(3, meta.compressed ? FLAG_GZIP : 0);
  dv.setUint32(4, meta.originalSize >>> 0, false);
  dv.setUint32(8, meta.compressedSize >>> 0, false);
  dv.setUint32(12, meta.blockCount >>> 0, false);
  dv.setUint16(16, meta.blockSize & 0xffff, false);
  buf.set(meta.sha256, 18);
  dv.setUint16(50, filenameBytes.length, false);
  dv.setUint16(52, mimeBytes.length, false);
  buf.set(filenameBytes, METADATA_FIXED_SIZE);
  buf.set(mimeBytes, METADATA_FIXED_SIZE + filenameBytes.length);
  return buf;
}

function deserializeMetadata(buf) {
  if (buf.length < METADATA_FIXED_SIZE) return null;
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint8(0) !== METADATA_MAGIC_0 || dv.getUint8(1) !== METADATA_MAGIC_1) return null;
  if (dv.getUint8(2) !== METADATA_VERSION) return null;

  const flags = dv.getUint8(3);
  const originalSize = dv.getUint32(4, false);
  const compressedSize = dv.getUint32(8, false);
  const blockCount = dv.getUint32(12, false);
  const blockSize = dv.getUint16(16, false);
  const hashBytes = buf.slice(18, 50);
  const filenameLen = dv.getUint16(50, false);
  const mimeLen = dv.getUint16(52, false);

  if (METADATA_FIXED_SIZE + filenameLen + mimeLen > buf.length) return null;
  if (blockCount > 0 && blockSize === 0) return null;
  if (compressedSize > 0 && blockCount === 0) return null;

  const filename = textDecoder.decode(buf.subarray(METADATA_FIXED_SIZE, METADATA_FIXED_SIZE + filenameLen));
  const mimeType = textDecoder.decode(
    buf.subarray(METADATA_FIXED_SIZE + filenameLen, METADATA_FIXED_SIZE + filenameLen + mimeLen),
  );

  return {
    version: METADATA_VERSION,
    compressed: (flags & FLAG_GZIP) !== 0,
    originalSize,
    compressedSize,
    blockCount,
    blockSize,
    sha256: hashBytes,
    sha256Hex: bytesToHex(hashBytes),
    filename,
    mimeType: mimeType || 'application/octet-stream',
  };
}

function wrapPacket(transferId, packetType, idField, degree, payloadBytes) {
  const packet = new Uint8Array(PACKET_OVERHEAD + payloadBytes.length);
  const dv = new DataView(packet.buffer);
  const verFlags = ((PROTOCOL_VERSION & 0x0f) << 4) | (packetType & 0x0f);
  dv.setUint16(0, transferId & 0xffff, false);
  dv.setUint8(2, verFlags);
  dv.setUint16(3, idField & 0xffff, false);
  dv.setUint8(5, degree & 0xff);
  packet.set(payloadBytes, PACKET_HEADER_SIZE);
  const checksum = crc32(packet, 0, PACKET_HEADER_SIZE + payloadBytes.length);
  dv.setUint32(PACKET_HEADER_SIZE + payloadBytes.length, checksum, false);
  return packet;
}

function randomTransferId() {
  if (globalThis.crypto && typeof globalThis.crypto.getRandomValues === 'function') {
    const arr = new Uint16Array(1);
    globalThis.crypto.getRandomValues(arr);
    return arr[0] === 0 ? 1 : arr[0];
  }
  return Math.max(1, Math.floor(Math.random() * 65535));
}

function xorInto(target, source) {
  for (let i = 0; i < target.length; i++) {
    target[i] ^= source[i];
  }
}

/**
 * Estimates optical transfer metrics for UI display.
 * @param {object} params
 * @param {number} params.compressedSize
 * @param {number} params.payloadBytes
 * @param {number} params.fps
 * @param {number} [params.overheadFactor=1.05]
 */
export function estimateTransfer({ compressedSize, payloadBytes, fps, overheadFactor = 1.05 }) {
  const blockCount = compressedSize === 0 ? 0 : Math.ceil(compressedSize / payloadBytes);
  const metaChunks = 1;
  const metaInterval = Math.max(4, Math.min(12, Math.round(Math.max(1, blockCount) / 4)));
  const estDataPackets = blockCount === 0 ? 0 : Math.ceil(blockCount * overheadFactor);
  const estMetaPackets = metaChunks + (estDataPackets > 0 ? Math.floor(estDataPackets / metaInterval) : 0);
  const totalFrames = Math.max(metaChunks, estDataPackets + estMetaPackets);
  const safeFps = Math.max(1, fps);
  return {
    blockCount,
    estDataPackets,
    estMetaPackets,
    totalFrames,
    estimatedSeconds: totalFrames / safeFps,
    rawKBps: (payloadBytes * safeFps) / 1024,
    effectiveKBps: blockCount === 0 ? 0 : (compressedSize / 1024) / (totalFrames / safeFps),
  };
}

// --- LT Fountain Code Encoder ---

export class FountainEncoder {
  /**
   * @param {object} init
   */
  constructor(init) {
    this.transferId = init.transferId;
    this.filename = init.filename;
    this.mimeType = init.mimeType;
    this.originalSize = init.originalSize;
    this.compressedSize = init.compressedSize;
    this.compressed = init.compressed;
    this.sha256 = init.sha256;
    this.sha256Hex = init.sha256Hex;
    this._payloadData = init.payloadData;
    this._blockSize = null;
    this._blockCount = 0;
    this._blocks = null;
    this._metaBytes = null;
    this._metaChunks = [];
    this._metaInterval = 8;
    this._frameCount = 0;
    this._dataCount = 0;
    this._sysIndex = 0;
    this._nextSeed = init.seedOffset;
    this._nextMetaIdx = 0;
    this._initialMetaRemaining = 0;
    this._seedOffset = init.seedOffset;
    this.lastPacketInfo = null;

    if (init.blockSize != null) {
      this._prepare(init.blockSize);
    }
  }

  /**
   * Creates and prepares a FountainEncoder asynchronously (SHA-256 + optional gzip).
   * @param {Uint8Array|ArrayBuffer} input
   * @param {object} [options]
   * @param {string} [options.filename='transfer.bin']
   * @param {string} [options.mimeType='application/octet-stream']
   * @param {boolean} [options.compress=true]
   * @param {number|null} [options.blockSize=null]
   * @param {number|null} [options.transferId=null]
   * @param {number|null} [options.seedOffset=null]
   * @returns {Promise<FountainEncoder>}
   */
  static async create(input, options = {}) {
    const raw = input instanceof Uint8Array ? input : new Uint8Array(input);
    const filename = options.filename || 'transfer.bin';
    const mimeType = options.mimeType || 'application/octet-stream';
    const wantCompress = options.compress !== false;
    const transferId = options.transferId != null ? (options.transferId & 0xffff) : randomTransferId();
    const seedOffset = options.seedOffset != null ? (options.seedOffset & 0xffff) : randomTransferId();

    const digest = await sha256(raw);
    let payloadData = raw;
    let compressed = false;

    if (wantCompress && supportsGzip() && raw.length > 0) {
      try {
        const gz = await gzipCompress(raw);
        // Only keep gzip if it meaningfully shrinks the payload (>= 2% saved)
        if (gz.length < raw.length * 0.98) {
          payloadData = gz;
          compressed = true;
        }
      } catch {
        // Gracefully fall back to uncompressed bytes
      }
    }

    return new FountainEncoder({
      transferId,
      filename,
      mimeType,
      originalSize: raw.length,
      compressedSize: payloadData.length,
      compressed,
      sha256: digest,
      sha256Hex: bytesToHex(digest),
      payloadData,
      blockSize: options.blockSize ?? null,
      seedOffset,
    });
  }

  _prepare(payloadBytes) {
    if (!Number.isInteger(payloadBytes) || payloadBytes < 16) {
      throw new RangeError(`payloadBytes must be an integer >= 16 (got ${payloadBytes})`);
    }
    this._blockSize = payloadBytes;
    const data = this._payloadData;
    this._blockCount = data.length === 0 ? 0 : Math.ceil(data.length / payloadBytes);
    this._blocks = new Array(this._blockCount);

    for (let i = 0; i < this._blockCount; i++) {
      const block = new Uint8Array(payloadBytes);
      const start = i * payloadBytes;
      const end = Math.min(start + payloadBytes, data.length);
      block.set(data.subarray(start, end), 0);
      this._blocks[i] = block;
    }

    this._metaBytes = serializeMetadata({
      compressed: this.compressed,
      originalSize: this.originalSize,
      compressedSize: this.compressedSize,
      blockCount: this._blockCount,
      blockSize: payloadBytes,
      sha256: this.sha256,
      filename: this.filename,
      mimeType: this.mimeType,
    });

    const chunkCap = payloadBytes - 2; // reserve 2 bytes for totalMetaLen
    const metaChunkCount = Math.ceil(this._metaBytes.length / chunkCap);
    if (metaChunkCount > 255) {
      throw new Error('Metadata too large to split into control packets');
    }

    this._metaChunks = new Array(metaChunkCount);
    for (let i = 0; i < metaChunkCount; i++) {
      const chunkPayload = new Uint8Array(payloadBytes);
      const dv = new DataView(chunkPayload.buffer);
      dv.setUint16(0, this._metaBytes.length, false);
      const start = i * chunkCap;
      const end = Math.min(start + chunkCap, this._metaBytes.length);
      chunkPayload.set(this._metaBytes.subarray(start, end), 2);
      this._metaChunks[i] = chunkPayload;
    }

    this._metaInterval = Math.max(4, Math.min(12, Math.round(Math.max(1, this._blockCount) / 4)));
    this._initialMetaRemaining = metaChunkCount;
    this._nextMetaIdx = 0;
    this._frameCount = 0;
    this._dataCount = 0;
    this._sysIndex = 0;
    this._nextSeed = this._seedOffset;
  }

  getMetadata() {
    return {
      transferId: this.transferId,
      filename: this.filename,
      mimeType: this.mimeType,
      originalSize: this.originalSize,
      compressedSize: this.compressedSize,
      compressed: this.compressed,
      blockCount: this._blockCount,
      blockSize: this._blockSize,
      metaChunkCount: this._metaChunks.length,
      sha256Hex: this.sha256Hex,
      frameCount: this._frameCount,
      dataCount: this._dataCount,
      protocolVersion: PROTOCOL_VERSION,
    };
  }

  reset() {
    this._frameCount = 0;
    this._dataCount = 0;
    this._sysIndex = 0;
    this._nextSeed = this._seedOffset;
    this._nextMetaIdx = 0;
    this._initialMetaRemaining = this._metaChunks.length;
    this.lastPacketInfo = null;
  }

  /**
   * Emits the next encoded packet:
   *   - Control metadata packet (PKT_TYPE_META)
   *   - Phase 1 Systematic raw source block 0..K-1 (PKT_TYPE_SYSTEMATIC, degree=1)
   *   - Phase 2+ Robust Soliton LT repair droplet (PKT_TYPE_REPAIR, degree=1..255)
   * @param {number} payloadBytes Number of payload bytes (excluding 10B header/CRC overhead)
   * @returns {Uint8Array} Exact packet of length (10 + payloadBytes)
   */
  nextPacket(payloadBytes) {
    if (this._blockSize === null) {
      this._prepare(payloadBytes);
    } else if (payloadBytes !== this._blockSize) {
      throw new Error(`Encoder locked to payloadBytes=${this._blockSize}; create a new encoder for ${payloadBytes}`);
    }

    const metaCount = this._metaChunks.length;
    const emitInitialMeta = this._initialMetaRemaining > 0;
    const emitPeriodicMeta =
      this._blockCount === 0 ||
      (this._dataCount > 0 && (this._frameCount % (this._metaInterval + 1)) === 0);

    if (emitInitialMeta || emitPeriodicMeta) {
      const chunkIdx = this._nextMetaIdx % metaCount;
      this._nextMetaIdx = (chunkIdx + 1) % metaCount;
      if (emitInitialMeta) this._initialMetaRemaining--;

      const idField = ((chunkIdx & 0xff) << 8) | (metaCount & 0xff);
      const packet = wrapPacket(this.transferId, PKT_TYPE_META, idField, 0, this._metaChunks[chunkIdx]);
      this.lastPacketInfo = {
        type: 'meta',
        phase: 'meta',
        frameIndex: this._frameCount++,
        seed: idField,
        degree: 0,
        metaChunkIndex: chunkIdx,
        metaChunkCount: metaCount,
        indices: [],
      };
      return packet;
    }

    // Phase 1: Systematic Pass (blocks 0 .. min(K, 65536) - 1 emitted once in order)
    const sysLimit = Math.min(this._blockCount, 65536);
    if (this._sysIndex < sysLimit) {
      const blockIndex = this._sysIndex++;
      const packet = wrapPacket(this.transferId, PKT_TYPE_SYSTEMATIC, blockIndex, 1, this._blocks[blockIndex]);
      this._dataCount++;
      this.lastPacketInfo = {
        type: 'data',
        phase: 'systematic',
        frameIndex: this._frameCount++,
        blockIndex,
        seed: blockIndex,
        degree: 1,
        indices: [blockIndex],
      };
      return packet;
    }

    // Phase 2+: Robust Soliton LT repair droplets
    const seed = this._nextSeed & 0xffff;
    this._nextSeed = (this._nextSeed + 1) & 0xffff;

    const degreeRng = createRng(seed);
    const degree = sampleDegree(degreeRng, this._blockCount);
    const indices = selectBlockIndices(seed, degree, this._blockCount);

    const payload = new Uint8Array(this._blockSize);
    for (let i = 0; i < indices.length; i++) {
      xorInto(payload, this._blocks[indices[i]]);
    }

    const packet = wrapPacket(this.transferId, PKT_TYPE_REPAIR, seed, degree, payload);
    this._dataCount++;
    this.lastPacketInfo = {
      type: 'data',
      phase: 'repair',
      frameIndex: this._frameCount++,
      seed,
      degree,
      indices,
    };
    return packet;
  }
}

// --- LT Fountain Code Peeling Decoder ---

export class FountainDecoder {
  constructor() {
    this.reset();
  }

  reset() {
    this.transferId = null;
    this.metadata = null;
    this._blocks = null;
    this._decoded = null;
    this._receivedCount = 0;
    this._blockToDroplets = null;
    this._bufferedDroplets = new Set();
    this._seenSeeds = new Set();
    this._seenSystematic = new Set();
    this._preMetaDroplets = new Map();
    this._pendingMeta = new Map();
    this._completedTransferIds = new Set();
    this._isComplete = false;
    this._verified = null;
    this._file = null;
    this._finalizing = null;

    // Telemetry counters
    this.crcErrors = 0;
    this.versionErrors = 0;
    this.validPackets = 0;
    this.metaPackets = 0;
    this.duplicatePackets = 0;
    this.systematicPackets = 0;
    this.repairPackets = 0;
    this.uniqueDataPackets = 0;
    this.uniqueDataBytes = 0;
    this.lastTransferStartMs = null;
  }

  getState() {
    const needed = this.metadata ? this.metadata.blockCount : 0;
    const progress = this._isComplete ? 1 : (needed > 0 ? this._receivedCount / needed : 0);
    return {
      transferId: this.transferId,
      metadata: this.metadata,
      progress,
      received: this._receivedCount,
      needed,
      bufferedCount: this._bufferedDroplets.size,
      preMetaCount: this._preMetaDroplets.size,
      isComplete: this._isComplete,
      verified: this._verified,
      file: this._file,
      crcErrors: this.crcErrors,
      versionErrors: this.versionErrors,
      validPackets: this.validPackets,
      metaPackets: this.metaPackets,
      duplicatePackets: this.duplicatePackets,
      systematicPackets: this.systematicPackets,
      repairPackets: this.repairPackets,
      uniqueDataPackets: this.uniqueDataPackets,
      uniqueDataBytes: this.uniqueDataBytes,
    };
  }

  _result(extra) {
    const state = this.getState();
    return {
      accepted: false,
      duplicate: false,
      reason: 'unknown',
      type: null,
      transferId: state.transferId,
      metadata: state.metadata,
      progress: state.progress,
      received: state.received,
      needed: state.needed,
      bufferedCount: state.bufferedCount,
      isComplete: state.isComplete,
      verified: state.verified,
      file: state.file ?? undefined,
      ...extra,
    };
  }

  _initSession(transferId, metadata, preservePreMeta) {
    const savedPreMeta = preservePreMeta ? new Map(this._preMetaDroplets) : new Map();
    this.transferId = transferId;
    this.metadata = metadata;
    this._receivedCount = 0;
    this._isComplete = false;
    this._verified = null;
    this._file = null;
    this._finalizing = null;
    this._seenSeeds.clear();
    this._seenSystematic.clear();
    this._bufferedDroplets.clear();
    this._preMetaDroplets.clear();
    this.duplicatePackets = 0;
    this.systematicPackets = 0;
    this.repairPackets = 0;
    this.uniqueDataPackets = 0;
    this.uniqueDataBytes = 0;
    this.lastTransferStartMs = performance.now();

    const k = metadata.blockCount;
    this._blocks = new Array(k);
    this._decoded = new Uint8Array(k);
    this._blockToDroplets = new Array(k);
    for (let i = 0; i < k; i++) {
      this._blockToDroplets[i] = new Set();
    }

    // Drain any packets captured before metadata finished arriving
    for (const entry of savedPreMeta.values()) {
      if (entry.payload.length !== metadata.blockSize) continue;
      if (entry.pktType === PKT_TYPE_SYSTEMATIC) {
        this._absorbSystematic(entry.idField, entry.payload);
      } else {
        this._absorbDroplet(entry.idField, entry.degree, entry.payload);
      }
    }
  }

  _handleMetaPacket(transferId, idField, payload) {
    if (payload.length < 2) {
      return { ok: false, reason: 'invalid_meta' };
    }
    const chunkIndex = (idField >>> 8) & 0xff;
    const chunkCount = idField & 0xff;
    if (chunkCount === 0 || chunkIndex >= chunkCount) {
      return { ok: false, reason: 'invalid_meta' };
    }

    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    const totalMetaLen = dv.getUint16(0, false);
    const chunkCap = payload.length - 2;
    if (totalMetaLen < METADATA_FIXED_SIZE || totalMetaLen > chunkCount * chunkCap) {
      return { ok: false, reason: 'invalid_meta' };
    }

    if (this.transferId === transferId && this.metadata) {
      return { ok: true, alreadyHave: true };
    }
    if (this._isComplete && this.transferId === transferId) {
      return { ok: true, alreadyHave: true };
    }

    let entry = this._pendingMeta.get(transferId);
    if (!entry || entry.totalMetaLen !== totalMetaLen || entry.chunkCount !== chunkCount || entry.chunkCap !== chunkCap) {
      entry = {
        totalMetaLen,
        chunkCount,
        chunkCap,
        chunks: new Map(),
      };
      if (this._pendingMeta.size >= MAX_TRANSFER_HISTORY) {
        const oldestKey = this._pendingMeta.keys().next().value;
        this._pendingMeta.delete(oldestKey);
      }
      this._pendingMeta.set(transferId, entry);
    }

    const copyLen = Math.min(chunkCap, totalMetaLen - chunkIndex * chunkCap);
    if (copyLen <= 0) return { ok: false, reason: 'invalid_meta' };
    entry.chunks.set(chunkIndex, payload.slice(2, 2 + copyLen));

    if (entry.chunks.size < chunkCount) {
      if (this.transferId === null) this.transferId = transferId;
      return { ok: true, assembled: false };
    }

    const assembled = new Uint8Array(totalMetaLen);
    let offset = 0;
    for (let i = 0; i < chunkCount; i++) {
      const part = entry.chunks.get(i);
      if (!part) return { ok: false, reason: 'invalid_meta' };
      assembled.set(part, offset);
      offset += part.length;
    }

    const meta = deserializeMetadata(assembled);
    if (!meta) {
      this._pendingMeta.delete(transferId);
      return { ok: false, reason: 'invalid_meta' };
    }

    if (meta.blockCount > 0 && meta.blockSize !== payload.length) {
      this._pendingMeta.delete(transferId);
      return { ok: false, reason: 'invalid_meta' };
    }

    this._pendingMeta.delete(transferId);
    const preservePreMeta = this.transferId === transferId && this.metadata === null;
    this._initSession(transferId, meta, preservePreMeta);
    return { ok: true, assembled: true };
  }

  _resolveAndPeel(startIdx, startData) {
    const queue = [{ idx: startIdx, data: startData }];

    while (queue.length > 0) {
      const { idx, data } = queue.shift();
      if (this._decoded[idx]) continue;

      this._decoded[idx] = 1;
      this._blocks[idx] = data;
      this._receivedCount++;

      const dependents = this._blockToDroplets[idx];
      if (dependents.size === 0) continue;

      const list = Array.from(dependents);
      dependents.clear();

      for (let i = 0; i < list.length; i++) {
        const droplet = list[i];
        if (!droplet.indices.has(idx)) continue;
        xorInto(droplet.data, data);
        droplet.indices.delete(idx);

        if (droplet.indices.size === 0) {
          this._bufferedDroplets.delete(droplet);
        } else if (droplet.indices.size === 1) {
          this._bufferedDroplets.delete(droplet);
          const nextIdx = droplet.indices.values().next().value;
          droplet.indices.delete(nextIdx);
          this._blockToDroplets[nextIdx].delete(droplet);
          if (!this._decoded[nextIdx]) {
            queue.push({ idx: nextIdx, data: droplet.data });
          }
        }
      }
    }
  }

  _absorbSystematic(blockIndex, payload) {
    const k = this.metadata.blockCount;
    if (k === 0 || blockIndex >= k) return 'invalid_block';

    if (this._seenSystematic.has(blockIndex) || this._decoded[blockIndex]) {
      this.duplicatePackets++;
      return 'duplicate';
    }
    this._seenSystematic.add(blockIndex);

    this.systematicPackets++;
    this.uniqueDataPackets++;
    this.uniqueDataBytes += payload.length;

    this._resolveAndPeel(blockIndex, payload.slice());
    return 'ok';
  }

  _absorbDroplet(seed, degree, payload) {
    if (this._seenSeeds.has(seed)) {
      this.duplicatePackets++;
      return 'duplicate';
    }
    this._seenSeeds.add(seed);

    const k = this.metadata.blockCount;
    if (k === 0) return 'redundant';

    const rawIndices = selectBlockIndices(seed, degree, k);
    const work = payload.slice();
    const remaining = new Set();

    for (let i = 0; i < rawIndices.length; i++) {
      const idx = rawIndices[i];
      if (this._decoded[idx]) {
        xorInto(work, this._blocks[idx]);
      } else {
        remaining.add(idx);
      }
    }

    this.repairPackets++;
    this.uniqueDataPackets++;
    this.uniqueDataBytes += payload.length;

    if (remaining.size === 0) {
      return 'redundant';
    }

    if (remaining.size === 1) {
      const loneIdx = remaining.values().next().value;
      this._resolveAndPeel(loneIdx, work);
    } else {
      const droplet = { indices: remaining, data: work };
      this._bufferedDroplets.add(droplet);
      for (const idx of remaining) {
        this._blockToDroplets[idx].add(droplet);
      }
    }

    return 'ok';
  }

  async _finalize() {
    if (this._file) return this._file;
    if (this._finalizing) return this._finalizing;

    this._finalizing = (async () => {
      const meta = this.metadata;
      const assembled = new Uint8Array(meta.compressedSize);
      let offset = 0;
      for (let i = 0; i < meta.blockCount; i++) {
        const remaining = meta.compressedSize - offset;
        if (remaining <= 0) break;
        const copyLen = Math.min(meta.blockSize, remaining);
        assembled.set(this._blocks[i].subarray(0, copyLen), offset);
        offset += copyLen;
      }

      let finalBytes = assembled;
      let decompressError = null;
      if (meta.compressed) {
        try {
          finalBytes = await gzipDecompress(assembled);
        } catch (err) {
          decompressError = err;
        }
      }

      const actualHash = await sha256(finalBytes);
      const verified = decompressError === null && bytesEqual(actualHash, meta.sha256);
      const actualHashHex = bytesToHex(actualHash);

      const blob = typeof Blob === 'function'
        ? new Blob([finalBytes], { type: meta.mimeType || 'application/octet-stream' })
        : null;

      this._verified = verified;
      this._isComplete = true;
      this._completedTransferIds.add(this.transferId);
      this._bufferedDroplets.clear();
      for (let i = 0; i < this._blockToDroplets.length; i++) {
        this._blockToDroplets[i].clear();
      }

      this._file = {
        name: meta.filename,
        type: meta.mimeType || 'application/octet-stream',
        size: finalBytes.length,
        originalSize: meta.originalSize,
        compressedSize: meta.compressedSize,
        compressed: meta.compressed,
        bytes: finalBytes,
        blob,
        sha256: actualHashHex,
        expectedSha256: meta.sha256Hex,
        verified,
        error: decompressError ? String(decompressError) : null,
      };
      return this._file;
    })();

    return this._finalizing;
  }

  /**
   * Validates CRC-32 and protocol version nibble, parses framing, handles systematic
   * blocks and LT repair droplets with peeling, and verifies SHA-256 on completion.
   * @param {Uint8Array} packetBytes
   * @returns {Promise<object>}
   */
  async ingestPacket(packetBytes) {
    if (!(packetBytes instanceof Uint8Array) || packetBytes.length <= PACKET_OVERHEAD) {
      this.crcErrors++;
      return this._result({ accepted: false, reason: 'too_short' });
    }

    const payloadLen = packetBytes.length - PACKET_OVERHEAD;
    const dv = new DataView(packetBytes.buffer, packetBytes.byteOffset, packetBytes.byteLength);
    const expectedCrc = dv.getUint32(PACKET_HEADER_SIZE + payloadLen, false);
    const actualCrc = crc32(packetBytes, 0, PACKET_HEADER_SIZE + payloadLen);
    if (expectedCrc !== actualCrc) {
      this.crcErrors++;
      return this._result({ accepted: false, reason: 'crc_mismatch' });
    }

    const transferId = dv.getUint16(0, false);
    const verFlags = dv.getUint8(2);
    const version = (verFlags >>> 4) & 0x0f;
    const pktType = verFlags & 0x0f;
    if (version !== PROTOCOL_VERSION || pktType > PKT_TYPE_REPAIR) {
      this.versionErrors++;
      return this._result({ accepted: false, reason: 'version_mismatch' });
    }

    const idField = dv.getUint16(3, false);
    const degree = dv.getUint8(5);
    const payload = packetBytes.subarray(PACKET_HEADER_SIZE, PACKET_HEADER_SIZE + payloadLen);

    this.validPackets++;

    // Control packet (metadata)
    if (pktType === PKT_TYPE_META) {
      if (degree !== 0) {
        return this._result({ accepted: false, type: 'meta', reason: 'invalid_meta' });
      }
      this.metaPackets++;
      const metaRes = this._handleMetaPacket(transferId, idField, payload);
      if (!metaRes.ok) {
        return this._result({ accepted: false, type: 'meta', reason: metaRes.reason });
      }
      if (this.metadata && this.metadata.blockCount === 0 && !this._isComplete) {
        await this._finalize();
      }
      return this._result({
        accepted: true,
        duplicate: Boolean(metaRes.alreadyHave),
        type: 'meta',
        reason: metaRes.alreadyHave ? 'duplicate' : 'ok',
      });
    }

    // Already finished this transfer
    if (this._isComplete && this.transferId === transferId) {
      this.duplicatePackets++;
      return this._result({ accepted: true, duplicate: true, type: 'data', reason: 'already_complete' });
    }

    // Data packet before metadata has arrived (supports mid-stream join!)
    if (this.metadata === null) {
      if (this.transferId === null) {
        this.transferId = transferId;
        this.lastTransferStartMs = performance.now();
      }
      if (transferId !== this.transferId) {
        return this._result({ accepted: false, type: 'data', reason: 'wrong_transfer' });
      }
      const key = ((pktType & 0x0f) << 16) | idField;
      if (this._preMetaDroplets.has(key)) {
        this.duplicatePackets++;
        return this._result({ accepted: true, duplicate: true, type: 'data', reason: 'duplicate' });
      }
      if (this._preMetaDroplets.size < MAX_PRE_META_DROPLETS) {
        this._preMetaDroplets.set(key, { pktType, idField, degree, payload: payload.slice() });
      }
      return this._result({ accepted: true, type: 'data', reason: 'buffered_pre_meta' });
    }

    if (transferId !== this.transferId) {
      return this._result({ accepted: false, type: 'data', reason: 'wrong_transfer' });
    }

    if (payload.length !== this.metadata.blockSize) {
      return this._result({ accepted: false, type: 'data', reason: 'size_mismatch' });
    }

    const status = pktType === PKT_TYPE_SYSTEMATIC
      ? this._absorbSystematic(idField, payload)
      : this._absorbDroplet(idField, degree, payload);

    if (status === 'invalid_block') {
      return this._result({ accepted: false, type: 'data', reason: status });
    }

    if (this._receivedCount >= this.metadata.blockCount && !this._isComplete) {
      await this._finalize();
    }

    return this._result({
      accepted: true,
      duplicate: status === 'duplicate',
      type: 'data',
      reason: status,
    });
  }
}
