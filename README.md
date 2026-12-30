# OpticLink

100% client-side, zero-dependency, offline-capable PWA for air-gapped optical file transfer using a modular two-layer architecture.

## Architecture

1. **Transport Layer ([`transport.js`](./transport.js))**
   - Optional native `CompressionStream('gzip')` / `DecompressionStream('gzip')` (with raw fallback).
   - Fixed-length binary `Uint8Array` framing: `[transferId: 2B][seed: 2B][degree: 1B][payload: N bytes][crc32: 4B]`.
   - Control packets (`degree = 0`) carry repeating file metadata (`filename`, `mimeType`, `originalSize`, `compressedSize`, `K`, `blockSize`, and `SHA-256` digest via `crypto.subtle.digest`).
   - Deterministic Mulberry32 PRNG + Robust Soliton-like degree distribution and iterative belief-propagation (peeling) decoder supporting mid-stream join, duplicate skipping, and packet loss.

2. **Physical Layer ([`phy-rgb-grid.js`](./phy-rgb-grid.js))**
   - Pluggable interface: `encodeFrame(packetBytes, canvas, options)` and `decodeFrame(imageData, options) -> Uint8Array | null` (plus `detectFrame(...)` for live corner overlay & centroid telemetry).
   - 8-color (3 bits/cell) RGB grid: **Safe** (`32×32`, 264 B), **Balanced** (`48×48`, 720 B default), **Dense** (`64×64`, 1368 B).
   - 4 asymmetric high-contrast corner finder squares (TL/TR/BL nested `1:1:3:1:1`, BR hollow `1:5:1`) for unambiguous orientation and perspective homography, plus automatic grid-size detection.
   - 8-color calibration strip (`K, R, G, B, C, M, Y, W`) along all 4 inner borders for per-frame white-balance, color-cast, crosstalk, and lighting-gradient compensation.
   - Easily swappable for a future `phy-ofdm-2d.js` module without modifying `transport.js`.

3. **UI & Offline PWA ([`index.html`](./index.html), [`styles.css`](./styles.css), [`app.js`](./app.js), [`sw.js`](./sw.js))**
   - Minimal dark-mode interface with **Send** and **Receive** tabs.
   - Zero external CDNs or libraries; pre-cached by `sw.js` + `manifest.webmanifest` for offline/airplane-mode use after first load.
