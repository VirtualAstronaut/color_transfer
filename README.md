# OpticLink

100% client-side, zero-dependency, offline-capable PWA for air-gapped optical file transfer using a modular two-layer architecture with **two pluggable physical layers** and automatic receiver modulation detection.

## Architecture

1. **Transport Layer ([`transport.js`](./transport.js))**
   - Optional native `CompressionStream('gzip')` / `DecompressionStream('gzip')` (applied only when saving ≥ 2%, with raw fallback).
   - Fixed-length binary `Uint8Array` framing: `[transferId: 2B][seed: 2B][degree: 1B][payload: N bytes][crc32: 4B]`.
   - Control packets (`degree = 0`) carry repeating file metadata (`filename`, `mimeType`, `originalSize`, `compressedSize`, `K`, `blockSize`, and `SHA-256` digest via `crypto.subtle.digest`).
   - Deterministic Mulberry32 PRNG + Robust Soliton-like degree distribution and iterative belief-propagation (peeling) decoder supporting mid-stream join, duplicate skipping, and packet loss.

2. **Physical Layers (Pluggable `Uint8Array` Interface)**
   - **Shared Fiducials ([`phy-fiducials.js`](./phy-fiducials.js)):** Single-pass adaptive-threshold BFS detector, DLT homography solver, and strict bounds validation distinguishing both asymmetric corner signatures automatically.
   - **8-Color RGB Grid ([`phy-rgb-grid.js`](./phy-rgb-grid.js)):** `3 solid + 1 hollow (BR)` finders, deterministic XOR whitening (no black metadata flashes), atomic `putImageData` rendering, 8-color border calibration strip, **Safe** (`32×32`, 264 B), **Balanced** (`48×48`, 720 B default), **Dense** (`64×64`, 1368 B).
   - **2D FFT / OFDM ([`phy-ofdm-2d.js`](./phy-ofdm-2d.js)):** `1 solid (TL) + 3 hollow` finders, Hermitian-symmetric `64×64` 2D IFFT/FFT across RGB channels, mid-band QPSK subcarriers (`r ∈ [3, 18]`) with 40 pilot tones and 3×3 crosstalk unmixing (`336 B/frame`, `327 B` payload).

3. **Minimal Offline PWA ([`index.html`](./index.html), [`styles.css`](./styles.css), [`app.js`](./app.js), [`sw.js`](./sw.js))**
   - Primary actions front and center; advanced controls and diagnostics live in collapsible **Settings** and **Diagnostics & tools** drawers.
   - Receive mode auto-detects **RGB Grid** vs **2D FFT-OFDM** per frame with a ~30 FPS thermal-friendly decode cap, frozen completion telemetry, and auto-paused camera on finish.
   - Zero external CDNs or libraries; pre-cached by `sw.js` (`opticlink-v3`) for airplane mode after first load.
