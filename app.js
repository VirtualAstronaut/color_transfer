/**
 * Layer 3: Application Controller (app.js)
 *
 * Connects Layer 1 (transport.js) and Layer 2 (phy-rgb-grid.js) strictly via
 * binary Uint8Array packets so the PHY module can be replaced cleanly later.
 */

import {
  FountainEncoder,
  FountainDecoder,
  PACKET_OVERHEAD,
  estimateTransfer,
  supportsGzip,
} from './transport.js';

import * as phy from './phy-rgb-grid.js';

const $ = (id) => document.getElementById(id);

const els = {
  // Header / tabs
  offlineDot: $('offline-dot'),
  offlineLabel: $('offline-label'),
  tabSend: $('tab-send'),
  tabReceive: $('tab-receive'),
  panelSend: $('panel-send'),
  panelReceive: $('panel-receive'),

  // Send controls
  dropzone: $('dropzone'),
  fileInput: $('file-input'),
  fileSummary: $('file-summary'),
  sendFilename: $('send-filename'),
  clearFileBtn: $('clear-file-btn'),
  sendOrigSize: $('send-orig-size'),
  sendWireSize: $('send-wire-size'),
  sendBlockCount: $('send-block-count'),
  sendTransferId: $('send-transfer-id'),
  sendSha256: $('send-sha256'),
  densityBtns: Array.from(document.querySelectorAll('.seg-btn[data-profile]')),
  densityCapacity: $('density-capacity'),
  fpsSlider: $('fps-slider'),
  fpsReadout: $('fps-readout'),
  gzipToggle: $('gzip-toggle'),
  gzipStatus: $('gzip-status'),
  estTime: $('est-time'),
  estRate: $('est-rate'),
  estFrames: $('est-frames'),
  sendStartBtn: $('send-start-btn'),
  sendPauseBtn: $('send-pause-btn'),
  sendStopBtn: $('send-stop-btn'),
  sendNotice: $('send-notice'),

  // Emitter stage
  emitterFrame: $('emitter-frame'),
  txCanvas: $('tx-canvas'),
  expandBtn: $('expand-btn'),
  expandCloseBtn: $('expand-close-btn'),
  expandPauseBtn: $('expand-pause-btn'),
  expandFrameLabel: $('expand-frame-label'),
  txFrame: $('tx-frame'),
  txPacketInfo: $('tx-packet-info'),
  txFps: $('tx-fps'),
  txElapsed: $('tx-elapsed'),

  // Receive controls & viewport
  rxStartBtn: $('rx-start-btn'),
  rxStopBtn: $('rx-stop-btn'),
  rxSwitchBtn: $('rx-switch-btn'),
  rxResetBtn: $('rx-reset-btn'),
  rxImageInput: $('rx-image-input'),
  rxStatus: $('rx-status'),
  rxNotice: $('rx-notice'),
  rxViewport: $('rx-viewport'),
  rxVideo: $('rx-video'),
  rxOverlay: $('rx-overlay'),
  rxGridBadge: $('rx-grid-badge'),
  rxEmpty: $('rx-empty'),
  rxEmptyText: $('rx-empty-text'),

  // Telemetry & completion
  rxTelemetry: $('rx-telemetry'),
  rxFpsLabel: $('rx-fps-label'),
  rxFps: $('rx-fps'),
  rxDecodeMs: $('rx-decode-ms'),
  rxPpsLabel: $('rx-pps-label'),
  rxPps: $('rx-pps'),
  rxCrcStats: $('rx-crc-stats'),
  rxPct: $('rx-pct'),
  rxBlocks: $('rx-blocks'),
  rxKbpsLabel: $('rx-kbps-label'),
  rxKbps: $('rx-kbps'),
  rxDupes: $('rx-dupes'),
  rxIncomingFile: $('rx-incoming-file'),
  rxTransferId: $('rx-transfer-id'),
  rxProgressBar: $('rx-progress-bar'),
  rxProgressFill: $('rx-progress-fill'),
  rxSwatches: Array.from(document.querySelectorAll('#rx-swatches .swatch')),
  rxComplete: $('rx-complete'),
  rxVerifyBadge: $('rx-verify-badge'),
  rxFileName: $('rx-file-name'),
  rxFileMeta: $('rx-file-meta'),
  rxSaveBtn: $('rx-save-btn'),
};

// --- Shared Formatting Helpers ---

function formatBytes(n) {
  if (!Number.isFinite(n) || n < 0) return '0 B';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 1) return '< 1s';
  const rounded = Math.ceil(seconds);
  const m = Math.floor(rounded / 60);
  const s = rounded % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function showNotice(el, msg) {
  if (!msg) {
    el.hidden = true;
    el.textContent = '';
    return;
  }
  el.textContent = msg;
  el.hidden = false;
}

function getPayloadBytes(profile) {
  return phy.getPacketSize(profile) - PACKET_OVERHEAD;
}

// --- Application State ---

const state = {
  mode: 'send',
  profile: phy.PHY_INFO.defaultProfile,
  fps: Number(els.fpsSlider.value) || 10,
  gzip: supportsGzip(),

  // Send state
  selectedFile: null,
  rawFileBytes: null,
  encoder: null,
  txStatus: 'idle', // 'idle' | 'playing' | 'paused'
  txRafId: null,
  txLastEmitMs: 0,
  txStartMs: 0,
  txPausedElapsedMs: 0,
  txFrameTimes: [],
  txFramesSent: 0,

  // Receive state
  decoder: new FountainDecoder(),
  rxStream: null,
  rxRunning: false,
  rxRafId: null,
  rxProcessing: false,
  rxCaptureCanvas: document.createElement('canvas'),
  rxCaptureCtx: null,
  rxDevices: [],
  rxDeviceIdx: 0,
  rxScanTimes: [],
  rxValidTimes: [],
  rxUniqueBytesWindow: [],
  rxDecodeMsWindow: [],
  rxTotalDecodeMs: 0,
  rxTotalDecodeCount: 0,
  rxLastDecodeMs: 0,
  rxLastOverlayAt: 0,
  rxCompletedBlobUrl: null,
  rxCompletedFile: null,
  rxCompletedSnapshot: null,
  rxLastTransferId: null,
};
state.rxCaptureCtx = state.rxCaptureCanvas.getContext('2d', { willReadFrequently: true });

// --- Service Worker Registration ---

async function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) {
    els.offlineLabel.textContent = 'No SW';
    return;
  }
  try {
    const reg = await navigator.serviceWorker.register('./sw.js', { scope: './' });
    const updateStatus = () => {
      const isReady = Boolean(navigator.serviceWorker.controller || reg.active);
      els.offlineDot.classList.toggle('ready', isReady);
      els.offlineDot.classList.toggle('warn', !isReady);
      if (isReady) {
        els.offlineLabel.textContent = navigator.onLine ? 'Offline Ready' : 'Offline';
      } else {
        els.offlineLabel.textContent = 'Caching…';
      }
    };
    const watchWorker = (worker) => {
      if (worker) worker.addEventListener('statechange', updateStatus);
    };
    updateStatus();
    watchWorker(reg.installing);
    watchWorker(reg.waiting);
    reg.addEventListener('updatefound', () => watchWorker(reg.installing));
    navigator.serviceWorker.addEventListener('controllerchange', updateStatus);
    navigator.serviceWorker.ready.then(updateStatus).catch(() => {});
    window.addEventListener('online', updateStatus);
    window.addEventListener('offline', updateStatus);
  } catch {
    els.offlineDot.classList.remove('ready', 'warn');
    els.offlineLabel.textContent = 'Local';
  }
}

// --- Tab Navigation ---

function setMode(mode) {
  state.mode = mode === 'receive' ? 'receive' : 'send';
  const isSend = state.mode === 'send';
  els.tabSend.setAttribute('aria-selected', String(isSend));
  els.tabReceive.setAttribute('aria-selected', String(!isSend));
  els.panelSend.classList.toggle('active', isSend);
  els.panelReceive.classList.toggle('active', !isSend);

  if (isSend) {
    stopCamera();
    if (els.emitterFrame.classList.contains('expanded')) {
      els.emitterFrame.classList.remove('expanded');
    }
  } else if (state.txStatus === 'playing') {
    pauseSending();
  }
  history.replaceState(null, '', isSend ? '#send' : '#receive');
}

els.tabSend.addEventListener('click', () => setMode('send'));
els.tabReceive.addEventListener('click', () => setMode('receive'));

// --- SEND MODE ---

function updateDensityUI() {
  const payloadBytes = getPayloadBytes(state.profile);
  els.densityCapacity.textContent = `${payloadBytes} B/pkt`;
  for (const btn of els.densityBtns) {
    btn.classList.toggle('active', btn.dataset.profile === state.profile);
  }
  updateEstimateUI();
}

function updateEstimateUI() {
  const payloadBytes = getPayloadBytes(state.profile);
  const rawKBps = (payloadBytes * state.fps) / 1024;
  els.fpsReadout.textContent = `${state.fps} FPS`;

  if (!state.encoder) {
    els.estTime.textContent = '—';
    els.estFrames.textContent = '—';
    els.estRate.textContent = `${rawKBps.toFixed(1)} KB/s`;
    return;
  }

  const meta = state.encoder.getMetadata();
  const est = estimateTransfer({
    compressedSize: meta.compressedSize,
    payloadBytes,
    fps: state.fps,
  });
  els.estTime.textContent = formatDuration(est.estimatedSeconds);
  els.estFrames.textContent = `~${est.totalFrames}`;
  els.estRate.textContent = `${est.effectiveKBps > 0 ? est.effectiveKBps.toFixed(1) : rawKBps.toFixed(1)} KB/s`;
}

function updateSendButtons() {
  const hasEnc = Boolean(state.encoder);
  const playing = state.txStatus === 'playing';
  const paused = state.txStatus === 'paused';

  els.sendStartBtn.disabled = !hasEnc || playing;
  els.sendStartBtn.textContent = paused ? 'Resume' : 'Start';
  els.sendPauseBtn.disabled = !hasEnc || (!playing && !paused);
  els.sendPauseBtn.textContent = paused ? 'Paused' : 'Pause';
  els.sendStopBtn.disabled = !hasEnc || state.txStatus === 'idle';
  els.expandPauseBtn.textContent = playing ? 'Pause' : (hasEnc ? 'Resume' : 'Start');
  els.expandPauseBtn.disabled = !hasEnc;
}

async function rebuildEncoder({ preserveStoppedState = true } = {}) {
  if (!state.rawFileBytes || !state.selectedFile) {
    state.encoder = null;
    els.fileSummary.hidden = true;
    phy.renderPreviewFrame(els.txCanvas, state.profile);
    updateEstimateUI();
    updateSendButtons();
    return;
  }

  showNotice(els.sendNotice, '');
  const payloadBytes = getPayloadBytes(state.profile);
  const wasPlaying = state.txStatus === 'playing';

  try {
    state.encoder = await FountainEncoder.create(state.rawFileBytes, {
      filename: state.selectedFile.name,
      mimeType: state.selectedFile.type || 'application/octet-stream',
      compress: state.gzip,
      blockSize: payloadBytes,
    });
  } catch (err) {
    showNotice(els.sendNotice, `Failed to prepare file: ${err.message}`);
    return;
  }

  const meta = state.encoder.getMetadata();
  els.sendFilename.textContent = meta.filename;
  els.sendOrigSize.textContent = formatBytes(meta.originalSize);
  if (meta.compressed && meta.originalSize > 0) {
    const saved = Math.round((1 - meta.compressedSize / meta.originalSize) * 100);
    els.sendWireSize.textContent = `${formatBytes(meta.compressedSize)} (-${saved}%)`;
  } else {
    els.sendWireSize.textContent = `${formatBytes(meta.compressedSize)} (raw)`;
  }
  els.sendBlockCount.textContent = String(meta.blockCount);
  els.sendTransferId.textContent = `0x${meta.transferId.toString(16).toUpperCase().padStart(4, '0')}`;
  els.sendSha256.textContent = `SHA-256: ${meta.sha256Hex}`;
  els.fileSummary.hidden = false;

  // Render first frame immediately as preview
  if (preserveStoppedState && !wasPlaying) {
    const firstPkt = state.encoder.nextPacket(payloadBytes);
    phy.encodeFrame(firstPkt, els.txCanvas, { profile: state.profile });
    state.encoder.reset();
    els.txFrame.textContent = '0';
    els.txPacketInfo.textContent = 'Ready';
    els.txFps.textContent = '0.0';
    els.txElapsed.textContent = '0:00';
    els.expandFrameLabel.textContent = 'Ready';
  }

  updateEstimateUI();
  updateSendButtons();
}

async function handleSelectedFile(file) {
  if (!file) return;
  stopSending();
  try {
    const buffer = await file.arrayBuffer();
    state.selectedFile = file;
    state.rawFileBytes = new Uint8Array(buffer);
    await rebuildEncoder();
  } catch (err) {
    showNotice(els.sendNotice, `Could not read file: ${err.message}`);
  }
}

function emitOneFrame(now) {
  const payloadBytes = getPayloadBytes(state.profile);
  const packet = state.encoder.nextPacket(payloadBytes);
  phy.encodeFrame(packet, els.txCanvas, { profile: state.profile });

  state.txFramesSent++;
  state.txFrameTimes.push(now);
  while (state.txFrameTimes.length > 0 && now - state.txFrameTimes[0] > 2000) {
    state.txFrameTimes.shift();
  }
  const actualFps = state.txFrameTimes.length >= 2
    ? ((state.txFrameTimes.length - 1) * 1000) / Math.max(1, now - state.txFrameTimes[0])
    : 0;

  const info = state.encoder.lastPacketInfo;
  const label = info.type === 'meta'
    ? `Meta ${info.metaChunkIndex + 1}/${info.metaChunkCount}`
    : `Data deg ${info.degree}`;

  els.txFrame.textContent = String(state.txFramesSent);
  els.txPacketInfo.textContent = label;
  els.txFps.textContent = actualFps.toFixed(1);
  els.expandFrameLabel.textContent = `Frame ${state.txFramesSent} · ${label}`;

  const elapsedSec = (state.txPausedElapsedMs + (now - state.txStartMs)) / 1000;
  els.txElapsed.textContent = formatDuration(elapsedSec);
}

function txLoop(now) {
  if (state.txStatus !== 'playing' || !state.encoder) return;
  const interval = 1000 / state.fps;
  if (state.txLastEmitMs === 0 || now - state.txLastEmitMs >= interval - 1) {
    emitOneFrame(now);
    // Keep cadence steady without runaway catch-up bursts after tab switches
    state.txLastEmitMs = state.txLastEmitMs === 0 || now - state.txLastEmitMs > interval * 2
      ? now
      : state.txLastEmitMs + interval;
  }
  state.txRafId = requestAnimationFrame(txLoop);
}

function startSending() {
  if (!state.encoder) return;
  if (state.txStatus === 'playing') return;

  const now = performance.now();
  if (state.txStatus === 'idle') {
    state.encoder.reset();
    state.txFramesSent = 0;
    state.txPausedElapsedMs = 0;
    state.txFrameTimes = [];
    state.txLastEmitMs = 0;
  }
  state.txStartMs = now;
  state.txStatus = 'playing';
  updateSendButtons();
  state.txRafId = requestAnimationFrame(txLoop);
}

function pauseSending() {
  if (state.txStatus !== 'playing') return;
  if (state.txRafId) cancelAnimationFrame(state.txRafId);
  state.txRafId = null;
  state.txPausedElapsedMs += performance.now() - state.txStartMs;
  state.txStatus = 'paused';
  updateSendButtons();
}

function stopSending() {
  if (state.txRafId) cancelAnimationFrame(state.txRafId);
  state.txRafId = null;
  state.txStatus = 'idle';
  state.txFramesSent = 0;
  state.txPausedElapsedMs = 0;
  state.txFrameTimes = [];
  state.txLastEmitMs = 0;

  if (state.encoder) {
    state.encoder.reset();
    const firstPkt = state.encoder.nextPacket(getPayloadBytes(state.profile));
    phy.encodeFrame(firstPkt, els.txCanvas, { profile: state.profile });
    state.encoder.reset();
    els.txPacketInfo.textContent = 'Ready';
  } else {
    phy.renderPreviewFrame(els.txCanvas, state.profile);
    els.txPacketInfo.textContent = 'Idle';
  }

  els.txFrame.textContent = '0';
  els.txFps.textContent = '0.0';
  els.txElapsed.textContent = '0:00';
  els.expandFrameLabel.textContent = 'Frame 0';
  updateSendButtons();
}

// Wire Send UI Events
els.fileInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) handleSelectedFile(file);
  e.target.value = '';
});

['dragenter', 'dragover'].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove('drag-over');
  });
});

els.dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) handleSelectedFile(file);
});

els.clearFileBtn.addEventListener('click', () => {
  stopSending();
  state.selectedFile = null;
  state.rawFileBytes = null;
  state.encoder = null;
  els.fileSummary.hidden = true;
  phy.renderPreviewFrame(els.txCanvas, state.profile);
  updateEstimateUI();
  updateSendButtons();
});

for (const btn of els.densityBtns) {
  btn.addEventListener('click', async () => {
    const next = btn.dataset.profile;
    if (next === state.profile) return;
    stopSending();
    state.profile = next;
    updateDensityUI();
    await rebuildEncoder();
  });
}

els.fpsSlider.addEventListener('input', () => {
  state.fps = Number(els.fpsSlider.value);
  updateEstimateUI();
});

els.gzipToggle.addEventListener('change', async () => {
  state.gzip = els.gzipToggle.checked && supportsGzip();
  stopSending();
  await rebuildEncoder();
});

els.sendStartBtn.addEventListener('click', startSending);
els.sendPauseBtn.addEventListener('click', () => {
  if (state.txStatus === 'playing') pauseSending();
  else if (state.txStatus === 'paused') startSending();
});
els.sendStopBtn.addEventListener('click', stopSending);

els.expandBtn.addEventListener('click', () => {
  els.emitterFrame.classList.add('expanded');
});
els.expandCloseBtn.addEventListener('click', () => {
  els.emitterFrame.classList.remove('expanded');
});
els.expandPauseBtn.addEventListener('click', () => {
  if (state.txStatus === 'playing') pauseSending();
  else startSending();
});

window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLButtonElement) return;
  if (e.key === 'Escape' && els.emitterFrame.classList.contains('expanded')) {
    els.emitterFrame.classList.remove('expanded');
  } else if (e.code === 'Space' && state.mode === 'send' && state.encoder) {
    e.preventDefault();
    if (state.txStatus === 'playing') pauseSending();
    else startSending();
  }
});

// --- RECEIVE MODE ---

function mapVideoPointToOverlay(pt, videoW, videoH, overlayW, overlayH) {
  // Matches CSS object-fit: cover on the <video>
  const videoAspect = videoW / Math.max(1, videoH);
  const viewAspect = overlayW / Math.max(1, overlayH);
  let scale;
  let offsetX = 0;
  let offsetY = 0;

  if (videoAspect > viewAspect) {
    scale = overlayH / videoH;
    offsetX = (overlayW - videoW * scale) * 0.5;
  } else {
    scale = overlayW / videoW;
    offsetY = (overlayH - videoH * scale) * 0.5;
  }
  return { x: pt.x * scale + offsetX, y: pt.y * scale + offsetY };
}

function drawOverlay(corners, isPacketValid, videoW, videoH) {
  const rect = els.rxViewport.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(1, Math.round(rect.width * dpr));
  const ch = Math.max(1, Math.round(rect.height * dpr));
  if (els.rxOverlay.width !== cw || els.rxOverlay.height !== ch) {
    els.rxOverlay.width = cw;
    els.rxOverlay.height = ch;
  }

  const ctx = els.rxOverlay.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);
  if (!corners || corners.length !== 4 || !videoW || !videoH) return;

  const mapped = corners.map((p) => mapVideoPointToOverlay(p, videoW, videoH, cw, ch));
  const strokeColor = isPacketValid ? '#10b981' : '#f59e0b';
  const fillColor = isPacketValid ? 'rgba(16, 185, 129, 0.10)' : 'rgba(245, 158, 11, 0.08)';

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(mapped[0].x, mapped[0].y);
  for (let i = 1; i < 4; i++) ctx.lineTo(mapped[i].x, mapped[i].y);
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.lineWidth = 2.5 * dpr;
  ctx.strokeStyle = strokeColor;
  ctx.stroke();

  // Corner markers (BR highlighted differently to confirm asymmetric orientation lock)
  const labels = ['TL', 'TR', 'BR', 'BL'];
  ctx.font = `600 ${11 * dpr}px ${getComputedStyle(document.body).fontFamily}`;
  for (let i = 0; i < 4; i++) {
    const p = mapped[i];
    ctx.beginPath();
    ctx.arc(p.x, p.y, (i === 2 ? 6 : 4.5) * dpr, 0, Math.PI * 2);
    ctx.fillStyle = i === 2 ? '#ffffff' : strokeColor;
    ctx.fill();
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = '#0b0d10';
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.fillText(labels[i], p.x + 8 * dpr, p.y - 6 * dpr);
  }
  ctx.restore();
}

function clearOverlay() {
  const ctx = els.rxOverlay.getContext('2d');
  ctx.clearRect(0, 0, els.rxOverlay.width, els.rxOverlay.height);
  els.rxGridBadge.hidden = true;
}

function updateSwatches(centroids) {
  if (!centroids || centroids.length !== 8) return;
  for (let i = 0; i < 8; i++) {
    const code = phy.CALIBRATION_ORDER[i];
    const [r, g, b] = centroids[code];
    els.rxSwatches[i].style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
    els.rxSwatches[i].title = `RGB(${r}, ${g}, ${b})`;
  }
}

function pruneRolling(arr, now, windowMs = 2000) {
  while (arr.length > 0 && now - arr[0].t > windowMs) arr.shift();
}

function updateReceiveTelemetry(now = performance.now()) {
  const st = state.decoder.getState();

  if (state.rxCompletedSnapshot) {
    const snap = state.rxCompletedSnapshot;
    els.rxTelemetry.classList.add('frozen');
    els.rxFpsLabel.textContent = 'Elapsed';
    els.rxFps.textContent = `${snap.elapsedSec.toFixed(1)}s`;
    els.rxDecodeMs.textContent = snap.avgDecodeMs > 0
      ? `avg ${snap.avgDecodeMs.toFixed(1)} ms/frame`
      : 'verified';
    els.rxPpsLabel.textContent = 'Avg pkts/s';
    els.rxPps.textContent = snap.avgPps.toFixed(1);
    els.rxCrcStats.textContent = snap.crcDropPct != null
      ? `${snap.crcErrors} CRC (${snap.crcDropPct}%)`
      : `${snap.crcErrors} CRC drop`;
    els.rxPct.textContent = '100%';
    els.rxBlocks.textContent = snap.overheadRatio != null
      ? `${snap.received} / ${snap.needed} · ${snap.overheadRatio.toFixed(2)}×`
      : `${snap.received} / ${snap.needed} blocks`;
    els.rxProgressFill.style.width = '100%';
    els.rxProgressBar.setAttribute('aria-valuenow', '100');
    els.rxKbpsLabel.textContent = 'Avg Speed';
    els.rxKbps.textContent = `${snap.avgKbps.toFixed(1)} KB/s`;
    els.rxDupes.textContent = `${snap.duplicatePackets} dup skip`;
  } else {
    els.rxTelemetry.classList.remove('frozen');
    pruneRolling(state.rxScanTimes, now);
    pruneRolling(state.rxValidTimes, now);
    pruneRolling(state.rxUniqueBytesWindow, now);
    pruneRolling(state.rxDecodeMsWindow, now);

    const scanFps = state.rxScanTimes.length >= 2
      ? ((state.rxScanTimes.length - 1) * 1000) / Math.max(1, now - state.rxScanTimes[0].t)
      : 0;
    const pps = state.rxValidTimes.length > 0
      ? (state.rxValidTimes.length * 1000) / 2000
      : 0;
    const bytesSum = state.rxUniqueBytesWindow.reduce((acc, e) => acc + e.b, 0);
    const kbps = bytesSum / 1024 / 2;
    const avgMs = state.rxDecodeMsWindow.length > 0
      ? state.rxDecodeMsWindow.reduce((acc, e) => acc + e.ms, 0) / state.rxDecodeMsWindow.length
      : state.rxLastDecodeMs;

    els.rxFpsLabel.textContent = 'Camera FPS';
    els.rxFps.textContent = scanFps.toFixed(1);
    els.rxDecodeMs.textContent = `${avgMs.toFixed(1)} ms/frame`;
    els.rxPpsLabel.textContent = 'Valid pkts/s';
    els.rxPps.textContent = pps.toFixed(1);
    els.rxCrcStats.textContent = `${st.crcErrors} CRC drop`;

    const pct = Math.min(100, Math.round(st.progress * 100));
    els.rxPct.textContent = `${pct}%`;
    els.rxBlocks.textContent = `${st.received} / ${st.needed} blocks`;
    els.rxProgressFill.style.width = `${pct}%`;
    els.rxProgressBar.setAttribute('aria-valuenow', String(pct));

    els.rxKbpsLabel.textContent = 'Speed';
    els.rxKbps.textContent = `${kbps.toFixed(1)} KB/s`;
    els.rxDupes.textContent = `${st.duplicatePackets} dup skip`;
  }

  if (st.metadata) {
    const gz = st.metadata.compressed ? ' · gzip' : '';
    els.rxIncomingFile.textContent = `${st.metadata.filename} (${formatBytes(st.metadata.originalSize)}${gz})`;
    els.rxTransferId.textContent = `0x${st.transferId.toString(16).toUpperCase().padStart(4, '0')}`;
  } else if (st.preMetaCount > 0) {
    els.rxIncomingFile.textContent = `Buffering ${st.preMetaCount} packet(s) before metadata…`;
    els.rxTransferId.textContent = st.transferId != null
      ? `0x${st.transferId.toString(16).toUpperCase().padStart(4, '0')}`
      : '—';
  } else {
    els.rxIncomingFile.textContent = 'Waiting for metadata packet…';
    els.rxTransferId.textContent = '—';
  }

  if (st.isComplete && st.file && !state.rxCompletedSnapshot) {
    showCompletedFile(st.file, st, now);
  }
}

function showCompletedFile(file, st, now = performance.now()) {
  if (state.rxCompletedFile === file) return;
  if (state.rxCompletedBlobUrl) {
    URL.revokeObjectURL(state.rxCompletedBlobUrl);
    state.rxCompletedBlobUrl = null;
  }
  state.rxCompletedFile = file;
  if (file.blob) {
    state.rxCompletedBlobUrl = URL.createObjectURL(file.blob);
  }

  const elapsedSec = state.decoder.lastTransferStartMs
    ? Math.max(0.05, (now - state.decoder.lastTransferStartMs) / 1000)
    : 0.05;
  const avgKbps = (file.originalSize / 1024) / elapsedSec;
  const avgPps = st.validPackets / elapsedSec;
  const totalAttempts = st.validPackets + st.crcErrors;
  const crcDropPct = totalAttempts > 0 ? Math.round((st.crcErrors / totalAttempts) * 100) : null;
  const overheadRatio = st.needed > 0 ? st.uniqueDataPackets / st.needed : null;
  const avgDecodeMs = state.rxTotalDecodeCount > 0
    ? state.rxTotalDecodeMs / state.rxTotalDecodeCount
    : 0;

  state.rxCompletedSnapshot = {
    elapsedSec,
    avgKbps,
    avgPps,
    avgDecodeMs,
    crcErrors: st.crcErrors,
    crcDropPct,
    duplicatePackets: st.duplicatePackets,
    received: st.received,
    needed: st.needed,
    overheadRatio,
  };

  els.rxComplete.hidden = false;
  els.rxComplete.classList.toggle('failed', !file.verified);
  els.rxVerifyBadge.classList.toggle('failed', !file.verified);
  els.rxVerifyBadge.textContent = file.verified ? 'SHA-256 Verified' : 'Integrity Check Failed';
  els.rxFileName.textContent = file.name;
  els.rxFileMeta.textContent = `${formatBytes(file.originalSize)} · ${elapsedSec.toFixed(1)}s · ${avgKbps.toFixed(1)} KB/s avg · SHA-256 ${file.sha256}`;
  els.rxStatus.textContent = file.verified ? 'Transfer complete' : 'SHA-256 mismatch';

  if (state.rxRunning) {
    stopCamera({ preserveStatus: true, completed: true });
  } else {
    els.rxStartBtn.textContent = 'Scan Next';
  }

  updateReceiveTelemetry(now);
  requestAnimationFrame(() => {
    els.rxComplete.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });
}

function resetDecoder() {
  state.decoder.reset();
  state.rxScanTimes = [];
  state.rxValidTimes = [];
  state.rxUniqueBytesWindow = [];
  state.rxDecodeMsWindow = [];
  state.rxTotalDecodeMs = 0;
  state.rxTotalDecodeCount = 0;
  state.rxLastDecodeMs = 0;
  state.rxCompletedFile = null;
  state.rxCompletedSnapshot = null;
  state.rxLastTransferId = null;
  if (state.rxCompletedBlobUrl) {
    URL.revokeObjectURL(state.rxCompletedBlobUrl);
    state.rxCompletedBlobUrl = null;
  }
  els.rxComplete.hidden = true;
  els.rxEmpty.classList.remove('done');
  els.rxEmptyText.textContent = 'Point the rear camera at the sender’s white-framed RGB grid. Corner fiducials lock automatically.';
  els.rxStartBtn.textContent = 'Start Camera';
  els.rxSwatches.forEach((s) => { s.style.backgroundColor = '#1f262f'; });
  updateReceiveTelemetry();
  if (state.rxRunning) els.rxStatus.textContent = 'Scanning…';
}

async function processImageData(imageData, { drawLiveOverlay = true } = {}) {
  if (state.rxCompletedSnapshot) {
    return { detected: null, packetAccepted: false };
  }

  const now = performance.now();
  const prevUniqueBytes = state.decoder.uniqueDataBytes;
  const detected = phy.detectFrame(imageData, { returnGeometryOnFail: true });
  state.rxScanTimes.push({ t: now });
  if (detected) {
    state.rxLastDecodeMs = detected.decodeMs;
    state.rxDecodeMsWindow.push({ t: now, ms: detected.decodeMs });
    state.rxTotalDecodeMs += detected.decodeMs;
    state.rxTotalDecodeCount++;
  }

  let packetAccepted = false;
  if (detected && detected.packetBytes) {
    updateSwatches(detected.centroids);
    if (drawLiveOverlay) {
      els.rxGridBadge.textContent = `${detected.gridSize}×${detected.gridSize}`;
      els.rxGridBadge.hidden = false;
    }

    const res = await state.decoder.ingestPacket(detected.packetBytes);
    if (res.accepted) {
      packetAccepted = true;
      state.rxValidTimes.push({ t: now });
      const deltaBytes = state.decoder.uniqueDataBytes - prevUniqueBytes;
      if (deltaBytes > 0) {
        state.rxUniqueBytesWindow.push({ t: now, b: deltaBytes });
      }
      if (res.transferId !== state.rxLastTransferId) {
        state.rxLastTransferId = res.transferId;
      }
    }
  } else if (detected && detected.gridSize && drawLiveOverlay) {
    els.rxGridBadge.textContent = `${detected.gridSize}×${detected.gridSize} (sync)`;
    els.rxGridBadge.hidden = false;
  } else if (drawLiveOverlay) {
    els.rxGridBadge.hidden = true;
  }

  if (drawLiveOverlay && !state.rxCompletedSnapshot) {
    drawOverlay(detected?.corners ?? null, packetAccepted, imageData.width, imageData.height);
    state.rxLastOverlayAt = now;
  }

  updateReceiveTelemetry(now);
  return { detected, packetAccepted };
}

function rxLoop() {
  if (!state.rxRunning) return;
  const video = els.rxVideo;
  if (video.readyState >= 2 && !state.rxProcessing) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw > 0 && vh > 0) {
      if (state.rxCaptureCanvas.width !== vw || state.rxCaptureCanvas.height !== vh) {
        state.rxCaptureCanvas.width = vw;
        state.rxCaptureCanvas.height = vh;
      }
      state.rxCaptureCtx.drawImage(video, 0, 0, vw, vh);
      const imageData = state.rxCaptureCtx.getImageData(0, 0, vw, vh);
      state.rxProcessing = true;
      processImageData(imageData)
        .catch(() => {})
        .finally(() => {
          state.rxProcessing = false;
        });
    }
  }
  state.rxRafId = requestAnimationFrame(rxLoop);
}

async function refreshCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    state.rxDevices = devices.filter((d) => d.kind === 'videoinput');
    els.rxSwitchBtn.hidden = state.rxDevices.length < 2;
  } catch {
    els.rxSwitchBtn.hidden = true;
  }
}

async function startCamera(deviceId = null) {
  showNotice(els.rxNotice, '');
  if (!navigator.mediaDevices?.getUserMedia) {
    showNotice(els.rxNotice, 'Camera API unavailable. Open over HTTPS or localhost, or use Decode Image.');
    return;
  }

  if (state.decoder.getState().isComplete) {
    resetDecoder();
  }
  stopCamera();

  const videoConstraints = {
    width: { ideal: 1280, min: 640 },
    height: { ideal: 720, min: 480 },
  };
  if (deviceId) {
    videoConstraints.deviceId = { exact: deviceId };
  } else {
    videoConstraints.facingMode = { ideal: 'environment' };
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: videoConstraints,
    });
    state.rxStream = stream;
    els.rxVideo.srcObject = stream;
    await els.rxVideo.play();

    state.rxRunning = true;
    els.rxEmpty.hidden = true;
    els.rxEmpty.classList.remove('done');
    els.rxStartBtn.disabled = true;
    els.rxStopBtn.disabled = false;
    const track = stream.getVideoTracks()[0];
    const settings = track?.getSettings?.() || {};
    els.rxStatus.textContent = settings.width && settings.height
      ? `Scanning · ${settings.width}×${settings.height}`
      : 'Scanning…';

    await refreshCameraDevices();
    state.rxRafId = requestAnimationFrame(rxLoop);
  } catch (err) {
    showNotice(els.rxNotice, `Camera error: ${err.message || err.name}`);
    els.rxStatus.textContent = 'Camera unavailable';
    els.rxEmpty.hidden = false;
  }
}

function stopCamera({ preserveStatus = false, completed = false } = {}) {
  state.rxRunning = false;
  if (state.rxRafId) cancelAnimationFrame(state.rxRafId);
  state.rxRafId = null;
  if (state.rxStream) {
    state.rxStream.getTracks().forEach((t) => t.stop());
    state.rxStream = null;
  }
  els.rxVideo.srcObject = null;
  els.rxStartBtn.disabled = false;
  els.rxStopBtn.disabled = true;
  els.rxEmpty.hidden = false;
  clearOverlay();

  if (completed) {
    els.rxEmpty.classList.add('done');
    els.rxEmptyText.textContent = 'Transfer complete · camera paused. Save the file below or tap Scan Next.';
    els.rxStartBtn.textContent = 'Scan Next';
  } else {
    els.rxEmpty.classList.remove('done');
    els.rxEmptyText.textContent = 'Point the rear camera at the sender’s white-framed RGB grid. Corner fiducials lock automatically.';
    els.rxStartBtn.textContent = 'Start Camera';
  }

  if (!preserveStatus) {
    els.rxStatus.textContent = 'Camera idle';
  }
}

async function decodeStaticImageFile(file) {
  if (!file) return;
  showNotice(els.rxNotice, '');
  if (state.decoder.getState().isComplete) {
    resetDecoder();
  }
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const imageData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    if (bitmap.close) bitmap.close();

    const { detected, packetAccepted } = await processImageData(imageData, { drawLiveOverlay: false });
    if (!detected || !detected.packetBytes) {
      showNotice(els.rxNotice, 'No valid 8-color RGB grid detected in that image.');
    } else if (!packetAccepted) {
      showNotice(els.rxNotice, `Grid (${detected.gridSize}×${detected.gridSize}) found, but CRC check rejected the packet.`);
    } else if (!state.rxCompletedSnapshot) {
      els.rxStatus.textContent = `Decoded ${detected.gridSize}×${detected.gridSize} image (${detected.decodeMs.toFixed(1)} ms)`;
    }
  } catch (err) {
    showNotice(els.rxNotice, `Could not decode image: ${err.message}`);
  }
}

els.rxStartBtn.addEventListener('click', () => startCamera());
els.rxStopBtn.addEventListener('click', () => stopCamera());
els.rxResetBtn.addEventListener('click', resetDecoder);
els.rxSwitchBtn.addEventListener('click', () => {
  if (state.rxDevices.length < 2) return;
  state.rxDeviceIdx = (state.rxDeviceIdx + 1) % state.rxDevices.length;
  startCamera(state.rxDevices[state.rxDeviceIdx].deviceId);
});

els.rxImageInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) decodeStaticImageFile(file);
  e.target.value = '';
});

els.rxSaveBtn.addEventListener('click', () => {
  if (!state.rxCompletedFile || !state.rxCompletedBlobUrl) return;
  const a = document.createElement('a');
  a.href = state.rxCompletedBlobUrl;
  a.download = state.rxCompletedFile.name || 'received.bin';
  document.body.appendChild(a);
  a.click();
  a.remove();
});

// --- Initialization ---

function init() {
  if (!supportsGzip()) {
    els.gzipToggle.checked = false;
    els.gzipToggle.disabled = true;
    els.gzipStatus.textContent = 'Unavailable in this browser (using raw bytes)';
    state.gzip = false;
  }

  updateDensityUI();
  updateSendButtons();
  phy.renderPreviewFrame(els.txCanvas, state.profile);

  if (location.hash === '#receive') {
    setMode('receive');
  }

  registerServiceWorker();
}

init();
