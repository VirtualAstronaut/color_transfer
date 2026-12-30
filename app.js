/**
 * Layer 3: Application Controller (app.js)
 *
 * Connects Layer 1 (transport.js) with pluggable Layer 2 modems strictly over
 * binary Uint8Array packets:
 *   - phy-rgb-grid.js (8-color RGB grid, 3 solid + 1 hollow BR)
 *   - phy-ofdm-2d.js  (2D FFT/OFDM QPSK wave modem, 1 solid TL + 3 hollow)
 *
 * Receive mode auto-detects which PHY modulation is on screen in a single pass.
 */

import {
  FountainEncoder,
  FountainDecoder,
  PACKET_OVERHEAD,
  estimateTransfer,
  supportsGzip,
} from './transport.js';
import { findFiducialQuad } from './phy-fiducials.js';
import * as phyRgb from './phy-rgb-grid.js';
import * as phyOfdm from './phy-ofdm-2d.js';

const PHY_MODULES = {
  'rgb-grid': phyRgb,
  'ofdm-2d': phyOfdm,
};

const $ = (id) => document.getElementById(id);

const els = {
  offlineDot: $('offline-dot'),
  offlineLabel: $('offline-label'),
  tabSend: $('tab-send'),
  tabReceive: $('tab-receive'),
  panelSend: $('panel-send'),
  panelReceive: $('panel-receive'),

  // Send primary
  dropzone: $('dropzone'),
  fileInput: $('file-input'),
  fileSummary: $('file-summary'),
  sendFilename: $('send-filename'),
  sendFileSub: $('send-file-sub'),
  clearFileBtn: $('clear-file-btn'),
  sendStartBtn: $('send-start-btn'),
  sendPauseBtn: $('send-pause-btn'),
  sendStopBtn: $('send-stop-btn'),
  estTime: $('est-time'),
  estRate: $('est-rate'),
  activePhySummary: $('active-phy-summary'),
  sendNotice: $('send-notice'),

  // Send settings drawer
  sendSettingsMeta: $('send-settings-meta'),
  phyBtns: Array.from(document.querySelectorAll('.seg-btn[data-phy]')),
  phyCapacity: $('phy-capacity'),
  densityBlock: $('density-block'),
  densityBtns: Array.from(document.querySelectorAll('.seg-btn[data-profile]')),
  fpsSlider: $('fps-slider'),
  fpsReadout: $('fps-readout'),
  gzipToggle: $('gzip-toggle'),
  gzipStatus: $('gzip-status'),
  sendDetailKv: $('send-detail-kv'),
  sendBlockCount: $('send-block-count'),
  estFrames: $('est-frames'),
  sendTransferId: $('send-transfer-id'),
  sendWireSize: $('send-wire-size'),
  sendSha256: $('send-sha256'),

  // Emitter stage
  emitterFrame: $('emitter-frame'),
  txCanvas: $('tx-canvas'),
  expandBtn: $('expand-btn'),
  expandCloseBtn: $('expand-close-btn'),
  expandPauseBtn: $('expand-pause-btn'),
  expandFrameLabel: $('expand-frame-label'),
  txStatusLine: $('tx-status-line'),

  // Receive primary
  rxToggleBtn: $('rx-toggle-btn'),
  rxResetBtn: $('rx-reset-btn'),
  rxStatus: $('rx-status'),
  rxNotice: $('rx-notice'),
  rxViewport: $('rx-viewport'),
  rxVideo: $('rx-video'),
  rxOverlay: $('rx-overlay'),
  rxGridBadge: $('rx-grid-badge'),
  rxEmpty: $('rx-empty'),
  rxEmptyText: $('rx-empty-text'),
  rxIncomingFile: $('rx-incoming-file'),
  rxPctLabel: $('rx-pct-label'),
  rxProgressBar: $('rx-progress-bar'),
  rxProgressFill: $('rx-progress-fill'),
  rxTelemetry: $('rx-telemetry'),
  rxFpsLabel: $('rx-fps-label'),
  rxFps: $('rx-fps'),
  rxPpsLabel: $('rx-pps-label'),
  rxPps: $('rx-pps'),
  rxKbpsLabel: $('rx-kbps-label'),
  rxKbps: $('rx-kbps'),

  // Completion card
  rxComplete: $('rx-complete'),
  rxVerifyBadge: $('rx-verify-badge'),
  rxFileName: $('rx-file-name'),
  rxFileStats: $('rx-file-stats'),
  rxFileHash: $('rx-file-hash'),
  rxSaveBtn: $('rx-save-btn'),

  // Diagnostics & tools drawer
  rxDetailsMeta: $('rx-details-meta'),
  rxSwitchBtn: $('rx-switch-btn'),
  rxImageInput: $('rx-image-input'),
  rxModeVal: $('rx-mode-val'),
  rxBlocks: $('rx-blocks'),
  rxDecodeMs: $('rx-decode-ms'),
  rxReadsPps: $('rx-reads-pps'),
  rxCrcStats: $('rx-crc-stats'),
  rxDupes: $('rx-dupes'),
  rxTransferId: $('rx-transfer-id'),
  rxSwatches: Array.from(document.querySelectorAll('#rx-swatches .swatch')),
};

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

function activeTxPhy() {
  return PHY_MODULES[state.phyId] || phyRgb;
}

function activeTxProfile() {
  return state.phyId === 'ofdm-2d' ? 'standard' : state.profile;
}

function getPayloadBytes() {
  return activeTxPhy().getPacketSize(activeTxProfile()) - PACKET_OVERHEAD;
}

function modeBadgeText(mode, gridSize, cols, rows) {
  if (mode === 'ofdm-2d') return `OFDM ${gridSize || 64}×${gridSize || 64}`;
  if (cols && rows) return `RGB ${cols}×${rows}`;
  if (typeof gridSize === 'string' && phyRgb.PROFILES[gridSize]) {
    const p = phyRgb.PROFILES[gridSize];
    return `RGB ${p.cols}×${p.rows}`;
  }
  return `RGB ${gridSize || 48}×${gridSize || 48}`;
}

const state = {
  mode: 'send',
  phyId: 'rgb-grid',
  profile: phyRgb.PHY_INFO.defaultProfile,
  fps: Number(els.fpsSlider.value) || 10,
  gzip: supportsGzip(),

  // Send state
  selectedFile: null,
  rawFileBytes: null,
  encoder: null,
  txStatus: 'idle',
  txRafId: null,
  txLastEmitMs: 0,
  txFrameTimes: [],
  txFramesSent: 0,

  // Receive state
  decoder: new FountainDecoder(),
  rxStream: null,
  rxRunning: false,
  rxRafId: null,
  rxVfcId: null,
  rxLastVideoTime: -1,
  rxProcessing: false,
  rxPrevQuad: null,
  rxLastSuccessSeq: null,
  rxLastSuccessAtMs: 0,
  rxTornDrops: 0,
  rxEarlyDupSkips: 0,
  rxCaptureCanvas: document.createElement('canvas'),
  rxCaptureCtx: null,
  rxDevices: [],
  rxDeviceIdx: 0,
  rxScanTimes: [],
  rxValidTimes: [],
  rxUniqueDataTimes: [],
  rxUniqueBytesWindow: [],
  rxDecodeMsWindow: [],
  rxTotalDecodeMs: 0,
  rxTotalDecodeCount: 0,
  rxLastDecodeMs: 0,
  rxRsCorrectedBytes: 0,
  rxRsCodewordsFixed: 0,
  rxRsFailed: 0,
  rxLockedMode: null,
  rxLockedGridSize: null,
  rxLockedProfile: null,
  rxLockedCols: null,
  rxLockedRows: null,
  rxCompletedBlobUrl: null,
  rxCompletedFile: null,
  rxCompletedSnapshot: null,
};
state.rxCaptureCtx = state.rxCaptureCanvas.getContext('2d', { willReadFrequently: true });

// --- Service Worker ---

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
      els.offlineLabel.textContent = isReady
        ? (navigator.onLine ? 'Offline Ready' : 'Offline')
        : 'Caching…';
    };
    const watch = (w) => { if (w) w.addEventListener('statechange', updateStatus); };
    updateStatus();
    watch(reg.installing);
    watch(reg.waiting);
    reg.addEventListener('updatefound', () => watch(reg.installing));
    navigator.serviceWorker.addEventListener('controllerchange', updateStatus);
    navigator.serviceWorker.ready.then(updateStatus).catch(() => {});
    window.addEventListener('online', updateStatus);
    window.addEventListener('offline', updateStatus);
  } catch {
    els.offlineDot.classList.remove('ready', 'warn');
    els.offlineLabel.textContent = 'Local';
  }
}

// --- Tabs ---

function setMode(mode) {
  state.mode = mode === 'receive' ? 'receive' : 'send';
  const isSend = state.mode === 'send';
  els.tabSend.setAttribute('aria-selected', String(isSend));
  els.tabReceive.setAttribute('aria-selected', String(!isSend));
  els.panelSend.classList.toggle('active', isSend);
  els.panelReceive.classList.toggle('active', !isSend);

  if (isSend) {
    stopCamera();
    els.emitterFrame.classList.remove('expanded');
  } else if (state.txStatus === 'playing') {
    pauseSending();
  }
  history.replaceState(null, '', isSend ? '#send' : '#receive');
}

els.tabSend.addEventListener('click', () => setMode('send'));
els.tabReceive.addEventListener('click', () => setMode('receive'));

// --- SEND MODE ---

function updateSettingsUI() {
  const isOfdm = state.phyId === 'ofdm-2d';
  const payloadBytes = getPayloadBytes();
  els.phyCapacity.textContent = `${payloadBytes} B/pkt`;
  els.densityBlock.hidden = isOfdm;

  for (const btn of els.phyBtns) {
    btn.classList.toggle('active', btn.dataset.phy === state.phyId);
  }
  for (const btn of els.densityBtns) {
    btn.classList.toggle('active', btn.dataset.profile === state.profile);
  }

  const spec = phyRgb.PROFILES[state.profile] || phyRgb.PROFILES.balanced;
  const phyLabel = isOfdm
    ? 'OFDM 64×64'
    : `RGB ${spec.cols}×${spec.rows}`;
  const totalCols = isOfdm ? 70 : spec.cols + phyRgb.QUIET_ZONE_CELLS * 2;
  const totalRows = isOfdm ? 70 : spec.rows + phyRgb.QUIET_ZONE_CELLS * 2;
  els.emitterFrame.style.setProperty('--tx-aspect', `${totalCols} / ${totalRows}`);
  els.emitterFrame.style.setProperty('--tx-aspect-num', String(totalCols / totalRows));
  els.activePhySummary.textContent = phyLabel;
  els.sendSettingsMeta.textContent = `${isOfdm ? 'OFDM' : 'RGB'} · ${state.fps} FPS`;
  els.fpsReadout.textContent = `${state.fps} FPS`;

  const rawKBps = (payloadBytes * state.fps) / 1024;
  if (!state.encoder) {
    els.estTime.textContent = 'Est. —';
    els.estRate.textContent = `${rawKBps.toFixed(1)} KB/s`;
    els.estFrames.textContent = '—';
    return;
  }

  const meta = state.encoder.getMetadata();
  const est = estimateTransfer({
    compressedSize: meta.compressedSize,
    payloadBytes,
    fps: state.fps,
  });
  els.estTime.textContent = `Est. ${formatDuration(est.estimatedSeconds)}`;
  els.estRate.textContent = `${est.effectiveKBps > 0 ? est.effectiveKBps.toFixed(1) : rawKBps.toFixed(1)} KB/s`;
  els.estFrames.textContent = `~${est.totalFrames}`;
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

function renderPreview() {
  activeTxPhy().renderPreviewFrame(els.txCanvas, activeTxProfile());
}

async function rebuildEncoder() {
  if (!state.rawFileBytes || !state.selectedFile) {
    state.encoder = null;
    els.dropzone.hidden = false;
    els.fileSummary.hidden = true;
    els.sendDetailKv.hidden = true;
    renderPreview();
    updateSettingsUI();
    updateSendButtons();
    return;
  }

  showNotice(els.sendNotice, '');
  const payloadBytes = getPayloadBytes();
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
  els.dropzone.hidden = true;
  els.fileSummary.hidden = false;
  els.sendDetailKv.hidden = false;
  els.sendFilename.textContent = meta.filename;
  if (meta.compressed && meta.originalSize > 0) {
    const saved = Math.round((1 - meta.compressedSize / meta.originalSize) * 100);
    els.sendFileSub.textContent = `${formatBytes(meta.originalSize)} → ${formatBytes(meta.compressedSize)} (-${saved}%)`;
    els.sendWireSize.textContent = `${formatBytes(meta.compressedSize)} (gzip)`;
  } else {
    els.sendFileSub.textContent = `${formatBytes(meta.originalSize)} · ${meta.blockCount} blocks`;
    els.sendWireSize.textContent = `${formatBytes(meta.compressedSize)} (raw)`;
  }
  els.sendBlockCount.textContent = String(meta.blockCount);
  els.sendTransferId.textContent = `0x${meta.transferId.toString(16).toUpperCase().padStart(4, '0')}`;
  els.sendSha256.textContent = `SHA-256: ${meta.sha256Hex}`;

  const firstPkt = state.encoder.nextPacket(payloadBytes);
  activeTxPhy().encodeFrame(firstPkt, els.txCanvas, { profile: activeTxProfile() });
  state.encoder.reset();

  els.txStatusLine.textContent = 'Frame 0 · Ready';
  els.expandFrameLabel.textContent = 'Ready';
  updateSettingsUI();
  updateSendButtons();
}

async function handleSelectedFile(file) {
  if (!file) return;
  stopSending();
  try {
    state.selectedFile = file;
    state.rawFileBytes = new Uint8Array(await file.arrayBuffer());
    await rebuildEncoder();
  } catch (err) {
    showNotice(els.sendNotice, `Could not read file: ${err.message}`);
  }
}

function emitOneFrame(now) {
  const payloadBytes = getPayloadBytes();
  const packet = state.encoder.nextPacket(payloadBytes);
  activeTxPhy().encodeFrame(packet, els.txCanvas, { profile: activeTxProfile() });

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
    : (info.phase === 'systematic' ? `blk ${info.blockIndex}` : `rep deg ${info.degree}`);

  els.txStatusLine.textContent = `Frame ${state.txFramesSent} · ${label} · ${actualFps.toFixed(1)} FPS`;
  els.expandFrameLabel.textContent = `Frame ${state.txFramesSent} · ${label}`;
}

function txLoop(now) {
  if (state.txStatus !== 'playing' || !state.encoder) return;
  const interval = 1000 / state.fps;
  if (state.txLastEmitMs === 0 || now - state.txLastEmitMs >= interval - 1) {
    emitOneFrame(now);
    state.txLastEmitMs = state.txLastEmitMs === 0 || now - state.txLastEmitMs > interval * 2
      ? now
      : state.txLastEmitMs + interval;
  }
  state.txRafId = requestAnimationFrame(txLoop);
}

function startSending() {
  if (!state.encoder || state.txStatus === 'playing') return;
  if (state.txStatus === 'idle') {
    state.encoder.reset();
    state.txFramesSent = 0;
    state.txFrameTimes = [];
    state.txLastEmitMs = 0;
  }
  state.txStatus = 'playing';
  updateSendButtons();
  state.txRafId = requestAnimationFrame(txLoop);
}

function pauseSending() {
  if (state.txStatus !== 'playing') return;
  if (state.txRafId) cancelAnimationFrame(state.txRafId);
  state.txRafId = null;
  state.txStatus = 'paused';
  updateSendButtons();
}

function stopSending() {
  if (state.txRafId) cancelAnimationFrame(state.txRafId);
  state.txRafId = null;
  state.txStatus = 'idle';
  state.txFramesSent = 0;
  state.txFrameTimes = [];
  state.txLastEmitMs = 0;

  if (state.encoder) {
    state.encoder.reset();
    const firstPkt = state.encoder.nextPacket(getPayloadBytes());
    activeTxPhy().encodeFrame(firstPkt, els.txCanvas, { profile: activeTxProfile() });
    state.encoder.reset();
    els.txStatusLine.textContent = 'Frame 0 · Ready';
  } else {
    renderPreview();
    els.txStatusLine.textContent = 'Frame 0 · Idle';
  }
  els.expandFrameLabel.textContent = 'Ready';
  updateSendButtons();
}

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
  rebuildEncoder();
});

for (const btn of els.phyBtns) {
  btn.addEventListener('click', async () => {
    const nextPhy = btn.dataset.phy;
    if (!PHY_MODULES[nextPhy] || nextPhy === state.phyId) return;
    stopSending();
    state.phyId = nextPhy;
    updateSettingsUI();
    await rebuildEncoder();
  });
}

for (const btn of els.densityBtns) {
  btn.addEventListener('click', async () => {
    const next = btn.dataset.profile;
    if (next === state.profile) return;
    stopSending();
    state.profile = next;
    updateSettingsUI();
    await rebuildEncoder();
  });
}

els.fpsSlider.addEventListener('input', () => {
  state.fps = Number(els.fpsSlider.value);
  updateSettingsUI();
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
els.expandBtn.addEventListener('click', () => els.emitterFrame.classList.add('expanded'));
els.expandCloseBtn.addEventListener('click', () => els.emitterFrame.classList.remove('expanded'));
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

// --- RECEIVE MODE (Auto-detects RGB Grid vs 2D FFT-OFDM) ---

function mapVideoPointToOverlay(pt, videoW, videoH, overlayW, overlayH) {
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

function drawOverlay(corners, mode, isPacketValid, videoW, videoH) {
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

  // Reject wildly out-of-frame corner artifacts before drawing
  for (let i = 0; i < 4; i++) {
    const p = corners[i];
    if (p.x < -videoW * 0.08 || p.x > videoW * 1.08 || p.y < -videoH * 0.08 || p.y > videoH * 1.08) {
      return;
    }
  }

  const mapped = corners.map((p) => mapVideoPointToOverlay(p, videoW, videoH, cw, ch));
  const strokeColor = isPacketValid ? '#10b981' : '#f59e0b';
  const fillColor = isPacketValid ? 'rgba(16, 185, 129, 0.10)' : 'rgba(245, 158, 11, 0.07)';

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

  // Highlight unique asymmetric anchor corner (BR for RGB, TL for OFDM)
  const anchorIdx = mode === 'ofdm-2d' ? 0 : 2;
  for (let i = 0; i < 4; i++) {
    const p = mapped[i];
    ctx.beginPath();
    ctx.arc(p.x, p.y, (i === anchorIdx ? 5.5 : 4) * dpr, 0, Math.PI * 2);
    ctx.fillStyle = i === anchorIdx ? '#ffffff' : strokeColor;
    ctx.fill();
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = '#0b0d10';
    ctx.stroke();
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
    const code = phyRgb.CALIBRATION_ORDER[i];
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
    els.rxPpsLabel.textContent = 'Unique/s';
    els.rxPps.textContent = snap.avgUniquePps.toFixed(1);
    els.rxKbpsLabel.textContent = 'Avg Speed';
    els.rxKbps.textContent = `${snap.avgKbps.toFixed(1)} KB/s`;
    els.rxPctLabel.textContent = '100%';
    els.rxProgressFill.style.width = '100%';
    els.rxProgressBar.setAttribute('aria-valuenow', '100');

    els.rxBlocks.textContent = snap.overheadRatio != null
      ? `${snap.received} / ${snap.needed} (${snap.overheadRatio.toFixed(2)}×)`
      : `${snap.received} / ${snap.needed}`;
    els.rxDecodeMs.textContent = snap.avgDecodeMs > 0 ? `avg ${snap.avgDecodeMs.toFixed(1)} ms` : '—';
    els.rxReadsPps.textContent = `${snap.avgReadsPps.toFixed(1)}/s`;
    const tearText = snap.tornDrops > 0 ? ` · ${snap.tornDrops} tear` : '';
    els.rxCrcStats.textContent = snap.crcDropPct != null
      ? `${snap.crcErrors} (${snap.crcDropPct}%)${snap.rsFixedText}${tearText}`
      : `${snap.crcErrors}${snap.rsFixedText}${tearText}`;
    els.rxDupes.textContent = snap.earlyDupSkips > 0
      ? `${snap.duplicatePackets + snap.earlyDupSkips} (${snap.earlyDupSkips} early)`
      : String(snap.duplicatePackets);
    const tearMeta = snap.tornDrops > 0 ? ` · ${snap.tornDrops}t` : '';
    els.rxDetailsMeta.textContent = snap.rsCorrectedBytes > 0
      ? `${snap.modeLabel} · ${snap.rsCorrectedBytes}B RS · ${snap.crcErrors} CRC${tearMeta}`
      : `${snap.modeLabel} · ${snap.crcErrors} CRC${tearMeta}`;
  } else {
    els.rxTelemetry.classList.remove('frozen');
    pruneRolling(state.rxScanTimes, now);
    pruneRolling(state.rxValidTimes, now);
    pruneRolling(state.rxUniqueDataTimes, now);
    pruneRolling(state.rxUniqueBytesWindow, now);
    pruneRolling(state.rxDecodeMsWindow, now);

    const scanFps = state.rxScanTimes.length >= 2
      ? ((state.rxScanTimes.length - 1) * 1000) / Math.max(1, now - state.rxScanTimes[0].t)
      : 0;
    const uniquePps = (state.rxUniqueDataTimes.length * 1000) / 2000;
    const readsPps = (state.rxValidTimes.length * 1000) / 2000;
    const kbps = state.rxUniqueBytesWindow.reduce((acc, e) => acc + e.b, 0) / 1024 / 2;
    const avgMs = state.rxDecodeMsWindow.length > 0
      ? state.rxDecodeMsWindow.reduce((acc, e) => acc + e.ms, 0) / state.rxDecodeMsWindow.length
      : state.rxLastDecodeMs;

    els.rxFpsLabel.textContent = 'FPS';
    els.rxFps.textContent = scanFps.toFixed(1);
    els.rxPpsLabel.textContent = 'Unique/s';
    els.rxPps.textContent = uniquePps.toFixed(1);
    els.rxKbpsLabel.textContent = 'Speed';
    els.rxKbps.textContent = `${kbps.toFixed(1)} KB/s`;

    const pct = Math.min(100, Math.round(st.progress * 100));
    els.rxPctLabel.textContent = st.metadata ? `${pct}% · ${st.received}/${st.needed}` : `${pct}%`;
    els.rxProgressFill.style.width = `${pct}%`;
    els.rxProgressBar.setAttribute('aria-valuenow', String(pct));

    els.rxBlocks.textContent = `${st.received} / ${st.needed}`;
    els.rxDecodeMs.textContent = `${avgMs.toFixed(1)} ms`;
    els.rxReadsPps.textContent = `${readsPps.toFixed(1)}/s`;
    const rsText = state.rxRsCorrectedBytes > 0 || state.rxRsFailed > 0
      ? ` · RS ${state.rxRsCorrectedBytes}B/${state.rxRsFailed}f`
      : '';
    const tearText = state.rxTornDrops > 0 ? ` · ${state.rxTornDrops} tear` : '';
    els.rxCrcStats.textContent = `${st.crcErrors}${rsText}${tearText}`;
    els.rxDupes.textContent = state.rxEarlyDupSkips > 0
      ? `${st.duplicatePackets + state.rxEarlyDupSkips} (${state.rxEarlyDupSkips} early)`
      : String(st.duplicatePackets);

    const shortMode = state.rxLockedMode
      ? (state.rxLockedMode === 'ofdm-2d' ? 'OFDM' : 'RGB')
      : 'Auto';
    const tearMeta = state.rxTornDrops > 0 ? ` · ${state.rxTornDrops}t` : '';
    els.rxDetailsMeta.textContent = state.rxRsCorrectedBytes > 0
      ? `${shortMode} · ${state.rxRsCorrectedBytes}B RS · ${st.crcErrors} CRC${tearMeta}`
      : `${shortMode} · ${st.crcErrors} CRC${tearMeta}`;
  }

  if (st.metadata) {
    const gz = st.metadata.compressed ? ' · gzip' : '';
    els.rxIncomingFile.textContent = `${st.metadata.filename} (${formatBytes(st.metadata.originalSize)}${gz})`;
    els.rxTransferId.textContent = `0x${st.transferId.toString(16).toUpperCase().padStart(4, '0')}`;
  } else if (st.preMetaCount > 0) {
    els.rxIncomingFile.textContent = `Buffering ${st.preMetaCount} packet(s)…`;
    els.rxTransferId.textContent = st.transferId != null
      ? `0x${st.transferId.toString(16).toUpperCase().padStart(4, '0')}`
      : '—';
  } else {
    els.rxIncomingFile.textContent = 'Waiting for transfer…';
    els.rxTransferId.textContent = '—';
  }

  els.rxModeVal.textContent = state.rxLockedMode
    ? modeBadgeText(state.rxLockedMode, state.rxLockedGridSize, state.rxLockedCols, state.rxLockedRows)
    : 'Auto';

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
  if (file.blob) state.rxCompletedBlobUrl = URL.createObjectURL(file.blob);

  const elapsedSec = state.decoder.lastTransferStartMs
    ? Math.max(0.05, (now - state.decoder.lastTransferStartMs) / 1000)
    : 0.05;
  const avgKbps = (file.originalSize / 1024) / elapsedSec;
  const avgUniquePps = st.uniqueDataPackets / elapsedSec;
  const avgReadsPps = st.validPackets / elapsedSec;
  const totalAttempts = st.validPackets + st.crcErrors;
  const crcDropPct = totalAttempts > 0 ? Math.round((st.crcErrors / totalAttempts) * 100) : null;
  const overheadRatio = st.needed > 0 ? st.uniqueDataPackets / st.needed : null;
  const avgDecodeMs = state.rxTotalDecodeCount > 0 ? state.rxTotalDecodeMs / state.rxTotalDecodeCount : 0;
  const modeLabel = state.rxLockedMode ? (state.rxLockedMode === 'ofdm-2d' ? 'OFDM' : 'RGB') : 'Auto';
  const rsFixedText = state.rxRsCorrectedBytes > 0 || state.rxRsFailed > 0
    ? ` · RS ${state.rxRsCorrectedBytes}B/${state.rxRsCodewordsFixed}cw/${state.rxRsFailed}f`
    : '';

  state.rxCompletedSnapshot = {
    elapsedSec,
    avgKbps,
    avgUniquePps,
    avgReadsPps,
    avgDecodeMs,
    crcErrors: st.crcErrors,
    crcDropPct,
    duplicatePackets: st.duplicatePackets,
    earlyDupSkips: state.rxEarlyDupSkips,
    tornDrops: state.rxTornDrops,
    received: st.received,
    needed: st.needed,
    overheadRatio,
    modeLabel,
    rsCorrectedBytes: state.rxRsCorrectedBytes,
    rsFixedText,
  };

  els.rxComplete.hidden = false;
  els.rxComplete.classList.toggle('failed', !file.verified);
  els.rxVerifyBadge.classList.toggle('failed', !file.verified);
  els.rxVerifyBadge.textContent = file.verified ? 'SHA-256 Verified' : 'Integrity Check Failed';
  els.rxFileName.textContent = file.name;
  // Non-breaking space prevents awkward mid-word wrap ("av / g")
  els.rxFileStats.textContent = `${formatBytes(file.originalSize)} · ${elapsedSec.toFixed(1)}s · ${avgKbps.toFixed(1)}\u00a0KB/s\u00a0avg`;
  els.rxFileHash.textContent = `SHA-256 ${file.sha256}`;
  els.rxStatus.textContent = file.verified ? 'Transfer complete' : 'SHA-256 mismatch';

  if (state.rxRunning) {
    stopCamera({ preserveStatus: true, completed: true });
  } else {
    els.rxToggleBtn.textContent = 'Scan Next';
    els.rxToggleBtn.classList.add('btn-primary');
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
  state.rxUniqueDataTimes = [];
  state.rxUniqueBytesWindow = [];
  state.rxDecodeMsWindow = [];
  state.rxTotalDecodeMs = 0;
  state.rxTotalDecodeCount = 0;
  state.rxLastDecodeMs = 0;
  state.rxRsCorrectedBytes = 0;
  state.rxRsCodewordsFixed = 0;
  state.rxRsFailed = 0;
  state.rxTornDrops = 0;
  state.rxEarlyDupSkips = 0;
  state.rxPrevQuad = null;
  state.rxLastSuccessSeq = null;
  state.rxLastSuccessAtMs = 0;
  state.rxLockedMode = null;
  state.rxLockedGridSize = null;
  state.rxLockedProfile = null;
  state.rxLockedCols = null;
  state.rxLockedRows = null;
  state.rxCompletedFile = null;
  state.rxCompletedSnapshot = null;
  if (state.rxCompletedBlobUrl) {
    URL.revokeObjectURL(state.rxCompletedBlobUrl);
    state.rxCompletedBlobUrl = null;
  }
  els.rxComplete.hidden = true;
  els.rxEmpty.classList.remove('done');
  els.rxEmptyText.textContent = 'Point at either an RGB Grid or 2D FFT-OFDM sender. Modulation locks automatically.';
  if (!state.rxRunning) {
    els.rxToggleBtn.textContent = 'Start Camera';
    els.rxToggleBtn.classList.add('btn-primary');
    els.rxStatus.textContent = 'Auto-detects RGB & OFDM';
  } else {
    els.rxStatus.textContent = 'Scanning…';
  }
  els.rxSwatches.forEach((s) => { s.style.backgroundColor = '#1f262f'; });
  updateReceiveTelemetry();
}

function detectAuto(imageData, now, isStaticImage) {
  const quad = findFiducialQuad(imageData, {
    expectedMode: 'auto',
    maxDim: 560,
    prevQuad: isStaticImage ? null : state.rxPrevQuad,
  });
  if (!quad) {
    if (!isStaticImage) state.rxPrevQuad = null;
    return null;
  }
  if (!isStaticImage) {
    state.rxPrevQuad = quad.hasPredicted ? null : quad;
  }

  if (quad.mode === 'ofdm-2d') {
    return phyOfdm.detectFrame(imageData, {
      preDetectedQuad: quad,
      returnGeometryOnFail: true,
    });
  }
  return phyRgb.detectFrame(imageData, {
    preDetectedQuad: quad,
    gridSizeHint: !isStaticImage && state.rxLockedMode === 'rgb-grid'
      ? (state.rxLockedProfile ?? state.rxLockedGridSize)
      : undefined,
    lastSuccessSeq: !isStaticImage && state.rxLockedMode === 'rgb-grid' ? state.rxLastSuccessSeq : null,
    lastSuccessAgeMs: state.rxLastSuccessAtMs > 0 ? (now - state.rxLastSuccessAtMs) : Infinity,
    ignoreDuplicate: isStaticImage,
    returnGeometryOnFail: true,
  });
}

async function processImageData(imageData, { drawLiveOverlay = true, isStaticImage = false } = {}) {
  if (state.rxCompletedSnapshot) return { detected: null, packetAccepted: false };

  const now = performance.now();
  const prevUniqueData = state.decoder.uniqueDataPackets;
  const prevUniqueBytes = state.decoder.uniqueDataBytes;
  const detected = detectAuto(imageData, now, isStaticImage);

  state.rxScanTimes.push({ t: now });
  if (detected) {
    state.rxLastDecodeMs = detected.decodeMs;
    state.rxDecodeMsWindow.push({ t: now, ms: detected.decodeMs });
    state.rxTotalDecodeMs += detected.decodeMs;
    state.rxTotalDecodeCount++;
    if (detected.rsCorrectedBytes) state.rxRsCorrectedBytes += detected.rsCorrectedBytes;
    if (detected.rsCodewordsFixed) state.rxRsCodewordsFixed += detected.rsCodewordsFixed;
    if (detected.status === 'torn') state.rxTornDrops++;
    else if (detected.status === 'duplicate') state.rxEarlyDupSkips++;
    else if (detected.rsFailed) state.rxRsFailed++;
  }

  let packetAccepted = false;
  let overlayHealthy = false;
  if (detected && detected.status === 'duplicate') {
    overlayHealthy = true;
    updateSwatches(detected.centroids);
    if (drawLiveOverlay) {
      const badgeMode = state.rxLockedMode || detected.mode;
      const badgeSize = state.rxLockedMode === detected.mode ? detected.gridSize : (state.rxLockedGridSize || detected.gridSize);
      const badgeCols = state.rxLockedMode === detected.mode ? detected.cols : state.rxLockedCols;
      const badgeRows = state.rxLockedMode === detected.mode ? detected.rows : state.rxLockedRows;
      els.rxGridBadge.textContent = modeBadgeText(badgeMode, badgeSize, badgeCols, badgeRows);
      els.rxGridBadge.hidden = false;
    }
  } else if (detected && detected.status === 'torn') {
    if (drawLiveOverlay) {
      const showMode = state.rxLockedMode || detected.mode;
      els.rxGridBadge.textContent = `${modeBadgeText(showMode, detected.gridSize, detected.cols, detected.rows)} · tear`;
      els.rxGridBadge.hidden = false;
    }
  } else if (detected && detected.packetBytes) {
    updateSwatches(detected.centroids);
    const res = await state.decoder.ingestPacket(detected.packetBytes);
    if (res.accepted) {
      packetAccepted = true;
      overlayHealthy = true;
      state.rxLockedMode = detected.mode;
      state.rxLockedGridSize = detected.gridSize;
      state.rxLockedProfile = detected.profile ?? null;
      state.rxLockedCols = detected.cols ?? detected.gridSize ?? null;
      state.rxLockedRows = detected.rows ?? detected.gridSize ?? null;
      // Only update lastSuccessSeq after BOTH RS-FEC and transport CRC-32 pass
      if (detected.frameSeq != null) {
        state.rxLastSuccessSeq = detected.frameSeq;
        state.rxLastSuccessAtMs = now;
      } else {
        state.rxLastSuccessSeq = null;
        state.rxLastSuccessAtMs = 0;
      }
      state.rxValidTimes.push({ t: now });

      if (state.decoder.uniqueDataPackets > prevUniqueData) {
        state.rxUniqueDataTimes.push({ t: now });
        state.rxUniqueBytesWindow.push({ t: now, b: state.decoder.uniqueDataBytes - prevUniqueBytes });
      }
    }
    if (drawLiveOverlay) {
      const badgeMode = state.rxLockedMode || detected.mode;
      const badgeSize = state.rxLockedMode === detected.mode ? detected.gridSize : (state.rxLockedGridSize || detected.gridSize);
      const badgeCols = state.rxLockedMode === detected.mode ? detected.cols : state.rxLockedCols;
      const badgeRows = state.rxLockedMode === detected.mode ? detected.rows : state.rxLockedRows;
      els.rxGridBadge.textContent = modeBadgeText(badgeMode, badgeSize, badgeCols, badgeRows);
      els.rxGridBadge.hidden = false;
    }
  } else if (detected && drawLiveOverlay) {
    const showMode = state.rxLockedMode || detected.mode;
    const showSize = state.rxLockedMode === 'rgb-grid' ? state.rxLockedGridSize : detected.gridSize;
    const showCols = state.rxLockedMode === 'rgb-grid' ? (detected.cols ?? state.rxLockedCols) : detected.cols;
    const showRows = state.rxLockedMode === 'rgb-grid' ? (detected.rows ?? state.rxLockedRows) : detected.rows;
    els.rxGridBadge.textContent = `${modeBadgeText(showMode, showSize, showCols, showRows)} · sync`;
    els.rxGridBadge.hidden = false;
  } else if (drawLiveOverlay) {
    els.rxGridBadge.hidden = true;
  }

  if (drawLiveOverlay && !state.rxCompletedSnapshot) {
    const showCorners = detected?.corners && (!state.rxLockedMode || overlayHealthy || detected.mode === state.rxLockedMode)
      ? detected.corners
      : null;
    drawOverlay(showCorners, detected?.mode, overlayHealthy, imageData.width, imageData.height);
  }

  updateReceiveTelemetry(now);
  return { detected, packetAccepted };
}

function captureAndDecodeCurrentVideoFrame() {
  const video = els.rxVideo;
  if (video.readyState < 2 || state.rxProcessing) return;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw <= 0 || vh <= 0) return;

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

function scheduleNextRxFrame() {
  if (!state.rxRunning) return;
  const video = els.rxVideo;
  if (typeof video.requestVideoFrameCallback === 'function') {
    state.rxVfcId = video.requestVideoFrameCallback(() => {
      state.rxVfcId = null;
      if (!state.rxRunning) return;
      captureAndDecodeCurrentVideoFrame();
      scheduleNextRxFrame();
    });
  } else {
    state.rxRafId = requestAnimationFrame(() => {
      state.rxRafId = null;
      if (!state.rxRunning) return;
      if (video.readyState >= 2 && video.currentTime !== state.rxLastVideoTime) {
        state.rxLastVideoTime = video.currentTime;
        captureAndDecodeCurrentVideoFrame();
      }
      scheduleNextRxFrame();
    });
  }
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
    showNotice(els.rxNotice, 'Camera API unavailable. Open over HTTPS or localhost, or use Decode Image in Diagnostics.');
    return;
  }
  if (state.decoder.getState().isComplete) resetDecoder();
  stopCamera();

  const baseConstraints = deviceId
    ? { deviceId: { exact: deviceId } }
    : { facingMode: { ideal: 'environment' } };

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...baseConstraints,
          width: { ideal: 1920, min: 640 },
          height: { ideal: 1080, min: 480 },
          frameRate: { ideal: 60 },
        },
      });
    } catch (err) {
      if (err?.name !== 'OverconstrainedError' && err?.name !== 'ConstraintNotSatisfiedError') {
        throw err;
      }
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...baseConstraints,
          width: { ideal: 1280, min: 640 },
          height: { ideal: 720, min: 480 },
        },
      });
    }
    state.rxStream = stream;
    els.rxVideo.srcObject = stream;
    await els.rxVideo.play();

    state.rxRunning = true;
    state.rxLastVideoTime = -1;
    state.rxPrevQuad = null;
    els.rxEmpty.hidden = true;
    els.rxEmpty.classList.remove('done');
    els.rxToggleBtn.textContent = 'Stop';
    els.rxToggleBtn.classList.remove('btn-primary');

    const track = stream.getVideoTracks()[0];
    const s = track?.getSettings?.() || {};
    const fpsTag = s.frameRate ? ` @ ${Math.round(s.frameRate)}fps` : '';
    els.rxStatus.textContent = s.width && s.height ? `Scanning · ${s.width}×${s.height}${fpsTag}` : 'Scanning…';

    await refreshCameraDevices();
    scheduleNextRxFrame();
  } catch (err) {
    showNotice(els.rxNotice, `Camera error: ${err.message || err.name}`);
    els.rxStatus.textContent = 'Camera unavailable';
    els.rxEmpty.hidden = false;
  }
}

function stopCamera({ preserveStatus = false, completed = false } = {}) {
  state.rxRunning = false;
  if (state.rxVfcId != null && typeof els.rxVideo.cancelVideoFrameCallback === 'function') {
    els.rxVideo.cancelVideoFrameCallback(state.rxVfcId);
  }
  state.rxVfcId = null;
  if (state.rxRafId != null) cancelAnimationFrame(state.rxRafId);
  state.rxRafId = null;
  state.rxLastVideoTime = -1;
  state.rxPrevQuad = null;
  if (state.rxStream) {
    state.rxStream.getTracks().forEach((t) => t.stop());
    state.rxStream = null;
  }
  els.rxVideo.srcObject = null;
  els.rxEmpty.hidden = false;
  clearOverlay();

  els.rxToggleBtn.classList.add('btn-primary');
  if (completed) {
    els.rxEmpty.classList.add('done');
    els.rxEmptyText.textContent = 'Transfer complete · camera paused. Save below or tap Scan Next.';
    els.rxToggleBtn.textContent = 'Scan Next';
  } else {
    els.rxEmpty.classList.remove('done');
    els.rxEmptyText.textContent = 'Point at either an RGB Grid or 2D FFT-OFDM sender. Modulation locks automatically.';
    els.rxToggleBtn.textContent = 'Start Camera';
  }
  if (!preserveStatus) els.rxStatus.textContent = 'Auto-detects RGB & OFDM';
}

async function decodeStaticImageFile(file) {
  if (!file) return;
  showNotice(els.rxNotice, '');
  if (state.decoder.getState().isComplete) resetDecoder();
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const imageData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    if (bitmap.close) bitmap.close();

    const { detected, packetAccepted } = await processImageData(imageData, {
      drawLiveOverlay: false,
      isStaticImage: true,
    });
    if (detected?.status === 'torn') {
      showNotice(els.rxNotice, `${modeBadgeText(detected.mode, detected.gridSize, detected.cols, detected.rows)} rolling-shutter tear detected.`);
    } else if (!detected || !detected.packetBytes) {
      showNotice(els.rxNotice, 'No RGB Grid or 2D FFT-OFDM frame detected in that image.');
    } else if (!packetAccepted) {
      showNotice(els.rxNotice, `${modeBadgeText(detected.mode, detected.gridSize, detected.cols, detected.rows)} detected, but CRC rejected the packet.`);
    } else if (!state.rxCompletedSnapshot) {
      els.rxStatus.textContent = `Decoded ${modeBadgeText(detected.mode, detected.gridSize, detected.cols, detected.rows)} (${detected.decodeMs.toFixed(1)} ms)`;
    }
  } catch (err) {
    showNotice(els.rxNotice, `Could not decode image: ${err.message}`);
  }
}

els.rxToggleBtn.addEventListener('click', () => {
  if (state.rxRunning) stopCamera();
  else startCamera();
});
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

function init() {
  if (!supportsGzip()) {
    els.gzipToggle.checked = false;
    els.gzipToggle.disabled = true;
    els.gzipStatus.textContent = 'Unavailable in this browser';
    state.gzip = false;
  }
  updateSettingsUI();
  updateSendButtons();
  renderPreview();
  if (location.hash === '#receive') setMode('receive');
  registerServiceWorker();
}

init();
