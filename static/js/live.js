const byId = (id) => document.getElementById(id);

let lastPlcTriggerKey = null;
let plcSignalHighlightUntil = 0;
let analysisRequestInFlight = false;
let statusRequestInFlight = false;
let lastDiagramFrameIndex = null;
let streamRetryTimer = null;
let streamRetryDelayMs = 1000;
let consecutiveStatusFailures = 0;
let lastLiveVideoProgressAt = Date.now();
let lastLiveVideoCurrentTime = -1;
let liveStreamGeneration = 0;
let liveStreamAbortController = null;
let liveMediaSource = null;
let liveObjectUrl = "";
let liveInitialPositioned = false;
let liveStreamRequested = false;
let webRtcPlayer = null;
let webRtcFailed = false;
let videoSourceUtcMs = null;
let liveSourceClock = null;
let sourceTimedMode = null;
let plcConnection = false;
let diagramEventVersion = "";
let timedSignalVersion = "";
let lastPlaybackCheckAt = -Infinity;
let lastDroppedFrameAt = -Infinity;
let lastDroppedFrameCount = 0;
const sourceEventTimeline = window.Tx2EventTimeline ? new window.Tx2EventTimeline()
  : { session: "", version: 0, ingest() {}, atFrame() { return { event: null, highlight: false }; } };
const liveRecovery = window.Tx2LiveRecovery ? new window.Tx2LiveRecovery() : null;
const videoPlcEvents = [];
const liveClientId = window.crypto?.randomUUID?.()
  || `${Date.now()}-${Math.random().toString(16).slice(2)}`;

const STATUS_FAILURE_THRESHOLD = 3;
const PLC_SIGNAL_HIGHLIGHT_MS = 4000;
const MEASUREMENT_HIGHLIGHT_MS = 900;
const LIVE_TARGET_LATENCY_SECONDS = 0.35;
const LIVE_SOFT_LATENCY_SECONDS = 0.7;
const LIVE_CATCHUP_RATE = 1.05;
const LIVE_STALL_TIMEOUT_MS = 8000;
const LIVE_STARTUP_TIMEOUT_MS = 15000;

function setPill(element, text, tone) {
  element.textContent = text;
  element.className = `pill ${tone || ""}`.trim();
}

function compactMeasurement(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "-";

  let total = Math.round(Math.abs(numeric) * 16);
  const sign = numeric < 0 ? "-" : "";
  const feet = Math.floor(total / 192);
  total -= feet * 192;
  const inches = Math.floor(total / 16);
  let numerator = total % 16;
  let denominator = 16;
  while (numerator && numerator % 2 === 0) {
    numerator /= 2;
    denominator /= 2;
  }
  const inchText = numerator
    ? `${inches} ${numerator}/${denominator}`
    : `${inches}`;
  return `${sign}${feet}' ${inchText}"`;
}

function updateDiagram(result) {
  const pieces = Array.isArray(result?.pieces) ? result.pieces : [];
  const rectWidth = Math.max(1, Number(result?.rectified_width || 1));
  const rectHeight = Math.max(1, Number(result?.rectified_height || 1));
  const mapY = (value) => (
    Math.max(66, Math.min(232, 58 + (Number(value) / rectHeight) * 182))
  );
  const referenceValue = result?.calibration?.reference_y;
  const referenceY = Number.isFinite(Number(referenceValue))
    ? mapY(referenceValue)
    : 156;

  byId("diagram-reference").setAttribute("y1", referenceY);
  byId("diagram-reference").setAttribute("y2", referenceY);
  byId("diagram-reference-label").setAttribute(
    "y",
    Math.min(252, referenceY + 22),
  );

  byId("diagram-pieces").innerHTML = pieces.map((piece, index) => {
    const box = piece.box || {};
    const lineY = piece?.sobel?.line?.y;
    if (!Number.isFinite(Number(lineY))) return "";

    const centerRatio = (
      Number(box.x || 0) + Number(box.w || 0) / 2
    ) / rectWidth;
    const x = 92 + Math.max(0, Math.min(1, centerRatio)) * 576;
    const width = Math.max(
      12,
      Math.min(34, (Number(box.w || 0) / rectWidth) * 576),
    );
    const frontY = mapY(lineY);
    const valid = Boolean(piece.valid);
    const color = valid ? "#16845a" : "#c5782d";
    const label = compactMeasurement(piece.measurement?.measurement_in);

    return `
      <g>
        <rect x="${x - width / 2}" y="68" width="${width}" height="${Math.max(8, frontY - 68)}" rx="3"
          fill="url(#live-steel)" stroke="#536066" stroke-width="1"></rect>
        <line x1="${x - width / 2 - 2}" x2="${x + width / 2 + 2}" y1="${frontY}" y2="${frontY}"
          stroke="${color}" stroke-width="5" stroke-linecap="round"></line>
        <text x="${x}" y="${Math.min(254, frontY + 17 + (index % 2) * 14)}" text-anchor="middle"
          fill="${color}" font-size="11" font-weight="900">P${Number(piece.piece_id)} ${label}</text>
      </g>`;
  }).join("");

  const summary = result?.measurement_summary || {};
  byId("diagram-summary").textContent = pieces.length
    ? `${Number(summary.valid_count || 0)} / ${pieces.length} valid piece measurements`
    : "No pieces detected";
}

function signalTime(trigger) {
  const raw = trigger?.event_source_timestamp || trigger?.read_utc;
  if (!raw) return "";

  const parsed = new Date(raw);
  return Number.isNaN(parsed.getTime())
    ? String(raw)
    : parsed.toLocaleTimeString(
      [],
      { hour: "2-digit", minute: "2-digit", second: "2-digit" },
    );
}

function plcTriggerKey(plc, trigger) {
  if (!trigger) return "";
  if (trigger.event_key) return String(trigger.event_key);
  return [
    trigger.event_source_timestamp || "",
    trigger.read_utc || "",
    Number(plc.events_found || 0),
  ].join("|");
}

function updateMeasurementHighlight() {
  if (sourceTimedMode === true) {
    const state = sourceEventTimeline.atFrame(videoSourceUtcMs);
    const fresh = Number.isFinite(videoSourceUtcMs) && Date.now() - videoSourceUtcMs <= 3000;
    byId("original-stage").classList.toggle("measurement-taken", fresh && state.highlight);
    liveVideo.dataset.skippedPlcMarkers = String(sourceEventTimeline.skippedMarkers);
    if (state.event && fresh) {
      const event = state.event;
      lastPlcTriggerKey = event.event_key;
      const signalVersion = `${sourceEventTimeline.session}:${event.event_key}:${state.highlight}`;
      if (plcConnection && signalVersion !== timedSignalVersion) {
        timedSignalVersion = signalVersion;
        byId("plc-signal").className = `plc-signal ${state.highlight ? "received" : "seen"}`;
        byId("plc-signal-text").textContent = `${state.highlight ? "PLC signal received" : "Last PLC Cut Signal"} | ${signalTime(event)}`;
        byId("plc-signal").title = event.event_source_timestamp || "";
      }
      const version = `${sourceEventTimeline.session}:${event.event_key}:${event.version}`;
      if (version !== diagramEventVersion) {
        diagramEventVersion = version;
        if (event.result) updateDiagram(event.result);
        else {
          byId("diagram-pieces").innerHTML = "";
          byId("diagram-summary").textContent = ["pending", "selected"].includes(event.sync_status) ? "Measuring..." : "Measurement unavailable";
        }
      }
    }
    return;
  }
  if (liveVideo?.dataset.transport === "webrtc") {
    const matched = Number.isFinite(videoSourceUtcMs)
      && Date.now() - videoSourceUtcMs <= 3000 && videoPlcEvents.some(
      (event) => videoSourceUtcMs >= event.utcMs - 100
        && videoSourceUtcMs <= event.utcMs + MEASUREMENT_HIGHLIGHT_MS,
    );
    byId("original-stage").classList.toggle("measurement-taken", matched);
    return;
  }
  // Receipt-time notifications must not color a video with an unknown source clock.
  byId("original-stage").classList.remove("measurement-taken");
}

function updatePlcSignal(plc) {
  const signal = byId("plc-signal");
  const text = byId("plc-signal-text");
  const trigger = plc.last_trigger;
  plcConnection = Boolean(plc.connected);
  if (sourceTimedMode === null) return;
  if (sourceTimedMode === true) {
    if (!plcConnection) {
      timedSignalVersion = "";
      signal.className = "plc-signal offline";
      text.textContent = "PLC disconnected";
    } else if (!Number.isFinite(videoSourceUtcMs)) {
      signal.className = "plc-signal";
      text.textContent = "Waiting for video...";
    } else if (!lastPlcTriggerKey) {
      signal.className = "plc-signal";
      text.textContent = "Waiting for PLC signal";
    }
    updateMeasurementHighlight();
    return;
  }

  if (!plc.connected) {
    plcSignalHighlightUntil = 0;
    signal.className = "plc-signal offline";
    text.textContent = "PLC disconnected";
    signal.title = "";
  } else if (!trigger) {
    plcSignalHighlightUntil = 0;
    signal.className = "plc-signal";
    text.textContent = "Waiting for PLC signal";
    signal.title = "";
  } else {
    const triggerKey = plcTriggerKey(plc, trigger);
    const receivedNow = (
      triggerKey !== lastPlcTriggerKey
      && (lastPlcTriggerKey !== null || Boolean(plc.signal_recent))
    );
    if (receivedNow) {
      const now = Date.now();
      plcSignalHighlightUntil = now + PLC_SIGNAL_HIGHLIGHT_MS;
      const utcMs = Date.parse(trigger.event_source_timestamp || "");
      if (Number.isFinite(utcMs)) {
        videoPlcEvents.push({ key: triggerKey, utcMs });
        if (videoPlcEvents.length > 64) videoPlcEvents.shift();
      }
    }

    updateMeasurementHighlight();

    const highlighting = Date.now() < plcSignalHighlightUntil;
    const time = signalTime(trigger);
    signal.className = `plc-signal ${highlighting ? "received" : "seen"}`;
    text.textContent = `${
      highlighting ? "PLC signal received" : "Last PLC Cut Signal"
    }${time ? ` | ${time}` : ""}`;
    signal.title = (
      trigger.event_source_timestamp || trigger.read_utc || ""
    );
    lastPlcTriggerKey = triggerKey;
  }
}

async function refreshAnalysis() {
  if (analysisRequestInFlight) return;
  analysisRequestInFlight = true;

  try {
    const response = await fetch(
      `/api/live/frame?metadata=1&timeline_after=${sourceEventTimeline.version}&timeline_session=${encodeURIComponent(sourceEventTimeline.session)}${sourceTimedMode === true ? "&timeline_only=1" : ""}`,
      { cache: "no-store" },
    );
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "frame error");

    const result = data.result;
    sourceEventTimeline.ingest(data.timeline);
    updatePlcSignal(data.plc || {});
    if (sourceTimedMode === false && result && result.frame_index !== lastDiagramFrameIndex) {
      lastDiagramFrameIndex = result.frame_index;
      updateDiagram(result);
    }
    updateMeasurementHighlight();
  } catch {
    // Preserve the last valid UI state during a transient metadata failure.
  } finally {
    analysisRequestInFlight = false;
  }
}

async function refreshStatus() {
  if (statusRequestInFlight) return;
  statusRequestInFlight = true;

  try {
    const response = await fetch(
      "/api/live/status?summary=1",
      { cache: "no-store" },
    );
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "status error");

    const camera = data.camera || {};
    const processor = data.processor || {};
    const database = data.database || {};
    consecutiveStatusFailures = 0;
    updatePlcSignal(data.plc || {});
    if (liveRecovery && sourceTimedMode && !document.hidden && !streamRetryTimer) {
      const published = data.live_stream?.presentation?.last_source_ms;
      if (!resumeTimedPlayback() && !liveVideo.seeking
        && liveRecovery.shouldRecover(published, videoSourceUtcMs, performance.now())) {
        if (!resumeTimedPlayback(true)) reconnectLiveVideo();
      }
    }
    const healthy = (
      camera.connected
      && processor.ok
      && !data.recorder?.error
      && (!camera.measurement_source_time_required
        || camera.source_clock === "camera_rtcp_sender_report")
      && (!database.enabled || database.ok)
      && (sourceTimedMode !== true || (Number.isFinite(videoSourceUtcMs) && Date.now() - videoSourceUtcMs <= 1500))
    );
    const label = database.enabled
      ? (healthy ? "live" : "check status")
      : "simulation";
    setPill(
      byId("top-state"),
      label,
      healthy && database.enabled ? "ok" : "warn",
    );
  } catch {
    consecutiveStatusFailures += 1;
    if (consecutiveStatusFailures >= STATUS_FAILURE_THRESHOLD) {
      setPill(byId("top-state"), "disconnected", "err");
    }
  } finally {
    statusRequestInFlight = false;
  }
}

const liveVideo = byId("live-video");
const liveStage = byId("original-stage");
const liveVideoState = byId("live-video-state");

function resumeTimedPlayback(recoverLag = false) {
  if (!sourceTimedMode || !liveInitialPositioned || liveVideo.seeking || document.hidden
    || !liveRecovery || !liveSourceClock
    || (!recoverLag && Date.now() - lastLiveVideoProgressAt <= 500)) {
    return false;
  }
  const nextTime = recoverLag
    ? liveSourceClock.recentFrame(liveVideo.buffered, liveVideo.currentTime,
      liveRecovery.lastShownMs + 750, LIVE_TARGET_LATENCY_SECONDS)
    : liveRecovery.resumeAfterGap(liveVideo.buffered, liveVideo.currentTime, liveSourceClock);
  if (nextTime === null) return false;
  liveRecovery.behindSince = null;
  liveVideo.currentTime = nextTime;
  return true;
}

function keepLiveVideoNearEdge() {
  if (liveVideo.dataset.transport === "webrtc") return;
  if (resumeTimedPlayback()) return;
  if (!liveVideo.buffered.length || liveVideo.readyState < 2) return;
  const now = performance.now();
  if (now - lastPlaybackCheckAt < 500) return;
  lastPlaybackCheckAt = now;
  const liveEdge = liveVideo.buffered.end(liveVideo.buffered.length - 1);
  const latency = liveEdge - liveVideo.currentTime;
  const quality = liveVideo.getVideoPlaybackQuality?.();
  const dropped = quality?.droppedVideoFrames ?? 0;
  if (dropped > lastDroppedFrameCount) lastDroppedFrameAt = now;
  lastDroppedFrameCount = dropped;
  const rate = quality && now - lastDroppedFrameAt > 3000 && latency > LIVE_SOFT_LATENCY_SECONDS
    ? LIVE_CATCHUP_RATE : 1;
  if (liveVideo.playbackRate !== rate) liveVideo.playbackRate = rate;
}

function stopLiveVideoTransport() {
  if (webRtcPlayer) webRtcPlayer.close();
  webRtcPlayer = null;
  videoSourceUtcMs = null;
  if (liveRecovery) liveRecovery.behindSince = null;
  timedSignalVersion = "";
  lastPlaybackCheckAt = lastDroppedFrameAt = -Infinity;
  lastDroppedFrameCount = 0;
  liveVideo.playbackRate = 1;
  liveSourceClock = null;
  liveInitialPositioned = false;
  if (liveStreamAbortController) liveStreamAbortController.abort();
  liveStreamAbortController = null;
  liveMediaSource = null;
  if (liveObjectUrl) URL.revokeObjectURL(liveObjectUrl);
  liveObjectUrl = "";
}

function releaseLiveStream() {
  liveStreamRequested = false;
  navigator.sendBeacon(
    `/api/live/disconnect?client_id=${encodeURIComponent(liveClientId)}`,
  );
}

function appendLiveChunk(sourceBuffer, chunk, generation) {
  return new Promise((resolve, reject) => {
    if (generation !== liveStreamGeneration) {
      resolve();
      return;
    }

    const cleanup = () => {
      sourceBuffer.removeEventListener("updateend", onUpdateEnd);
      sourceBuffer.removeEventListener("error", onError);
    };
    const onUpdateEnd = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error("The browser rejected a live video fragment."));
    };

    sourceBuffer.addEventListener("updateend", onUpdateEnd, { once: true });
    sourceBuffer.addEventListener("error", onError, { once: true });
    try {
      sourceBuffer.appendBuffer(chunk);
    } catch (error) {
      cleanup();
      reject(error);
    }
  });
}

async function trimLiveBuffer(sourceBuffer, generation) {
  if (
    generation !== liveStreamGeneration
    || !sourceBuffer.buffered.length
  ) return;
  const now = liveVideo.currentTime;
  if (now - sourceBuffer.buffered.start(0) < 30) return;
  const removeEnd = now - 15;
  await new Promise((resolve, reject) => {
    const cleanup = () => {
      sourceBuffer.removeEventListener("updateend", onUpdateEnd);
      sourceBuffer.removeEventListener("error", onError);
    };
    const onUpdateEnd = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error("Could not trim the live video buffer."));
    };
    sourceBuffer.addEventListener("updateend", onUpdateEnd, { once: true });
    sourceBuffer.addEventListener("error", onError, { once: true });
    try {
      sourceBuffer.remove(0, removeEnd);
    } catch (error) {
      cleanup();
      reject(error);
    }
  });
}

async function consumeLiveStream(mediaSource, generation, config) {
  const sourceBuffer = mediaSource.addSourceBuffer(config.mime_type);
  const controller = new AbortController();
  liveStreamAbortController = controller;
  const clock = config.source_clock_verified ? new window.Tx2SourceClock() : null;
  liveSourceClock = clock;
  liveVideo.dataset.sourceClockSession = config.session_id || "";
  const afterSource = clock && Number.isFinite(liveRecovery?.lastShownMs)
    ? `&after_source_ms=${encodeURIComponent(liveRecovery.lastShownMs)}` : "";
  const response = await fetch(
    `/api/live/stream.mp4?generation=${generation}&client_id=${
      encodeURIComponent(liveClientId)
    }&session_id=${encodeURIComponent(config.session_id || "")}${afterSource}`,
    { cache: "no-store", signal: controller.signal },
  );
  if (!response.ok || !response.body) {
    throw new Error(`Live stream returned HTTP ${response.status}.`);
  }

  const reader = response.body.getReader();
  let pendingChunks = [];
  let pendingBytes = 0;
  let lastAppendAt = performance.now();
  const bufferingStarted = lastAppendAt;
  while (generation === liveStreamGeneration) {
    const { done, value } = await reader.read();
    if (done) throw new Error("The live stream ended.");
    if (!value?.byteLength) continue;
    if (clock) clock.feed(value);
    pendingChunks.push(value);
    pendingBytes += value.byteLength;
    if (pendingBytes < config.append_bytes
      && performance.now() - lastAppendAt < 50) continue;

    const appendData = new Uint8Array(pendingBytes);
    let offset = 0;
    pendingChunks.forEach((part) => {
      appendData.set(part, offset);
      offset += part.byteLength;
    });
    pendingChunks = [];
    pendingBytes = 0;
    await appendLiveChunk(sourceBuffer, appendData, generation);
    lastAppendAt = performance.now();
    await trimLiveBuffer(sourceBuffer, generation);
    if (generation !== liveStreamGeneration) return;
    if (sourceTimedMode && !liveInitialPositioned) {
      if (!liveVideo.buffered.length) continue;
      const start = liveVideo.buffered.start(liveVideo.buffered.length - 1);
      const end = liveVideo.buffered.end(liveVideo.buffered.length - 1);
      if (end - start < LIVE_TARGET_LATENCY_SECONDS
        && lastAppendAt - bufferingStarted < 650) continue;
      liveInitialPositioned = true;
      const position = Math.max(start, end - LIVE_TARGET_LATENCY_SECONDS);
      if (position > liveVideo.currentTime) liveVideo.currentTime = position;
    }
    keepLiveVideoNearEdge();
    if (liveVideo.paused) liveVideo.play().catch(() => {});
  }
}

async function waitForLiveConfig(generation) {
  const deadline = performance.now() + LIVE_STARTUP_TIMEOUT_MS - 1000;
  const url = `/api/live/presentation/config?client_id=${encodeURIComponent(liveClientId)}`;
  while (generation === liveStreamGeneration) {
    const response = await fetch(url, { cache: "no-store" });
    if (response.ok) return response.json();
    if (response.status !== 503 || performance.now() >= deadline) {
      throw new Error(`Presentation returned HTTP ${response.status}.`);
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  return null;
}

async function startLiveVideo() {
  const generation = liveStreamGeneration + 1;
  liveStreamGeneration = generation;
  stopLiveVideoTransport();
  liveVideo.dataset.streamError = "";
  liveStage.classList.remove("stream-ready");
  liveVideoState.textContent = "Connecting to live video...";
  lastLiveVideoProgressAt = Date.now();
  lastLiveVideoCurrentTime = -1;

  if (new URLSearchParams(location.search).get("transport") === "webrtc"
    && !webRtcFailed && window.Tx2WebRtcPlayer) {
    const player = new window.Tx2WebRtcPlayer(liveVideo, (utcMs, metadata) => {
      const age = utcMs === null ? null : Date.now() - utcMs;
      videoSourceUtcMs = age !== null && age >= -50 && age <= 3000 ? utcMs : null;
      liveVideo.dataset.sourceUtcMs = videoSourceUtcMs === null ? "" : String(videoSourceUtcMs);
      liveVideo.dataset.sourceAgeMs = age === null ? "" : age.toFixed(1);
      liveVideo.dataset.rtpTimestamp = String(metadata.rtpTimestamp ?? "");
      updateMeasurementHighlight();
      noteLiveVideoProgress(true);
    });
    webRtcPlayer = player;
    try {
      const started = await player.start();
      if (generation !== liveStreamGeneration) return;
      if (started) return;
    } catch (error) {
      liveVideo.dataset.webRtcError = String(error?.message || error);
    }
    player.close();
    webRtcPlayer = null;
    webRtcFailed = true;
  }
  liveVideo.dataset.transport = "mp4";
  liveStreamRequested = true;

  let config;
  try {
    config = await waitForLiveConfig(generation);
  } catch (error) {
    if (generation !== liveStreamGeneration) return;
    liveVideo.dataset.streamError = String(error?.message || error);
    reconnectLiveVideo();
    return;
  }
  if (!config || generation !== liveStreamGeneration) return;
  if (config.source_clock_verified && !window.Tx2SourceClock) {
    releaseLiveStream();
    liveVideoState.textContent = "Reload the Live page to load source-timed playback.";
    liveVideo.dataset.streamError = liveVideoState.textContent;
    return;
  }
  if (config.source_clock_verified && sourceTimedMode !== true) lastPlcTriggerKey = null;
  sourceTimedMode = config.source_clock_verified === true;
  liveVideo.dataset.sourceClockVerified = String(sourceTimedMode);
  if (!window.MediaSource || !MediaSource.isTypeSupported(config.mime_type)) {
    if (sourceTimedMode) {
      releaseLiveStream();
      liveVideoState.textContent = "Source-timed playback is not supported in this browser.";
      liveVideo.dataset.streamError = liveVideoState.textContent;
      return;
    }
    liveVideo.src = `/api/live/stream.mp4?fallback=${Date.now()}&client_id=${
      encodeURIComponent(liveClientId)
    }`;
    liveVideo.load();
    liveVideo.play().catch(() => {});
    return;
  }

  const mediaSource = new MediaSource();
  liveMediaSource = mediaSource;
  liveObjectUrl = URL.createObjectURL(mediaSource);
  liveVideo.src = liveObjectUrl;
  mediaSource.addEventListener("sourceopen", () => {
    if (generation !== liveStreamGeneration) return;
    consumeLiveStream(mediaSource, generation, config).catch((error) => {
      if (error?.name !== "AbortError" && generation === liveStreamGeneration) {
        liveVideo.dataset.streamError = String(error?.message || error);
        reconnectLiveVideo();
      }
    });
  }, { once: true });
  liveVideo.load();
}

function reconnectLiveVideo() {
  if (streamRetryTimer !== null) return;
  streamRetryTimer = setTimeout(() => {
    streamRetryTimer = null;
    liveVideoState.textContent = "Reconnecting to live video...";
    startLiveVideo();
    streamRetryDelayMs = Math.min(streamRetryDelayMs * 2, 8000);
  }, streamRetryDelayMs);
}

function noteLiveVideoProgress(fromPresentedFrame = false) {
  if (liveVideo.requestVideoFrameCallback && fromPresentedFrame !== true) return;
  const currentTime = Number(liveVideo.currentTime || 0);
  liveVideo.dataset.currentTime = currentTime.toFixed(3);
  if (
    currentTime > lastLiveVideoCurrentTime + 0.01
    || currentTime < lastLiveVideoCurrentTime
  ) {
    lastLiveVideoCurrentTime = currentTime;
    lastLiveVideoProgressAt = Date.now();
  }
}

function monitorLiveVideo() {
  noteLiveVideoProgress();
  const progressAge = Date.now() - lastLiveVideoProgressAt;
  liveVideo.dataset.lastProgressAgeMs = String(progressAge);
  const timeout = liveStage.classList.contains("stream-ready")
    ? LIVE_STALL_TIMEOUT_MS
    : LIVE_STARTUP_TIMEOUT_MS;
  if (
    !document.hidden
    && progressAge > timeout
    && !resumeTimedPlayback()
  ) {
    if (liveVideo.dataset.transport === "webrtc") webRtcFailed = true;
    reconnectLiveVideo();
  }
}

liveVideo.addEventListener("playing", () => {
  clearTimeout(streamRetryTimer);
  streamRetryTimer = null;
  streamRetryDelayMs = 1000;
  liveVideo.dataset.streamError = "";
  liveStage.classList.add("stream-ready");
  noteLiveVideoProgress();
  keepLiveVideoNearEdge();
});
liveVideo.addEventListener("timeupdate", noteLiveVideoProgress);
if (liveVideo.requestVideoFrameCallback) {
  const framePresented = (_now, metadata) => {
    if (sourceTimedMode && liveSourceClock) {
      const sourceMs = liveSourceClock.frameTime(metadata.mediaTime);
      videoSourceUtcMs = !liveRecovery || liveRecovery.shown(sourceMs) ? sourceMs : null;
      liveVideo.dataset.presentedMediaTime = String(metadata.mediaTime);
      liveVideo.dataset.sourceUtcMs = videoSourceUtcMs === null ? "" : String(videoSourceUtcMs);
      liveVideo.dataset.sourceAgeMs = videoSourceUtcMs === null ? "" : (Date.now() - videoSourceUtcMs).toFixed(3);
      updateMeasurementHighlight();
    }
    noteLiveVideoProgress(true);
    liveVideo.requestVideoFrameCallback(framePresented);
  };
  liveVideo.requestVideoFrameCallback(framePresented);
}
liveVideo.addEventListener("error", reconnectLiveVideo);
document.addEventListener("visibilitychange", () => {
  if (
    !document.hidden
    && Date.now() - lastLiveVideoProgressAt > LIVE_STALL_TIMEOUT_MS
  ) reconnectLiveVideo();
});
window.addEventListener("pagehide", () => {
  stopLiveVideoTransport();
  releaseLiveStream();
});

function sendLiveHeartbeat() {
  if (!liveStreamRequested) return;
  fetch(
    `/api/live/heartbeat?client_id=${encodeURIComponent(liveClientId)}`,
    { method: "POST", cache: "no-store", keepalive: true },
  ).catch(() => {});
}

setInterval(keepLiveVideoNearEdge, 500);
setInterval(monitorLiveVideo, 1000);
setInterval(sendLiveHeartbeat, 2000);
setInterval(refreshAnalysis, 100);
setInterval(refreshStatus, 1000);
startLiveVideo();
sendLiveHeartbeat();
refreshAnalysis();
refreshStatus();
