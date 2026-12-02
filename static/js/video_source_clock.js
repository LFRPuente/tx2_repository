"use strict";

window.Tx2SourceClock = class {
  constructor() {
    this.header = new Uint8Array(16);
    this.headerLength = 0;
    this.headerSize = 8;
    this.remaining = 0;
    this.kind = "";
    this.parts = [];
    this.timescale = null;
    this.track = null;
    this.references = new Map();
  }

  static number64(view, offset) {
    const value = Number(view.getBigUint64(offset));
    if (!Number.isSafeInteger(value)) throw new Error("Unsafe video timestamp.");
    return value;
  }

  feed(data) {
    let offset = 0;
    while (offset < data.byteLength) {
      if (!this.kind) {
        const take = Math.min(this.headerSize - this.headerLength, data.byteLength - offset);
        this.header.set(data.subarray(offset, offset + take), this.headerLength);
        this.headerLength += take;
        offset += take;
        if (this.headerLength < this.headerSize) continue;
        const view = new DataView(this.header.buffer);
        const shortSize = view.getUint32(0);
        if (shortSize === 1 && this.headerSize === 8) {
          this.headerSize = 16;
          continue;
        }
        const size = shortSize === 1 ? this.constructor.number64(view, 8) : shortSize;
        if (size < this.headerSize || size > 8 * 1024 * 1024) throw new Error("Invalid MP4 timing box.");
        this.kind = String.fromCharCode(...this.header.subarray(4, 8));
        this.remaining = size - this.headerSize;
        this.parts = [];
      }
      const take = Math.min(this.remaining, data.byteLength - offset);
      if (take && (this.kind === "moov" || this.kind === "prft")) {
        this.parts.push(data.slice(offset, offset + take));
      }
      this.remaining -= take;
      offset += take;
      if (this.remaining) continue;
      if (this.kind === "moov" || this.kind === "prft") {
        const payload = new Uint8Array(this.parts.reduce((total, part) => total + part.length, 0));
        let position = 0;
        for (const part of this.parts) { payload.set(part, position); position += part.length; }
        if (this.kind === "moov") this.readMovie(payload);
        else this.readReference(payload);
      }
      this.kind = "";
      this.headerLength = 0;
      this.headerSize = 8;
      this.parts = [];
    }
  }

  readMovie(data, depth = 0) {
    if (depth > 4) throw new Error("Invalid movie timing hierarchy.");
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    let offset = 0;
    while (offset < data.byteLength) {
      if (offset + 8 > data.byteLength) throw new Error("Truncated movie header.");
      const size = view.getUint32(offset);
      if (size < 8 || offset + size > data.byteLength) throw new Error("Invalid movie header.");
      const kind = String.fromCharCode(...data.subarray(offset + 4, offset + 8));
      const payload = data.subarray(offset + 8, offset + size);
      if (kind === "trak" || kind === "mdia") this.readMovie(payload, depth + 1);
      if (kind === "mdhd" || kind === "tkhd") {
        const header = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
        const field = header.getUint32(payload[0] === 1 ? 20 : 12);
        if (kind === "mdhd") this.timescale = field;
        else this.track = field;
      }
      offset += size;
    }
  }

  readReference(data) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    if (data.length < 24 || data[0] !== 1 || view.getUint32(0) !== 0x01000018
      || !this.timescale || view.getUint32(4) !== this.track) {
      throw new Error("The video frame has no verified camera timestamp.");
    }
    const seconds = view.getUint32(8) - 2208988800;
    const fraction = view.getUint32(12) / 2 ** 32;
    const mediaTicks = this.constructor.number64(view, 16);
    const utcMs = (seconds + fraction) * 1000;
    const previous = this.references.get(mediaTicks);
    if (previous !== undefined && Math.abs(previous - utcMs) > 0.001) {
      throw new Error("Ambiguous frame source timestamp.");
    }
    this.references.set(mediaTicks, utcMs);
    while (this.references.size > 2048) this.references.delete(this.references.keys().next().value);
  }

  frameTime(mediaTime) {
    if (!this.timescale || !Number.isFinite(mediaTime)) return null;
    const ticks = Math.round(mediaTime * this.timescale);
    for (const candidate of [ticks, ticks - 1, ticks + 1]) {
      if (this.references.has(candidate)) return this.references.get(candidate);
    }
    return null;
  }

  recentFrame(buffered, currentTime, minSourceMs, targetLatency) {
    if (!this.timescale || !buffered.length) return null;
    const index = buffered.length - 1;
    const start = buffered.start(index);
    const end = buffered.end(index);
    if (end - start < 0.10) return null;
    const target = Math.max(start, end - targetLatency);
    let result = null;
    for (const [tick, utc] of this.references) {
      const pts = tick / this.timescale;
      if (pts >= start && pts <= target && pts > currentTime + 0.25
        && utc >= minSourceMs && (result === null || pts > result)) result = pts;
    }
    return result;
  }
};

window.Tx2EventTimeline = class {
  constructor() {
    this.session = "";
    this.version = 0;
    this.events = new Map();
    this.skippedMarkers = 0;
  }

  ingest(timeline) {
    if (!timeline) return;
    if (timeline.session_id !== this.session) {
      this.events.clear();
      this.skippedMarkers = 0;
    }
    this.session = timeline.session_id;
    this.version = timeline.version;
    for (const event of timeline.events || []) {
      this.events.set(event.event_key, { ...this.events.get(event.event_key), ...event });
    }
    while (this.events.size > 64) this.events.delete(this.events.keys().next().value);
  }

  atFrame(utcMs) {
    if (!Number.isFinite(utcMs)) return { event: null, highlight: false };
    let event = null;
    let latest = -Infinity;
    let highlight = false;
    for (const candidate of this.events.values()) {
      const hasFrame = Number.isFinite(candidate.frame_source_unix);
      const start = hasFrame ? candidate.frame_source_unix * 1000
        : Date.parse(candidate.event_source_timestamp || "");
      if (!Number.isFinite(start) || start > utcMs + 0.001) continue;
      const marked = hasFrame && ["selected", "complete"].includes(candidate.sync_status);
      if (marked && !candidate.presented && !candidate.skipped) {
        if (Math.abs(utcMs - start) <= 0.001) candidate.presented = true;
        else {
          candidate.skipped = true;
          this.skippedMarkers += 1;
        }
      }
      if (start >= latest) {
        event = candidate;
        latest = start;
        highlight = marked && Boolean(candidate.presented) && utcMs <= start + 900;
      }
    }
    return { event, highlight };
  }
};

window.Tx2LiveRecovery = class {
  constructor() {
    this.lastShownMs = null;
    this.behindSince = null;
    this.nextRecovery = 0;
  }

  shown(sourceMs) {
    if (!Number.isFinite(sourceMs)
      || (this.lastShownMs !== null && sourceMs + 0.001 < this.lastShownMs)) return false;
    this.lastShownMs = Math.max(this.lastShownMs ?? sourceMs, sourceMs);
    return true;
  }

  resumeAfterGap(buffered, currentTime, clock) {
    for (let index = 0; index < buffered.length; index++) {
      const start = buffered.start(index);
      const end = buffered.end(index);
      if (end <= currentTime + 0.05) continue;
      // Do not skip playable frames or land on footage without a verified time.
      if (start <= currentTime + 0.06 || end < start + 0.10) return null;
      const sourceMs = clock.frameTime(start);
      return Number.isFinite(sourceMs) && sourceMs >= (this.lastShownMs ?? -Infinity)
        ? start : null;
    }
    return null;
  }

  shouldRecover(publishedMs, displayedMs, now) {
    if (!Number.isFinite(publishedMs) || !Number.isFinite(displayedMs)
      || publishedMs - displayedMs < 1800) {
      this.behindSince = null;
      return false;
    }
    this.behindSince ??= now;
    if (now - this.behindSince < 1500 || now < this.nextRecovery) return false;
    this.behindSince = null;
    this.nextRecovery = now + 10000;
    return true;
  }
};
