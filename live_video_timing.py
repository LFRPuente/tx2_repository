"""Frame-accurate MP4 source references and a bounded, shared Live fanout."""

from __future__ import annotations

import io
import math
import queue
import struct
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from fractions import Fraction

MAX_BOX_BYTES = 8 * 1024 * 1024
LIVE_STREAM_MAX_AGE_SECONDS = 3.0


class LiveEventTimeline:
    def __init__(self, capacity=64):
        self.lock = threading.Lock()
        self.session = uuid.uuid4().hex
        self.version = 0
        self.capacity = capacity
        self.events = OrderedDict()

    def update(self, event_key, **changes):
        with self.lock:
            self.version += 1
            event = self.events.pop(event_key, {"event_key": event_key})
            event.update(changes, version=self.version)
            self.events[event_key] = event
            while len(self.events) > self.capacity:
                self.events.popitem(last=False)

    def since(self, version, session):
        with self.lock:
            if session != self.session or version > self.version:
                version = 0
            return {
                "session_id": self.session,
                "version": self.version,
                "events": [
                    event.copy()
                    for event in self.events.values()
                    if event["version"] > version
                ],
            }


def boxes(data: bytes):
    offset = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated MP4 box")
        size, kind = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            if offset + 16 > len(data):
                raise ValueError("Truncated extended MP4 box")
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        if size < header or size > MAX_BOX_BYTES or offset + size > len(data):
            raise ValueError("Invalid MP4 box length")
        yield kind, data[offset + header : offset + size]
        offset += size


def find_box(data: bytes, path: tuple[bytes, ...]) -> bytes:
    for kind, payload in boxes(data):
        if kind == path[0]:
            return find_box(payload, path[1:]) if len(path) > 1 else payload
    raise ValueError(f"Missing MP4 timing box {path[0]!r}")


@dataclass(frozen=True)
class SourceSample:
    pts: int
    time_base: Fraction
    source_unix: float
    keyframe: bool
    frame_index: int


def reference_box(track: int, media_pts: int, source_unix: float) -> bytes:
    if not math.isfinite(source_unix) or media_pts < 0:
        raise ValueError("Invalid source reference time")
    seconds = math.floor(source_unix)
    fraction = round((source_unix - seconds) * 2**32)
    if fraction == 2**32:
        seconds, fraction = seconds + 1, 0
    ntp = ((seconds + 2208988800) << 32) | fraction
    return struct.pack(">I4sIIQQ", 32, b"prft", 0x01000018, track, ntp, media_pts)


class FragmentSink(io.RawIOBase):
    """FFmpeg muxes the video; only its source-reference metadata is supplied here."""

    def __init__(self, on_header, on_fragment):
        self.on_header, self.on_fragment = on_header, on_fragment
        self.pending = bytearray()
        self.header = bytearray()
        self.fragment = bytearray()
        self.samples: deque[SourceSample] = deque()
        self.timescale = None
        self.track = None
        self.position = 0

    def writable(self):
        return True

    def tell(self):
        return self.position

    def write(self, data):
        self.position += len(data)
        self.pending.extend(data)
        while len(self.pending) >= 8:
            size, kind = struct.unpack_from(">I4s", self.pending)
            header = 8
            if size == 1:
                if len(self.pending) < 16:
                    break
                size = struct.unpack_from(">Q", self.pending, 8)[0]
                header = 16
            if size < header or size > MAX_BOX_BYTES:
                raise ValueError("Invalid live muxer box")
            if len(self.pending) < size:
                break
            box = bytes(self.pending[:size])
            del self.pending[:size]
            self._consume(kind, box, box[header:])
        return len(data)

    def _consume(self, kind, box, payload):
        if kind in (b"ftyp", b"moov"):
            self.header.extend(box)
            if kind == b"moov":
                mdhd = find_box(payload, (b"trak", b"mdia", b"mdhd"))
                tkhd = find_box(payload, (b"trak", b"tkhd"))
                self.timescale = struct.unpack_from(
                    ">I", mdhd, 20 if mdhd[0] == 1 else 12
                )[0]
                self.track = struct.unpack_from(">I", tkhd, 20 if tkhd[0] == 1 else 12)[
                    0
                ]
                if not self.timescale:
                    raise ValueError("Invalid video timescale")
                self.on_header(bytes(self.header))
        elif kind in (b"moof", b"mdat"):
            self.fragment.extend(box)
            if len(self.fragment) > MAX_BOX_BYTES:
                raise ValueError("Live fragment exceeds limit")
            if kind == b"mdat":
                if not self.samples or self.timescale is None:
                    raise ValueError("Muxed frame has no source timestamp")
                sample = self.samples.popleft()
                tfdt = find_box(bytes(self.fragment), (b"moof", b"traf", b"tfdt"))
                media_pts = struct.unpack_from(">Q" if tfdt[0] == 1 else ">I", tfdt, 4)[
                    0
                ]
                expected = round(sample.pts * sample.time_base * self.timescale)
                if media_pts != expected:
                    raise ValueError("Encoded/muxed frame PTS do not match")
                reference = reference_box(self.track, media_pts, sample.source_unix)
                self.on_fragment(reference + bytes(self.fragment), sample)
                self.fragment.clear()


@dataclass(eq=False)
class Viewer:
    client_id: str
    header: bytes
    prefix: tuple[bytes, ...]
    session: str
    frames: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=24))

    def close(self):
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break
        self.frames.put_nowait(None)


class SourceVideoHub:
    LEASE_SECONDS = 15
    MAX_CLIENTS = 64

    def __init__(self):
        self.lock = threading.Lock()
        self.viewers: dict[str, Viewer] = {}
        self.requests: dict[str, float] = {}
        self.session = uuid.uuid4().hex
        self.header = b""
        self.gop: list[bytes] = []
        self.gop_first_source_unix = None
        self.last_source_unix = None
        self.mime_type = None
        self.frames_published = 0
        self.warmup_expirations = 0
        self.viewer_disconnects = dict(queue_full=0, stream_reset=0, http_closed=0, replaced=0, released=0)

    def _expire_requests(self, now):
        for client_id, expires in tuple(self.requests.items()):
            if expires <= now:
                self.requests.pop(client_id)
                self.warmup_expirations += 1

    def _has_client_slot(self, client_id):
        return (
            client_id in self.viewers or client_id in self.requests
            or len(self.viewers) + len(self.requests) < self.MAX_CLIENTS
        )

    def _close_viewer(self, viewer, reason):
        if self.viewers.get(viewer.client_id) is viewer:
            self.viewers.pop(viewer.client_id)
            viewer.close()
            self.viewer_disconnects[reason] += 1

    def request(self, client_id):
        with self.lock:
            now = time.monotonic()
            self._expire_requests(now)
            if client_id in self.viewers:
                return True
            if not self._has_client_slot(client_id):
                return False
            self.requests[client_id] = now + self.LEASE_SECONDS
            return True

    def has_demand(self):
        with self.lock:
            self._expire_requests(time.monotonic())
            # An open HTTP stream supplies demand; a throttled JS timer does not own it.
            return bool(self.viewers or self.requests)

    def reset(self):
        with self.lock:
            now = time.monotonic()
            self._expire_requests(now)
            for viewer in tuple(self.viewers.values()):
                self._close_viewer(viewer, "stream_reset")
                self.requests[viewer.client_id] = now + self.LEASE_SECONDS
            self.session = uuid.uuid4().hex
            self.header, self.gop = b"", []
            self.gop_first_source_unix = None
            self.last_source_unix = None

    def set_header(self, header):
        with self.lock:
            self.header = header

    def publish(self, data, sample):
        with self.lock:
            if sample.keyframe:
                self.gop = []
                self.gop_first_source_unix = sample.source_unix
            elif not self.gop:
                return
            if len(self.gop) >= 120:
                raise ValueError("No recent keyframe in Live output")
            self.gop.append(data)
            self.last_source_unix = sample.source_unix
            self.frames_published += 1
            for viewer in tuple(self.viewers.values()):
                try:
                    viewer.frames.put_nowait(data)
                except queue.Full:
                    self._close_viewer(viewer, "queue_full")

    def snapshot(self):
        with self.lock:
            age = (
                None
                if self.last_source_unix is None
                else time.time() - self.last_source_unix
            )
            ready = bool(
                self.header
                and self.gop
                and self.mime_type
                and age is not None
                and -0.05 <= age <= LIVE_STREAM_MAX_AGE_SECONDS
            )
            return {
                "ready": ready,
                "source_clock_verified": ready,
                "session_id": self.session,
                "mime_type": self.mime_type,
                "frames_encoded": self.frames_published,
                "source_age_ms": None if age is None else round(age * 1000, 3),
                "last_source_ms": self.last_source_unix * 1000 if ready else None,
                "viewers": len(self.viewers),
                "slow_viewer_disconnects": self.viewer_disconnects["queue_full"],
                "viewer_disconnects": self.viewer_disconnects.copy(),
                "warmup_expirations": self.warmup_expirations,
            }

    def subscribe(self, client_id, session, *, after_source_ms=None):
        with self.lock:
            if session != self.session:
                raise ValueError("The Live timestamp session changed")
            if (
                not self.header
                or not self.gop
                or self.last_source_unix is None
                or not -0.05 <= time.time() - self.last_source_unix <= LIVE_STREAM_MAX_AGE_SECONDS
            ):
                raise RuntimeError("Source-timed video is not ready")
            if (
                after_source_ms is not None
                and (self.gop_first_source_unix is None
                     or self.gop_first_source_unix * 1000 + 0.001 < after_source_ms)
            ):
                raise RuntimeError("Waiting for a forward Live keyframe")
            self._expire_requests(time.monotonic())
            if not self._has_client_slot(client_id):
                raise RuntimeError("Live client limit reached")
            previous = self.viewers.get(client_id)
            if previous is not None:
                self._close_viewer(previous, "replaced")
            viewer = Viewer(client_id, self.header, tuple(self.gop), self.session)
            self.viewers[client_id] = viewer
            self.requests.pop(client_id, None)
            return viewer

    def touch(self, client_id):
        with self.lock:
            if client_id in self.viewers:
                return True
            now = time.monotonic()
            self._expire_requests(now)
            if client_id not in self.requests:
                return False
            self.requests[client_id] = now + self.LEASE_SECONDS
            return True

    def disconnect(self, client_id):
        with self.lock:
            self.requests.pop(client_id, None)
            viewer = self.viewers.get(client_id)
            if viewer is not None:
                self._close_viewer(viewer, "released")

    def stream(self, viewer):
        try:
            yield viewer.header
            yield from viewer.prefix
            while True:
                try:
                    data = viewer.frames.get(timeout=1)
                except queue.Empty:
                    continue
                if data is None:
                    break
                yield data
        finally:
            with self.lock:
                self._close_viewer(viewer, "http_closed")
