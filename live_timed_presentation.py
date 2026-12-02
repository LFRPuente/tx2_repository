"""Source-timed NVDEC capture cache and independent, on-demand NVENC output."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from fractions import Fraction

import av

from live_presentation import h264_mime_type
from live_video_timing import (
    LIVE_STREAM_MAX_AGE_SECONDS, FragmentSink, SourceSample, SourceVideoHub,
)

VIDEO_TIME_BASE = Fraction(1, 90000)
MEDIA_ERRORS = (av.error.FFmpegError, OSError, ValueError, RuntimeError)
PREVIEW_MAX_QUEUE_AGE_SECONDS = 1.0
DECODE_CATCHUP_AGE_SECONDS = 0.75
DECODE_CATCHUP_MIN_SKIP = 24


def source_epoch(item):
    return item.get("source_clock_session"), item.get("source_clock_generation")


def verified(item):
    return item.get("source_clock") == "camera_rtcp_sender_report"


def decode_catchup_index(items, now):
    """Jump only across complete H264 groups, and only on a missed latency budget."""
    if len(items) <= DECODE_CATCHUP_MIN_SKIP:
        return 0
    if now - items[0]["monotonic"] < DECODE_CATCHUP_AGE_SECONDS:
        return 0
    epoch = source_epoch(items[-1])
    for index in range(len(items) - 1, DECODE_CATCHUP_MIN_SKIP - 1, -1):
        item = items[index]
        if (
            verified(item)
            and source_epoch(item) == epoch
            and now - item["monotonic"] <= DECODE_CATCHUP_AGE_SECONDS
            and item["frame"].packets[-1].is_keyframe
        ):
            return index
    return 0


class SourceTimedPresentation:
    def __init__(self, buffer, resolution: str, fps: float, bitrate_mbps: float, *, input_stall_timeout: float | None = 3):
        self.buffer = buffer
        self.input_stall_timeout = input_stall_timeout
        self.dimensions = tuple(int(value) for value in resolution.split("x"))
        self.fps, self.bitrate_mbps = fps, bitrate_mbps
        self.hub = SourceVideoHub()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.state = {
            "error": None,
            "decoder_error": None,
            "restarts": 0,
            "last_encoder_restart": None,
            "decoder_restarts": 0,
            "decoder_catchups": 0,
            "decoder_catchup_dropped_packets": 0,
            "skipped_frames": 0,
            "replaced_preview_frames": 0,
            "late_encoded_frames": 0,
            "frame_index": None,
        }
        self.thread = threading.Thread(
            target=self._run, name="source-timed-nvdec", daemon=True
        )
        self.encoder_thread = threading.Thread(
            target=self._run_encoder, name="source-timed-nvenc", daemon=True
        )
        self.preview_frames = queue.Queue(maxsize=1)
        self.decoded_cache = deque()
        self.last_decoded_at = None

    def snapshot(self):
        with self.lock:
            state = self.state.copy()
            decoder_ready = (
                self.last_decoded_at is not None
                and time.monotonic() - self.last_decoded_at < 3
                and not state["decoder_error"]
            )
        demand = self.hub.has_demand()
        return {
            **state,
            **self.hub.snapshot(),
            "running": self.thread.is_alive() and self.encoder_thread.is_alive(),
            "decoder_ready": decoder_ready,
            "idle": not demand,
            "preview_queue_depth": self.preview_frames.qsize(),
            "encoder": "h264_nvenc",
            "decoder": "nvidia_nvdec_shared_source_packets",
            "bitrate_mbps": self.bitrate_mbps,
        }

    def start(self):
        self.thread.start()
        self.encoder_thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=15)
        self.encoder_thread.join(timeout=15)
        self.hub.reset()
        if self.thread.is_alive() or self.encoder_thread.is_alive():
            raise RuntimeError("Source-timed presentation did not stop")

    def _run(self):
        timer = None
        if os.name == "nt":
            from ctypes import WinDLL

            requested = WinDLL("winmm")
            if requested.timeBeginPeriod(1) == 0:
                timer = requested
        with self.lock:
            self.state["timer_resolution_ms"] = 1 if timer is not None else None
        try:
            self._run_sessions()
        finally:
            if timer is not None:
                timer.timeEndPeriod(1)

    def _run_sessions(self):
        while not self.stop_event.is_set():
            try:
                self._decode_session()
            except MEDIA_ERRORS as exc:
                with self.lock:
                    self.state["decoder_error"] = f"{type(exc).__name__}: {exc}"
                    self.state["decoder_restarts"] += 1
            finally:
                while self.decoded_cache:
                    self.decoded_cache.popleft().clear_decoded()
            self.stop_event.wait(0.1)

    def _offer_preview(self, item, frame, decoder_context):
        if not self.hub.has_demand():
            return
        try:
            self.preview_frames.put_nowait((item, frame, decoder_context))
        except queue.Full:
            try:
                self.preview_frames.get_nowait()
            except queue.Empty:
                pass
            else:
                with self.lock:
                    self.state["replaced_preview_frames"] += 1
            self.preview_frames.put_nowait((item, frame, decoder_context))

    def _decode_session(self):
        decoder = None
        epoch = None
        decoder_context = None
        known = {}
        last_index = -1
        last_input_at = time.monotonic()
        while not self.stop_event.is_set():
            items = self.buffer.wait_after(last_index, self.stop_event)
            if not items:
                if (
                    decoder is not None and self.input_stall_timeout is not None
                    and time.monotonic() - last_input_at > self.input_stall_timeout
                ):
                    raise RuntimeError("No fresh camera packets for presentation")
                continue
            last_input_at = time.monotonic()
            newest = items[-1]
            key = source_epoch(newest)
            if epoch is not None and key != epoch:
                raise ValueError("Camera clock session changed")
            discontinuity = last_index >= 0 and items[0]["index"] != last_index + 1
            last_index = int(newest["index"])
            recovery_index = decode_catchup_index(items, time.perf_counter()) if decoder else 0
            if recovery_index:
                # Keep the CUDA context shared with NVENC when skipping to an IDR in this epoch.
                decoder.flush_buffers()
                known = {}
                inputs = [(item["frame"].packets[-1], item) for item in items[recovery_index:]]
                with self.lock:
                    self.state["decoder_catchups"] += 1
                    self.state["decoder_catchup_dropped_packets"] += recovery_index
            elif decoder is None or discontinuity:
                anchor = newest
                if not verified(anchor):
                    decoder = epoch = None
                    continue
                native = anchor["frame"]
                hardware = av.codec.hwaccel.HWAccel(
                    "cuda", allow_software_fallback=False, is_hw_owned=True,
                    options={"primary_ctx": "0"},
                )
                decoder = av.CodecContext.create("h264", "r", hwaccel=hardware)
                decoder.extradata = native.extradata
                decoder.thread_count = 1
                decoder.flags |= av.codec.context.Flags.low_delay
                decoder_context = object()
                epoch = key
                known = {native.pts: newest}
                inputs = [(packet, None) for packet in native.packets]
            else:
                inputs = [(item["frame"].packets[-1], item) for item in items]
            for original, item in inputs:
                if self.stop_event.is_set():
                    return
                if item is not None and verified(item) and source_epoch(item) == epoch:
                    known[original.pts] = item
                packet = av.Packet(bytes(original))
                packet.pts, packet.dts, packet.time_base = (
                    original.pts, original.dts, original.time_base,
                )
                stage = time.perf_counter()
                decoded = decoder.decode(packet)
                with self.lock:
                    self.state.update(
                        last_input_index=item["index"] if item is not None else None,
                        decode_ms=round((time.perf_counter() - stage) * 1000, 3),
                        decoder_pending_frames=len(known),
                        native_decoder_delay=decoder.delay,
                        native_has_b_frames=decoder.has_b_frames,
                    )
                for frame in decoded:
                    source = known.pop(frame.pts, None)
                    if source is None:
                        continue
                    if frame.format.name != "cuda" or not decoder.is_hwaccel:
                        raise RuntimeError("Presentation decoding must stay on NVIDIA hardware")
                    if (frame.width, frame.height) != self.dimensions:
                        raise ValueError("Presentation resolution differs from the camera")
                    native = source["frame"]
                    native.cache_decoded(frame)
                    self.decoded_cache.append(native)
                    while len(self.decoded_cache) > 4:
                        self.decoded_cache.popleft().clear_decoded()
                    with self.lock:
                        self.last_decoded_at = time.monotonic()
                        self.state["decoder_error"] = None
                    self._offer_preview(source, frame, decoder_context)
                if len(known) > 300:
                    raise ValueError("Unmatched decoder source timestamp queue exceeded its limit")

    def _run_encoder(self):
        while not self.stop_event.is_set():
            if not self.hub.has_demand():
                self.stop_event.wait(0.05)
                continue
            try:
                self._encode_session()
            except MEDIA_ERRORS as exc:
                with self.lock:
                    reason = f"{type(exc).__name__}: {exc}"
                    self.state["error"] = reason
                    self.state["restarts"] += 1
                    self.state["last_encoder_restart"] = {"reason": reason, "unix": time.time()}
                self.stop_event.wait(0.15)
            finally:
                self.hub.reset()

    def _validate_output_age(self, age):
        if age > LIVE_STREAM_MAX_AGE_SECONDS:
            raise RuntimeError("NVENC finished after the Live freshness budget")
        if age > PREVIEW_MAX_QUEUE_AGE_SECONDS:
            # Later P-frames may depend on this packet; keep the bitstream intact.
            with self.lock:
                self.state["late_encoded_frames"] += 1

    def _encode_session(self):
        origin = epoch = None
        last_pts = -1
        encoded_sources = {}
        sent_config = False
        last_frame_at = time.monotonic()
        sink = FragmentSink(self.hub.set_header, self.hub.publish)
        with av.open(
            sink, "w", format="mp4",
            options={
                "movflags": "frag_every_frame+empty_moov+default_base_moof",
                "flush_packets": "1",
                "avoid_negative_ts": "disabled",
            },
        ) as movie:
            video = movie.add_stream("h264_nvenc", rate=Fraction(self.fps))
            video.width, video.height = self.dimensions
            video.pix_fmt = "cuda"
            video.time_base = video.codec_context.time_base = VIDEO_TIME_BASE
            video.codec_context.bit_rate = round(self.bitrate_mbps * 1_000_000)
            video.codec_context.gop_size = round(self.fps)
            video.codec_context.max_b_frames = 0
            video.options = {
                "preset": "p1", "tune": "ull", "profile": "baseline", "rc": "cbr",
                "bufsize": str(round(self.bitrate_mbps * 1_000_000 / self.fps)),
                "rc-lookahead": "0", "zerolatency": "1", "delay": "0",
            }
            while not self.stop_event.is_set() and self.hub.has_demand():
                try:
                    source, frame, decoder_context = self.preview_frames.get(timeout=0.1)
                except queue.Empty:
                    if self.input_stall_timeout is not None and time.monotonic() - last_frame_at > self.input_stall_timeout:
                        raise RuntimeError("No fresh timestamped frames for NVENC")
                    continue
                last_frame_at = time.monotonic()
                key = (source_epoch(source), decoder_context)
                if epoch is not None and key != epoch:
                    raise ValueError("Camera epoch changed; starting a new presentation")
                unix = float(source["source_unix"])
                age = time.time() - unix
                pts = round((unix - origin) * 90000) if origin is not None else 0
                if not -0.05 <= age <= PREVIEW_MAX_QUEUE_AGE_SECONDS or pts <= last_pts:
                    with self.lock:
                        self.state["skipped_frames"] += 1
                    continue
                if origin is None:
                    origin, epoch = unix, key
                    for attribute in ("color_range", "colorspace", "color_primaries", "color_trc"):
                        setattr(video.codec_context, attribute, getattr(frame, attribute))
                    frame.pict_type = av.video.frame.PictureType.I
                # Only the encoder changes presentation metadata, never the pixels
                # or the original PTS stored with the camera frame.
                frame.pts, frame.time_base = pts, VIDEO_TIME_BASE
                last_pts = pts
                encoded_sources[pts] = source
                stage = time.perf_counter()
                encoded_frames = video.encode(frame)
                encode_ms = (time.perf_counter() - stage) * 1000
                for encoded in encoded_frames:
                    metadata = encoded_sources.pop(encoded.pts, None)
                    if metadata is None or encoded.dts != encoded.pts:
                        raise ValueError("NVENC output lost the original frame PTS")
                    self._validate_output_age(time.time() - metadata["source_unix"])
                    sample = SourceSample(
                        encoded.pts, encoded.time_base, metadata["source_unix"],
                        bool(encoded.is_keyframe), int(metadata["index"]),
                    )
                    sink.samples.append(sample)
                    if not sent_config:
                        with self.hub.lock:
                            self.hub.mime_type = h264_mime_type(video.codec_context.extradata)
                        sent_config = True
                    stage = time.perf_counter()
                    movie.mux(encoded)
                    with self.lock:
                        self.state.update(
                            error=None,
                            frame_index=sample.frame_index,
                            encode_ms=round(encode_ms, 3),
                            mux_ms=round((time.perf_counter() - stage) * 1000, 3),
                            source_age_before_encode_ms=round(age * 1000, 3),
                            encoder_pending_frames=len(encoded_sources),
                        )
                if len(encoded_sources) > 120:
                    raise ValueError("Unmatched encoder source timestamp queue exceeded its limit")
