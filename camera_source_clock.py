"""Correlate decoded frames with the RTCP sender clock, never receipt time."""

from __future__ import annotations

import math
import struct
import threading
from datetime import UTC, datetime
from typing import Any


def utc_seconds(value: Any) -> float:
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError("A timezone-aware timestamp is required")
    result = parsed.timestamp()
    if not math.isfinite(result):
        raise ValueError("A finite timestamp is required")
    return result


def utc_text(value: float) -> str:
    return datetime.fromtimestamp(value, UTC).isoformat(timespec="microseconds")


class RtspIngressStats:
    """Raw demux observations, before the application decides what to queue."""

    def __init__(self) -> None:
        self.previous_received = None
        self.previous_pts = None
        self.stats = dict(
            demuxed=0, queued=0, missing_pts=0, awaiting_keyframe=0,
            gop_limit=0, stale_source=0, stale_recoveries=0, corrupt=0, discarded_corrupt=0,
            native_pts_gaps_over_100ms=0,
            max_native_pts_gap_ms=0.0, max_demux_interval_ms=0.0,
        )

    def observe(self, packet: Any, received: float) -> None:
        self.stats["demuxed"] += 1
        self.stats["corrupt"] += int(getattr(packet, "is_corrupt", False))
        if self.previous_received is not None:
            gap = (received - self.previous_received) * 1000
            self.stats["max_demux_interval_ms"] = max(self.stats["max_demux_interval_ms"], gap)
        self.previous_received = received
        if packet.pts is not None and packet.time_base:
            pts = float(packet.pts * packet.time_base)
            if self.previous_pts is not None:
                gap = (pts - self.previous_pts) * 1000
                self.stats["native_pts_gaps_over_100ms"] += int(gap > 100)
                self.stats["max_native_pts_gap_ms"] = max(self.stats["max_native_pts_gap_ms"], gap)
            self.previous_pts = pts

    def record(self, disposition: str) -> dict[str, Any]:
        self.stats[disposition] += 1
        return self.stats.copy()


class EncodedCameraFrame:
    """Decode the selected access unit and its H264 references only on demand."""

    def __init__(self, packets: tuple[Any, ...], extradata: bytes, pts: int) -> None:
        self.packets = packets
        self.extradata = extradata
        self.pts = pts
        self._decoded = None
        self.decoded_lock = threading.Lock()

    def cache_decoded(self, frame: Any) -> None:
        with self.decoded_lock:
            if (
                frame.pts != self.pts
                or frame.format.name != "cuda"
                or getattr(frame, "is_corrupt", False)
            ):
                raise ValueError(
                    "Decoded GPU frame does not match the original camera PTS"
                )
            self._decoded = (self.pts, frame)

    def clear_decoded(self) -> None:
        with self.decoded_lock:
            self._decoded = None

    def pin_decoded(self) -> Any:
        with self.decoded_lock:
            decoded = self._decoded
        if decoded is None:
            return None
        if decoded[0] != self.pts:
            raise ValueError("Cached GPU source PTS changed")
        return decoded[1]

    def to_ndarray(self, *, format: str, threads: int = 1, use_cache: bool = True) -> Any:
        decoded = self.pin_decoded() if use_cache else None
        if decoded is not None:
            return decoded.to_ndarray(format=format, threads=threads)
        import av

        hardware = av.codec.hwaccel.HWAccel(
            "cuda",
            allow_software_fallback=False,
            is_hw_owned=True,
            options={"primary_ctx": "0"},
        )
        decoder = av.CodecContext.create("h264", "r", hwaccel=hardware)
        decoder.extradata = self.extradata
        decoder.thread_count = 1
        for original in (*self.packets, None):
            packet = None
            if original is not None:
                packet = av.Packet(bytes(original))
                packet.pts, packet.dts = original.pts, original.dts
                packet.time_base = original.time_base
            for frame in decoder.decode(packet):
                if not decoder.is_hwaccel:
                    raise RuntimeError(
                        "Camera measurements require NVIDIA hardware decoding"
                    )
                if frame.pts == self.pts:
                    if (
                        frame.format.name != "cuda"
                        or getattr(frame, "is_corrupt", False)
                    ):
                        raise ValueError("The selected camera frame is corrupt or not on NVIDIA hardware")
                    return frame.to_ndarray(format=format, threads=threads)
        raise ValueError(
            "The selected camera timestamp did not decode to its matching frame"
        )


class CameraSourceClock:
    def __init__(self) -> None:
        self.origin: float | None = None
        self.reference_received: float | None = None
        self.reference_count = 0
        self.generation = 0

    def observe(self, packet: Any, received_monotonic: float) -> None:
        if packet.pts is None or packet.time_base is None:
            return
        for side in packet.iter_sidedata():
            if str(side.data_type) != "prft":
                continue
            raw = bytes(side)
            if len(raw) < 12:
                continue
            wallclock_us, flags = struct.unpack_from("=qi", raw)
            if flags != 24 or wallclock_us <= 0:
                continue
            origin = wallclock_us / 1_000_000 - float(packet.pts * packet.time_base)
            if self.origin is not None and abs(origin - self.origin) > 0.050:
                self.reference_count = 0
                self.generation += 1
            self.origin = origin
            self.reference_count += 1
            self.reference_received = received_monotonic

    def frame_time(
        self, frame: Any, received_unix: float, received_monotonic: float
    ) -> dict[str, Any]:
        if (
            self.origin is None
            or self.reference_count < 3
            or self.reference_received is None
            or received_monotonic - self.reference_received > 1.0
            or frame.pts is None
            or frame.time_base is None
        ):
            return {"source_clock": "unavailable", "source_clock_generation": self.generation}
        source = self.origin + float(frame.pts * frame.time_base)
        age = received_unix - source
        if not math.isfinite(age) or not -0.050 <= age <= 3.0:
            return {
                "source_clock": "invalid",
                "source_clock_generation": self.generation,
                "source_age_ms": round(age * 1000, 3),
            }
        return {
            "source_clock": "camera_rtcp_sender_report",
            "source_unix": source,
            "source_utc": utc_text(source),
            "source_pts": frame.pts,
            "source_time_base": str(frame.time_base),
            "source_clock_generation": self.generation,
            "source_age_ms": round(age * 1000, 3),
        }


def plc_sync_target(event: dict[str, Any]) -> float:
    if event.get("event_status") != "StatusCode(value=0)":
        raise ValueError("PLC OPC sample quality is not good")
    target = utc_seconds(event.get("event_source_timestamp"))
    received = utc_seconds(event.get("read_utc"))
    if not -0.050 <= received - target <= 0.250:
        raise ValueError(
            "PLC OPC sample clock is stale or inconsistent with receipt time"
        )
    return target


def source_sync_evidence(
    source: dict[str, Any], target: float, tolerance_ms: float
) -> dict[str, Any]:
    if source.get("source_clock") != "camera_rtcp_sender_report":
        raise ValueError("Camera RTCP source timestamp is unavailable")
    offset_ms = (float(source["source_unix"]) - target) * 1000
    if not -tolerance_ms <= offset_ms <= 0.001:
        raise ValueError(
            f"Camera frame offset {offset_ms:.1f} ms exceeds the {tolerance_ms:g} ms source-time limit"
        )
    return {
        "status": "source_time_matched",
        "reference": "camera_rtcp_sender_report_to_plc_opc_sample",
        "plc_target_utc": utc_text(target),
        "camera_source_utc": source["source_utc"],
        "frame_received_utc": source["utc"],
        "source_to_plc_ms": round(offset_ms, 3),
        "tolerance_ms": tolerance_ms,
        "frame_receive_age_ms": source.get("source_age_ms"),
        "camera_clock_session": source.get("source_clock_session"),
        "camera_clock_generation": source.get("source_clock_generation"),
        "camera_source_pts": source.get("source_pts"),
        "camera_source_time_base": source.get("source_time_base"),
        "physical_cut_verified": False,
    }
