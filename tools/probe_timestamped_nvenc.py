"""Verify source PTS through NVDEC/NVENC and MP4 PRFT, without PLC/History writes."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av

from camera_source_clock import CameraSourceClock
from live_mvp_app import build_rtsp_url, parse_args
from tools.validate_plc_video_sync import ReferenceTimes


def source_reference(packet, unix):
    raw = struct.pack("=qi4x", round(unix * 1_000_000), 24)
    side = av.packet.PacketSideData(
        av.packet.packet_sidedata_type_from_literal("prft"), len(raw)
    )
    side.update(raw)
    packet.set_sidedata(side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=8)
    options = parser.parse_args()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            for name in ("AXIS_USER", "AXIS_PASSWORD"):
                if not os.environ.get(name):
                    os.environ[name] = winreg.QueryValueEx(key, name)[0]
    args = parse_args([])
    destination = (
        ROOT
        / "outputs/diagnostics"
        / f"timestamped_nvenc_{datetime.now(UTC):%Y%m%d_%H%M%S}.mp4"
    )
    hardware = av.codec.hwaccel.HWAccel(
        "cuda",
        allow_software_fallback=False,
        is_hw_owned=True,
        options={"primary_ctx": "0"},
    )
    clock = CameraSourceClock()
    source_times, output_times, evidence = {}, {}, []
    counts = {"packets": 0, "decoded": 0, "missing_clock": 0}
    timings = {"decode_ms": 0.0, "encode_ms": 0.0, "mux_ms": 0.0}
    origin = None
    started = time.monotonic()
    av.logging.set_level(av.logging.PANIC)
    with (
        av.open(
            build_rtsp_url(args),
            hwaccel=hardware,
            timeout=(8, 3),
            options={
                "rtsp_transport": "tcp",
                "fflags": "nobuffer",
                "analyzeduration": "0",
                "probesize": "32768",
                "reorder_queue_size": "0",
                "max_delay": "0",
            },
        ) as camera,
        av.open(
            str(destination),
            "w",
            format="mp4",
            options={
                "movflags": "frag_every_frame+empty_moov+default_base_moof",
                "write_prft": "wallclock",
                "flush_packets": "1",
                "avoid_negative_ts": "disabled",
            },
        ) as movie,
    ):
        camera.streams.video[0].codec_context.thread_count = 1
        video = movie.add_stream("h264_nvenc", rate=30)
        video.width, video.height = 2880, 2160
        video.pix_fmt = "cuda"
        video.time_base = video.codec_context.time_base = Fraction(1, 90000)
        video.codec_context.bit_rate = 12_000_000
        video.codec_context.gop_size = 30
        video.codec_context.max_b_frames = 0
        video.options = {
            "preset": "p1",
            "tune": "ull",
            "profile": "baseline",
            "rc": "cbr",
            "bufsize": "400000",
            "rc-lookahead": "0",
            "zerolatency": "1",
            "delay": "0",
        }
        for packet in camera.demux(video=0):
            counts["packets"] += 1
            now = time.monotonic()
            clock.observe(packet, now)
            timing = clock.frame_time(packet, time.time(), now)
            if timing.get("source_clock") == "camera_rtcp_sender_report":
                source_times[packet.pts] = timing
            stage = time.perf_counter()
            decoded = packet.decode()
            timings["decode_ms"] += (time.perf_counter() - stage) * 1000
            for frame in decoded:
                counts["decoded"] += 1
                if (
                    frame.format.name != "cuda"
                    or not camera.streams.video[0].codec_context.is_hwaccel
                ):
                    raise RuntimeError("The decoder did not return a GPU frame")
                timing = source_times.pop(frame.pts, None)
                if timing is None:
                    counts["missing_clock"] += 1
                    continue
                unix = timing["source_unix"]
                if origin is None:
                    origin = unix
                original_pts = frame.pts
                frame.pts, frame.time_base = (
                    round((unix - origin) * 90000),
                    Fraction(1, 90000),
                )
                output_times[frame.pts] = (unix, original_pts)
                stage = time.perf_counter()
                encoded_frames = video.encode(frame)
                timings["encode_ms"] += (time.perf_counter() - stage) * 1000
                for encoded in encoded_frames:
                    unix, original_pts = output_times.pop(encoded.pts)
                    source_reference(encoded, unix)
                    evidence.append(
                        {
                            "source_pts": original_pts,
                            "output_pts": encoded.pts,
                            "output_time_base": str(encoded.time_base),
                            "source_utc": unix,
                        }
                    )
                    stage = time.perf_counter()
                    movie.mux(encoded)
                    timings["mux_ms"] += (time.perf_counter() - stage) * 1000
            if time.monotonic() - started > options.seconds and evidence:
                break
        for encoded in video.encode(None):
            unix, original_pts = output_times.pop(encoded.pts)
            source_reference(encoded, unix)
            evidence.append(
                {
                    "source_pts": original_pts,
                    "output_pts": encoded.pts,
                    "output_time_base": str(encoded.time_base),
                    "source_utc": unix,
                }
            )
            movie.mux(encoded)
    references = ReferenceTimes()
    with destination.open("rb") as file:
        while data := file.read(1024 * 1024):
            references.feed(data)
    errors = [
        abs(reference["unix"] - frame["source_utc"]) * 1000
        for reference, frame in zip(references.references, evidence, strict=True)
    ]
    report = {
        "kind": "REAL_CAMERA_NO_PLC_OR_HISTORY_WRITES",
        "video": str(destination),
        "frames": len(evidence),
        "prft_count": len(references.references),
        "prft_flags": sorted({r["flags"] for r in references.references}),
        "max_source_timestamp_error_ms": max(errors),
        "wall_seconds": time.monotonic() - started,
        "first": evidence[0],
        "last": evidence[-1],
    }
    report.update(counts=counts, timings=timings)
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
