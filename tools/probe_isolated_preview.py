"""Exercise the hardware preview and suspend only the process started by this probe."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camera_source_clock import EncodedCameraFrame
from live_isolated_presentation import IsolatedSourceTimedPresentation
from live_mvp_app import FrameBuffer, has_repeated_scanline_artifact


def wait_for(preview, predicate, seconds=14):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        preview.hub.request("local-probe")
        state = preview.snapshot()
        if predicate(state):
            return state
        time.sleep(0.05)
    raise RuntimeError(f"Preview did not reach expected state: {preview.snapshot()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with av.open(str(args.source)) as movie:
        stream = movie.streams.video[0]
        codec = stream.codec_context
        resolution = f"{codec.width}x{codec.height}"
        extradata = codec.extradata
        packets = [p for p in movie.demux(stream) if p.pts is not None]
    keys = [i for i, p in enumerate(packets) if p.is_keyframe]
    packets = [(bytes(p), p.is_keyframe) for p in packets[keys[0]:keys[-1]]]
    buffer = FrameBuffer(90)
    stop = threading.Event()
    camera_pause = threading.Event()
    pause_started = threading.Event()
    video_time_base = Fraction(1, 90000)

    def feed():
        begin_mono, begin_utc = time.perf_counter(), time.time()
        index = 0
        gop = []
        while not stop.is_set():
            if camera_pause.is_set():
                camera_pause.clear()
                paused_at = time.perf_counter()
                pause_started.set()
                if stop.wait(3.5):
                    break
                paused_for = time.perf_counter() - paused_at
                begin_mono += paused_for
                begin_utc += paused_for
            due = begin_mono + index / 30
            if stop.wait(max(0, due - time.perf_counter())):
                break
            raw, keyframe = packets[index % len(packets)]
            packet = av.Packet(raw)
            packet.pts = packet.dts = index * 3000
            packet.time_base = video_time_base
            packet.is_keyframe = keyframe
            if keyframe:
                gop = []
            gop.append(packet)
            buffer.append(dict(
                index=index, frame=EncodedCameraFrame(tuple(gop), extradata, packet.pts),
                monotonic=due, utc=str(begin_utc + index / 30),
                source_clock="camera_rtcp_sender_report", source_unix=begin_utc + index / 30 - 0.1,
                source_clock_session="archive", source_clock_generation=0,
            ))
            index += 1

    source = threading.Thread(target=feed, daemon=True)
    preview = IsolatedSourceTimedPresentation(buffer, resolution, 30, 12)
    source.start()
    preview.start()
    try:
        first = wait_for(preview, lambda s: s["ready"] and s["frames_encoded"] >= 30)
        camera_pause.set()
        assert pause_started.wait(1.0)
        time.sleep(3.15)
        assert preview.snapshot()["worker_pid"] == first["worker_pid"]
        after_pause = wait_for(preview, lambda s: s["ready"] and s["frames_encoded"] > first["frames_encoded"] + 10)
        assert after_pause["session_id"] == first["session_id"]
        first = after_pause
        index = buffer.latest()["index"]
        began = time.monotonic()
        psutil.Process(first["worker_pid"]).suspend()
        time.sleep(0.7)
        target = time.time() - 0.12
        selected = buffer.wait_for_source_frame(target, 0.4, stop)
        replay_started = time.monotonic()
        evidence = selected["frame"].to_ndarray(format="bgr24", threads=1, use_cache=False)
        replay_seconds = time.monotonic() - replay_started
        assert not has_repeated_scanline_artifact(evidence)
        while_paused = preview.snapshot()
        assert while_paused["worker_pid"] == first["worker_pid"]
        assert buffer.latest()["index"] > index
        recovered = wait_for(preview, lambda s: (
            s["worker_pid"] is not None and s["worker_pid"] != first["worker_pid"] and s["ready"]
        ))
        recovery_time = time.monotonic() - began
        reference = recovered["last_source_ms"] / 1000
        assert any(abs(reference - row["source_unix"]) < 0.000001 for row in buffer.frames_since(index))
        print(json.dumps(dict(
            resolution=resolution, old_pid=first["worker_pid"], new_pid=recovered["worker_pid"],
            camera_pause_kept_video_session=True,
            capture_frames_during_recovery=buffer.latest()["index"] - index,
            selection_offset_ms=(selected["source_unix"] - target) * 1000,
            evidence_replay_seconds_during_stall=replay_seconds,
            recovery_seconds=recovery_time, worker_restarts=recovered["worker_restarts"],
            encoded_before=first["frames_encoded"], encoded_after=recovered["frames_encoded"],
            original_source_timestamp_preserved=True, evidence_shape=list(evidence.shape),
        )), flush=True)
    finally:
        stop.set()
        preview.stop()
        source.join(2)


if __name__ == "__main__":
    main()
