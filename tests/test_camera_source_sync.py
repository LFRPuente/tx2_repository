from __future__ import annotations

import json
import struct
import sys
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av
import numpy as np

import live_mvp_app as live
from camera_source_clock import (
    CameraSourceClock,
    EncodedCameraFrame,
    RtspIngressStats,
    plc_sync_target,
    source_sync_evidence,
    utc_text,
)
from live_mvp_app import (
    ClipRecorder,
    FrameBuffer,
    camera_pixels,
    parse_args,
)
from tx2_sqlite_database import SQLiteDatabaseRepository


class Side(bytes):
    data_type = "prft"


def packet(pts=90000, unix=1800000001.0):
    return SimpleNamespace(
        pts=pts,
        time_base=Fraction(1, 90000),
        iter_sidedata=lambda: [Side(struct.pack("=qi", round(unix * 1e6), 24))],
    )


def item(index, source, received, session="one", generation=0):
    return {
        "index": index,
        "utc": utc_text(received),
        "monotonic": 10.0 + index,
        "source_unix": source,
        "source_utc": utc_text(source),
        "source_clock": "camera_rtcp_sender_report",
        "source_clock_session": session,
        "source_clock_generation": generation,
        "frame": np.zeros((10, 10, 3), np.uint8),
    }


class SourceSyncTests(unittest.TestCase):
    def test_camera_retries_quickly_after_stable_capture_and_backs_off_failures(self):
        args = SimpleNamespace(
            source="rtsp", snapshot_only=True, measurement_sync_mode="camera",
            record_fps=30, rtsp_url="rtsp://host/stream", source_rtsp_transport="tcp",
        )
        reader = live.CameraReader(args, FrameBuffer(8))
        delays = []

        def fail(_source, _label, _frame_index, _started, recovery):
            if len(delays) == 2:
                recovery["first_verified_ms"] = 500
            raise TimeoutError("rtsp://user:example@host/stream did not respond")

        def wait(delay):
            delays.append(delay)
            if len(delays) == 7:
                reader.stop_event.set()

        with (
            patch.object(reader, "_resolve_source", return_value=(args.rtsp_url, "RTSP")),
            patch.object(reader, "_read_source_clock_packets", side_effect=fail),
            patch.object(reader.stop_event, "wait", side_effect=wait),
            patch.object(live.time, "perf_counter", side_effect=[0, 1, 2, 6, 7, 8, 10, 13]),
        ):
            reader._run()

        self.assertEqual(delays, [0.25, 0.5, 0.25, 0.5, 1.0, 2.0, 2.0])
        self.assertEqual(reader.state["last_rtsp_disconnect"]["exception"], "TimeoutError")
        self.assertEqual(reader.state["last_rtsp_disconnect"]["retry_seconds"], 2.0)
        self.assertNotIn("example", reader.state["last_capture_error"])

    def test_camera_recovery_distinguishes_open_keyframe_and_verified_source(self):
        args = SimpleNamespace(source="rtsp", record_fps=30, capture_fps=30, source_rtsp_transport="tcp")
        reader = live.CameraReader(args, FrameBuffer(8))
        packets = [packet(pts=9_000 * i, unix=1800000000 + i / 10) for i in range(3)]
        for i, p in enumerate(packets):
            p.is_keyframe = i == 0
            p.is_corrupt = False
        codec = SimpleNamespace(width=2880, height=2160, extradata=b"")
        recovery = dict(session="new", first_keyframe_ms=None, first_verified_ms=None)
        with (
            patch.object(av, "open") as av_open,
            patch.object(live.time, "perf_counter", side_effect=[10.5, 10.6, 10.7, 10.8]),
            patch.object(live.time, "time", side_effect=[1800000000.2, 1800000000.3, 1800000000.4]),
        ):
            container = av_open.return_value.__enter__.return_value
            container.streams.video = [SimpleNamespace(codec_context=codec)]
            container.demux.return_value = iter(packets)
            count = reader._read_source_clock_packets("rtsp://host", "RTSP", 0, 10, recovery)

        self.assertEqual(count, 3)
        observed = reader.state["rtsp_recovery"]
        self.assertEqual(observed["open_ms"], 500)
        self.assertEqual(observed["first_keyframe_ms"], 600)
        self.assertEqual(observed["first_verified_ms"], 800)
        self.assertEqual(observed["first_verified_source_utc"], utc_text(1800000000.2))

    def test_udp_capture_waits_for_a_clean_keyframe_after_a_corrupt_packet(self):
        args = parse_args(["--source-rtsp-transport", "udp", "--snapshot-only"])
        reader = live.CameraReader(args, FrameBuffer(8))
        packets = [packet(pts=9_000 * i, unix=1800000000 + i / 10) for i in range(4)]
        for i, p in enumerate(packets):
            p.is_keyframe = i in (0, 3)
            p.is_corrupt = i == 1
        codec = SimpleNamespace(width=2880, height=2160, extradata=b"")
        recovery = dict(session="new", first_keyframe_ms=None, first_verified_ms=None)
        with (
            patch.object(av, "open") as av_open,
            patch.object(live.time, "perf_counter", side_effect=[10.5, 10.6, 10.7, 10.8, 10.9]),
            patch.object(live.time, "time", side_effect=[1800000000.2, 1800000000.4, 1800000000.5]),
        ):
            container = av_open.return_value.__enter__.return_value
            container.streams.video = [SimpleNamespace(codec_context=codec)]
            container.demux.return_value = iter(packets)
            count = reader._read_source_clock_packets("rtsp://host", "RTSP", 0, 10, recovery)

        options = av_open.call_args.kwargs["options"]
        self.assertEqual(options["rtsp_transport"], "udp")
        self.assertEqual(options["max_delay"], "50000")
        self.assertEqual(count, 2)
        self.assertEqual(reader.state["rtsp_ingress"]["discarded_corrupt"], 1)
        self.assertEqual(reader.state["rtsp_ingress"]["awaiting_keyframe"], 1)
        self.assertEqual(reader.buffer.latest()["frame"].packets, (packets[3],))

    def test_short_stale_backlog_recovers_on_a_clean_keyframe_without_reconnecting(self):
        reader, packets, run = self._stale_source_session(persistent=False)
        self.assertEqual(run(), 4)
        self.assertEqual(reader.buffer.latest()["frame"].packets, (packets[-1],))
        self.assertEqual(reader.state["rtsp_ingress"]["stale_source"], 1)
        self.assertEqual(reader.state["rtsp_ingress"]["stale_recoveries"], 1)
        self.assertEqual(reader.state["rtsp_ingress"]["awaiting_keyframe"], 1)
        self.assertEqual(reader.state["source_clock"], "camera_rtcp_sender_report")

    def test_persistent_staleness_still_requires_reconnect(self):
        reader, _, run = self._stale_source_session(persistent=True)
        with self.assertRaisesRegex(ValueError, "remained stale"):
            run()
        self.assertEqual(reader.state["rtsp_ingress"]["queued"], 3)
        self.assertEqual(reader.state["rtsp_ingress"]["stale_source"], 2)
        self.assertEqual(reader.state["rtsp_ingress"]["stale_recoveries"], 0)

    def _stale_source_session(self, *, persistent):
        args = SimpleNamespace(source="rtsp", record_fps=30, capture_fps=30, source_rtsp_transport="tcp")
        reader = live.CameraReader(args, FrameBuffer(8))
        base = 1800000000.0
        ticks = (0, 0.1, 0.2, 0.3, 0.4 if persistent else 3.5, 3.6)
        packets = [packet(pts=round(t * 90000), unix=base + t) for t in ticks]
        if persistent:
            packets = packets[:-1]
        for i, p in enumerate(packets):
            p.is_keyframe = i in (0, 5)
            p.is_corrupt = False
        clocks = [10.5, 10.6, 10.7, 10.8, 13.8, 15.0 if persistent else 14.0, 14.1]
        walls = [base + t for t in (0.2, 0.3, 0.4, 3.5, 4.7 if persistent else 3.7, 3.8)]

        def run():
            with (
                patch.object(av, "open") as av_open,
                patch.object(live.time, "perf_counter", side_effect=clocks),
                patch.object(live.time, "time", side_effect=walls),
            ):
                container = av_open.return_value.__enter__.return_value
                codec = SimpleNamespace(width=2880, height=2160, extradata=b"")
                container.streams.video = [SimpleNamespace(codec_context=codec)]
                container.demux.return_value = iter(packets)
                return reader._read_source_clock_packets(
                    "rtsp://host", "RTSP", 0, 10,
                    dict(session="one", first_keyframe_ms=None, first_verified_ms=None),
                )
        return reader, packets, run

    def test_raw_demux_counts_gaps_even_across_application_discards(self):
        stats = RtspIngressStats()
        stats.observe(packet(pts=0), 1.0)
        first = stats.record("awaiting_keyframe")
        stats.observe(packet(pts=None), 1.01)
        stats.record("missing_pts")
        stats.observe(packet(pts=18000), 1.2)
        current = stats.record("queued")
        self.assertEqual(first["demuxed"], 1)
        self.assertEqual(current["demuxed"], 3)
        self.assertEqual(current["queued"], 1)
        self.assertEqual(current["native_pts_gaps_over_100ms"], 1)
        self.assertAlmostEqual(current["max_native_pts_gap_ms"], 200)
        self.assertAlmostEqual(current["max_demux_interval_ms"], 190)

    def test_second_exact_gop_cannot_open_another_decoder_during_replay(self):
        recorder = ClipRecorder(
            SimpleNamespace(measurement_sync_timeout_seconds=0.01), FrameBuffer(8)
        )
        frame = EncodedCameraFrame((), b"", 123)
        self.assertTrue(recorder.measurement_replay.acquire(blocking=False))
        with patch.object(frame, "to_ndarray") as decode:
            try:
                with self.assertRaises(live.MeasurementReplayBusy):
                    recorder._read_snapshot_pixels({"frame": frame}, {})
                decode.assert_not_called()
            finally:
                recorder.measurement_replay.release()
            synchronization = {}
            recorder._read_snapshot_pixels({"frame": frame}, synchronization)
        self.assertEqual(synchronization["decode_path"], "exact_gop_replay")

    def test_decoded_timestamp_uses_pts_not_receipt_even_when_two_seconds_late(self):
        clock = CameraSourceClock()
        for _ in range(3):
            clock.observe(packet(), 1.0)
        frame = SimpleNamespace(pts=93000, time_base=Fraction(1, 90000))
        result = clock.frame_time(frame, 1800000003.0, 1.2)
        self.assertAlmostEqual(result["source_unix"], 1800000001 + 1 / 30)
        self.assertGreater(result["source_age_ms"], 1900)

    def test_no_rtcp_reference_is_never_replaced_with_host_time(self):
        clock = CameraSourceClock()
        result = clock.frame_time(
            SimpleNamespace(pts=0, time_base=Fraction(1, 30)), 1800000000, 1
        )
        self.assertEqual(result["source_clock"], "unavailable")
        self.assertNotIn("source_unix", result)

    def test_clock_jump_requires_reacquisition(self):
        clock = CameraSourceClock()
        for _ in range(3):
            clock.observe(packet(), 1)
        clock.observe(packet(unix=1800000011), 2)
        result = clock.frame_time(
            SimpleNamespace(pts=90000, time_base=Fraction(1, 90000)), 1800000011, 2
        )
        self.assertEqual(result["source_clock"], "unavailable")
        self.assertEqual(clock.generation, 1)

    def test_expired_reference_is_not_used(self):
        clock = CameraSourceClock()
        for _ in range(3):
            clock.observe(packet(), 1)
        self.assertEqual(
            clock.frame_time(packet(), 1800000001, 3)["source_clock"], "unavailable"
        )

    def test_selection_waits_for_late_arriving_correct_source_frame(self):
        buffer = FrameBuffer(8)
        target = 1800000000.5
        buffer.append(item(1, target - 0.7, target))

        def deliver():
            time.sleep(0.03)
            buffer.append(item(2, target - 0.02, target + 0.5))
            buffer.append(item(3, target + 0.02, target + 0.6))

        worker = threading.Thread(target=deliver)
        worker.start()
        selected = buffer.wait_for_source_frame(target, 0.5, threading.Event())
        worker.join()
        self.assertEqual(selected["index"], 2)
        proof = source_sync_evidence(selected, target, 100)
        self.assertAlmostEqual(proof["source_to_plc_ms"], -20, places=3)
        self.assertFalse(proof["physical_cut_verified"])

    def test_clock_sessions_cannot_be_mixed(self):
        buffer = FrameBuffer(8)
        buffer.append(item(1, 99.98, 100, session="old"))
        buffer.append(item(2, 100.02, 101, session="new"))
        with self.assertRaises(ValueError):
            buffer.wait_for_source_frame(100, 0.01, threading.Event())

    def test_clock_discontinuity_invalidates_old_candidates_before_new_clock_locks(self):
        for session, generation in (("new", 0), ("one", 1)):
            with self.subTest(session=session, generation=generation):
                buffer = FrameBuffer(8)
                buffer.append(item(1, 99.98, 100))
                buffer.append(item(2, 100.02, 100.04))
                unlocked = item(3, 100.05, 100.07, session, generation)
                unlocked["source_clock"] = "unavailable"
                buffer.append(unlocked)
                with self.assertRaisesRegex(ValueError, "Timed out"):
                    buffer.wait_for_source_frame(100, 0.01, threading.Event())

    def test_old_or_future_frame_is_rejected(self):
        for offset in (-0.2, 0.02):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                source_sync_evidence(item(1, 100 + offset, 101), 100, 100)

    def test_buffer_reports_observed_spacing_instead_of_configured_fps(self):
        buffer = FrameBuffer(8)
        for index, source in enumerate((100.0, 100.033333, 100.566666)):
            buffer.append(item(index, source, source + 0.2))
        stats = buffer.stats()
        self.assertEqual(stats["source_verified_count"], 3)
        self.assertAlmostEqual(stats["observed_source_fps"], 3.53, places=2)
        self.assertAlmostEqual(stats["max_source_gap_ms"], 533.333, places=3)

    def test_rejection_diagnostics_preserve_native_timing_without_image_data(self):
        buffer = FrameBuffer(8)
        native = packet(pts=90000, unix=100.0)
        source = item(1, 100.0, 100.2)
        source["frame"] = EncodedCameraFrame((native,), b"", native.pts)
        buffer.append(source)
        evidence = buffer.source_time_diagnostics()
        self.assertEqual(evidence[0]["native_pts_seconds"], 1.0)
        self.assertEqual(evidence[0]["source_unix"], 100.0)
        self.assertNotIn("frame", evidence[0])
        json.dumps(evidence)

    def test_stale_bad_quality_and_naive_plc_timestamps_are_rejected(self):
        valid = {
            "event_source_timestamp": utc_text(100),
            "read_utc": utc_text(100.01),
            "event_status": "StatusCode(value=0)",
        }
        self.assertEqual(plc_sync_target(valid), 100)
        for changes in (
            {"read_utc": utc_text(101)},
            {"event_status": "Bad"},
            {"read_utc": "2026-01-01T00:00:00"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plc_sync_target({**valid, **changes})

    def test_native_gpu_frame_is_downloaded_only_when_requested(self):
        calls = []
        frame = SimpleNamespace(
            to_ndarray=lambda **options: (
                calls.append(options) or np.zeros((2, 2, 3), np.uint8)
            )
        )
        self.assertEqual(camera_pixels({"frame": frame}).shape, (2, 2, 3))
        self.assertEqual(calls, [{"format": "bgr24", "threads": 1}])

    def test_repeated_scanline_guard_requires_broad_textured_stripes(self):
        clean = np.random.default_rng(45).integers(0, 256, (360, 520, 3), dtype=np.uint8)
        flat = np.full_like(clean, 64)
        local = clean.copy()
        local[160:, :64] = local[159, :64]
        self.assertFalse(live.has_repeated_scanline_artifact(clean))
        self.assertFalse(live.has_repeated_scanline_artifact(flat))
        self.assertFalse(live.has_repeated_scanline_artifact(local))
        clean[160:] = clean[159]
        self.assertTrue(live.has_repeated_scanline_artifact(clean))

    def test_live_defaults_require_camera_source_time(self):
        self.assertEqual(parse_args([]).measurement_sync_mode, "camera")

    def test_decoder_does_not_reconfigure_tensorrt_primary_context(self):
        with (
            patch("av.codec.hwaccel.HWAccel") as hardware,
            patch("av.CodecContext.create") as created,
        ):
            created.return_value.decode.return_value = []
            with self.assertRaises(ValueError):
                EncodedCameraFrame((), b"", 0).to_ndarray(format="bgr24")
        self.assertEqual(hardware.call_args.kwargs["options"], {"primary_ctx": "0"})
        self.assertFalse(hardware.call_args.kwargs["allow_software_fallback"])

    def test_decoder_returns_only_the_exact_selected_pts(self):
        def wrong(**_kwargs):
            raise AssertionError("An earlier decoded frame was substituted")

        frames = [
            SimpleNamespace(pts=1, to_ndarray=wrong),
            SimpleNamespace(
                pts=2, format=SimpleNamespace(name="cuda"),
                to_ndarray=lambda **_kwargs: np.ones((2, 2, 3), np.uint8)
            ),
        ]
        with (
            patch("av.codec.hwaccel.HWAccel"),
            patch("av.CodecContext.create") as created,
        ):
            created.return_value.decode.return_value = frames
            selected = EncodedCameraFrame((), b"", 2).to_ndarray(format="bgr24")
        self.assertTrue(selected.all())

    def test_selected_frame_survives_cache_eviction_and_buffer_rollover(self):
        target = 100.0
        buffer = FrameBuffer(8)
        selected_packet = av.Packet(b"selected access unit")
        selected_packet.pts = selected_packet.dts = 123
        selected_packet.time_base = Fraction(1, 90000)
        source = item(1, target - 0.02, target)
        source["frame"] = EncodedCameraFrame((selected_packet,), b"", selected_packet.pts)
        expected = np.ones((2, 2, 3), np.uint8)
        frame = SimpleNamespace(
            pts=selected_packet.pts, format=SimpleNamespace(name="cuda"),
            to_ndarray=lambda **_kwargs: expected,
        )
        source["frame"].cache_decoded(frame)
        buffer.append(source)
        buffer.append(item(2, target + 0.01, target + 0.1))
        reserved = buffer.wait_for_source_frame(target, 0.01, threading.Event())
        for index in range(3, 12):
            buffer.append(item(index, target + index / 30, target + 0.1))
        source["frame"].clear_decoded()
        with patch("av.CodecContext.create") as created:
            created.return_value.decode.return_value = [frame]
            self.assertIs(camera_pixels(reserved), expected)
            cloned = created.return_value.decode.call_args.args[0]
            self.assertEqual((bytes(cloned), cloned.pts), (bytes(selected_packet), 123))
            frame.is_corrupt = True
            with self.assertRaisesRegex(ValueError, "corrupt"):
                camera_pixels(reserved)

    def test_shared_gpu_cache_keeps_original_pts_when_encoder_rebases_its_frame(self):
        source = EncodedCameraFrame((), b"", 123)
        frame = SimpleNamespace(pts=123, format=SimpleNamespace(name="cuda"),
                                to_ndarray=lambda **_kwargs: np.ones((2, 2, 3), np.uint8))
        source.cache_decoded(frame)
        frame.pts = 0
        with patch("av.CodecContext.create") as decoder:
            self.assertTrue(source.to_ndarray(format="bgr24").all())
            decoder.assert_not_called()
        source.clear_decoded()
        self.assertIsNone(source._decoded)

    def test_gpu_cache_never_accepts_another_or_corrupt_source_frame(self):
        source = EncodedCameraFrame((), b"", 123)
        for pts, corrupt in ((124, False), (123, True)):
            frame = SimpleNamespace(pts=pts, is_corrupt=corrupt, format=SimpleNamespace(name="cuda"))
            with self.assertRaises(ValueError):
                source.cache_decoded(frame)

    def test_snapshot_selects_source_time_even_if_it_arrived_after_plc(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                source="rtsp",
                snapshot_only=True,
                measurement_sync_mode="camera",
                measurement_sync_timeout_seconds=0.05,
                measurement_sync_tolerance_ms=100,
                output_dir=Path(directory),
                max_clips=100,
            )
            buffer = FrameBuffer(8)
            target = 1800000000.0
            buffer.append(item(1, target - 1.0, target - 0.01))
            buffer.append(item(2, target - 0.02, target + 0.5))
            buffer.append(item(3, target + 0.02, target + 0.6))

            class Processor:
                def process_measurement_frame(self, source):
                    return {
                        "frame_index": source["index"],
                        "frame_utc": source["utc"],
                        "pieces": [{"piece_id": 1}],
                        "_recording_frame": source,
                    }, 1.0

            recorder = ClipRecorder(args, buffer, Processor())
            event = {
                "event_key": "matched-key",
                "event_source_timestamp": utc_text(target),
                "read_utc": utc_text(target + 0.01),
                "event_status": "StatusCode(value=0)",
                "event_read_monotonic": time.perf_counter(),
            }
            with patch.object(
                recorder,
                "_configuration_snapshot",
                return_value={"configuration_hash": "test"},
            ):
                recorder._record_snapshot(1, event)
            path = next(Path(directory).rglob("*.json"))
            data = json.loads(path.read_text())
            self.assertEqual(data["measurement_snapshot_frame_index"], 2)
            self.assertEqual(data["measurement_sync"]["status"], "source_time_matched")
            self.assertAlmostEqual(
                data["measurement_sync"]["source_to_plc_ms"], -20, places=3
            )
            self.assertEqual(data["measurement_sync"]["camera_clock_session"], "one")
            self.assertEqual(data["event"]["measurement_frame_offset_ms"], -20)
            self.assertEqual(data["measurement_actual_offset_seconds"], -0.02)
            self.assertEqual(data["measurement_source_frame_offset_seconds"], -0.02)
            snapshot = data["processing_snapshots"][0]
            self.assertEqual(snapshot["measurement_frame_offset_ms"], -20)
            self.assertEqual(snapshot["measurement_source_frame_offset_seconds"], -0.02)
            self.assertEqual(snapshot["plc_delivery_latency_ms"], 10)
            self.assertEqual(data["first_frame_utc"], utc_text(target - 0.02))
            self.assertEqual(len(list(Path(directory).rglob("*.jpg"))), 1)

    def test_rejected_event_is_persisted_without_image_or_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                source="rtsp",
                snapshot_only=True,
                measurement_sync_mode="camera",
                measurement_sync_timeout_seconds=0.01,
                measurement_sync_tolerance_ms=100,
                output_dir=Path(directory),
                max_clips=100,
            )
            recorder = ClipRecorder(args, FrameBuffer(8), None)
            event = {
                "event_key": "test-key",
                "event_source_timestamp": utc_text(100),
                "read_utc": utc_text(100.01),
                "event_status": "StatusCode(value=0)",
                "event_read_monotonic": time.perf_counter(),
            }
            with patch.object(
                recorder,
                "_configuration_snapshot",
                return_value={"configuration_hash": "test"},
            ):
                recorder._record_snapshot(1, event)
            paths = list(Path(directory).rglob("*.json"))
            self.assertEqual(len(paths), 1)
            data = json.loads(paths[0].read_text())
            self.assertEqual(data["measurement_sync"]["status"], "rejected")
            self.assertFalse(data["measurement_event_frame_processed"])
            self.assertEqual(data["processing_snapshots"], [])
            self.assertEqual(list(Path(directory).rglob("*.jpg")), [])

    def test_timestamp_match_does_not_allow_a_distorted_image_to_be_measured(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                source="rtsp", snapshot_only=True, measurement_sync_mode="camera",
                measurement_sync_timeout_seconds=0.05, measurement_sync_tolerance_ms=100,
                output_dir=Path(directory), max_clips=100,
            )
            target = 1800000000.0
            buffer = FrameBuffer(8)
            buffer.append(item(1, target - 0.02, target + 0.1))
            frame = item(2, target - 0.01, target + 0.2)
            damaged = np.random.default_rng(45).integers(0, 256, (360, 520, 3), dtype=np.uint8)
            damaged[160:] = damaged[159]
            frame["frame"] = damaged
            buffer.append(frame)
            buffer.append(item(3, target + 0.02, target + 0.3))
            inference = Mock()
            recorder = ClipRecorder(args, buffer, SimpleNamespace(process_measurement_frame=inference))
            event = {
                "event_key": "damaged-key", "event_source_timestamp": utc_text(target),
                "read_utc": utc_text(target + 0.01), "event_status": "StatusCode(value=0)",
                "event_read_monotonic": time.perf_counter(),
            }
            with patch.object(recorder, "_configuration_snapshot", return_value={"configuration_hash": "test"}):
                recorder._record_snapshot(1, event)
            inference.assert_not_called()
            path = next(Path(directory).rglob("*.json"))
            data = json.loads(path.read_text())
            self.assertEqual(data["measurement_sync"]["status"], "rejected")
            self.assertIn("scanline", data["measurement_sync"]["reason"])
            self.assertFalse(list(Path(directory).rglob("*.jpg")))

    def test_sqlite_history_preserves_rejection_and_timing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            database = SQLiteDatabaseRepository(output / "history.sqlite3")
            database.open()
            try:
                args = SimpleNamespace(
                    source="rtsp",
                    snapshot_only=True,
                    measurement_sync_mode="camera",
                    measurement_sync_timeout_seconds=0.01,
                    measurement_sync_tolerance_ms=100,
                    output_dir=output,
                    max_clips=100,
                )
                recorder = ClipRecorder(args, FrameBuffer(8), None, database)
                configuration = {
                    "homography_sha256": "h" * 64,
                    "calibration_sha256": "c" * 64,
                    "model_sha256": "m" * 64,
                    "homography_json": {},
                    "calibration_json": {},
                    "model_path": "test.pt",
                    "model_name": "test.pt",
                    "confidence_threshold": 0.1,
                    "inference_size": 960,
                }
                event = {
                    "event_key": "rejected-sqlite",
                    "event_source_timestamp": utc_text(100),
                    "read_utc": utc_text(100.01),
                    "event_status": "StatusCode(value=0)",
                    "event_read_monotonic": time.perf_counter(),
                }
                with patch.object(
                    recorder, "_configuration_snapshot", return_value=configuration
                ):
                    recorder._record_snapshot(1, event)
                events = database.list_measurement_events()
                self.assertEqual(len(events), 1)
                with (
                    patch.object(live, "_database", database),
                    patch.object(live, "_args", args, create=True),
                ):
                    detail = live.database_event_detail(str(events[0]["id"]))
                self.assertEqual(detail["measurement_sync"]["status"], "rejected")
                self.assertEqual(detail["status"], "needs_review")
                self.assertEqual(detail["snapshots"], [])
                self.assertEqual(detail["pieces"], [])
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
