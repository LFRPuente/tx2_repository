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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import live_mvp_app as live
from camera_source_clock import (
    CameraSourceClock,
    EncodedCameraFrame,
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

    def test_old_or_future_frame_is_rejected(self):
        for offset in (-0.2, 0.02):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                source_sync_evidence(item(1, 100 + offset, 101), 100, 100)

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
                pts=2, to_ndarray=lambda **_kwargs: np.ones((2, 2, 3), np.uint8)
            ),
        ]
        with (
            patch("av.codec.hwaccel.HWAccel"),
            patch("av.CodecContext.create") as created,
        ):
            created.return_value.decode.return_value = frames
            selected = EncodedCameraFrame((), b"", 2).to_ndarray(format="bgr24")
        self.assertTrue(selected.all())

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
