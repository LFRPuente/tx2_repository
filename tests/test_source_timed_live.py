from __future__ import annotations

import sys
import time
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import av

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_mvp_app as live
from live_timed_presentation import SourceTimedPresentation, decode_catchup_index
from live_video_timing import LiveEventTimeline, SourceSample


class SourceTimedLiveTests(unittest.TestCase):
    def test_event_selection_and_result_updates_are_not_lost_after_receipt(self):
        timeline = LiveEventTimeline()
        timeline.update("cut", sync_status="pending")
        first = timeline.since(0, "")
        self.assertEqual(len(first["events"]), 1)
        self.assertEqual(
            timeline.since(first["version"], first["session_id"])["events"], []
        )
        timeline.update("cut", frame_source_unix=100.0, sync_status="selected")
        selected = timeline.since(first["version"], first["session_id"])
        self.assertEqual(selected["events"][0]["frame_source_unix"], 100.0)
        timeline.update("cut", result={"pieces": []}, sync_status="complete")
        self.assertEqual(
            timeline.since(selected["version"], first["session_id"])["events"][0][
                "sync_status"
            ],
            "complete",
        )

    def test_timeline_bounds_memory_and_resets_a_foreign_cursor(self):
        timeline = LiveEventTimeline(capacity=2)
        for key in ("one", "two", "three"):
            timeline.update(key, sync_status="pending")
        self.assertEqual(
            [e["event_key"] for e in timeline.since(999, "other")["events"]],
            ["two", "three"],
        )

    def presentation(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        presentation.hub.mime_type = 'video/mp4; codecs="avc1.42c033"'
        presentation.hub.set_header(b"header")
        presentation.hub.publish(
            b"keyframe", SourceSample(0, Fraction(1, 90000), time.time(), True, 123)
        )
        return presentation

    def test_source_timed_api_fans_out_one_stream_without_ffmpeg_per_viewer(self):
        presentation = self.presentation()
        with (
            patch.object(live, "_runtime", SimpleNamespace(presentation=presentation)),
            patch.object(live, "_args", SimpleNamespace(codec="h264"), create=True),
            patch.object(live.subprocess, "Popen") as popen,
            live.app.test_client() as client,
        ):
            config = client.get("/api/live/presentation/config").json
            self.assertTrue(config["source_clock_verified"])
            self.assertEqual(config["mode"], "nvenc-source-time")
            response = client.get(
                f"/api/live/stream.mp4?generation=1&client_id=timed-test&session_id={config['session_id']}",
                buffered=False,
            )
            chunks = iter(response.response)
            self.assertEqual(next(chunks), b"header")
            self.assertEqual(next(chunks), b"keyframe")
            self.assertEqual(
                client.post("/api/live/heartbeat?client_id=timed-test").status_code, 204
            )
            self.assertEqual(
                response.headers["X-Live-Source-Clock"], "camera_rtcp_sender_report"
            )
            presentation.hub.reset()
            self.assertEqual(list(chunks), [])
            popen.assert_not_called()

    def test_reconnected_session_cannot_be_spliced_into_an_old_player(self):
        presentation = self.presentation()
        with (
            patch.object(live, "_runtime", SimpleNamespace(presentation=presentation)),
            patch.object(live, "_args", SimpleNamespace(codec="h264"), create=True),
            live.app.test_client() as client,
        ):
            response = client.get(
                "/api/live/stream.mp4?generation=1&client_id=timed-test&session_id=old-session"
            )
            self.assertEqual(response.status_code, 409)
            self.assertEqual(presentation.hub.snapshot()["viewers"], 0)

    def test_config_creates_demand_before_encoder_is_ready(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        with (
            patch.object(live, "_runtime", SimpleNamespace(presentation=presentation)),
            live.app.test_client() as client,
        ):
            self.assertEqual(client.get("/api/live/presentation/config?client_id=new").status_code, 503)
            self.assertTrue(presentation.hub.has_demand())
            self.assertEqual(client.post("/api/live/heartbeat?client_id=new").status_code, 204)
            self.assertEqual(client.post("/api/live/disconnect?client_id=new").status_code, 204)
            self.assertFalse(presentation.hub.has_demand())

    def test_busy_encoder_does_not_retain_a_queue_of_old_frames(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        context = object()
        frame = object()
        presentation._offer_preview({"index": 0}, frame, context)
        self.assertTrue(presentation.preview_frames.empty())
        presentation.hub.request("viewer")
        for index in range(5):
            presentation._offer_preview({"index": index}, frame, context)
        self.assertEqual(presentation.preview_frames.get_nowait(), ({"index": 4}, frame, context))
        self.assertEqual(presentation.snapshot()["replaced_preview_frames"], 4)

    def test_decoder_catchup_only_uses_a_fresh_keyframe_in_the_current_epoch(self):
        entries = [
            {
                "monotonic": 99 + index / 30,
                "frame": SimpleNamespace(packets=[SimpleNamespace(is_keyframe=(index == 30))]),
                "source_clock": "camera_rtcp_sender_report",
                "source_clock_session": "camera",
                "source_clock_generation": 1,
            }
            for index in range(40)
        ]
        self.assertEqual(decode_catchup_index(entries, 100.4), 30)
        self.assertEqual(decode_catchup_index(entries, 101.0), 0)
        entries[30]["source_clock_generation"] = 0
        self.assertEqual(decode_catchup_index(entries, 100.4), 0)

    def test_catchup_reuses_the_decoder_at_a_new_keyframe(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        entries = []
        for index in range(40):
            native = av.Packet(b"sample")
            native.pts = native.dts = index * 3000
            native.time_base = Fraction(1, 90000)
            native.is_keyframe = index in (0, 30)
            entries.append(dict(
                index=index, monotonic=99 + index / 30,
                source_clock="camera_rtcp_sender_report", source_clock_session="camera",
                source_clock_generation=1,
                frame=SimpleNamespace(packets=[native], pts=native.pts, extradata=b"config"),
            ))

        def decode(packet):
            if packet.pts == 39 * 3000:
                presentation.stop_event.set()
            return []

        presentation.buffer.wait_after.side_effect = [[entries[0]], entries[1:]]
        with (
            patch("live_timed_presentation.av") as media,
            patch("live_timed_presentation.time.perf_counter", return_value=100.4),
        ):
            media.Packet = av.Packet
            media.codec.context.Flags.low_delay = 1
            decoder = media.CodecContext.create.return_value
            decoder.flags = 0
            decoder.decode.side_effect = decode
            presentation._decode_session()
            media.CodecContext.create.assert_called_once()
            decoder.flush_buffers.assert_called_once()
            self.assertEqual(
                [call.args[0].pts for call in decoder.decode.call_args_list],
                [0, *(i * 3000 for i in range(30, 40))],
            )
        self.assertEqual(presentation.snapshot()["decoder_catchups"], 1)

    def test_stream_rejects_a_nonfinite_forward_timestamp(self):
        presentation = self.presentation()
        with (
            patch.object(live, "_runtime", SimpleNamespace(presentation=presentation)),
            patch.object(live, "_args", SimpleNamespace(codec="h264"), create=True),
            live.app.test_client() as client,
        ):
            url = f"/api/live/stream.mp4?generation=1&client_id=timed-test&session_id={presentation.hub.session}"
            self.assertEqual(client.get(url + "&after_source_ms=nan").status_code, 400)

    def test_timeline_poll_does_not_build_a_repeated_measurement_payload(self):
        timeline = LiveEventTimeline()
        timeline.update("event", sync_status="selected")
        with (
            patch.object(live, "_recorder", SimpleNamespace(timeline=timeline), create=True),
            patch.object(live, "_plc", Mock(snapshot=lambda: {"connected": True}), create=True),
            patch.object(live, "_processor", create=True) as processor,
            live.app.test_client() as client,
        ):
            response = client.get("/api/live/frame?metadata=1&timeline_only=1").json
            self.assertEqual(response["timeline"]["events"][0]["event_key"], "event")
            self.assertEqual(set(response), {"timeline", "plc"})
            processor.snapshot.assert_not_called()

    def test_moderately_late_encoded_packet_keeps_the_stream_intact(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        presentation._validate_output_age(0.9)
        presentation._validate_output_age(1.5)
        presentation._validate_output_age(3)
        self.assertEqual(presentation.snapshot()["late_encoded_frames"], 2)
        with self.assertRaisesRegex(RuntimeError, "freshness budget"):
            presentation._validate_output_age(3.1)

    def test_source_timed_cli_requires_native_timestamped_packets(self):
        args = live.parse_args(
            [
                "--live-presentation-mode",
                "nvenc-source-time",
                "--snapshot-only",
                "--db-disabled",
            ]
        )
        self.assertTrue(live.source_sync_required(args))

    def test_windows_timer_request_is_balanced_without_changing_clock_values(self):
        presentation = SourceTimedPresentation(Mock(), "2880x2160", 30, 12)
        timer = Mock()
        timer.timeBeginPeriod.return_value = 0
        with (
            patch("live_timed_presentation.os.name", "nt"),
            patch("ctypes.WinDLL", return_value=timer),
            patch.object(
                presentation, "_run_sessions", side_effect=RuntimeError("test failure")
            ),
            self.assertRaises(RuntimeError),
        ):
            presentation._run()
        timer.timeBeginPeriod.assert_called_once_with(1)
        timer.timeEndPeriod.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
