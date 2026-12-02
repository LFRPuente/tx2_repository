from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import av

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_mvp_app as live
from live_media_gateway import LiveMediaGateway
from live_presentation import (
    CAMERA_RTSP,
    PRESENTATION_RTSP,
    LivePresentationEncoder,
    build_presentation_command,
    h264_mime_type,
)


class PresentationTests(unittest.TestCase):
    def test_gpu_frames_never_download_or_resize_in_preview(self):
        command = build_presentation_command("ffmpeg", 30, 12)
        self.assertEqual(command[command.index("-i") + 1], CAMERA_RTSP)
        self.assertEqual(command[-1], PRESENTATION_RTSP)
        for option, value in (
            ("-hwaccel_output_format", "cuda"),
            ("-c:v", "h264_cuvid"),
            ("-profile:v", "baseline"),
            ("-bf", "0"),
            ("-bufsize", "400000"),
            ("-fps_mode", "passthrough"),
        ):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertIn("h264_nvenc", command)
        self.assertNotIn("-r", command)
        for forbidden in ("hwdownload", "scale", "-vf", "rawvideo", "libx264"):
            self.assertNotIn(forbidden, " ".join(command))

    def test_invalid_parameters_rejected(self):
        for fps, bitrate in (
            (0, 12),
            (61, 12),
            (30, -1),
            (30, 101),
            (float("nan"), 12),
        ):
            with self.assertRaises(ValueError):
                build_presentation_command("ffmpeg", fps, bitrate)

    def test_mime_uses_actual_sps_not_original_high_profile(self):
        for data in (
            bytes.fromhex("0142c033ffe1"),
            bytes.fromhex("000000016742c033ab"),
            bytes.fromhex("0000016742c033ab"),
        ):
            self.assertEqual(h264_mime_type(data), 'video/mp4; codecs="avc1.42c033"')
        with self.assertRaises(ValueError):
            h264_mime_type(b"")

    def test_preview_source_is_separate_from_measurement_source(self):
        args = SimpleNamespace(
            shared_camera_rtsp_url=CAMERA_RTSP, presentation_rtsp_url=PRESENTATION_RTSP
        )
        self.assertEqual(
            live.resolve_live_stream_source(args), (PRESENTATION_RTSP, True)
        )
        self.assertEqual(args.shared_camera_rtsp_url, CAMERA_RTSP)
        gateway = LiveMediaGateway(
            Path("outputs"), "private-source", "127.0.0.1", presentation=True
        )
        self.assertEqual(gateway.base, "http://127.0.0.1:8889/presentation/whep")

    def test_config_waits_for_encoder_and_never_certifies_its_clock(self):
        encoder = Mock()
        encoder.snapshot.return_value = {"ready": False}
        runtime = SimpleNamespace(presentation=encoder, media_gateway=None)
        with patch.object(live, "_runtime", runtime), live.app.test_client() as client:
            self.assertEqual(
                client.get("/api/live/presentation/config").status_code, 503
            )
            encoder.snapshot.return_value = {
                "ready": True,
                "mime_type": 'video/mp4; codecs="avc1.42c033"',
            }
            config = client.get("/api/live/presentation/config").json
            self.assertEqual(config["mode"], "nvenc")
            self.assertEqual(config["append_bytes"], 65536)
            self.assertFalse(
                client.get("/api/live/webrtc/config").json["absolute_timestamps"]
            )

    def test_preview_relay_is_not_the_measurement_source_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            gateway = LiveMediaGateway(
                Path(directory), "private-source", "127.0.0.1", presentation=True
            )
            gateway.directory.mkdir()
            (gateway.directory / "mediamtx.exe").touch()
            process = Mock()
            process.poll.return_value = None
            gateway.http = MagicMock()
            with patch("live_media_gateway.subprocess.Popen", return_value=process):
                gateway.start()
                config = json.loads((gateway.directory / "mediamtx.json").read_text())
                self.assertTrue(config["pathDefaults"]["useAbsoluteTimestamp"])
                self.assertFalse(config["paths"]["camera"]["useAbsoluteTimestamp"])
                self.assertFalse(
                    config["paths"]["presentation"]["useAbsoluteTimestamp"]
                )
                self.assertNotIn("private-source", json.dumps(config))
                gateway.stop()

    def test_headers_with_wrong_resolution_are_rejected_without_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            encoder = LivePresentationEncoder(
                Path(directory), "ffmpeg", "2880x2160", 30, 12
            )
            container = MagicMock()
            container.__enter__.return_value.streams.video = [
                SimpleNamespace(width=1920, height=1080)
            ]
            with (
                patch("live_presentation.av.open", return_value=container),
                self.assertRaisesRegex(ValueError, "resolution"),
            ):
                encoder._inspect_stream()
            container.decode.assert_not_called()

    def test_copy_mode_remains_available(self):
        with patch.object(live, "_runtime", None), live.app.test_client() as client:
            response = client.get("/api/live/presentation/config")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["mode"], "copy")

    def test_stream_uses_small_unbuffered_reads_without_per_viewer_encoding(self):
        process = Mock()
        process.poll.return_value = None
        process.stdout.read.side_effect = [b"fragment", b""]
        args = SimpleNamespace(codec="h264", live_stream_fps=30)
        with (
            patch.object(live, "_args", args, create=True),
            patch.object(
                live, "bundled_ffmpeg_executable", return_value=Path("ffmpeg")
            ),
            patch.object(
                live,
                "resolve_live_stream_source",
                return_value=(PRESENTATION_RTSP, True),
            ),
            patch.object(live.subprocess, "Popen", return_value=process) as popen,
            live.app.test_client() as client,
        ):
            response = client.get(
                "/api/live/stream.mp4?generation=1&client_id=small-read-test"
            )
            self.assertEqual(response.data, b"fragment")
            self.assertEqual(process.stdout.read.call_args.args, (16 * 1024,))
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("-c:v") + 1], "copy")
            self.assertEqual(popen.call_args.kwargs["bufsize"], 0)

    def test_stop_cleans_up_encoder_even_if_process_does_not_terminate(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 3), 0]
        LivePresentationEncoder._terminate(process)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    def test_shared_worker_publishes_once_and_stops(self):
        process = Mock()
        process.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("live_presentation.subprocess.Popen", return_value=process) as popen,
        ):
            encoder = LivePresentationEncoder(
                Path(directory), "ffmpeg", "2880x2160", 30, 12
            )
            with patch.object(
                encoder,
                "_inspect_stream",
                side_effect=[
                    av.error.HTTPNotFoundError(404, "Publisher is starting"),
                    'video/mp4; codecs="avc1.42c033"',
                ],
            ) as inspect:
                encoder.start()
                import time

                deadline = time.monotonic() + 3
                while not encoder.snapshot()["ready"] and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(encoder.snapshot()["ready"])
                self.assertFalse(encoder.snapshot()["source_clock_verified"])
                encoder.stop()
                self.assertEqual(inspect.call_count, 2)
            popen.assert_called_once()
            self.assertFalse(encoder._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
