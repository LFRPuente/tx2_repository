"""One supervised GPU preview encoder, independent of measurement capture."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import av

PRESENTATION_RTSP = "rtsp://127.0.0.1:8554/presentation"
CAMERA_RTSP = "rtsp://127.0.0.1:8554/camera"


def build_presentation_command(
    ffmpeg: str, fps: float, bitrate_mbps: float
) -> list[str]:
    if not 0 < fps <= 60 or not 0 < bitrate_mbps <= 100:
        raise ValueError("Invalid presentation frame rate or bitrate")
    bitrate = round(bitrate_mbps * 1_000_000)
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-nostdin",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-c:v",
        "h264_cuvid",
        "-threads",
        "1",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "5000000",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-analyzeduration",
        "0",
        "-probesize",
        "32768",
        "-reorder_queue_size",
        "0",
        "-max_delay",
        "0",
        "-i",
        CAMERA_RTSP,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p1",
        "-tune",
        "ull",
        "-profile:v",
        "baseline",
        "-rc",
        "cbr",
        "-b:v",
        str(bitrate),
        "-maxrate",
        str(bitrate),
        "-bufsize",
        str(round(bitrate / fps)),
        "-bf",
        "0",
        "-g",
        str(round(fps)),
        "-rc-lookahead",
        "0",
        "-zerolatency",
        "1",
        "-delay",
        "0",
        "-fps_mode",
        "passthrough",
        "-f",
        "rtsp",
        "-rtsp_transport",
        "tcp",
        PRESENTATION_RTSP,
    ]


def h264_mime_type(extradata: bytes) -> str:
    # AVC configuration and Annex B both contain the SPS profile/constraints/level.
    if len(extradata) >= 4 and extradata[0] == 1:
        parameters = extradata[1:4]
    else:
        parameters = b""
        for unit in extradata.replace(b"\x00\x00\x00\x01", b"\x00\x00\x01").split(
            b"\x00\x00\x01"
        ):
            if len(unit) >= 4 and unit[0] & 31 == 7:
                parameters = unit[1:4]
                break
    if len(parameters) != 3:
        raise ValueError("The preview did not provide an H264 SPS")
    return f'video/mp4; codecs="avc1.{parameters.hex()}"'


class LivePresentationEncoder:
    def __init__(
        self,
        output_dir: Path,
        ffmpeg: str,
        resolution: str,
        fps: float,
        bitrate_mbps: float,
    ):
        self.directory = output_dir / "media_gateway"
        self.command = build_presentation_command(ffmpeg, fps, bitrate_mbps)
        self.dimensions = tuple(int(value) for value in resolution.split("x"))
        self.bitrate_mbps = bitrate_mbps
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.process: subprocess.Popen | None = None
        self._state = {"ready": False, "mime_type": None, "error": None, "restarts": 0}

    def snapshot(self) -> dict:
        with self._lock:
            running = self.process is not None and self.process.poll() is None
            return {
                **self._state,
                "running": running,
                "ready": self._state["ready"] and running,
                "encoder": "h264_nvenc",
                "decoder": "h264_cuvid",
                "bitrate_mbps": self.bitrate_mbps,
                "source_clock_verified": False,
            }

    def start(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._run, name="gpu-presentation", daemon=True
        )
        self._thread.start()

    def _inspect_stream(self) -> str:
        with av.open(
            PRESENTATION_RTSP,
            timeout=(5, 5),
            options={
                "rtsp_transport": "tcp",
                "analyzeduration": "0",
                "probesize": "32768",
            },
        ) as container:
            stream = container.streams.video[0]
            if (stream.width, stream.height) != self.dimensions:
                raise ValueError("Presentation resolution differs from the original")
            return h264_mime_type(stream.codec_context.extradata or b"")

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def _run(self) -> None:
        while not self._stop.is_set():
            process = None
            try:
                with (self.directory / "presentation.log").open("ab") as log:
                    process = subprocess.Popen(
                        self.command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=log,
                        creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
                    )
                    with self._lock:
                        self.process = process
                    # RTSP is published asynchronously; inspect only headers, never decode on CPU.
                    for attempt in range(8):
                        if self._stop.wait(0.5) or process.poll() is not None:
                            break
                        try:
                            mime = self._inspect_stream()
                        except (av.error.FFmpegError, OSError, ValueError, IndexError):
                            if attempt == 7:
                                raise RuntimeError(
                                    "Preview validation timed out"
                                ) from None
                            continue
                        with self._lock:
                            self._state.update(ready=True, mime_type=mime, error=None)
                        break
                    while not self._stop.wait(0.5) and process.poll() is None:
                        pass
                    if not self._stop.is_set():
                        raise RuntimeError("GPU preview encoder stopped")
            except (OSError, RuntimeError) as exc:
                with self._lock:
                    self._state["error"] = str(exc)
            finally:
                if process is not None:
                    self._terminate(process)
                with self._lock:
                    self._state["ready"] = False
                    self.process = None
            if not self._stop.wait(2):
                with self._lock:
                    self._state["restarts"] += 1

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            process = self.process
        if process is not None:
            self._terminate(process)
        if self._thread is not None:
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                raise RuntimeError("GPU preview worker did not stop")
