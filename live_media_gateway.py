"""One H264 relay for all WebRTC viewers; no per-viewer vision or re-encoding."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

SESSION_ID = re.compile(r"^[a-f0-9-]{36}$")


class LiveMediaGateway:
    def __init__(
        self,
        output_dir: Path,
        source: str,
        public_host: str,
        *,
        presentation: bool = False,
    ) -> None:
        self.directory = (output_dir / "media_gateway").resolve()
        self.source = source
        self.public_host = public_host
        self.process: subprocess.Popen | None = None
        self.log = None
        self.http = build_opener(ProxyHandler({}))
        self.presentation = presentation
        stream = "presentation" if presentation else "camera"
        self.base = f"http://127.0.0.1:8889/{stream}/whep"

    def start(self) -> None:
        binary = self.directory / "mediamtx.exe"
        if not binary.is_file():
            raise RuntimeError(
                "Install the WebRTC relay with tools/install_live_gateway.py"
            )
        configuration = {
            "logLevel": "warn",
            "logDestinations": ["stdout"],
            "writeQueueSize": 4096,
            "rtsp": True,
            "rtspAddress": "127.0.0.1:8554",
            "rtspTransports": ["tcp"],
            "rtmp": False,
            "hls": False,
            "srt": False,
            "playback": False,
            "webrtc": True,
            "webrtcAddress": "127.0.0.1:8889",
            "webrtcLocalUDPAddress": ":8189",
            "webrtcLocalTCPAddress": ":8189",
            "webrtcIPsFromInterfaces": False,
            "webrtcAdditionalHosts": list(
                dict.fromkeys([self.public_host, "127.0.0.1"])
            ),
            "pathDefaults": {"useAbsoluteTimestamp": True},
            "paths": {
                "camera": {
                    "source": "rtsp://127.0.0.1/placeholder",
                    "rtspTransport": "tcp",
                    "sourceOnDemand": True,
                    "sourceOnDemandCloseAfter": "10s",
                }
            },
        }
        if self.presentation:
            configuration["paths"]["camera"]["useAbsoluteTimestamp"] = False
            # NVENC output timestamps are not the original camera's RTCP clock.
            configuration["paths"]["presentation"] = {
                "source": "publisher",
                "useAbsoluteTimestamp": False,
            }
        path = self.directory / "mediamtx.json"
        path.write_text(json.dumps(configuration), encoding="utf-8")
        environment = {**os.environ, "MTX_PATHS_CAMERA_SOURCE": self.source}
        self.log = (self.directory / "relay.log").open("ab")
        self.process = subprocess.Popen(
            [str(binary), str(path)],
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env=environment,
            cwd=self.directory,
            creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
        )
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.stop()
                raise RuntimeError(
                    "The WebRTC relay could not start; check outputs/media_gateway/relay.log"
                )
            try:
                with self.http.open("http://127.0.0.1:8889/camera", timeout=0.5):
                    return
            except OSError:
                time.sleep(0.1)
        self.stop()
        raise RuntimeError("WebRTC relay startup timed out")

    def offer(self, sdp: str) -> dict[str, str]:
        request = Request(
            self.base, data=sdp.encode(), headers={"Content-Type": "application/sdp"}
        )
        with self.http.open(request, timeout=10) as response:
            location = urlsplit(response.headers["Location"]).path
            session = location.rsplit("/", 1)[-1]
            if not SESSION_ID.fullmatch(session):
                raise RuntimeError("The WebRTC relay returned an invalid session")
            return {
                "type": "answer",
                "sdp": response.read().decode(),
                "session_id": session,
            }

    def disconnect(self, session: str) -> None:
        if not SESSION_ID.fullmatch(session):
            raise ValueError("Invalid WebRTC session")
        with self.http.open(
            Request(f"{self.base}/{session}", method="DELETE"), timeout=3
        ):
            pass

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        if self.log is not None:
            self.log.close()
            self.log = None
