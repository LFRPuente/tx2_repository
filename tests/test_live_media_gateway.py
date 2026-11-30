from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_mvp_app as live
from live_media_gateway import LiveMediaGateway


class GatewayTests(unittest.TestCase):
    def test_invalid_session_cannot_proxy_arbitrary_paths(self):
        gateway = LiveMediaGateway(Path("outputs"), "private-source", "10.0.0.1")
        with self.assertRaises(ValueError):
            gateway.disconnect("../other")

    def test_disabled_gateway_has_no_offer_and_reports_disabled(self):
        with patch.object(live, "_runtime", None), live.app.test_client() as client:
            self.assertFalse(client.get("/api/live/webrtc/config").json["enabled"])
            response = client.post(
                "/api/live/webrtc/offer", json={"type": "offer", "sdp": "v=0"}
            )
            self.assertEqual(response.status_code, 503)

    def test_offer_schema_is_validated(self):
        with live.app.test_client() as client:
            for body in (
                {},
                [],
                None,
                {"type": "answer", "sdp": "v=0"},
                {"type": "offer", "sdp": {}},
            ):
                self.assertEqual(
                    client.post("/api/live/webrtc/offer", json=body).status_code, 400
                )

    def test_native_negotiation_error_does_not_expose_camera_credentials(self):
        gateway = SimpleNamespace(
            offer=lambda _sdp: (_ for _ in ()).throw(OSError("private-password"))
        )
        with (
            patch.object(live, "_runtime", SimpleNamespace(media_gateway=gateway)),
            live.app.test_client() as client,
        ):
            response = client.post(
                "/api/live/webrtc/offer", json={"type": "offer", "sdp": "v=0"}
            )
            self.assertEqual(response.status_code, 503)
            self.assertNotIn(b"private-password", response.data)


if __name__ == "__main__":
    unittest.main()
