from __future__ import annotations

import threading
import time
import unittest
from fractions import Fraction
from types import SimpleNamespace

from live_isolated_presentation import IsolatedSourceTimedPresentation
from live_video_timing import SourceSample


def _hang_after_first_fragment(input_pipe, output_pipe, *_settings):
    item, *_ = input_pipe.recv()
    output_pipe.send(("init", 'video/mp4; codecs="avc1.42c033"', b"init"))
    output_pipe.send(("frame", b"frame", SourceSample(
        0, Fraction(1, 90000), item["source_unix"], True, item["index"],
    )))
    time.sleep(60)


class _OneFrameBuffer:
    available = True

    def latest(self):
        if self.available:
            return dict(source_clock="camera_rtcp_sender_report", source_unix=time.time(), monotonic=time.perf_counter())
        return None

    def wait_after(self, index, stop):
        if index >= 0:
            stop.wait(0.05)
            return []
        packet = _TestPacket()
        return [dict(
            index=0, source_clock_session="camera", source_clock_generation=1,
            source_unix=time.time(), frame=SimpleNamespace(packets=(packet,), extradata=b""),
        )]


class _TestPacket:
    pts = dts = 0
    time_base = Fraction(1, 90000)
    is_keyframe = True

    def __bytes__(self):
        return b"packet"


class IsolatedPresentationTests(unittest.TestCase):
    def test_stalled_child_is_replaced_and_parent_can_serve_state(self):
        source = _OneFrameBuffer()
        preview = IsolatedSourceTimedPresentation(
            source, "2880x2160", 30, 12, worker=_hang_after_first_fragment,
        )
        preview.FRAME_TIMEOUT = 0.7
        preview.hub.request("one-viewer")
        preview.start()
        try:
            self._wait_for(lambda: preview.snapshot()["ready"])
            old = preview.snapshot()["worker_pid"]
            session = preview.snapshot()["session_id"]
            source.available = False
            time.sleep(1.1)
            self.assertEqual(preview.snapshot()["worker_pid"], old)
            self.assertEqual(preview.snapshot()["worker_restarts"], 0)
            source.available = True
            self._wait_for(lambda: preview.snapshot()["worker_restarts"] >= 1)
            self._wait_for(lambda: preview.snapshot()["ready"])
            current = preview.snapshot()
            self.assertNotEqual(old, current["worker_pid"])
            self.assertNotEqual(session, current["session_id"])
            self.assertEqual(current["frames_encoded"], 2)
            self.assertIn("stopped publishing", current["last_worker_failure"]["reason"])
        finally:
            preview.stop()

    def _wait_for(self, condition):
        end = time.monotonic() + 9
        while not condition():
            if time.monotonic() >= end:
                self.fail("Preview worker did not reach expected state")
            time.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
