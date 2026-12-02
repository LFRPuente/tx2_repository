from __future__ import annotations

import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av

from live_video_timing import FragmentSink, SourceSample, SourceVideoHub, reference_box
from tools.validate_plc_video_sync import ReferenceTimes


class LiveVideoTimingTests(unittest.TestCase):
    def sample(self, pts=0, keyframe=True):
        return SourceSample(
            pts, Fraction(1, 90000), 1796075193.243880 + pts / 90000, keyframe, pts
        )

    def test_reference_preserves_submillisecond_camera_timestamp(self):
        sample = self.sample()
        clock = ReferenceTimes()
        clock.timescale = 90000
        clock.feed(reference_box(1, sample.pts, sample.source_unix))
        self.assertEqual(clock.references[0]["flags"], 24)
        self.assertLessEqual(
            abs(clock.references[0]["unix"] - sample.source_unix), 0.000001
        )

    def test_ffmpeg_fragment_pts_and_source_references_remain_paired(self):
        headers, fragments = [], []
        sink = FragmentSink(
            headers.append, lambda data, sample: fragments.append((data, sample))
        )
        with av.open(
            sink,
            "w",
            format="mp4",
            options={
                "movflags": "frag_every_frame+empty_moov+default_base_moof",
                "avoid_negative_ts": "disabled",
            },
        ) as movie:
            video = movie.add_stream("mpeg4", rate=10)
            video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
            video.codec_context.time_base = Fraction(1, 1000)
            video.codec_context.max_b_frames = 0
            timestamps = {}
            for index in range(4):
                frame = av.VideoFrame(64, 48, "yuv420p")
                frame.pts, frame.time_base = index * 100, Fraction(1, 1000)
                timestamps[frame.pts] = 1796075193.243880 + index / 10
                for encoded in video.encode(frame):
                    sample = SourceSample(
                        encoded.pts,
                        encoded.time_base,
                        timestamps[encoded.pts],
                        bool(encoded.is_keyframe),
                        index,
                    )
                    sink.samples.append(sample)
                    movie.mux(encoded)
            for encoded in video.encode(None):
                sample = SourceSample(
                    encoded.pts,
                    encoded.time_base,
                    timestamps[encoded.pts],
                    bool(encoded.is_keyframe),
                    3,
                )
                sink.samples.append(sample)
                movie.mux(encoded)
        self.assertEqual(len(fragments), 4)
        clock = ReferenceTimes()
        clock.feed(headers[0])
        for fragment, sample in fragments:
            clock.feed(fragment)
            ref = clock.references[-1]
            self.assertEqual(
                ref["media_ticks"],
                round(sample.pts * sample.time_base * clock.timescale),
            )
            self.assertLessEqual(abs(ref["unix"] - sample.source_unix), 0.000001)

    def test_invalid_times_and_box_lengths_fail_closed(self):
        with self.assertRaises(ValueError):
            reference_box(1, -1, 100)
        with self.assertRaises(ValueError):
            reference_box(1, 0, float("nan"))
        sink = FragmentSink(lambda _: None, lambda *_: None)
        with self.assertRaises(ValueError):
            sink.write(struct.pack(">I4s", 0, b"mdat"))

    def test_muxed_frame_without_source_metadata_is_not_published(self):
        published = []
        sink = FragmentSink(lambda _: None, lambda *args: published.append(args))
        with self.assertRaises(ValueError):
            sink.write(struct.pack(">I4s", 8, b"mdat"))
        self.assertEqual(published, [])

    def test_old_session_cannot_subscribe_to_a_new_video(self):
        hub = SourceVideoHub()
        session = hub.session
        hub.reset()
        with self.assertRaises(ValueError):
            hub.subscribe("viewer", session)

    def test_warmup_requests_expire_and_survive_session_reset(self):
        hub = SourceVideoHub()
        with patch("live_video_timing.time.monotonic") as now:
            now.return_value = 100
            self.assertTrue(hub.request("viewer"))
            hub.reset()
            now.return_value = 110
            self.assertTrue(hub.touch("viewer"))
            now.return_value = 124
            self.assertTrue(hub.has_demand())
            now.return_value = 126
            self.assertFalse(hub.has_demand())
            self.assertFalse(hub.touch("viewer"))
            self.assertEqual(hub.snapshot()["warmup_expirations"], 1)

    def test_open_http_stream_outlives_the_warmup_lease_without_heartbeat(self):
        hub = SourceVideoHub()
        with (
            patch("live_video_timing.time.time", return_value=self.sample().source_unix),
            patch("live_video_timing.time.monotonic", return_value=100) as now,
        ):
            hub.set_header(b"init")
            hub.publish(b"keyframe", self.sample())
            self.assertTrue(hub.request("viewer"))
            viewer = hub.subscribe("viewer", hub.session)
            stream = hub.stream(viewer)
            self.assertEqual(next(stream), b"init")
            self.assertEqual(next(stream), b"keyframe")
            for seconds in (16, 31, 46):
                now.return_value = 100 + seconds
                self.assertTrue(hub.has_demand())
                hub.publish(b"new", self.sample(3000, False))
                self.assertEqual(next(stream), b"new")
            self.assertEqual(hub.snapshot()["warmup_expirations"], 0)
            self.assertEqual(hub.snapshot()["slow_viewer_disconnects"], 0)
            stream.close()
            self.assertFalse(hub.has_demand())
            self.assertFalse(hub.touch("viewer"))
            self.assertEqual(hub.snapshot()["viewer_disconnects"]["http_closed"], 1)

    def test_encoder_reset_warms_a_reconnect_without_leaving_a_viewer_open(self):
        hub = SourceVideoHub()
        with (
            patch("live_video_timing.time.time", return_value=self.sample().source_unix),
            patch("live_video_timing.time.monotonic", return_value=100) as now,
        ):
            hub.set_header(b"init")
            hub.publish(b"keyframe", self.sample())
            viewer = hub.subscribe("viewer", hub.session)
            now.return_value = 130
            hub.reset()
            self.assertIsNone(viewer.frames.get_nowait())
            self.assertEqual(hub.snapshot()["viewer_disconnects"]["stream_reset"], 1)
            self.assertEqual(hub.snapshot()["viewers"], 0)
            self.assertTrue(hub.has_demand())
            now.return_value = 146
            self.assertFalse(hub.has_demand())

    def test_pending_and_connected_clients_share_capacity(self):
        hub = SourceVideoHub()
        with (
            patch.object(hub, "MAX_CLIENTS", 1),
            patch("live_video_timing.time.time", return_value=self.sample().source_unix),
        ):
            hub.set_header(b"init")
            hub.publish(b"keyframe", self.sample())
            self.assertTrue(hub.request("one"))
            with self.assertRaisesRegex(RuntimeError, "client limit"):
                hub.subscribe("two", hub.session)
            first = hub.subscribe("one", hub.session)
            stream = hub.stream(first)
            self.assertEqual(next(stream), b"init")
            self.assertFalse(hub.request("two"))
            hub.subscribe("one", hub.session)
            stream.close()
            self.assertEqual(hub.snapshot()["viewers"], 1)
            self.assertEqual(hub.snapshot()["viewer_disconnects"]["replaced"], 1)
            hub.disconnect("one")
            self.assertTrue(hub.request("two"))

    def test_all_viewers_share_identical_timestamped_frames(self):
        hub = SourceVideoHub()
        with patch(
            "live_video_timing.time.time", return_value=self.sample().source_unix
        ):
            hub.set_header(b"init")
            hub.publish(b"keyframe", self.sample())
            one = hub.subscribe("one", hub.session)
            two = hub.subscribe("two", hub.session)
            hub.publish(b"frame", self.sample(3000, False))
            self.assertEqual(one.prefix, two.prefix)
            self.assertEqual(one.frames.get_nowait(), two.frames.get_nowait())
            self.assertEqual(hub.snapshot()["frames_encoded"], 2)
            hub.reset()
            self.assertIsNone(one.frames.get_nowait())
            self.assertIsNone(two.frames.get_nowait())

    def test_reconnecting_viewer_waits_for_a_forward_keyframe(self):
        hub = SourceVideoHub()
        start = self.sample()
        with patch("live_video_timing.time.time", return_value=start.source_unix + 0.2):
            hub.set_header(b"init")
            hub.publish(b"old-gop", start)
            floor = (start.source_unix + 0.05) * 1000
            with self.assertRaisesRegex(RuntimeError, "forward"):
                hub.subscribe("viewer", hub.session, after_source_ms=floor)
            hub.publish(b"new-keyframe", self.sample(9000, True))
            view = hub.subscribe("viewer", hub.session, after_source_ms=floor)
            self.assertEqual(view.prefix, (b"new-keyframe",))

    def test_slow_viewer_does_not_stall_the_shared_encoder(self):
        hub = SourceVideoHub()
        with patch(
            "live_video_timing.time.time", return_value=self.sample().source_unix
        ):
            hub.set_header(b"init")
            hub.publish(b"keyframe", self.sample())
            viewer = hub.subscribe("slow", hub.session)
            for index in range(25):
                hub.publish(b"next", self.sample((index + 1) * 3000, False))
            self.assertIsNone(viewer.frames.get_nowait())
            self.assertEqual(hub.snapshot()["viewers"], 0)
            self.assertEqual(hub.snapshot()["slow_viewer_disconnects"], 1)
            self.assertEqual(hub.snapshot()["viewer_disconnects"]["queue_full"], 1)
            self.assertFalse(hub.has_demand())


if __name__ == "__main__":
    unittest.main()
