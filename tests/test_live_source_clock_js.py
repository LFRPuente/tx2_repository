from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live_video_timing import reference_box


def box(kind, data):
    return struct.pack(">I4s", len(data) + 8, kind) + data


class SourceClockJavaScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ModuleNotFoundError:
            sys.path.insert(0, str(ROOT / "outputs/diagnostics/browser_probe_deps"))
            try:
                from playwright.sync_api import sync_playwright
            except ModuleNotFoundError as error:
                raise unittest.SkipTest("Playwright is unavailable") from error
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(channel="msedge", headless=True)
        cls.page = cls.browser.new_page()
        cls.page.add_script_tag(path=str(ROOT / "static/js/video_source_clock.js"))

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def fixture(self):
        tkhd = bytes(12) + struct.pack(">I", 1) + bytes(8)
        mdhd = bytes(12) + struct.pack(">I", 90000) + bytes(8)
        movie = box(
            b"moov", box(b"trak", box(b"tkhd", tkhd) + box(b"mdia", box(b"mdhd", mdhd)))
        )
        return list(
            movie
            + box(b"mdat", bytes(1000))
            + reference_box(1, 3000, 1796075193.243880)
        )

    def test_arbitrary_chunks_map_only_the_actual_presented_pts(self):
        result = self.page.evaluate(
            """(bytes) => {
            const clock = new Tx2SourceClock(); const data = new Uint8Array(bytes);
            for(let i=0;i<data.length;i+=7) clock.feed(data.slice(i,i+7));
            return {actual:clock.frameTime(3000/90000), wrong:clock.frameTime(3100/90000),
                count:clock.references.size, pending:clock.parts.length};
        }""",
            self.fixture(),
        )
        self.assertAlmostEqual(result["actual"], 1796075193.243880 * 1000, places=3)
        self.assertIsNone(result["wrong"])
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["pending"], 0)

    def test_host_clock_references_are_rejected(self):
        fixture = self.fixture()
        fixture[-23:-20] = [0, 0, 0]
        result = self.page.evaluate(
            """(bytes) => {
            try { new Tx2SourceClock().feed(new Uint8Array(bytes)); return false; }
            catch { return true; }
        }""",
            fixture,
        )
        self.assertTrue(result)

    def test_results_never_appear_before_their_selected_video_frame(self):
        result = self.page.evaluate("""() => {
            const timeline = new Tx2EventTimeline();
            timeline.ingest({session_id:'one',version:1,events:[{event_key:'cut',version:1,
                frame_source_unix:100,event_source_unix:100.01,sync_status:'complete',result:{pieces:[1]}}]});
            return {before:timeline.atFrame(99999).event,
                exact:timeline.atFrame(100000), after:timeline.atFrame(100400), later:timeline.atFrame(101000)};
        }""")
        self.assertIsNone(result["before"])
        self.assertTrue(result["exact"]["highlight"])
        self.assertTrue(result["after"]["highlight"])
        self.assertFalse(result["later"]["highlight"])

    def test_skipping_the_actual_measurement_frame_does_not_fake_a_marker(self):
        result = self.page.evaluate("""() => {
            const timeline=new Tx2EventTimeline();
            timeline.ingest({session_id:'one',version:1,events:[{event_key:'cut',version:1,
                frame_source_unix:100,sync_status:'selected'}]});
            const state=timeline.atFrame(100033);
            return {highlight:state.highlight, skipped:timeline.skippedMarkers};
        }""")
        self.assertFalse(result["highlight"])
        self.assertEqual(result["skipped"], 1)

    def test_late_batch_accounts_for_each_missed_marker_once(self):
        result = self.page.evaluate("""() => {
            const timeline = new Tx2EventTimeline();
            timeline.atFrame(99990);
            timeline.ingest({session_id:'one',version:2,events:[
                {event_key:'a',frame_source_unix:100,sync_status:'selected'},
                {event_key:'b',frame_source_unix:100.05,sync_status:'complete'},
                {event_key:'c',frame_source_unix:100.07,sync_status:'rejected'},
            ]});
            const first = timeline.atFrame(100100);
            const second = timeline.atFrame(100133);
            return {first,second,skipped:timeline.skippedMarkers};
        }""")
        self.assertFalse(result["first"]["highlight"])
        self.assertFalse(result["second"]["highlight"])
        self.assertEqual(result["skipped"], 2)

    def test_recovery_only_after_sustained_lag_and_never_rewinds(self):
        seen = self.page.evaluate("""() => {
            const r = new Tx2LiveRecovery();
            return [
              r.shown(10000),
              r.shouldRecover(12000, 10000, 0),
              r.shouldRecover(11500, 10000, 1000),
              r.shouldRecover(12000, 10000, 2000),
              r.shouldRecover(12000, 10000, 3500),
              r.shown(9990),
              r.shown(12000),
              r.shouldRecover(14000, 12000, 6000),
              r.shouldRecover(14000, 12000, 8000),
              r.lastShownMs,
            ];
        }""")
        self.assertEqual(seen, [True, False, False, False, True, False, True, False, False, 12000])

    def test_gap_resume_only_uses_forward_verified_buffered_frames(self):
        seen = self.page.evaluate("""() => {
            const r = new Tx2LiveRecovery();
            r.shown(10000);
            const buffered = {length: 2, start: i => [0, 4][i], end: i => [1, 4.5][i]};
            const small = {...buffered, end: i => [1, 4.05][i]};
            const clock = {frameTime: time => time === 4 ? 13500 : null};
            return [
              r.resumeAfterGap(buffered, 0.98, clock),
              r.resumeAfterGap(buffered, 0.75, clock),
              r.resumeAfterGap(buffered, 4.2, clock),
              r.resumeAfterGap(small, 0.98, clock),
              r.resumeAfterGap(buffered, 0.98, {frameTime: () => null}),
              r.resumeAfterGap(buffered, 0.98, {frameTime: () => 9990}),
              r.lastShownMs,
            ];
        }""")
        self.assertEqual(seen, [4, None, None, None, None, None, 10000])

    def test_lag_recovery_seeks_only_forward_to_an_actual_buffered_timestamp(self):
        seen = self.page.evaluate("""() => {
            const clock = new Tx2SourceClock();
            clock.timescale = 1000;
            clock.references = new Map([[1500, 101500], [3000, 103000], [3500, 103500], [3950, 103950]]);
            const buffered = {length: 2, start: i => [0, 3][i], end: i => [1.6, 4][i]};
            return [
              clock.recentFrame(buffered, 1.5, 102250, 0.35),
              clock.recentFrame(buffered, 3.4, 101000, 0.35),
              clock.recentFrame(buffered, 1.5, 103600, 0.35),
              clock.recentFrame(buffered, 1.5, 101000, 0.9),
            ];
        }""")
        self.assertEqual(seen, [3.5, None, None, 3])


if __name__ == "__main__":
    unittest.main()
