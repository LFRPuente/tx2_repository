from __future__ import annotations

import asyncio
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_mvp_app import ClipRecorder, FrameBuffer, PLCMonitor, parse_args
from tx2_database import build_event_key, build_plc_edge_key, event_uuid


class PLCSamplingTests(unittest.TestCase):
    def test_repeated_opc_edge_keeps_one_job_and_preserves_legacy_ids(self):
        first = {
            "event_edge": "rising",
            "event_source_timestamp": "2026-11-30T21:00:00+00:00",
            "read_utc": "2026-11-30T21:00:00.010+00:00",
            "watchdog_value": 123,
        }
        replay = {
            **first, "event_source_timestamp": "2026-11-30T15:00:00-06:00",
            "read_utc": "2026-11-30T21:00:00.050+00:00", "watchdog_value": 124,
        }
        args = parse_args(["--snapshot-only", "--db-disabled"])
        recorder = ClipRecorder(args, FrameBuffer(8))
        with patch.object(recorder, "_record_snapshot") as record:
            accepted = recorder.start_event_clip(first)
            repeated = recorder.start_event_clip(replay)
            recorder.stop(timeout_seconds=2)
            record.assert_called_once()
        self.assertEqual(repeated, {"event_key": accepted["event_key"], "duplicate": True})
        next_cut = {**first, "event_source_timestamp": "2026-11-30T21:00:00.100+00:00"}
        self.assertNotEqual(
            accepted["event_key"], build_plc_edge_key(next_cut, args.plc_endpoint, args.event_node)
        )
        missing_source = {**first, "event_source_timestamp": None}
        self.assertEqual(
            build_plc_edge_key(missing_source, args.plc_endpoint, args.event_node),
            build_event_key(missing_source, args.plc_endpoint, args.event_node),
        )

        restarted = ClipRecorder(args, FrameBuffer(8))
        restarted.persisted_edge_ids.add(event_uuid(accepted["event_key"]))
        self.assertEqual(restarted.start_event_clip(replay), repeated)
        self.assertEqual(restarted.recording_threads, set())

    def test_batch_keeps_opc_source_time_and_shared_receipt_time(self):
        monitor = PLCMonitor(parse_args(["--db-disabled"]), Mock())
        timestamp = datetime(2026, 11, 30, 21, 0, tzinfo=UTC)
        value = SimpleNamespace(
            StatusCode="StatusCode(value=0)",
            Value=SimpleNamespace(Value=True),
            SourceTimestamp=timestamp,
            ServerTimestamp=None,
        )
        client = SimpleNamespace(read_attributes=AsyncMock(return_value=[value, value]))
        watchdog, event = asyncio.run(
            monitor._read_samples(client, ("watchdog", "cut"))
        )
        client.read_attributes.assert_awaited_once_with(("watchdog", "cut"))
        self.assertEqual(event["source_timestamp"], timestamp.isoformat())
        self.assertEqual(watchdog["read_utc"], event["read_utc"])
        self.assertEqual(watchdog["read_monotonic"], event["read_monotonic"])

    def run_samples(self, samples):
        recorder = Mock()
        recorder.start_event_clip.return_value = {"event_key": "test-cut"}
        args = parse_args(["--db-disabled"])
        monitor = PLCMonitor(args, recorder)
        client = AsyncMock()
        client.get_node = Mock(side_effect=lambda node: node)
        client.__aenter__.return_value = client
        index = 0

        async def read(_client, _nodes):
            nonlocal index
            current, quality = samples[index]
            index += 1
            if index == len(samples):
                monitor.stop_event.set()
            common = {
                "source_timestamp": "2026-11-30T21:00:00+00:00",
                "server_timestamp": None,
                "read_utc": "2026-11-30T21:00:00.010+00:00",
                "read_monotonic": 10.0,
            }
            return (
                {**common, "value": 123, "status": "StatusCode(value=0)"},
                {**common, "value": current, "status": quality},
            )

        with (
            patch("asyncua.Client", return_value=client),
            patch.object(monitor, "_read_samples", side_effect=read),
            patch("live_mvp_app.asyncio.sleep", new_callable=AsyncMock),
        ):
            asyncio.run(monitor._monitor_once())
        return monitor, recorder

    def test_cut_is_read_even_when_watchdog_does_not_change(self):
        good = "StatusCode(value=0)"
        monitor, recorder = self.run_samples(
            [(False, good), (True, good), (True, good), (False, good)]
        )
        recorder.start_event_clip.assert_called_once()
        event = recorder.start_event_clip.call_args.args[0]
        self.assertEqual(event["event_edge"], "rising")
        self.assertEqual(event["read_utc"], "2026-11-30T21:00:00.010+00:00")
        self.assertEqual(monitor.snapshot()["watchdog_ticks"], 1)

    def test_bad_quality_does_not_manufacture_an_edge_on_recovery(self):
        good = "StatusCode(value=0)"
        _, recorder = self.run_samples([(False, good), (False, "Bad"), (True, good)])
        recorder.start_event_clip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
