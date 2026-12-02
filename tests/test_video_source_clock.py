from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.validate_plc_video_sync import ReferenceTimes


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack('>I4s', len(payload) + 8, kind) + payload


def movie(timescale: int = 90000) -> bytes:
    media_header = bytes(12) + struct.pack('>I', timescale) + bytes(8)
    return box(b'moov', box(b'trak', box(b'mdia', box(b'mdhd', media_header))))


def reference(version: int = 1) -> bytes:
    ntp = ((1796064900 + 2208988800) << 32) | (1 << 31)
    payload = bytes([version, 0, 0, 24]) + struct.pack('>IQ', 1, ntp)
    payload += struct.pack('>Q' if version == 1 else '>I', 180000)
    return box(b'prft', payload)


class VideoSourceClockTests(unittest.TestCase):
    def test_reference_clock_survives_arbitrary_network_chunk_boundaries(self) -> None:
        clock = ReferenceTimes()
        stream = movie() + box(b'mdat', bytes(150)) + reference()
        for start in range(0, len(stream), 7):
            clock.feed(stream[start:start + 7])

        self.assertEqual(clock.timescale, 90000)
        self.assertEqual(len(clock.references), 1)
        self.assertAlmostEqual(clock.origin(), 1796064898.5)

    def test_version_zero_uses_the_same_camera_clock(self) -> None:
        clock = ReferenceTimes()
        clock.feed(movie() + reference(version=0))

        self.assertAlmostEqual(clock.origin(), 1796064898.5)
        self.assertEqual(clock.references[0]['flags'], 24)

    def test_reference_without_media_timescale_is_not_treated_as_verified(self) -> None:
        clock = ReferenceTimes()
        clock.feed(reference())

        self.assertIsNone(clock.origin())

    def test_extended_mp4_box_header_is_supported(self) -> None:
        clock = ReferenceTimes()
        payload = reference()[8:]
        extended = struct.pack('>I4sQ', 1, b'prft', len(payload) + 16) + payload
        clock.feed(movie() + extended)

        self.assertAlmostEqual(clock.origin(), 1796064898.5)

    def test_encoder_wallclock_is_not_a_verified_camera_reference(self) -> None:
        clock = ReferenceTimes()
        data = bytearray(reference())
        data[9:12] = bytes(3)
        clock.feed(movie() + data)
        self.assertIsNone(clock.origin())

    def test_a_later_unverified_reference_invalidates_the_mapping(self) -> None:
        clock = ReferenceTimes()
        clock.feed(movie() + reference())
        self.assertIsNotNone(clock.origin())
        data = bytearray(reference())
        data[9:12] = bytes(3)
        clock.feed(data)
        self.assertIsNone(clock.origin())


if __name__ == '__main__':
    unittest.main()
