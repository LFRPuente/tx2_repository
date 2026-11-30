"""Exercise real camera/NVDEC/TensorRT with a simulated target, never a PLC write."""

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from camera_source_clock import utc_text
from live_mvp_app import (
    CameraReader,
    ClipRecorder,
    FrameBuffer,
    LiveProcessor,
    configure_vision_module,
    parse_args,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--relay",
        action="store_true",
        help="Validate the deployed local RTSP relay path",
    )
    options = parser.parse_args()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            for name in ("AXIS_USER", "AXIS_PASSWORD"):
                if not os.environ.get(name):
                    os.environ[name] = winreg.QueryValueEx(key, name)[0]
    destination = ROOT / "outputs/diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "SIMULATED_TARGET_NO_PLC_WRITE",
        "database_disabled": True,
        "results": [],
    }
    with tempfile.TemporaryDirectory(
        prefix="sync_validation_", dir=destination
    ) as temporary:
        output = Path(temporary)
        for name in (
            "homography_selection.json",
            "table_measurement_calibration.json",
            "roi_selection.json",
        ):
            original = ROOT / "outputs" / name
            if original.is_file():
                shutil.copy2(original, output / name)
        args = parse_args(["--snapshot-only", "--output-dir", str(output)])
        if options.relay:
            args.shared_camera_rtsp_url = "rtsp://127.0.0.1:8554/camera"
        configure_vision_module(args)
        cv2.setNumThreads(1)
        buffer = FrameBuffer(60)
        processor = LiveProcessor(args, buffer)
        processor.warm_up()
        camera = CameraReader(args, buffer)
        recorder = ClipRecorder(args, buffer, processor, None)
        camera.start()
        try:
            deadline = time.monotonic() + 20
            while camera.snapshot().get("source_clock") != "camera_rtcp_sender_report":
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        "No camera source clock during diagnostic startup"
                    )
                time.sleep(0.1)
            for index in range(3):
                target = time.time()
                event = {
                    "event_key": f"diagnostic-only-{index}-{target}",
                    "event_edge": "rising",
                    "event_value": True,
                    "previous_event_value": False,
                    "event_source_timestamp": utc_text(target),
                    "read_utc": utc_text(target),
                    "event_status": "StatusCode(value=0)",
                    "event_read_monotonic": time.perf_counter(),
                }
                recorder._record_snapshot(index + 1, event)
                saved = recorder.snapshot()
                result = processor.live_measurement_snapshot() or {}
                row = {
                    "index": index,
                    "measurement_sync": result.get("measurement_sync"),
                    "processor_error": processor.snapshot().get("error"),
                    "recorder_error": saved.get("error"),
                    "detected_count": len(result.get("pieces") or []),
                }
                samples = [
                    float(f["source_unix"])
                    for f in buffer.frames_since(-1)
                    if "source_unix" in f
                ]
                gaps = [(after - before) * 1000 for before, after in pairwise(samples)]
                row["source_frame_gap_ms_median"] = (
                    statistics.median(gaps) if gaps else None
                )
                row["source_frame_gap_ms_max"] = max(gaps) if gaps else None
                report["results"].append(row)
                print(json.dumps(row), flush=True)
                time.sleep(0.5)
        finally:
            camera.stop()
    report["finished_utc"] = datetime.now(UTC).isoformat()
    path = (
        destination / f"measurement_source_clock_{datetime.now(UTC):%Y%m%d_%H%M%S}.json"
    )
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(path), "kind": report["kind"]}), flush=True)


if __name__ == "__main__":
    main()
