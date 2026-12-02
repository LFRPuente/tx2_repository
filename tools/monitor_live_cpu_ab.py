"""Record a bounded VS Code open/closed comparison independently of the editor."""

import argparse
import json
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import psutil


def now_utc():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def processes():
    out = {}
    for process in psutil.process_iter(["name", "cpu_times"], ad_value=None):
        name = (process.info["name"] or "").lower()
        cpu = process.info["cpu_times"]
        if name == "code.exe" or (cpu and name not in ("system idle process", "")):
            out[process.pid] = (name, cpu.user + cpu.system if cpu else None)
    return out


def process_load(previous, current, elapsed, app_pid):
    result = defaultdict(float)
    for pid, (name, cpu) in current.items():
        old_name, old_cpu = previous.get(pid, (None, None))
        if name != old_name or old_cpu is None or cpu is None:
            continue
        label = "live_mvp" if pid == app_pid else name
        result[label] += max(0.0, cpu - old_cpu) * 100 / elapsed / psutil.cpu_count()
    return {k: round(v, 2) for k, v in sorted(result.items(), key=lambda row: -row[1])[:8]}


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if "viewers" not in row:
            continue
        key = (row["vscode_open"], row["viewers"])
        groups[key].append(row)
    out = []
    for (editor, viewers), samples in sorted(groups.items()):
        result = {
            "vscode_open": editor,
            "viewers": viewers,
            "samples": len(samples),
            "ready_samples": sum(row["ready"] for row in samples),
        }
        for field in ("cpu_pct", "api_ms", "output_age_ms", "encode_ms", "camera_gap_ms"):
            values = [row[field] for row in samples if row.get(field) is not None]
            if values:
                result[field] = {
                    "median": round(statistics.median(values), 2),
                    "p95": round(statistics.quantiles(values, n=20, method="inclusive")[18], 2)
                    if len(values) > 1 else values[0],
                    "max": round(max(values), 2),
                }
        result["camera_gap_over_100ms_samples"] = sum(
            (r.get("camera_gap_ms") or 0) > 100 for r in samples
        )
        result["output_age_over_1000ms_samples"] = sum(
            (r.get("output_age_ms") or 0) > 1000 for r in samples
        )
        out.append(result)
    return {
        "groups": out,
        "api_errors": sum("error" in row for row in rows),
    }


def poll(base):
    with urlopen(f"{base}/api/live/status?summary=1", timeout=3) as response:
        status = json.load(response)
    camera = status["camera"]
    stage = status["live_stream"]["presentation"]
    return {
        "camera_frames": camera["frames_read"],
        "camera_gap_ms": camera["buffer"].get("max_source_gap_ms"),
        "camera_source_fps": camera["buffer"].get("observed_source_fps"),
        "camera_age_ms": camera.get("source_age_ms"),
        "encoded_frames": stage["frames_encoded"],
        "output_age_ms": stage.get("source_age_ms"),
        "decode_ms": stage.get("decode_ms"),
        "encode_ms": stage.get("encode_ms"),
        "ready": stage["ready"],
        "viewers": stage["viewers"],
        "session": stage["session_id"],
        "presentation_restarts": stage["restarts"],
        "slow_viewer_disconnects": stage["slow_viewer_disconnects"],
        "plc_events": status["plc"]["events_found"],
        "measuring": bool(status["recorder"]["active_recordings"]),
    }


def record(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    previous = processes()
    started = previous_time = time.monotonic()
    psutil.cpu_percent(None)
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(row):
            log.write(json.dumps(row, separators=(",", ":")) + "\n")

        write({"kind": "start", "utc": now_utc(), "duration_s": args.duration,
               "interval_s": args.interval, "logical_cpus": psutil.cpu_count()})
        while time.monotonic() - started < args.duration:
            sample_start = time.monotonic()
            row = {"kind": "sample", "utc": now_utc(), "elapsed_s": round(sample_start - started, 3)}
            try:
                row.update(poll(args.url))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row["error"] = type(exc).__name__
            row["api_ms"] = round((time.monotonic() - sample_start) * 1000, 2)
            current = processes()
            measured_at = time.monotonic()
            row["cpu_pct"] = psutil.cpu_percent(None)
            row["vscode_processes"] = sum(name == "code.exe" for name, _ in current.values())
            row["vscode_open"] = row["vscode_processes"] > 0
            row["top_process_cpu_pct"] = process_load(previous, current, measured_at - previous_time, args.app_pid)
            write(row)
            rows.append(row)
            previous, previous_time = current, measured_at
            time.sleep(max(0.0, min(args.interval + sample_start, started + args.duration) - measured_at))
        write({"kind": "finish", "utc": now_utc(), **summary(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://10.14.6.84:8767")
    parser.add_argument("--duration", type=float, default=720)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--app-pid", type=int)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        rows = []
        with args.summarize.open(encoding="utf-8") as log:
            for line in log:
                if line.endswith("\n"):
                    row = json.loads(line)
                    if row.get("kind") == "sample":
                        rows.append(row)
        print(json.dumps(summary(rows), indent=2))
        return
    if not args.output or not 1 <= args.interval <= 30 or not 2 <= args.duration <= 1800:
        parser.error("recording requires --output, an interval of 1-30 s and a duration of 2-1800 s")
    record(args)


if __name__ == "__main__":
    main()
