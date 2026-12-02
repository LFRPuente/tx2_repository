"""Observe actual browser frame presentation, source age and fresh PLC events."""

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://10.14.6.84:8767")
    parser.add_argument("--transport", choices=("webrtc", "mp4"), default="webrtc")
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        sys.path.insert(0, str(ROOT / "outputs/diagnostics/browser_probe_deps"))
        from playwright.sync_api import sync_playwright
    report = {
        "transport": args.transport,
        "started_utc": datetime.now(UTC).isoformat(),
        "errors": [],
        "samples": [],
        "plc_events": [],
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--autoplay-policy=no-user-gesture-required"],
        )
        try:
            report["gpu"] = (
                browser.new_browser_cdp_session()
                .send("SystemInfo.getInfo")["gpu"]
                .get("featureStatus")
            )
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: report["errors"].append(str(error)))
            page.add_init_script("""document.addEventListener('DOMContentLoaded', () => {
                window.probeFrames = []; window.probeGreen = [];
                const video = document.getElementById('live-video');
                const frame = (now, m) => {
                    window.probeFrames.push({now: Date.now(), mediaTime:m.mediaTime,
                        captureTime:m.captureTime, sourceUtcMs:video.dataset.sourceUtcMs || null,
                        sourceClockSession:video.dataset.sourceClockSession || null,
                        presentedFrames:m.presentedFrames});
                    if(window.probeFrames.length>1500) window.probeFrames.shift();
                    video.requestVideoFrameCallback(frame);
                }; video.requestVideoFrameCallback(frame);
                let green=false;
                const stage=document.getElementById('original-stage');
                new MutationObserver(() => {
                    const next=stage.classList.contains('measurement-taken');
                    if(next&&!green) window.probeGreen.push({now:Date.now(),
                        key:lastPlcTriggerKey, frame:{
                            mediaTime:Number(video.dataset.presentedMediaTime),
                            sourceUtcMs:video.dataset.sourceUtcMs || null,
                            sourceClockSession:video.dataset.sourceClockSession || null}});
                    green=next;
                }).observe(stage,{attributes:true,attributeFilter:['class']});
            });""")
            page.goto(
                args.url + "/?transport=" + args.transport,
                wait_until="domcontentloaded",
                timeout=20000,
            )
            started = time.monotonic()
            with urlopen(args.url + "/api/live/status?summary=1", timeout=5) as response:
                initial_status = json.load(response)
            baseline = (initial_status["plc"].get("last_trigger") or {}).get("event_key")
            previous_sample = initial_status
            keys = set()
            while time.monotonic() - started < args.seconds:
                page.wait_for_timeout(2000)
                sample = page.evaluate("""() => {const v=document.getElementById('live-video');
                    return {now:Date.now(),transport:v.dataset.transport,currentTime:v.currentTime,
                        frames:v.getVideoPlaybackQuality().totalVideoFrames,
                        dropped:v.getVideoPlaybackQuality().droppedVideoFrames,
                        callbacks:window.probeFrames.length,sourceAgeMs:v.dataset.sourceAgeMs,
                        skippedPlcMarkers:Number(v.dataset.skippedPlcMarkers || 0),
                        bufferedAhead:v.buffered.length ? v.buffered.end(v.buffered.length-1)-v.currentTime : null,
                        width:v.videoWidth,height:v.videoHeight,
                        webRtcError:v.dataset.webRtcError||'',streamError:v.dataset.streamError||''};}""")
                report["samples"].append(sample)
                with urlopen(
                    args.url + "/api/live/status?summary=1", timeout=5
                ) as response:
                    status = json.load(response)
                report["live_stream"] = status.get("live_stream")
                previous_presentation = (previous_sample.get("live_stream") or {}).get("presentation") or {}
                current_presentation = (status.get("live_stream") or {}).get("presentation") or {}
                for label, last, current in (
                    ("camera_frames_delta", previous_sample["camera"].get("frames_read"), status["camera"].get("frames_read")),
                    ("encoded_frames_delta", previous_presentation.get("frames_encoded"), current_presentation.get("frames_encoded")),
                ):
                    if isinstance(last, int) and isinstance(current, int) and current >= last:
                        sample[label] = current - last
                previous_sample = status
                event = status["plc"].get("last_trigger") or {}
                key = event.get("event_key")
                if key and key != baseline and key not in keys:
                    keys.add(key)
                    report["plc_events"].append(event)
                if len(report["samples"]) % 10 == 0:
                    print(
                        json.dumps(
                            {"progress": round(time.monotonic() - started), **sample}
                        ),
                        flush=True,
                    )
            report["frames"] = page.evaluate("window.probeFrames")
            report["rtp_stats"] = page.evaluate("""async () => {
                if (!webRtcPlayer?.peer) return null;
                const stats=await webRtcPlayer.peer.getStats();
                const receiver=webRtcPlayer.peer.getReceivers()[0];
                return {inbound:[...stats.values()].filter(s=>s.type==='inbound-rtp'),
                    syncSources:receiver.getSynchronizationSources()};
            }""")
            report["green_events"] = page.evaluate("window.probeGreen")
            with urlopen(
                args.url + "/api/live/frame?metadata=1", timeout=5
            ) as response:
                timeline = json.load(response).get("timeline", {}).get("events", [])
            by_key = {event["event_key"]: event for event in timeline}
            report["green_frame_matches"] = []
            for green in report["green_events"]:
                event = by_key.get(green["key"], {})
                displayed = (green.get("frame") or {}).get("sourceUtcMs")
                selected = event.get("frame_source_unix")
                if displayed and selected is not None:
                    error_ms = float(displayed) - float(selected) * 1000
                    report["green_frame_matches"].append(
                        {
                            "event_key": green["key"],
                            "error_ms": error_ms,
                            "matches_selected_frame": abs(error_ms) <= 0.001,
                        }
                    )
            matched_keys = {
                match["event_key"]
                for match in report["green_frame_matches"]
                if match["matches_selected_frame"]
            }
            report["plc_validation"] = [
                {
                    "event_key": event["event_key"],
                    "sync_status": by_key.get(event["event_key"], {}).get("sync_status"),
                    "error": by_key.get(event["event_key"], {}).get("error"),
                    "exact_green_observed": event["event_key"] in matched_keys,
                }
                for event in report["plc_events"]
            ]
            destination = ROOT / "outputs/diagnostics"
            destination.mkdir(parents=True, exist_ok=True)
            page.screenshot(
                path=str(destination / f"{args.transport}_source_time_desktop.png")
            )
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(1000)
            page.screenshot(
                path=str(destination / f"{args.transport}_source_time_mobile.png"),
                full_page=True,
            )
            report["frontend_clock_guard"] = page.evaluate("""() => {
                const video=document.getElementById('live-video');
                const stage=document.getElementById('original-stage');
                const target=Date.now();
                if (sourceTimedMode === true) {
                    sourceEventTimeline.ingest({session_id:'browser-diagnostic',version:1,events:[{
                        event_key:'browser-only-diagnostic',version:1,sync_status:'selected',
                        frame_source_unix:target/1000,event_source_timestamp:new Date(target).toISOString()}]});
                    videoSourceUtcMs=null; updateMeasurementHighlight();
                    const noClock=!stage.classList.contains('measurement-taken');
                    videoSourceUtcMs=target-200; updateMeasurementHighlight();
                    const earlier=!stage.classList.contains('measurement-taken');
                    videoSourceUtcMs=target; updateMeasurementHighlight();
                    const matched=stage.classList.contains('measurement-taken');
                    videoSourceUtcMs=target+2000; updateMeasurementHighlight();
                    return {kind:'browser_only_no_plc_write',noClock,earlier,matched,
                        later:!stage.classList.contains('measurement-taken')};
                }
                video.dataset.transport='webrtc';
                videoSourceUtcMs=null;
                updatePlcSignal({connected:true,signal_recent:true,last_trigger:{
                    event_key:'browser-only-diagnostic',
                    event_source_timestamp:new Date(target).toISOString()}});
                const noClock=!stage.classList.contains('measurement-taken');
                videoSourceUtcMs=target-200; updateMeasurementHighlight();
                const earlier=!stage.classList.contains('measurement-taken');
                videoSourceUtcMs=target-20; updateMeasurementHighlight();
                const matched=stage.classList.contains('measurement-taken');
                videoSourceUtcMs=target+2000; updateMeasurementHighlight();
                const later=!stage.classList.contains('measurement-taken');
                return {kind:'browser_only_no_plc_write',noClock,earlier,matched,later};
            }""")
        finally:
            browser.close()
    frames = [
        f for f in report["frames"] if f["now"] > report["samples"][0]["now"] + 5000
    ]
    if len(frames) > 1:
        gaps = [b["now"] - a["now"] for a, b in zip(frames, frames[1:])]
        report["interframe_gap_p95_ms"] = statistics.quantiles(gaps, n=20, method="inclusive")[18]
        report["interframe_gap_max_ms"] = max(gaps)
        report["stream_sessions_observed"] = len({f.get("sourceClockSession") for f in frames})
        source_times = [float(f["sourceUtcMs"]) for f in frames if f.get("sourceUtcMs")]
        report["source_time_regressions"] = sum(b < a for a, b in zip(source_times, source_times[1:]))
        duration = (frames[-1]["now"] - frames[0]["now"]) / 1000
        report["presented_callback_fps"] = (len(frames) - 1) / duration
        ages = [
            f["now"] - float(f["sourceUtcMs"]) for f in frames if f.get("sourceUtcMs")
        ]
        report["source_age_ms_median"] = statistics.median(ages) if ages else None
        report["source_age_ms_max"] = max(ages) if ages else None
        report["source_time_mapped_frames"] = len(ages)
        report["source_time_mapping_coverage"] = len(ages) / len(frames)
        report["media_progress_per_wall_second"] = (
            frames[-1]["mediaTime"] - frames[0]["mediaTime"]
        ) / duration
        report["source_time_verification"] = (
            "unavailable" if not ages else "browser_source_clock_observed"
        )
    output = (
        ROOT
        / "outputs/diagnostics"
        / f"live_{args.transport}_{datetime.now(UTC):%Y%m%d_%H%M%S}.json"
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(output),
                **{
                    key: value
                    for key, value in report.items()
                    if key not in ("frames", "samples", "gpu")
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
