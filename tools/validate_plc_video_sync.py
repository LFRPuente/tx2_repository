"""Measure a browser's Live video time against PLC event reception."""

import argparse
import base64
import json
import statistics
import struct
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASE = 'http://10.14.6.84:8767'


def status():
    with urllib.request.urlopen(BASE + '/api/live/status?summary=1', timeout=5) as response:
        return json.load(response)


def boxes(data):
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from('>I4s', data, offset)
        header = 8
        if size == 1:
            if offset + 16 > len(data):
                return
            size = struct.unpack_from('>Q', data, offset + 8)[0]
            header = 16
        if size < header or offset + size > len(data):
            return
        yield kind, data[offset + header:offset + size]
        offset += size


class ReferenceTimes:
    def __init__(self):
        self.buffer = bytearray()
        self.timescale = None
        self.references = []
        self.bytes = 0

    def read_moov(self, data):
        for kind, payload in boxes(data):
            if kind in (b'trak', b'mdia'):
                self.read_moov(payload)
            elif kind == b'mdhd':
                offset = 20 if payload[0] == 1 else 12
                self.timescale = struct.unpack_from('>I', payload, offset)[0]

    def feed(self, data):
        self.bytes += len(data)
        self.buffer.extend(data)
        offset = 0
        while offset + 8 <= len(self.buffer):
            size, kind = struct.unpack_from('>I4s', self.buffer, offset)
            header = 8
            if size == 1:
                if offset + 16 > len(self.buffer):
                    break
                size = struct.unpack_from('>Q', self.buffer, offset + 8)[0]
                header = 16
            if size < header:
                raise ValueError('Invalid MP4 metadata size')
            if offset + size > len(self.buffer):
                break
            if kind in (b'moov', b'prft'):
                payload = bytes(self.buffer[offset + header:offset + size])
                if kind == b'moov':
                    self.read_moov(payload)
                else:
                    version = payload[0]
                    if version not in (0, 1):
                        raise ValueError('Unsupported producer-reference version')
                    flags = int.from_bytes(payload[1:4], 'big')
                    track, ntp = struct.unpack_from('>IQ', payload, 4)
                    media = struct.unpack_from('>Q' if version == 1 else '>I', payload, 16)[0]
                    unix = (ntp >> 32) - 2208988800 + (ntp & 0xffffffff) / 2**32
                    self.references.append({'unix': unix, 'media_ticks': media,
                                            'flags': flags, 'track': track})
            offset += size
        if offset:
            del self.buffer[:offset]

    def origin(self):
        if not self.references or not self.timescale:
            return None
        last = self.references[-1]
        if last['flags'] != 24:
            return None
        return last['unix'] - last['media_ticks'] / self.timescale


INSTRUMENT = r'''
(() => {
  const frames = [];
  const greenEvents = [];
  window.__syncFrames = frames;
  window.__syncGreenEvents = greenEvents;
  document.addEventListener('DOMContentLoaded', () => {
    const video = document.getElementById('live-video');
    const stage = document.getElementById('original-stage');
    const observe = (now, metadata) => {
      frames.push({utcMs: Date.now(), mediaTime: metadata.mediaTime,
        presentationMs: performance.timeOrigin + metadata.presentationTime,
        expectedDisplayMs: performance.timeOrigin + metadata.expectedDisplayTime,
        generation: typeof liveStreamGeneration === 'undefined' ? null : liveStreamGeneration});
      if (frames.length > 1800) frames.shift();
      video.requestVideoFrameCallback(observe);
    };
    video.requestVideoFrameCallback(observe);
    let green = false;
    new MutationObserver(() => {
      const next = stage.classList.contains('measurement-taken');
      if (next && !green) greenEvents.push({utcMs: Date.now(),
        key: typeof lastPlcTriggerKey === 'undefined' ? null : lastPlcTriggerKey,
        frame: frames[frames.length - 1] || null});
      green = next;
    }).observe(stage, {attributes: true, attributeFilter: ['class']});
  });
})();
'''


def main(argv=None):
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=BASE)
    parser.add_argument('--seconds', type=float, default=125)
    parser.add_argument('--signals', type=int, default=3)
    parser.add_argument('--browser-executable', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.seconds < 15 or args.signals < 0:
        parser.error('--seconds must be at least 15 and --signals must be nonnegative')
    BASE = args.url.rstrip('/')
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        sys.path.insert(0, str(ROOT / 'outputs/diagnostics/browser_probe_deps'))
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright

    started = datetime.now(UTC).isoformat()
    baseline = status()
    presentation = baseline.get('live_stream', {}).get('presentation') or {}
    if presentation.get('source_clock_verified') is False:
        print('BLOCKED: the presentation does not carry a verified camera source clock; '
              'host/encoder timestamps cannot prove PLC/video synchronization.', flush=True)
        return 2
    baseline_key = (baseline['plc'].get('last_trigger') or {}).get('event_key')
    refs = ReferenceTimes()
    request_id = None
    network_errors = []
    app_events = {}
    last_key = baseline_key
    last_sample = 0.0
    mapped_generation = None
    frozen_origin = None
    samples = []
    start = time.perf_counter()
    with sync_playwright() as p:
        launch = {'headless': True, 'args': ['--autoplay-policy=no-user-gesture-required']}
        if args.browser_executable:
            launch['executable_path'] = str(args.browser_executable)
        else:
            launch['channel'] = 'msedge'
        browser = p.chromium.launch(**launch)
        try:
            system_info = browser.new_browser_cdp_session().send('SystemInfo.getInfo')
            gpu = system_info.get('gpu', {})
            graphics = {'devices': gpu.get('devices', []), 'features': gpu.get('featureStatus', {})}
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            page.add_init_script(INSTRUMENT)
            cdp = page.context.new_cdp_session(page)
            cdp.send('Network.enable')

            def on_response(event):
                nonlocal request_id, refs
                if '/api/live/stream.mp4?' not in event['response']['url']:
                    return
                request_id = event['requestId']
                refs = ReferenceTimes()
                try:
                    initial = cdp.send('Network.streamResourceContent', {'requestId': request_id})
                    if initial.get('bufferedData'):
                        refs.feed(base64.b64decode(initial['bufferedData']))
                except (PlaywrightError, ValueError, TypeError, KeyError) as exc:
                    network_errors.append(type(exc).__name__ + ': ' + str(exc))

            def on_data(event):
                if event.get('requestId') == request_id and event.get('data'):
                    refs.feed(base64.b64decode(event['data']))

            cdp.on('Network.responseReceived', on_response)
            cdp.on('Network.dataReceived', on_data)
            page.goto(BASE + '/', wait_until='domcontentloaded', timeout=20000)
            progress_at = time.perf_counter()
            while time.perf_counter() - start < args.seconds:
                page.wait_for_timeout(250)
                elapsed = time.perf_counter() - start
                observation = page.evaluate('''() => {
                    const v=document.getElementById('live-video');
                    const f=window.__syncFrames;
                    const q=v.getVideoPlaybackQuality();
                    return {utcMs:Date.now(), frame:f[f.length-1]||null,
                      generation:liveStreamGeneration, currentTime:v.currentTime,
                      bufferSeconds:v.buffered.length ? v.buffered.end(v.buffered.length-1)-v.currentTime : null,
                      frames:q.totalVideoFrames,dropped:q.droppedVideoFrames,
                      greenEvents:window.__syncGreenEvents,
                      streamError:v.dataset.streamError||''};
                }''')
                if frozen_origin is None and elapsed > 8 and len(refs.references) > 100 and refs.origin() is not None:
                    frozen_origin = refs.origin()
                    mapped_generation = observation['generation']
                    cdp.send('Network.disable')
                    print('SOURCE_TIME_MAPPED', json.dumps({'timescale':refs.timescale,
                          'references':len(refs.references),'media_origin_unix':frozen_origin,
                          'generation':mapped_generation}), flush=True)
                if observation['frame'] and frozen_origin is not None:
                    if observation['generation'] != mapped_generation:
                        network_errors.append('Video reconnected after timestamp mapping; remaining samples are not mapped.')
                        break
                    observation['displayed_frame_unix'] = frozen_origin + observation['frame']['mediaTime']
                    observation['video_age_ms'] = round(observation['utcMs'] - observation['displayed_frame_unix'] * 1000, 1)
                    samples.append({k:v for k,v in observation.items() if k!='greenEvents'})
                if elapsed - last_sample > 0.5:
                    last_sample = elapsed
                    current = status()
                    trigger = current['plc'].get('last_trigger') or {}
                    key = trigger.get('event_key')
                    if key and key != last_key:
                        app_events[key] = trigger
                        last_key = key
                        print('NEW_PLC', json.dumps(trigger), flush=True)
                fresh_green = [e for e in observation['greenEvents'] if e['key'] != baseline_key and e['key'] in app_events]
                if frozen_origin is not None and args.signals and len(fresh_green) >= args.signals:
                    break
                if time.perf_counter() - progress_at > 20:
                    print('PROGRESS', json.dumps({'seconds':round(elapsed,1),'producer_references':len(refs.references),
                          'signals':len(app_events),'green_events':len(fresh_green),
                          'latest_video_age_ms':samples[-1]['video_age_ms'] if samples else None}), flush=True)
                    progress_at = time.perf_counter()
                if network_errors and frozen_origin is None and elapsed > 15:
                    break
            green_events = page.evaluate('window.__syncGreenEvents')
            screenshot = ROOT / 'outputs/diagnostics/plc_video_sync_live.png'
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshot), full_page=True)
        finally:
            browser.close()
    measurements = []
    for event in green_events:
        trigger = app_events.get(event['key'])
        frame = event['frame']
        if trigger is None or frame is None or frozen_origin is None or frame['generation'] != mapped_generation:
            continue
        displayed = frozen_origin + frame['mediaTime']
        if not trigger.get('event_source_timestamp'):
            continue
        plc_utc = datetime.fromisoformat(trigger['event_source_timestamp']).timestamp()
        measurements.append({'event_key':event['key'],'plc_read_utc':trigger['read_utc'],
            'plc_source_timestamp':trigger['event_source_timestamp'],
            'green_utc':datetime.fromtimestamp(event['utcMs']/1000,UTC).isoformat(timespec='milliseconds'),
            'displayed_camera_utc':datetime.fromtimestamp(displayed,UTC).isoformat(timespec='milliseconds'),
            'green_after_plc_source_ms':round(event['utcMs']-plc_utc*1000,1),
            'displayed_frame_before_plc_ms':round((plc_utc-displayed)*1000,1),
            'displayed_frame_age_at_green_ms':round(event['utcMs']-displayed*1000,1),
            'measurement_frame_offset_ms':trigger.get('measurement_frame_offset_ms'),
            'measurement_frame_offset_basis':trigger.get('measurement_frame_offset_basis')})
    ages=[s['video_age_ms'] for s in samples]
    report={'started_utc':started,'finished_utc':datetime.now(UTC).isoformat(),
        'verification':'PLC_EVENTS_OBSERVED' if measurements else 'NO_MATCHED_PLC_EVENTS',
        'browser_graphics':graphics,
        'producer_references':len(refs.references),'timescale':refs.timescale,
        'reference_flags':sorted({r['flags'] for r in refs.references}),
        'video_age_ms_median':statistics.median(ages) if ages else None,
        'video_age_ms_max':max(ages) if ages else None,
        'fresh_plc_events':len(app_events),'matched_green_events':measurements,
        'errors':network_errors,'samples':samples,'references':refs.references,
        'limitations':['Media reference uses camera RTCP/NTP and assumes stable clocks over the observation.',
                       'FFmpeg can use its host clock before the first RTCP sender report; verify camera clock separately.',
                       'This browser session may use software video decoding and does not characterize every operator workstation.',
                       'Camera reference is video source time; exact exposure and physical-cut time are not independently measured.',
                       'This diagnostic freezes one media-clock origin; use validate_live_transports.py for exact per-frame green identity.',
                       'Measurement offsets must be interpreted with their recorded source/receipt basis.']}
    output=args.output or ROOT/'outputs/diagnostics'/('plc_video_sync_'+datetime.now(UTC).strftime('%Y%m%d_%H%M%SZ')+'.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('REPORT',str(output),flush=True)
    print('SUMMARY',json.dumps({k:v for k,v in report.items() if k not in ('samples','references')}),flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
