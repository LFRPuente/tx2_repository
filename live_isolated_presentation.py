"""Keep native preview failures outside the camera and measurement process."""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections import deque

from live_video_timing import SourceVideoHub


class _PreviewInput:
    def __init__(self):
        self.frames = deque(maxlen=90)
        self.changed = threading.Condition()

    def append(self, item):
        with self.changed:
            self.frames.append(item)
            self.changed.notify()

    def wait_after(self, index, stop):
        with self.changed:
            if not stop.is_set() and (not self.frames or self.frames[-1]["index"] <= index):
                self.changed.wait(0.1)
            return [item for item in self.frames if item["index"] > index]


class _PreviewOutput:
    def __init__(self, pipe):
        self.pipe = pipe
        self.pipe_lock = threading.Lock()
        self.lock = threading.Lock()
        self.mime_type = None
        self.header = None

    def has_demand(self):
        return True

    def send(self, message):
        with self.pipe_lock:
            self.pipe.send(message)

    def set_header(self, data):
        self.header = data

    def publish(self, data, sample):
        if self.header is not None:
            self.send(("init", self.mime_type, self.header))
            self.header = None
        self.send(("frame", data, sample))

    def reset(self):
        self.header = self.mime_type = None
        self.send(("reset",))


def _preview_worker(input_pipe, output_pipe, resolution, fps, bitrate):
    import av

    from camera_source_clock import EncodedCameraFrame
    from live_timed_presentation import SourceTimedPresentation

    av.logging.set_level(av.logging.PANIC)
    buffer = _PreviewInput()
    # The parent watchdog distinguishes input starvation from a blocked renderer.
    preview = SourceTimedPresentation(buffer, resolution, fps, bitrate, input_stall_timeout=None)
    output = _PreviewOutput(output_pipe)
    preview.hub = output
    gop = []
    next_stats = 0.0
    preview.start()
    try:
        while True:
            item, bootstrap, extradata, packets = input_pipe.recv()
            if bootstrap:
                gop = []
            for data, pts, dts, time_base, keyframe in packets:
                if keyframe:
                    gop = []
                packet = av.Packet(data)
                packet.pts, packet.dts, packet.time_base = pts, dts, time_base
                packet.is_keyframe = keyframe
                gop.append(packet)
            item["frame"] = EncodedCameraFrame(tuple(gop), extradata, gop[-1].pts)
            buffer.append(item)
            now = time.monotonic()
            if now >= next_stats:
                with preview.lock:
                    state = preview.state.copy()
                    state["decoder_ready"] = bool(preview.last_decoded_at and now - preview.last_decoded_at < 3)
                output.send(("stats", state))
                next_stats = now + 1
    except (EOFError, OSError):
        pass
    finally:
        preview.stop_event.set()


class IsolatedSourceTimedPresentation:
    START_TIMEOUT = 10.0
    FRAME_TIMEOUT = 5.0

    def __init__(self, buffer, resolution, fps, bitrate, *, worker=_preview_worker):
        self.buffer = buffer
        self.params = (resolution, fps, bitrate)
        self.worker = worker
        self.hub = SourceVideoHub()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.state = dict(worker_pid=None, worker_restarts=0, last_worker_failure=None, decoder_ready=False)
        self.thread = threading.Thread(target=self._run, name="preview-supervisor", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(8)
        if self.thread.is_alive():
            raise RuntimeError("Preview supervisor did not stop")

    def snapshot(self):
        with self.lock:
            state = self.state.copy()
        return {
            **state, **self.hub.snapshot(),
            "running": self.thread.is_alive(), "idle": not self.hub.has_demand(),
            "worker_isolated": True, "encoder": "h264_nvenc", "decoder": "nvidia_nvdec_isolated",
            "bitrate_mbps": self.params[2],
        }

    def _send_frames(self, pipe, finished):
        index, epoch = -1, None
        try:
            while not finished.is_set():
                items = self.buffer.wait_after(index, finished)
                if index == -1:
                    items = items[-1:]
                for item in items:
                    if finished.is_set():
                        return
                    key = (item["source_clock_session"], item["source_clock_generation"])
                    bootstrap = index < 0 or item["index"] != index + 1 or key != epoch
                    native = item["frame"]
                    packets = native.packets if bootstrap else native.packets[-1:]
                    pipe.send((
                        {k: v for k, v in item.items() if k != "frame"}, bootstrap, native.extradata,
                        [(bytes(p), p.pts, p.dts, p.time_base, p.is_keyframe) for p in packets],
                    ))
                    index, epoch = item["index"], key
        except (EOFError, OSError):
            finished.set()
        finally:
            pipe.close()

    def _receive_frames(self, pipe, finished, progress):
        try:
            while not finished.is_set():
                kind, *parts = pipe.recv()
                if finished.is_set():
                    break
                if kind == "init":
                    with self.hub.lock:
                        self.hub.mime_type, self.hub.header = parts
                elif kind == "frame":
                    self.hub.publish(*parts)
                    progress[0] = time.monotonic()
                elif kind == "reset":
                    self.hub.reset()
                elif kind == "stats":
                    with self.lock:
                        self.state.update(parts[0])
        except (EOFError, OSError, ValueError):
            finished.set()
        finally:
            pipe.close()

    def _fresh_source_available(self):
        item = self.buffer.latest()
        return bool(
            item and item.get("source_clock") == "camera_rtcp_sender_report"
            and time.perf_counter() - item["monotonic"] < 1
            and -0.05 <= time.time() - item["source_unix"] <= 1
        )

    def _run_worker(self):
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        response, result = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=self.worker, args=(reader, result, *self.params),
                           name="TX2 Live Preview", daemon=True)
        finished = threading.Event()
        progress = [None]
        sender = threading.Thread(target=self._send_frames, args=(writer, finished), daemon=True)
        receiver = threading.Thread(target=self._receive_frames, args=(response, finished, progress), daemon=True)
        try:
            proc.start()
            reader.close()
            result.close()
            with self.lock:
                self.state.update(worker_pid=proc.pid, decoder_ready=False)
            sender.start()
            receiver.start()
            started = time.monotonic()
            last_source_wait = started
            while not self.stop_event.is_set() and self.hub.has_demand():
                if finished.is_set() or not proc.is_alive():
                    return "Preview process exited"
                now = time.monotonic()
                if not self._fresh_source_available():
                    last_source_wait = now
                last = progress[0]
                budget = self.START_TIMEOUT if last is None else self.FRAME_TIMEOUT
                if now - max(last or started, last_source_wait) >= budget:
                    return "Preview process stopped publishing frames"
                self.stop_event.wait(0.1)
            return None
        except (EOFError, OSError, ValueError, RuntimeError) as exc:
            return f"Preview IPC failed ({type(exc).__name__})"
        finally:
            finished.set()
            if proc.pid is not None:
                proc.join(0.2)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(3)
                if proc.is_alive():
                    raise RuntimeError("Preview process could not be stopped")
            for thread in (sender, receiver):
                if thread.ident is not None:
                    thread.join(1)
            for pipe in (reader, writer, response, result):
                pipe.close()
            proc.close()
            self.hub.reset()
            with self.lock:
                self.state.update(worker_pid=None, decoder_ready=False)

    def _run(self):
        while not self.stop_event.is_set():
            if not self.hub.has_demand():
                self.stop_event.wait(0.1)
                continue
            failure = self._run_worker()
            if failure:
                with self.lock:
                    self.state["worker_restarts"] += 1
                    self.state["last_worker_failure"] = {"reason": failure, "unix": time.time()}
                self.stop_event.wait(0.5)
