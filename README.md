# TX2 Computer Vision

Tools and MVP applications for TX2 piece-front measurement from video.

The full implementation runbook for moving the calibration tool, red exclusion
zones, individual-piece measurement, SQLite persistence, and operator
corrections into the real-time MVP is:

[`LIVE_MVP_INTEGRATION_README.md`](LIVE_MVP_INTEGRATION_README.md)

The current deployment decision is Windows + IIS, with SQLite during the
initial internal rollout and a future migration to an external Microsoft SQL
Server. This supersedes the older PostgreSQL deployment target. See:

[`docs/WINDOWS_IIS_DEPLOYMENT_PLAN.md`](docs/WINDOWS_IIS_DEPLOYMENT_PLAN.md)

The production backend is served by Waitress on loopback. The internal URL
reserved for the IIS publication is
`https://tx2-measurement.barnstxprod.local`; corporate DNS, an internal-CA
certificate, IIS/ARR, and the Windows service account must be supplied by IT
before that hostname is reachable from VPN clients.

## Main Pieces

- `homography_web_app.py`: Flask tool for homography, YOLO annotation, measurement calibration, Sobel front detection, and frame review.
- `live_mvp_app.py`: Live MVP backend with AXIS video, PLC-triggered snapshots, measurement processing, APIs, and event history. The 8-second clip path remains available but is currently disabled.
- `torch_cuda_geometry.py`: PyTorch CUDA homography backend with validated OpenCV fallback and an optional CUDA Sobel path.
- `templates/`: Flask HTML views for Live, History, homography, ROI selection, and annotation.
- `static/css/` and `static/js/`: presentation and browser behavior for every Flask app, kept outside the Python backends.
- `mvp_react_app/`: React/Vite MVP showing the simplified measurement view with the real video overlay and a diagram.
- `yolo_roi_sobel_projection.py`: YOLO ROI plus Sobel Y projection analysis.
- `tools/plc_timestamp_probe.ipynb`: notebook to probe PLC/OPC UA timestamp tags from the VPN.
- `tools/plc_vision_plain_test.py`: notebook-free PLC/OPC UA smoke test for `MeasureLength` and `VisionWD`.
- `tools/plc_cut_sync_monitor.py`: synchronizes reads to `VisionWD` changes and logs `MeasureLength` edges for cut/measure timing.
- `tools/axis_camera_viewer.py`: opens the live AXIS camera stream through RTSP.
- `tools/axis_live_processor.py`: runs the live AXIS stream through the same homography, YOLO, Sobel, and measurement pipeline used by the app.
- `tools/plc_triggered_video_recorder.py`: records AXIS RTSP clips when the PLC cut/measure tag changes.
- `dataset/` and `dataset_yolo11/`: legacy package-front YOLO datasets.
- `dataset_pieces/`: source annotations with one box per measurable piece.
- `training_videos/`: curated native-resolution AXIS clips stored with Git LFS.
- `prepare_yolo_dataset.py`: creates the piece train/validation split.
- `train_yolo11_pieces.py`: trains the individual-piece YOLO11 detector.
- `runs/detect/runs_tx2/yolo11n_pieces_v3/weights/best.pt`: current individual-piece model.
- `runs/detect/runs_tx2/yolo11n_tubos_v1/weights/best.pt`: legacy fallback model.

Generated videos, local caches, `node_modules`, previews, and redundant checkpoints are intentionally ignored.
Only reviewed raw clips under `training_videos/` are versioned.

## Individual Piece Detection

The target pipeline detects and measures every visible piece independently:

1. YOLO returns one box per piece.
2. Boxes are ordered from left to right and assigned `piece_id`.
3. Sobel Y runs only in the lower front band of each box.
4. Each detected front is forced to be horizontal and limited to that piece.
5. Each piece is measured independently against the shared reference line.

YOLO predictions pass through geometric rules learned from the saved annotations:

- Strongly overlapping boxes are treated as duplicate detections; the highest-confidence box is kept.
- Severe width or height outliers are removed using the median piece profile.
- A large internal gap is considered a missing piece only when normal spacing exists on both sides (`1, 2 -- gap -- 3, 4`).
- A box inferred from a gap is accepted automatically only when Sobel confirms a valid horizontal front inside it.

The previous package annotations are not compatible with this detector and must
not be mixed into `dataset_pieces/`. In the annotation view, draw one box around
each visible piece whose front edge can be measured. Include the full visible
piece down to its lower front edge. Do not draw one box around the whole bundle.
Frames with no measurable pieces remain valid negative examples.

Use **Run model** in the annotation view to test the current checkpoint. Model
boxes appear as a separate dashed overlay and never replace saved annotations.
The side panel reports detections, matches, and annotated pieces missed by the
model.

Legacy frames can be exposed as pending annotation candidates by launching the
app with `--legacy-candidates-dir dataset`. Their old package boxes are never
loaded. Do not enable those candidates while annotating a different source
video, because frame indexes would refer to unrelated images.

Run the annotation app and save the new labels under `dataset_pieces/`:

```powershell
.\run_homography_web_app.ps1
```

After annotating a representative set of frames:

```powershell
python prepare_yolo_dataset.py
python train_yolo11_pieces.py
```

Curated RAW clips can be downloaded on a training computer with:

```powershell
git lfs install
git lfs pull --include="training_videos/**"
```

See [`training_videos/README.md`](training_videos/README.md) for clip hashes,
capture metadata, and commands for opening a clip in the annotation tool.

The v3 training command starts from the v2 individual-piece checkpoint when
available and never overwrites previous versions. Only reviewed annotations
are included. The default command uses `imgsz=1280`; the current v3 checkpoint
was trained explicitly at `imgsz=960` on CUDA.

The trained weights are written to:

```text
runs/detect/runs_tx2/yolo11n_pieces_v3/weights/best.pt
```

Current `v3` checkpoint (2026-07-29):

- Source snapshot: 89 frames, 632 piece boxes, and 6 negative frames.
- The snapshot includes 21 new 4K frames with 189 manually reviewed boxes.
- Temporal-group split: 71 train / 18 validation, with no source-frame pairs
  closer than 90 frames divided across the two splits.
- Base checkpoint: `yolo11n_pieces_v2/weights/best.pt`.
- Best epoch: 47 (early stopping completed at epoch 77).
- Independent `best.pt` validation: precision `0.940`, recall `1.000`,
  mAP50 `0.988`, and mAP50-95 `0.737`.
- Held-out 4K slice at confidence `0.25`: 63/63 boxes found, one false
  positive, precision `0.984`, recall `1.000`, and mean matched IoU `0.895`.
- `best.pt` SHA-256:
  `4B2F6B6292DED79BDA00043BFA6BE9DE1091513FCB342E4485903BD87EC3BCB2`.

Both MVP launchers select that model automatically when it exists. The
individual checkpoint is present in the current repository. A launcher only
falls back to `v2`, then `v1`, and finally the legacy package model if newer
checkpoints are missing.

Vision API responses now include:

- `pieces`: ordered piece boxes, Sobel result, measurement, confidence, and validity.
- `measurement_summary`: detected/valid counts plus minimum, maximum, and average measurements.

The singular `sobel` and `measurement` fields remain temporarily available for
older clients and refer to the first valid piece.

In either supported database backend, one PLC measurement event owns zero or
more piece measurement rows. `measurement_event.detected_piece_count` stores
the detected quantity and `valid_piece_count` stores the validated quantity.
Automatic and operator-entered values remain separate for every piece.

## Python Setup

The source-timed camera capture requires Python 3.12 or newer and PyAV 19.

```powershell
py -m pip install -r requirements.txt
```

## Run The Full Local Tool

```powershell
.\run_homography_web_app.ps1
```

The calibration and annotation launcher reads temporary raw clips produced by
the Live MVP:

```text
outputs/live_plc_clips/<YYYY-MM-DD>/*_raw.mp4
```

It searches recursively, ignores processed MP4s when raw clips exist, skips a
new RAW clip while its MP4 container is still being finalized, and loads only
complete clips matching the resolution and nominal rounded FPS of the newest
complete recording. Small container-reported FPS variations are grouped
together without mixing older Full HD material with the new `2880x2160`
source. The backend exposes the selected files as one continuous timeline
while retaining the source video name, source frame index, and source
timestamp in each annotation.

If the Live folder contains only incomplete RAW files, the launcher falls back
to the reviewed clips in `training_videos/` instead of failing at startup.

When the camera resolution, zoom, or position changes, recreate and validate
these files from a native `2880x2160` raw clip before accepting measurements:

```text
outputs/homography_selection.json
outputs/table_measurement_calibration.json
```

The annotation history creates evenly spaced pending candidates for each
selected raw clip. A candidate is excluded from the training dataset until it
is reviewed and saved. Save frames without boxes as negative examples; draw
one tight box per visible piece on positive frames.

### Spatial scale map

The Measurements view builds a local conversion map from known physical
references without warping the rectified image:

1. Add vertical known-length segments near the left, center, and right sides of
   the working ROI. Add references at multiple heights only when scale also
   changes from top to bottom.
2. Add horizontal references when the X or free manual ruler must be accurate.
3. Click `Guardar y crear mapa`.
4. Inspect the colored overlay, the Y scale range, and the calibrated coverage.
5. Validate the resulting piece measurements in Player.

Each nearly vertical segment contributes to `scaleY(x,y)` and each nearly
horizontal segment contributes to `scaleX(x,y)`. Two or more references along
one direction use clamped linear interpolation. References distributed in both
image dimensions use inverse-distance interpolation. Diagonal references are
ignored because they do not identify an individual axis reliably.

Piece measurements integrate `scaleY` from the saved horizontal reference to
the Sobel front. The X, Y, and free manual rulers integrate the corresponding
local axis scales along their complete paths. Measurements outside calibrated
coverage are explicitly marked as extrapolated and use the nearest boundary
scale.

The map is stored as `scale_map` in
`outputs/table_measurement_calibration.json`. Homography, rectified images,
YOLO boxes, exclusion zones, and training images remain unchanged, so updating
the map does not require retraining YOLO.

Then open:

```text
http://127.0.0.1:5050
```

## Run The React MVP

```powershell
.\run_mvp_react_app.ps1
```

Then open:

```text
http://127.0.0.1:5173
```

## Run The Live MVP

Configure the AXIS credentials in the terminal that will launch the app. The
current internal rollout uses the local SQLite database
`outputs/tx2_live_mvp.sqlite3`:

```powershell
$env:AXIS_USER="your-user"
$env:AXIS_PASSWORD="your-password"
.\run_live_mvp_app.ps1
```

On GPU hosts, create `.venv-gpu` with a CUDA-enabled PyTorch build. The
launcher prefers `.venv-gpu\Scripts\python.exe` automatically and resolves
`-Device auto` to `cuda:0` when CUDA is available:

```powershell
.\run_live_mvp_app.ps1 -Device auto
```

The deployed L40S host can run the v3 detector through TensorRT. Install the
optional export/runtime dependencies and build the hardware-specific dynamic
FP16 engine once:

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-tensorrt.txt
.\.venv-gpu\Scripts\python.exe tools\export_tensorrt_model.py --force
```

`run_live_mvp_app.ps1` selects `best.engine` before `best.pt`. The engine keeps
dynamic spatial dimensions so the rectangular YOLO input is identical to the
PyTorch path. If the engine is absent or cannot load on the installed GPU, the
Live automatically falls back to the matching checkpoint. TensorRT engines
are generated locally because they depend on the GPU, TensorRT, CUDA, and
driver versions; they are not committed to Git.

Use the single-process Waitress launcher for the IIS backend:

```powershell
.\run_live_mvp_production.ps1 -Device auto
```

It binds to `127.0.0.1:8767` by default. Verify it locally with
`http://127.0.0.1:8767/api/health`. The versioned IIS reverse-proxy
configuration is under `deployment/`.

For the temporary direct-IP deployment on the current VPN host, set the
machine-specific address outside the repository and restart production:

```powershell
[Environment]::SetEnvironmentVariable(
    "TX2_LISTEN_ADDRESS", "10.14.6.84", "User"
)
.\run_live_mvp_production.ps1 -Device auto
```

The Live MVP is then served at `http://10.14.6.84:8767`. An administrator must
allow inbound TCP `8767` on the Domain firewall profile, restricted to the
approved VPN address range. This direct mode does not provide IIS Windows
Authentication or TLS, so it is intended only for the internal pilot. Remove
`TX2_LISTEN_ADDRESS` to return to the loopback-only IIS backend.

The selected device, GPU name, inference backend and active model are exposed
under `processor` in `/api/live/status`. The same payload reports whether the
PyTorch fallback was activated and why. Use `-Device cpu` only for an explicit
CPU fallback.

### Current PLC capture mode

The deployed launcher currently passes `--snapshot-only`. At every rising PLC
signal, the app selects the closest camera frame at or immediately before the
signal, runs homography, YOLO, geometric rules, Sobel, and per-piece
measurement once, then stores:

- one JPEG evidence image with the green measurement perimeter;
- one JSON sidecar with the PLC timing and complete automatic result;
- the event, canonical snapshot, and per-piece measurements in SQLite.

It does not open an MP4 writer, create a processed clip, or create a RAW clip.
An event with no detected pieces is still discarded and does not enter
History. Retention keeps the 1,000 newest saved events. The launcher accepts
`-MaxEvents` to override this limit; Python exposes the same setting as
`--max-clips`, including for snapshot-only events. To restore
the existing 8-second clip implementation later, remove `--snapshot-only` from
`run_live_mvp_app.ps1` and restore `--save-raw-clips` only if RAW collection is
needed again.

Import existing clip sidecars before the first SQLite launch:

```powershell
python tools\import_live_sidecars_to_sqlite.py `
  --output-dir .\outputs `
  --model .\runs\detect\runs_tx2\yolo11n_pieces_v3\weights\best.pt
```

The import is idempotent. The background reconciler also registers legacy
sidecars that have not yet been associated with the selected backend.

Do not configure `TX2_POSTGRES_DSN` for the agreed Windows deployment. The
legacy PostgreSQL repository remains in the codebase for compatibility and
tests, but the next database target is an external Microsoft SQL Server.

Then open:

```text
http://127.0.0.1:8767
```

The Live MVP provides a light interface with the live camera view and
measurement diagram. It requests the AXIS stream at its configured
`2880x2160` resolution. The browser receives a separate 30 FPS fragmented MP4
whose H.264 packets are copied without decoding or re-encoding. Edge consumes
the fragments through Media Source Extensions. Browser GPU decoding requires a
Windows graphics adapter; CUDA availability in the backend does not establish
that the browser can use the L40S.
The camera reader requests the same fixed 30 FPS profile, then NVDEC selects 10
FPS for the PLC inference buffer. The browser stream therefore does not double
YOLO/Sobel work or JPEG encoding. Batched fragment appends, playback-rate
catch-up, an 8-second playback watchdog, and status hysteresis keep the operator
view close to real time without leaving a stalled player on screen. Each browser
session sends a heartbeat; abandoned FFmpeg camera connections are replaced or
closed after 12 seconds so an old tab cannot exhaust the camera streams.
The player catches up gradually at up to `1.25x` instead of seeking over visible
frames, and trims media older than 15 seconds to bound long-running sessions.
The 30 FPS presentation path remains independent of the 10 FPS PLC measurement
and recording path.
The H.264 copy path disables RTSP demux buffering and exports standard MP4
producer-reference (`prft`) timestamps. FFmpeg uses the camera's RTCP/NTP time
when available and can fall back to its own clock before the first sender
report. This metadata supports timing diagnostics without re-encoding video.
The one-second health poll also uses a compact processor summary instead of
resending piece and Sobel evidence already supplied by the analysis endpoint.
YOLO runs through TensorRT on the L40S and processed clips are written through
an asynchronous NVIDIA NVENC queue. Geometry mode defaults to `auto`, which
runs homography and the small per-piece Sobel ROIs through OpenCV CPU. On the
deployed L40S system this path is faster than transferring full-resolution
frames through PyTorch CUDA. Use `--geometry-device cuda` only to benchmark the
experimental CUDA homography and Sobel path. `/api/live/status`
reports `homography_backend`, `sobel_backend`, and `geometry_backend_error`.
Any CUDA geometry failure switches the processor to OpenCV without dropping
the PLC event.
Live inference uses
the individual-piece model at an initial confidence of `0.10`, applies the same
geometric rules as the offline tool, filters boxes against configured exclusion
zones before Sobel, and retains the full `box_rules` diagnostics. Measurements
are shown in compact sixteenth-inch format such as `40' 9 1/16"`.

### Live performance baseline

Benchmark from 2026-08-24 using a retained `2880x2160` clip, YOLO v3 at
`imgsz=960`, and the installed NVIDIA L40S:

| Path | Before | Current |
|---|---:|---:|
| Vision frame, median | 110.32 ms | 68.88 ms |
| Vision frame, p95 | 137.26 ms | 89.40 ms |
| Analysis + video submission, median | sequential | 69.08 ms |
| Processing throughput | below 10 FPS | 13.28 FPS |
| End-to-end throughput including MP4 flush | below 10 FPS | 11.12 FPS |

The previous path encoded a full JPEG for every processed frame and wrote H.264
synchronously. The current path creates JPEG evidence only for the canonical
PLC measurement frame, gives that frame priority over queued clip work, caches
frame metadata for overlapping clips, and overlaps NVENC with the next frame's
analysis. Cached overlays are rebuilt outside the YOLO lock, the cache covers
up to 32 seconds at 10 FPS, and the NVENC input queue is deliberately bounded
to one frame per writer to limit memory during overlapping events. Startup
warms YOLO with the deployed rectified geometry before PLC monitoring begins,
so the first production signal does not pay the model initialization cost. The
camera decoder runs above the clip encoders in Windows scheduling priority and
fills each retained frame directly instead of copying an intermediate 18.7 MB
buffer. On the deployed two-vCPU host this reduced the Python process sample
from 25.9% to 18.0% of total CPU.
Clip NVENC uses its low-latency `p1/ll` preset. Snapshot-only production leaves
that clip encoder disabled, and the browser stream copies camera H.264 directly.
`/api/live/status` exposes the selected encoder, cache hit/miss counts, and the
latest per-stage durations.

CUDA geometry validation on 2026-08-31 compared the saved 2880x2160 PLC frame
against OpenCV. The rectified image differed by at most one 8-bit color level;
the detected front and calibrated measurement matched exactly (`0 px` and
`0 in` difference). Full PyTorch CUDA Sobel was not selected for production:
real events spent 287-722 ms synchronizing small ROIs after TensorRT, while the
same OpenCV Sobel stage normally used 3-8 ms. The deployed default uses OpenCV
CPU for homography and Sobel because the full-resolution PyTorch transfers also
increased homography latency. TensorRT inference and NVDEC remain on the L40S.
NVDEC still downloads BGR frames to host memory for the PLC ring buffer, so
this is not a zero-CPU pipeline. Keeping decoded surfaces entirely on the GPU
requires a CUDA-native decoder/buffer integration rather than the current
FFmpeg raw-video pipe.

TensorRT validation on 2026-08-27 used eight current `2880x2160` camera frames
after the saved homography. The dynamic FP16 engine matched the PyTorch count
on 8/8 frames, with mean matched-box IoU `0.99188`. Mean YOLO inference time
fell from `37.19 ms` to `2.12 ms`; median full `predict()` wall time was
`14.45 ms` for PyTorch and `5.59 ms` for TensorRT. A static square engine was
explicitly rejected because it changed the detector geometry and results.

It connects to the PLC through OPC UA and creates one measurement snapshot when
`MeasureLength` changes from `False` to `True`. If YOLO does not detect a piece
in that frame, no JPEG, sidecar, or database event is retained. The AXIS
P1388-LE stream profile was changed to 30 FPS and validated on 2026-08-27 at
`2880x2160`: an isolated five-second RTSP probe received 138 frames (27.6
effective FPS).

The automatic per-piece measurements for a retained event come from the camera
frame immediately preceding the PLC signal. The recorder freezes that frame
while accepting the PLC edge, before starting the asynchronous YOLO task, so a
busy inference queue cannot replace it with a different frame. The same frame
is embedded in the saved evidence JPEG with a green perimeter. The Live UI does
not replace the continuous video with that JPEG. It marks the uninterrupted
video with a green perimeter as soon as the browser receives a new PLC event,
then updates the diagram as soon as a new measurement result is available.
The deployed launcher uses `--measurement-delay-seconds 0` and
`--pre-trigger-seconds 0`. There is no additional presentation delay based on
the browser's media buffer. The green perimeter indicates event receipt; it
does not establish synchronization with the camera exposure time. The saved
frame is selected by its application receive timestamp, so decoder or transport
buffering can still cause a discrepancy with the physical cut. The video is
never paused, replaced, or seeked for a PLC event.

`/api/live/frame?metadata=1` exposes `preview_frame_utc` and
`preview_frame_age_ms`. The PLC payload exposes `delivery_latency_ms`, while
each completed result includes `plc_event_key`, `plc_delivery_latency_ms`, and
`measurement_frame_offset_ms`. These fields distinguish OPC delivery, camera
alignment, processing time, and browser presentation when diagnosing timing.

The database reconciler also verifies retained sidecar event IDs against the
active database. A sidecar marked as synced is imported again if its database
row is missing, keeping History aligned with the retained events.

The deployed `outputs/table_measurement_calibration.json` currently contains no
`exclusion_zones`. The filtering and overlay support are active in code, but
remain inert until zones are saved from the calibration tool. Do not restore
coordinates from an older calibration without validating them against the
deployed homography.

Open the saved clip history at:

```text
http://127.0.0.1:8767/history
```

Each new history entry contains PLC event metadata, the per-piece measurements,
and only the canonical PLC-signal evidence image with a green perimeter. New
snapshot-only events have no video player or `Raw clip` action. Historical MP4
events remain readable. The app retains the 1,000 most recent events and removes
their sidecar and evidence assets automatically when they expire. History loads
100 entries at a time; select `Load older events` to browse the rest. Pagination
uses the event ID and creation timestamp together so identical timestamps and
new incoming events do not skip or repeat entries. Existing events deleted by
the previous retention policy are not restored by increasing the limit.

A live input check on 2026-11-30 compared an independent 50 ms OPC UA
subscription with the application's event reads. All three new `MeasureLength`
rising edges matched once each, with absolute reader differences below 42 ms
and good OPC status. Their selected camera frames were received 73-327 ms before
the app read the signal. The camera reader also experienced a restart after
3.5 seconds without a frame. Correct OPC event reception does not prove camera
exposure or physical-cut synchronization; transport and decoding still need
separate observation.

### PLC and video synchronization diagnostics

The browser's buffered duration alone does not measure camera-to-display age.
`tools/validate_plc_video_sync.py` reads MP4 producer references, observes actual
presented frames through `requestVideoFrameCallback`, and records the visible
frame at each green PLC indicator. It also reports browser GPU capabilities.
Playwright and an installed Microsoft Edge browser are needed in the diagnostic
environment; the production runtime does not import Playwright.

```powershell
python tools\validate_plc_video_sync.py --url http://10.14.6.84:8767 --seconds 180 --signals 3
```

Reports and screenshots are written under `outputs/diagnostics/`. A report with
no new matched PLC events does not establish synchronization. Producer time is
not an independent measurement of sensor exposure or the physical cutting
instant. The saved measurement frame currently carries application receive time.

A 2026-11-30 local browser test observed a green indicator 108 ms after the app
read a new PLC signal while the displayed camera frame was 2.4 seconds older
than the signal. The test browser used Microsoft Basic Render Driver with
software video decoding on a two-logical-processor RDP host. The L40S was in TCC
mode. Faster RTSP copy settings reduced median packet age in a separate probe
from 318 ms to 245 ms, but did not resolve browser presentation latency. Tested
aggressive seeking and smaller append batches did not help that software
renderer and were removed. Zero-delay synchronization is not verified.

Snapshot-only RTSP capture now uses PyAV/NVDEC with packet producer references
from camera RTCP sender reports. Compressed H264 access units and their GOP
references are retained until a PLC event. NVDEC decodes those references on
demand and only the selected frame is downloaded for measurement. A private CUDA context
(`primary_ctx=0`) avoids conflicting with the active TensorRT primary context.
The recorder waits for the camera source timeline to cross the PLC OPC sample
timestamp, then selects the last frame at or before that timestamp. Receipt time
is no longer used as a substitute for camera source time in this mode.

The default source-time tolerance is 100 ms, with a maximum 3-second wait for
delivery, not a 3-second measurement offset. Missing timestamps, bad/stale OPC
samples, clock discontinuities, timeouts and gaps outside tolerance produce a
`synchronization_rejected` History event with no image or piece measurements.
The sidecar `measurement_sync` records the camera UTC, OPC sample UTC, receive
UTC, measured offset and tolerance. History displays this evidence; existing
records without it remain `Not verified`. No old event or calibration is rewritten.
`source_time_matched` bounds timestamps, not sensor exposure against the physical
cut: `physical_cut_verified` remains false until an independent line test is done.
There is no claim of zero physical latency or zero clock uncertainty.

The optional shared WebRTC relay preserves camera absolute timestamps and
forwards H264 without per-viewer YOLO, decoding or re-encoding. Python owns relay
lifecycle and proxies WHEP signaling on the existing app port. Install the pinned,
checksum-verified relay with `python tools/install_live_gateway.py`; enable it
with `--live-webrtc`. Compare `/?transport=webrtc` against `/?transport=mp4` with
`python tools/validate_live_transports.py --transport webrtc --seconds 60`.
The normal Live remains MP4 until the experimental path is verified faster.
When capture and Live use the same camera URL, both share the relay's single
upstream connection. No idle frame decoding or vision inference is required.
WebRTC uses port 8189 UDP/TCP in addition to HTTP signaling; remote intranet/VPN
access to that media port still requires firewall approval/testing. Its signaling
and RTSP listeners bind only to localhost. Camera credentials are passed in the
relay environment, not written into the configuration or browser responses.
See [MediaMTX absolute timestamps](https://mediamtx.org/docs/features/absolute-timestamps).

The WebRTC green perimeter follows the displayed frame's source clock, not the
arrival time of the JSON PLC notification. Without a usable video source clock,
the perimeter is not presented as synchronized. The PLC text still reports the
actual event immediately. The video is never replaced with the History image.
Use `tools/restart_live_mvp.ps1` for maintenance: it also stops verified app-owned
Python/relay descendants that Task Scheduler can leave alive after stopping the
PowerShell launcher. Database backups and configuration hashes are retained
under `outputs/diagnostics/source_sync_backup_*`.

On 2026-11-30, three real-camera/TensorRT diagnostics with simulated targets
matched source times by -19.333, -29.900 and -6.226 ms. Frame spacing was about
33.333 ms, with a maximum observed gap near 50 ms. These tests did not write to
the PLC or the production History. They are not a validation of physical cuts;
the operator confirmed the line was stopped. In the initial RDP browser tests,
WebRTC was slower than MP4 and exposed neither `captureTime` nor
`estimatedPlayoutTimestamp`; source-timed green marking is unavailable in that
browser configuration. Do not claim it is fixed from transport negotiation alone.
The same three-target diagnostic through the deployed local RTSP relay matched
by -14.339, -32.150 and -3.571 ms, including hardware decoding, model inference
and image saving in an isolated temporary History. The default MP4 presentation
also leaves the perimeter unmarked because it does not expose a verified source
clock to the player. The receipt-time PLC text remains active; this is a known
presentation limitation, not a claim that the video and PLC are synchronized.

The read-only Windows check is:

```powershell
.\tools\configure_live_browser_gpu.ps1
```

Applying WDDM and the RDP hardware-adapter policy requires an administrator and
an approved maintenance window. NVIDIA's driver-mode command can restart the
driver and interrupt CUDA workloads; the script never restarts Windows itself.
It creates a JSON backup and supports `-RestoreFrom` for the previous settings.
After administrator approval, the maintenance commands are:

```powershell
.\tools\configure_live_browser_gpu.ps1 -Apply -MaintenanceWindow
# After the required Windows/RDP restart, verify edge://gpu and repeat real cuts.
# To restore during maintenance:
.\tools\configure_live_browser_gpu.ps1 -Apply -MaintenanceWindow -RestoreFrom <backup.json>
```

The required settings and restrictions are described by
[NVIDIA driver-model documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
and Microsoft's
[RDP hardware-adapter policy](https://learn.microsoft.com/en-us/windows/client-management/mdm/policy-csp-admx-terminalserver#ts-dx-use-full-hwgpu).
An administrator-approved maintenance attempt on 2026-11-30 returned
`Unable to set driver model ... Not Supported` on this Pass-Through GPU. NVIDIA
returned exit status zero, but both current and pending modes remained `TCC`.
The maintenance tool now verifies the pending model before changing RDP policy;
exit status alone is not treated as success. No Windows restart was issued for
the rejected mode change. Per-attempt logs, original policy backups and restore
results are under `outputs/diagnostics/gpu_maintenance*` and
`outputs/diagnostics/browser_gpu_before*`.
This driver/VM configuration needs infrastructure review for a supported Windows
graphics path; administrator elevation alone did not make WDDM available.
TensorRT/NVDEC and browser hardware decoding must both be checked again after
any supported driver or GPU-assignment change.

The selected database is the History system of record. Each PLC signal creates an
idempotent event, snapshots the active model/homography/calibration hashes,
stores all processing snapshots, selects one canonical snapshot, and persists
the per-piece automatic measurements from the PLC-signal snapshot.
Operator corrections preserve the
automatic value and create immutable audit revisions with optimistic
concurrency checks. The SQLite schema keeps the event, piece, asset and revision
boundaries needed for a later SQL Server adapter without changing the Live or
History API.

The live frame buffer is capped to avoid retaining several gigabytes of images.
In the current snapshot-only mode, a PLC event consumes one buffered frame and
does not start an encoder. If another signal arrives, it creates another short,
independent snapshot task.

Live MVP data is stored directly under:

```text
outputs/live_plc_clips/<date>/
```

JPEG assets remain on disk for new events; SQLite stores event, snapshot, piece, asset
and audit metadata. Sidecars record `db_sync_backend` so the
reconciler can idempotently register legacy clips and move between backends.
If the configured database is temporarily unavailable after startup, the JPEG
and sidecar are kept with `db_sync_status: pending` and a background reconciler
retries them. For an explicit camera/PLC simulation only:

```powershell
.\run_live_mvp_app.ps1 -DatabaseDisabled
```

The Live and History pages visibly report simulation mode and operator
corrections are disabled.

## Database And Deployment Direction

SQLite is the active backend for the initial internal rollout. PostgreSQL is no
longer the agreed production destination; its repository and migration tools
remain available only as legacy code. The planned production path is Windows,
IIS as the internal HTTPS reverse proxy, one application process, and a future
external Microsoft SQL Server. Keep MP4/JPEG assets on disk and migrate only
event, piece, measurement, asset-path and audit metadata.

## Next Steps On The TX2 Server

Run the following preparation commands from the repository root:

```powershell
git pull
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Activate the latest YOLO checkpoint

A GitHub push does not update the running TX2 server by itself. `git pull`
downloads the checkpoint and launcher changes, but the existing Python process
keeps its previously loaded YOLO weights in memory until the MVP is restarted.

After pulling, verify that the expected `v3` checkpoint exists and matches the
trained artifact:

```powershell
$modelPath = "runs\detect\runs_tx2\yolo11n_pieces_v3\weights\best.pt"
$expectedHash = "4B2F6B6292DED79BDA00043BFA6BE9DE1091513FCB342E4485903BD87EC3BCB2"

if (-not (Test-Path -LiteralPath $modelPath)) {
    throw "Missing YOLO checkpoint: $modelPath"
}

$actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $modelPath).Hash
if ($actualHash -ne $expectedHash) {
    throw "Unexpected YOLO checkpoint hash: $actualHash"
}

Write-Host "YOLO v3 checkpoint verified: $actualHash"
```

Stop the currently running MVP with `Ctrl+C`, or stop the Windows service or
scheduled task that owns it, and then start it again:

```powershell
.\run_live_mvp_app.ps1
```

At startup, confirm that the console reports
`yolo11n_pieces_v3\weights\best.pt` and the SHA-256 shown above. Both launchers
prioritize `v3`; they fall back to `v2`, then `v1`, and finally the legacy
package model.

Before the live test, confirm that these calibration and model files are the
ones intended for the production camera:

```text
outputs/homography_selection.json
outputs/roi_selection.json
outputs/table_measurement_calibration.json
runs/detect/runs_tx2/yolo11n_pieces_v3/weights/best.pt
```

Use this checklist for the on-machine validation:

- [ ] Set `AXIS_USER` and `AXIS_PASSWORD`, then run `run_live_mvp_app.ps1`.
- [ ] Confirm `outputs\tx2_live_mvp.sqlite3` is writable by the Windows account running the MVP.
- [ ] Confirm `/api/live/status` reports snapshot-only mode, CUDA YOLO and a healthy SQLite backend.
- [ ] Back up SQLite with the service stopped or through the SQLite backup API; include retained JPEG assets.
- [ ] Open `http://127.0.0.1:8767` and confirm the original camera image remains at its native resolution.
- [ ] Confirm YOLO detects each piece independently in the rectified image and Sobel Y runs only inside each piece ROI.
- [ ] Confirm boxes with more than 20% overlap in a saved red zone are discarded before Sobel.
- [ ] Confirm every detected piece front is horizontal and remains associated with its own piece.
- [ ] Confirm the reference distance is correct and total lengths use the compact `40' 9 1/16"` format.
- [ ] Confirm OPC UA connects to `opc.tcp://10.14.6.48:49320` and `VisionWD` keeps changing.
- [ ] Trigger a `MeasureLength` rising edge and verify that exactly one JPEG event appears in `/history` with no video player.
- [ ] Trigger two nearby events and verify that neither event is lost.
- [ ] Confirm each trigger/result pair shares the same `event_key` and that `delivery_latency_ms` remains well below the visible browser delay.
- [ ] Verify each sidecar JSON contains the PLC source timestamp, watchdog value, selected frame timestamp, and one canonical processing snapshot.
- [ ] Verify no new processed or RAW MP4 is created while `--snapshot-only` is active.
- [ ] Verify SQLite stores one event with zero or more per-piece automatic measurements.
- [ ] Verify History can save and clear an operator measurement without changing the automatic value.
- [ ] Verify every operator change creates an immutable audit revision.
- [ ] Confirm the reconciler restores a retained sidecar event missing from SQLite.
- [ ] Leave the app running for at least 30 minutes and confirm the frame buffer stays capped and process memory does not grow continuously.

After the live validation, decide the production host binding, Windows service
or scheduled-task setup, log retention, clip retention, and final storage path.
The current PLC tag `MeasureLength` is used as a Boolean trigger; locating a
separate numeric PLC length tag remains necessary if the calculated measurement
must also be compared with or written back to the PLC.

## AXIS Live Camera

The AXIS cameras at `10.14.115.74` and `10.14.115.75` expose the standard
RTSP endpoint, but require Digest authentication.

Open a raw live view:

```powershell
$env:AXIS_USER="user"
$env:AXIS_PASSWORD="password"
python tools\axis_camera_viewer.py --ip 10.14.115.74
```

Run the live stream through the TX2 processing pipeline:

```powershell
$env:AXIS_USER="user"
$env:AXIS_PASSWORD="password"
python tools\axis_live_processor.py --ip 10.14.115.74 --output-dir outputs
```

If inference falls behind the stream, process every third frame:

```powershell
python tools\axis_live_processor.py --ip 10.14.115.74 --output-dir outputs --process-every 3
```

## PLC Triggered Video Clips

Record the live AXIS stream around each PLC cut/measure event. The script keeps
a pre-roll buffer, waits for the configured OPC UA tag edge, then writes an MP4
clip plus a JSON sidecar with PLC and frame timestamps.

```powershell
$env:AXIS_USER="your-user"
$env:AXIS_PASSWORD="your-password"
python tools\plc_triggered_video_recorder.py --ip 10.14.115.241 --edge rising --pre-seconds 3 --post-seconds 3
```

Clips are saved under:

```text
outputs/plc_cut_clips/
```

## PLC Timestamp Notebook

Open:

```text
tools/plc_timestamp_probe.ipynb
```

Default TX2 endpoint:

```text
opc.tcp://10.14.6.48:49320
```

## PLC Plain Tests

Run a read-only smoke test against Kepware/OPC UA:

```powershell
python tools\plc_vision_plain_test.py --samples 100 --interval 0.07
```

Run a cut/measure sync monitor. It watches `VisionWD` and reads `MeasureLength`
on watchdog changes, then writes JSON and CSV reports under `outputs/`:

```powershell
python tools\plc_cut_sync_monitor.py --duration 120 --poll-interval 0.01
```

Default tags:

```text
ns=2;s=ControlLogix.AS20.VisionSystem.MeasureLength
ns=2;s=ControlLogix.AS20.VisionSystem.VisionWD
```
