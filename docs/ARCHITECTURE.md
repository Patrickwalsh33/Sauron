# Padel serve judge: system architecture

Dylan, Eddie and Paddy · CS6524 Computer Vision · December 2026

This is the build reference for development. The camera layout and the reasoning behind each decision are in the design doc ("Padel serve judge: camera layouts and system architecture", Tab 1 and the "Two-camera layout" tab). This file says what to build. The work plan is in [ROADMAP.md](ROADMAP.md). How capture works as built: [client/README.md](../client/README.md).

## 1. What the system does

For each serve, decide whether the ball was struck at or below the server's waist (FIP Rule 6), and check that at least one foot was on the ground. The output is one of:

| Verdict | Meaning |
|---|---|
| `LEGAL` | Every plausible contact height is at or below the waist |
| `FAULT` | Every plausible contact height is above the waist |
| `UNCERTAIN` | The uncertainty range straddles the waist |
| `NOT_A_SERVE` | No valid drop, bounce and racket strike was found (throw, catch, missed swing, lost track) |

Each verdict comes with the contact height, waist height, margin, uncertainty and a 3D replay.

## 2. Decisions so far

| Area | Decision |
|---|---|
| Cameras | Two, one on each side wall at the end of the side glass (about 4.3 m from the back wall), level at 1 m, turned 40° toward the back wall |
| Timing | Second camera offset by half a frame from the first, if libcamera allows it. The fit uses per-frame timestamps either way |
| Fallback camera | Net-centre camera, only if the demo-room test shows the far camera losing the ball too often |
| Capture | Raspberry Pi 4 + OV5647, 1296 × 972 at 46 fps, fixed exposure and gain |
| Ball detection | OpenCV colour and motion first, then WASB-SBDT behind the same interface |
| Ball modelling | One ballistic curve fitted through detections from both cameras, using each camera's timestamps |
| Contact | Where the incoming and outgoing ball paths meet |
| Waist | Hip midpoint from a 3D skeleton, plus a per-player offset |
| Racket | Not modelled. The hit is found from the ball alone: the serve state machine sees it in each camera's picture. Racket is a stretch goal for the replay |
| Processing | All detection, fitting and judging on the server. Pis only capture and stream |

## 3. System overview

```
 ┌──────────── Camera node (×2) ────────────┐
 │ Picamera2 capture → H.264 (hardware)     │
 │ per-frame header (cam id, frame no,      │      wired gigabit + PoE
 │ sensor timestamp) → ZeroMQ PUB           │ ─────────────────────────┐
 │ ring buffer + local backup recording     │                          │
 └──────────────────────────────────────────┘                          ▼
 ┌──────────────────────────── Server (GPU) ───────────────────────────────┐
 │ 1 Ingest → 2 Sync/calibration → 3 Serve segmentation                    │
 │ → 4 2D detection (ball + pose) → 5 3D fusion (ball fit, skeleton)       │
 │ → 6 Hit and contact → 7 Judge → 8 Store + publish                       │
 └───────────────────────────────────────────┬─────────────────────────────┘
                                             ▼
                     Umpire screen; replay video on request (tools/replay)
                     Rerun viewer for debugging
```

## 4. Camera nodes

Runs on each Pi. Keep it small: no vision runs here.

- Capture with Picamera2 at 1296 × 972, 46 fps. Fix exposure, analogue gain, white balance and frame duration, so frames stay consistent. Keep exposure short (about 2 ms or less) to limit blur on the ball after the hit. This is the `game` mode; for calibration the server switches each Pi to a `calibrate` mode with auto exposure (bright, flicker-free, same frame rate) over a control socket on the port after the stream, and back to `game` when a game starts ([client/README.md](../client/README.md)).
- Encode H.264 in hardware.
- Attach a header to every frame (see §6) using the `SensorTimestamp` from the request metadata, not the time of encoding or sending.
- Keep nothing on the SD card while streaming: the server records on the computer. A recording made without streaming keeps only the last 20 seconds, in keyframe-aligned segments.
- Time: chrony with the server as the time source. Log the measured offset.
- Stagger: try libcamera's software camera sync to set the second camera half a frame behind the first. If it does not work with the OV5647, let the cameras run free and record their phase. The fit does not depend on the cameras being aligned.
- Lens: calibrate before mounting (§8), then tape the focus ring.

## 5. Network

- Wired gigabit switch, PoE HAT on each Pi. No Wi-Fi.
- About 8 Mbit/s per camera.
- Transport: ZeroMQ (PUB/SUB, or PUSH/PULL for back-pressure) carrying header + H.264 payload per frame. Not RTSP, which drops the sensor timestamp.

## 6. Data contracts

Define these once in the shared `lib/` package and use them everywhere. All world coordinates are in metres: origin at the centre of the back wall, X across the court, Y toward the net, Z up. All times are in nanoseconds on the server clock.

### Frame message (Pi → server)

| Field | Type | Meaning |
|---|---|---|
| `camera_id` | str | `side_left` or `side_right` |
| `frame_number` | int | Sequence number, to detect dropped frames |
| `sensor_timestamp_ns` | int | Start of exposure, from Picamera2 |
| `exposure_us` | int | Exposure time, used to model blur |
| `frame_duration_us` | int | To check the frame rate |
| `payload` | bytes | H.264 data for the frame |

### Pipeline types (server)

```python
@dataclass
class Frame:                    # stage 1 output, stage 4 input
    header: FrameHeader         # times still on the Pi clock; stage 2 gives t_ns
    image: np.ndarray           # H x W x 3 uint8, BGR

@dataclass
class BallDetection2D:          # stage 4 output, one per camera per frame (or none)
    camera_id: str
    t_ns: int                   # exposure midpoint on server clock
    uv: tuple[float, float]     # pixel position, centre of the blur streak
    confidence: float
    blur_vec: tuple[float, float] | None   # optional streak direction and length

@dataclass
class Keypoints2D:              # stage 4 output
    camera_id: str
    t_ns: int
    points: dict[str, tuple[float, float, float]]   # name -> (u, v, confidence)

@dataclass
class BallSegment3D:            # stage 5 output: one ballistic flight
    kind: str                   # "drop", "post_bounce", "outgoing"
    t_start_ns: int
    t_end_ns: int
    params: np.ndarray          # p0, v0 (and drag term if used)
    covariance: np.ndarray
    residual_px: float

@dataclass
class Skeleton3D:               # stage 5 output, per time step
    t_ns: int
    joints: dict[str, np.ndarray]   # hips, knees, ankles, wrists, elbows, shoulders

@dataclass
class Contact:                  # stage 6 output
    t_ns: int
    position: np.ndarray        # world xyz of the ball at contact
    height_m: float
    height_sigma_m: float
    method: str                 # "path_intersection" or "frame_window"

@dataclass
class Verdict:                  # stage 7 output
    serve_id: str
    result: str                 # LEGAL | FAULT | UNCERTAIN | NOT_A_SERVE
    contact_height_m: float | None
    waist_height_m: float | None
    margin_m: float | None      # waist minus contact; positive is legal
    uncertainty_m: float | None
    foot_on_ground: bool | None
    reasons: list[str]          # which rules passed or failed
```

## 7. Server pipeline

Python 3.11 on a machine with an NVIDIA GPU. Each stage is a module with a plain function interface, so stages can be tested on recorded clips without the cameras.

### Stage 1: Ingest

- One ZeroMQ SUB socket connected to both Pis; everything after it is per camera (decoder, gap check, recording, buffer). Decode H.264 with PyAV into `Frame`s.
- Keep a per-camera buffer keyed by `sensor_timestamp_ns` (the last few seconds of decoded frames). Flag gaps in `frame_number`. After a gap, wait for the next keyframe (one per second), because P-frames that refer to a lost frame decode into corrupted images.
- Record every stream to disk, so every stage can be re-run offline: per camera, raw H.264 plus one header line per frame, the same format the Pi writes locally. Live and replayed sessions go through the same code (`python main.py ingest`, `--replay`).

### Stage 2: Sync and calibration

- Convert each camera's sensor timestamps to the server clock using the chrony offset, and use the exposure midpoint as each frame's time.
- Check the offsets with a shared visual event (an LED flash or a dropped ball hitting the floor) at the start of each session.
- Load each camera's intrinsics, distortion and pose (§8) and expose a projection matrix `P` per camera.

### Stage 3: Serve segmentation

Find the roughly 1–2 s of video around each serve, so the heavy stages only run there.

- Cheap trigger: motion in a region of interest behind the service line, plus a ball-coloured blob that falls and bounces.
- Output: a serve clip (frames from both cameras, from 0.5 s before the drop to 0.5 s after the ball crosses the service line).

### Stage 4: 2D detection

Ball detector behind one interface, so OpenCV and WASB are interchangeable:

```python
class BallDetector(Protocol):
    def detect(self, frames: list[Frame]) -> list[BallDetection2D | None]: ...
```

- `OpenCvBallDetector` (build first): background subtraction (median background or MOG2), HSV threshold for ball yellow, size and roundness filter for the expected 7–17 px, at most one candidate per frame after the fit gate.
- `WasbBallDetector` (swap in): WASB-SBDT, run separately on each camera's frame sequence. Fine-tune on PadelTracker100, then on our labelled frames with the ball marked at the centre of its blur streak. Its published results are on 25–30 fps HD broadcast footage, so check it on our 46 fps frames and the 7 px far-camera ball.

Pose: a 2D body keypoint model run on each camera (for example RTMPose through `rtmlib`, or MediaPipe), keeping hips, knees, ankles, wrists, elbows and shoulders with confidences.

### Stage 5: 3D fusion

Ball:

- Fit ballistic segments directly to the 2D detections from both cameras: minimise reprojection error of `p(t) = p0 + v0·t + ½·g·t²` (add a drag term if residuals need it) over each camera's own timestamps. This is what lets staggered or unsynchronised cameras work together.
- Split the track into segments at bounces and at the hit: `drop` → bounce → `post_bounce` → hit → `outgoing`.
- Reject detections that are far from the fitted curve in either camera (detector false positives, the racket or hand mistaken for the ball).
- If only one camera sees a segment, fit it from that camera alone, using the court floor and the server's feet for distance, and mark it lower confidence.

Body:

- Triangulate each joint from the two views at each time step, then smooth over time.
- Waist height = a quarter of the way from the hip midpoint up to the shoulder midpoint, so it scales with each body and nobody is measured ([waist-definition.md](../server/fuse/waist-definition.md)).

### Stage 6: Hit and contact

A segment break counts as the hit only if every rule passes. Otherwise the serve is `NOT_A_SERVE`, with the failed rule in `reasons`.

| Rule | Rejects |
|---|---|
| Order is drop → bounce → break (the bounce may be anywhere: no court lines in the kitchen) | Anything that is not a serve |
| Ball is in free flight on the `post_bounce` curve up to the frame before the break | Catch and throw (the ball moves with the hand and speeds up over several frames) |
| Break happens above about 0.3 m and the ball gains over about 8 m/s across the floor, in any direction | Floor bounces, wall and glass rebounds (they lose speed) |
| Break point is 0.4–0.7 m from the hitting wrist, along the forearm direction | Throws (change happens at the hand), detection swaps |
| Speed changes within one frame gap | Throws and carried balls |
| Missed swing | Handled automatically: the ball stays on one curve, so there is no break |

The hitting wrist is the wrist nearest the break point, so left-handed servers need no special case.

Contact time and height:

1. **Path intersection (primary):** find the time where the `post_bounce` and `outgoing` curves meet (least-squares on position, searched within the frame gap). Take the contact height from the `post_bounce` curve at that time. Propagate the fit covariances to get `height_sigma_m`. The outgoing ball moves about 20 m/s, so a 2 cm position error moves the time by about 1 ms, which is about 2 mm of height.
2. **Frame window (fallback):** if fewer than 2–3 outgoing frames are usable, take the contact height range as the `post_bounce` curve between the last frame before the break and the first frame after it (about 4 cm at 46 fps, about 2 cm with the stagger).

### Stage 7: Judge

- Waist at contact: skeleton waist height interpolated to the contact time.
- `LEGAL` if `contact + k·sigma ≤ waist`, `FAULT` if `contact − k·sigma > waist`, otherwise `UNCERTAIN`. Start with `k = 2` and tune it on the labelled test set.
- Foot check: at least one ankle within a threshold of the floor at contact (FIP Rule 6.4).
- Write the `Verdict` with its reasons.

### Stage 8: Store and publish

- Per serve, save a folder: the raw clips from both cameras, detections, fitted segments, skeleton, contact and verdict as JSON.
- Publish the verdict to the umpire screen: pushed over Server-Sent Events (one-way, standard library; `python main.py umpire`).

## 8. Calibration

How to run it, with the printable board: [tools/calib/README.md](../tools/calib/README.md).

- **Lens:** ChArUco board, once per camera before mounting. Save intrinsics and distortion to `config/cameras/<camera_id>.yaml`.
- **Pose:** solvePnP from court points with known floor positions (service line ends, centre line, corners, side glass end). In the demo room, use a taped grid on the floor.
- **Height check:** a pole marked every 10 cm, then a ball held still at measured heights. Hitting ±1 cm on the stationary ball is the first milestone.
- **Waist offset:** each player stands still for 2 s at the start of a session. Measure the waist mark with the pole and store the offset from the hip midpoint.

## 9. Umpire screen and 3D replay

- Replay video, rendered from the saved serve folder (`python main.py replay-video`, [replay.md](replay.md)): court model, 3D skeleton, the ball's trail, a freeze at contact with the waist line, the margin and the verdict.
- Rendered off the judging path, on request, never while a serve is being judged. No vision code: it draws the stored stage outputs.
- Use Rerun during development to inspect detections, fitted curves and skeletons frame by frame.
- Stretch goals: racket model in the replay, SMPL body mesh in place of the stick figure.

## 10. Repository layout

```
Sauron/
├── client/                # runs on each Pi: Picamera2 capture, header, ZeroMQ (README = capture guide)
├── server/                # the pipeline (README = how ball tracking works)
│   ├── ingest/            # stage 1: receive, record, decode
│   ├── sync/              # stage 2: clock, LED-flash check
│   ├── segment/           # stage 3
│   ├── detect/            # stage 4: ball + pose (pose-model-comparison.md)
│   ├── fuse/              # stage 5: ballistic fit, skeleton, waist (waist-definition.md)
│   ├── contact/           # stage 6: the ball in 3D where the cameras saw the hit
│   ├── judge/             # stage 7
│   ├── publish/           # stage 8: storage, umpire screen (SSE)
│   ├── calib/             # lens maths (ChArUco) and the guided lens page's live session
│   └── pipeline.py        # stages 5-7 for one serve
├── lib/                   # shared by client, server and tools: data contracts (§6), geometry,
│                          # camera model, config loading, transport
├── tools/                 # operator and dev scripts; may import server, nothing imports tools
│   ├── calib/             # court-point and height calibration (README = how-to, lens too)
│   ├── replay/            # replay video of a saved serve (docs/replay.md)
│   ├── roadmap/           # roadmap_issues.py: writes ROADMAP.md and the GitHub issues
│   └── label_ball.py
├── tests/                 # mirrors the tree; generators/ provides synthetic test inputs
├── docs/                  # cross-cutting: this file, ROADMAP.md
├── config/                # cameras/*.yaml, court.yaml, judge.yaml (thresholds), node.yaml
├── main.py                # single entry point: python main.py <command>
└── data/                  # recordings and labels (not committed)
```

Import rules, enforced by `tests/test_packages.py`: `lib` imports nothing else from the repo;
`client` and `server` import only `lib`; `tools` may import `lib` and `server`.
Docs live next to the code they describe; `docs/` holds only what spans the whole system.

Keep every threshold (ball size, colour range, hit speed, wrist distance, `k`) in `config/judge.yaml`, not in code, so it can be tuned against the test set.

## 11. Testing and evaluation

Unit tests run on synthetic data: project a known 3D ball path into two virtual cameras with the real calibration, add 2 px noise and a half-frame offset, and check that the fit, contact time and height come back within tolerance.

Recorded test set from the demo room:

| Clip type | Why |
|---|---|
| Serves, face-on and side-on, legal and fault, both hands | Main accuracy test |
| Borderline serves near the waist | Tests the `UNCERTAIN` band |
| Throws, catches, missed swings | Must give `NOT_A_SERVE` |
| Stationary ball at measured heights | Calibration accuracy |

Metrics:

- Ball detection rate and pixel error per camera, OpenCV versus WASB on the same labelled frames
- Contact height error against a reference (high-speed phone video from the side, or a marked backdrop)
- Verdict accuracy and the share of serves called `UNCERTAIN`
- False hits on the throw, catch and missed-swing clips

## 12. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Two-camera recording rig in the demo room | Both Pis stream with sensor timestamps; server records both streams; no dropped frames over 5 minutes |
| M1 | Calibration | Stationary ball height within ±1 cm |
| M2 | Ball tracking with OpenCV | Ballistic segments fitted on recorded serves; Rerun shows fitted curves over both views |
| M3 | Hit, contact and verdict (ball only, fixed waist height) | Contact found by path intersection; throws and missed swings rejected |
| M4 | Pose and waist | Waist height from the skeleton; foot check working |
| M5 | WASB detector | Fine-tuned, swapped in, compared with OpenCV on the labelled set |
| M6 | Umpire screen and replay | Replay video rendered from the per-serve folder |
| M7 | Evaluation | Metrics in §11 on the full test set, results written up |

M2 and M4 can run in parallel once M1 is done.

## 13. Open questions

- Does libcamera's software camera sync work with the OV5647 on a Pi 4, and can it hold a half-frame offset?
- How reliably is the 7 px ball detected at the far camera with blur, for OpenCV and for WASB?
- Does the server's body block the far camera on face-on serves in real footage?
- How should the waist be defined against the FIP wording, and how accurate is the hip estimate with loose clothing?
- Which pose model gives the best wrist and hip accuracy from side views?
