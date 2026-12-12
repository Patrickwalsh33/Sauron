# Capture: from camera to server

How video gets from each Raspberry Pi camera to the server, ready for the vision stages. This
covers the capture track's work so far: issues #4 (Pi capture), #5 (frame transport), #6
(rolling recording), #9 (server ingest), #11-#14 (calibration, sync, height check) and #18 (serve
segmentation). The build reference is [ARCHITECTURE.md](../docs/ARCHITECTURE.md) §4, §5, §7 stages 1-3
and §8. How to calibrate a camera is in
[tools/calib/README.md](../tools/calib/README.md).

```
 Raspberry Pi (one per camera)                              Server
 ┌──────────────────────────────────────┐                   ┌────────────────────────────────┐
 │ OV5647 → Picamera2 (fixed controls)  │                   │ ZeroMQ SUB (both Pis)          │
 │   → hardware H.264 encoder           │  header + H.264   │   → record raw H.264 + headers │
 │   → pair each frame with its sensor  │ ────────────────▶ │   → gap check (frame_number)   │
 │     timestamp                        │  ZeroMQ PUB/SUB   │   → decode (PyAV) → Frame      │
 │   → SD-card recording (writer thread)│  per frame        │   → last 4 s buffer per camera │
 └──────────────────────────────────────┘                   └────────────────────────────────┘
        client/capture.py                                        server/ingest/ingest.py
```

The rule behind every choice here: **the Pis only capture and send.** All vision runs on the
server. A Pi must never stall, because a stalled camera loses frames for good.

## 1. Capturing on the Pi (#4)

Code: `client/capture.py`. Settings: `config/node.yaml`.

### Camera settings

| Setting | Value | Why |
|---|---|---|
| Resolution | 1296 × 972 | The OV5647's 2×2 binned mode, the fastest mode with the full field of view |
| Frame rate | 46 fps requested | The fastest that mode runs. The sensor sets timing in steps, so it really runs at about **46.01 fps** (21 733 µs per frame). Nothing assumes exactly 46: every stage uses each frame's own timestamp |
| Exposure | 10 ms (10 000 µs) | 2 ms was too dark in the demo room even at full gain. The trade: a 15–25 m/s serve smears 15–25 cm per frame (3–5 cm at 2 ms). 10 ms is one 50 Hz flicker cycle, so mains lights cause no banding. Go shorter if the room gets more light |
| Analogue gain | 7.81 | Set by `--auto` in the demo room. Close to the noise limit of ~8: more light in the room would help |
| White balance | fixed colour gains, per camera (`cameras:` in `node.yaml`) | Auto white balance would change the ball's colour between frames and confuse the colour-based detector |
| Auto-exposure, auto white balance | off | Same reason: every frame must look the same |

Find exposure, gain and colour gains for a new room with `--auto`, which holds the exposure
and lets the camera choose the rest, then paste them into `config/node.yaml`: colour gains under
that camera in `cameras:`, since each camera sees the room differently. Redo it only if the
lighting changes.

### Exposure modes: calibrate and game

The table above is the **game** mode, for judging serves. Calibration wants the opposite: the
board is held still, so blur doesn't matter, but at 2 ms the picture is too dark to find it.

| Mode | Exposure | Used for |
|---|---|---|
| `game` (default) | Pinned: the values above | Judging serves |
| `calibrate` | Auto exposure and white balance, in whole 10 ms steps so the lights' 100 Hz flicker leaves no bands, still 46 fps (so at most ~21 ms) | Lens and court calibration |

Start the Pi with `--control tcp://*:5556` and the server switches it live, without
restarting the capture (`client.capture.ModeControl`, `server/ingest/control.py`):
**Start** on the lens page sets `calibrate` on every camera, and every **Start game** sets
`game`. `--mode calibrate` starts in calibrate mode instead. Each frame's header carries its
real exposure, so frames from either mode are always told apart.

### Encoding

The Pi 4's **hardware** H.264 encoder compresses each frame at a target of **8 Mbit/s**, with
a keyframe every 12 frames (about 0.26 s) and the stream headers (SPS/PPS) repeated before every
keyframe. That lets a receiver that joins partway through, or loses a packet, start decoding again
within a quarter of a second. In a dark room at maximum gain the picture is noisy and the stream
measured about 12 Mbit/s. There are no
B-frames, so frames come out in capture order.

### Per-frame metadata and timestamps

Every frame is paired with the camera's metadata for it:

| Field | Meaning |
|---|---|
| `frame_number` | Counts up from 0, so a missing frame shows up as a gap |
| `sensor_timestamp_ns` | When the sensor captured the frame (libcamera's `SensorTimestamp`), **not** when it was encoded or sent |
| `exposure_us` | Actual exposure time |
| `frame_duration_us` | Actual time between frames |

These are the fields of `FrameHeader` in `lib/contracts.py`. The sensor timestamp is what
everything downstream relies on: contact height comes from when the ball was where, so
frame times have to be exact.

Frames and metadata arrive from Picamera2 separately and are **paired in order**. `--check`
verifies the pairing on the real hardware: the encoder's and the sensor's timestamps must
advance together (skew 0 µs), and no metadata may be left over at the end apart from the
last frame caught mid-stop.

### Recording to the SD card

Each run writes to `data/raw/` on the Pi:

- `<camera>_<time>_NNNN.h264`: the video, in 60 s segments numbered from `0001`
- `<camera>_<time>_NNNN.jsonl`: one line per frame with the metadata above and the frame's size in
  bytes
- `<camera>_<time>.session.json`: the settings used, plus a sample of the Pi's clocks taken at
  the same moment. The sensor timestamps use a kernel clock, not wall-clock time, and stage 2
  (#13) needs this sample to convert them

**The recording rolls (#6).** Each segment starts on a keyframe, so it decodes on its own, and
only the last 10 minutes are kept (`recording` in `config/node.yaml`; the count of segments
includes the one being written, so in practice 9-10 minutes): older segments are deleted,
so a long session never fills the SD card. The Pi writes every frame whether or not the network is
up, so a network drop loses frames from the stream but never from this copy. There is no separate
in-memory ring buffer: the segments on disk already hold the last minutes.

**Writing happens on a separate thread.** In testing, the SD card sometimes paused for around
200 ms. When writes ran inside the encoder's callback, that pause backed up the encoder until
the camera ran out of buffers and dropped frames. Now the callback only puts the frame on a
queue and a writer thread saves it. A pause costs a little memory instead of frames.
`--check` reports `max_write_backlog`, the most frames that were ever waiting.

### Checking it works

`--check 60` records for 60 s and prints PASS or FAIL. The checks:

- measured fps matches what the sensor reports
- the sensor's rate is close to 46 (catches a wrong sensor mode)
- jitter under 100 µs
- no dropped frames
- frames paired with the right metadata

Results on the Pi, writing to the SD card: three runs, all PASS. 46.005 fps, about 5 µs
jitter, 0 dropped, and in one run a 9-frame write backlog was absorbed by the writer thread.

## 2. Sending frames to the server (#5)

Code: `lib/transport.py` (wire format, gap detection), `client/capture.py --publish`, and
`server/ingest/receiver.py` (a simple test receiver).

### Why not normal video streaming

Ordinary video streaming (RTSP) sends pictures and throws away our per-frame sensor
timestamp, which the server needs most. So every frame travels as its own **ZeroMQ** message
in two parts:

```
part 1: FrameHeader as JSON   {"camera_id": "side_left", "frame_number": 812, "sensor_timestamp_ns": ..., ...}
part 2: H.264 bytes           (raw, about 22 KB per frame)
```

The video goes as raw bytes rather than inside the JSON. Encoding it as text (base64) would
add a third to every frame.

### PUB/SUB, not PUSH/PULL

| | PUB/SUB (chosen) | PUSH/PULL |
|---|---|---|
| Server slow or offline | The Pi drops the network copy and keeps capturing | The Pi waits (back-pressure) |
| Effect | The camera never stalls. The SD card still has every frame, and the server knows exactly which it missed | A network problem would stall the camera |
| Listeners | Several at once (ingest plus a debug viewer) | One |

The Pi binds a port (`--publish tcp://*:5555`) and the server connects to every Pi. ZeroMQ
reconnects by itself if either side restarts. The Pi queues up to **2 s** of frames
(`publish.hwm_frames: 92`) for a slow server and drops beyond that.

### Gaps: frames lost on the network are counted, never hidden

The server tracks `frame_number` per camera. A jump from 52 to 56 is reported as 3 lost
frames, and a count that goes back to 0 means the Pi restarted. The first frame after joining
never counts as a gap.

**Nothing is lost overall**: the network copy can drop frames, but the Pi's SD-card copy has
all of them, and the server knows which ones it is missing. The rolling recording (#6) keeps
that copy on the Pi for the last 10 minutes. Fetching it is manual for now (`scp` the segments);
the server cannot yet ask a Pi to resend what it missed.

### Test results

| Receiver | Pi check | Published | Received | Lost |
|---|---|---|---|---|
| On the Pi itself | PASS | 2754 | 2754 | 0 |
| On the Pi, receiver frozen 5 s, then capture restarted | PASS | 1527 | 1430 | 97 (one gap), restart detected |
| Mac over an iPhone hotspot | PASS | 2754 | 2456 | 298 |

Received + lost always equals published, so no frame goes missing unnoticed. The hotspot losses
come from bandwidth: Pi-to-Mac traffic goes through the phone and uses the radio twice, leaving
less than the 8 Mbit/s one camera needs. The real setup is a **wired gigabit network with PoE**
(#7). Two cameras need about 16 Mbit/s.

Two edge effects, both expected:

- **Start:** frames sent in the first ~0.25 s, before the server's subscription reaches the Pi,
  are dropped. PUB/SUB always does this, and it looks the same as joining partway through.
- **Stop:** the Pi waits up to 1 s to deliver frames still queued when it stops, then gives up,
  so it never hangs when no server is listening.

## 3. Server ingest (#9)

Code: `server/ingest/ingest.py`. Run: `python main.py ingest`.

### One path for live and recorded video

Live streams and recorded sessions both produce the same messages (header + H.264 bytes).
Everything after that is shared:

```
live:   ZeroMQ from the Pis ─┐
                             ├→ record → gap check → decode → buffer → later stages
replay: a saved session ─────┘
```

So every later stage can be developed and tested on recordings, without the cameras. Replaying a
session gives exactly the same frames as when it was recorded live (tested, and confirmed on a
real recording: identical counts).

### Session recordings

Each live run saves to `data/sessions/<date_time>/`:

- `<camera>.h264` and `<camera>.jsonl`, the same format the Pi writes to its SD card, so a
  recording from the Pi replays here too. Each header line also gets an `arrival` count, shared
  across cameras, so replay merges the cameras in the order they arrived. Sensor timestamps
  can't do that: each Pi's is its own kernel clock (§4)
- `session.json` with per-camera counts: received, lost (gaps), skipped (not decodable) and decoded

Raw H.264 is recorded rather than decoded images: about 1 MB/s per camera instead of about
90 MB/s.

### Decoding

**PyAV** (FFmpeg) decodes each camera's H.264 into images. Each decoded image is matched back to
its header by frame number, which is carried through the decoder.

**After any gap, decoding waits for the next keyframe.** The frames after a lost frame depend on
it, and decoding them anyway produces corrupted, smeared images that would mislead the ball
detector. Waiting costs at most 12 frames (about 0.26 s), counted as `skipped`. Decoding also starts
at the first keyframe when joining partway through.

### The `Frame` type

The decoded output is `Frame` in `lib/contracts.py`: the `FrameHeader` plus the image
(H × W × 3, uint8, BGR, the layout OpenCV and the pose model use). It keeps the Pi's sensor time.
Turning that into a server-clock exposure midpoint (`t_ns`) is stage 2's job (#13).

### Buffer

The last 4 s of decoded frames per camera stay in memory (`--buffer-seconds`).
`between(camera, t0, t1)` returns a time window, for serve segmentation (#18). Decoded images
are large (~3.8 MB each), so 4 s of two cameras is about 1.4 GB of RAM.

### Test result (one Pi, Mac over the hotspot)

| | Received | Lost (in 20 gaps) | Skipped | Decoded |
|---|---|---|---|---|
| Live | 2385 | 351 | 462 | 1923 |
| Replay of that session | 2385 | 351 | 462 | 1923 |

Decoded frames are full 1296 × 972 camera images, with no corrupted images after any of the
gaps.

## 4. Timing and the camera stagger

### Clocks

Each frame's time starts as the Pi's **sensor timestamp**: a kernel clock on that Pi, in
nanoseconds. To compare frames from two cameras they must be on one clock:

1. **chrony** (#7) keeps each Pi's wall clock in step with the server. The target is well under a
   millisecond; it hasn't been measured yet, because #7 needs the wired network.
2. Each recording's `session.json` samples the Pi's kernel clocks and wall clock at the same moment.
3. **Stage 2** (#13, `server/sync/sync.py`) converts sensor timestamps to the server clock:
   sensor time + (wall clock − kernel clock from `session.json`) + half the exposure, which is the
   middle of the exposure. Each session it checks this with an **LED flash** both cameras see
   (`python main.py sync-check <left>.jsonl <right>.jsonl`): the first flash sets a small
   per-camera correction, and every later flash must then agree within 1 ms.
   - The sensor reads its rows one after another (rolling shutter), so the row where the flash
     first appears times it to one row (~21 µs), not one frame (21.7 ms). The time per row is
     `line_time_us` in `config/sync.yaml`, still to be measured.
   - A flash that switches on in the ~1.3 ms gap between frames lights the whole frame at once.
     Its time is uncertain, so the check leaves it out. Flash a few times, a second or two apart.

### Why stagger the cameras

Each camera takes a picture every 21.7 ms. If both cameras fired at the same moment, the two of
them together would still sample the ball only every 21.7 ms. The plan is to run the second
camera **half a frame** (about 10.9 ms) behind the first:

```
left:   |-----------|-----------|-----------|
right:        |-----------|-----------|-----------|
              ← ~10.9 ms →
together: a view of the ball about every 10.9 ms (about 92 per second)
```

That matters most around the hit. When too few frames of the outgoing ball are usable, the
contact height falls back to the range the ball covered between the last frame before the hit
and the first after it. That's about **4 cm at 46 fps, and about 2 cm with the stagger**
(ARCHITECTURE.md §7 stage 6).

**The stagger is a bonus, not a requirement.** The ball fit uses each camera's own timestamps
(ARCHITECTURE.md §7 stage 5), so it works with cameras at any phase, including unsynchronised.
Whether libcamera can hold a half-frame offset on the OV5647 is the spike in issue **#8**, which
needs both cameras and the wired network. If it can't, the cameras run free and their phase is
recorded.

## 5. Lens calibration (#11)

Each lens is measured once, before mounting, from a recording of a printed **ChArUco board** (a
chessboard with ID markers in the white squares). `python main.py calibrate-lens` reads a normal
Pi recording, keeps still and varied views of the board, and writes the focal length, optical
centre and distortion to `config/cameras/<camera>.yaml`. `python main.py calibrate-pose` (#12)
then solves where the camera is from measured floor points; until that is run on the demo court
(#69), the file holds the planned camera pose as a labelled placeholder.

**How to do it, with the printable board: [tools/calib/README.md](../tools/calib/README.md).** It also covers the
pose and the height check (#14), the ±1 cm M1 exit test.

## 6. Serve segmentation (#18)

Code: `server/segment/segment.py`, settings under `segmentation` in `config/judge.yaml`.

The cameras record all the time, but the heavy stages (ball detector, pose, 3D fit) should only
run on the 1-2 s around each serve. Stage 3 is a cheap watcher that finds the serves and cuts a
clip for each, from 0.5 s before the drop to 0.5 s after the ball crosses the service line:

```bash
python main.py segment data/sessions/<session> --out data/serves
```

- **Only the serving area is watched**: the box behind the service line, floor to 2.5 m,
  projected into each camera's image with its pose. So every camera needs its yaml in
  `config/cameras/`; a camera without one is skipped.
- **The ball** is the biggest yellow, ball-sized, round blob that differs from a running
  background (the same colour and shape filter as the OpenCV ball detector), on frames shrunk to
  half size.
- **A serve starts with a drop and a bounce**: the ball moves down the image for 5+ frames, then
  up. Carrying, rolling or tossing a ball rarely does that. It **ends** when the ball leaves the
  box (crosses the service line after the hit), or 2 s after the drop.
- **Either camera can trigger.** Each Pi's sensor clock counts from its own boot, so the cameras
  can be hours apart. The offset is estimated from the order frames arrived at the server, which is
  accurate to tens of milliseconds: plenty for cutting clips, though not for 3D (that's stage 2).
- The drop is seen about 4 frames late, because a ball held still fades into the background; the
  0.5 s before the drop covers it.

The heavy ball detector (OpenCV or WASB, decided in #38) then runs only on these clips. The
thresholds are first guesses: tuning them on the dev clips (#10) is what meets the done-when
(every serve found, at most 1 false trigger per 5 minutes): issue #76.

## 7. Packages

| Package | Where | Used for |
|---|---|---|
| **Picamera2** + **libcamera** | Pi only, from apt (`python3-picamera2`) | Camera control, sensor metadata, hardware H.264 encoder |
| **pyzmq** (ZeroMQ) | Pi and server | Sending frames (PUB/SUB) |
| **PyAV** (`av`, wraps FFmpeg) | Server | Decoding H.264 to images. Tests also use its libx264 encoder to make real H.264 |
| **NumPy** | Pi and server | Images and arrays; needed by the shared contracts in `lib/` |
| **PyYAML** | Pi and server | Reading `config/*.yaml` |
| **OpenCV** (`opencv-python`) | Server (core dependency) | Ball detection (#17), ChArUco detection and lens calibration |
| **chrony** | Pi and server, system service | Clock sync (#7) |

On the Pi, create the virtual environment with `--system-site-packages` so it can see Picamera2
from apt. On the server or Mac, `uv sync` (adds the pose and ball models) or `pip install -e ".[dev]"`.

**On the Pi, install with `--no-deps`.** OpenCV is a core dependency, and installing it can
pull in a newer NumPy that shadows the system NumPy Picamera2 is built against, breaking the
camera. The capture environment only needs the packages that aren't already there:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install pyzmq pyyaml av && .venv/bin/pip install --no-deps -e .
```

Calibration on the Pi uses its own environment instead (see [tools/calib/README.md](../tools/calib/README.md)).

**Known harmless warning on macOS:** OpenCV and PyAV each bundle FFmpeg's device library, so a
process that imports both prints `objc ... implemented in both`. It only matters when capturing
from a device through those libraries, which we never do.

## 8. Commands

On the Pi (from `~/Sauron`):

```bash
.venv/bin/python -m client.capture --auto                                    # settings for the room
.venv/bin/python -m client.capture --camera-id side_left --check 60          # 60 s timing check
.venv/bin/python -m client.capture --camera-id side_left                     # record until Ctrl-C
.venv/bin/python -m client.capture --camera-id side_left --publish tcp://*:5555   # record + stream
.venv/bin/python -m client.capture --camera-id side_left --publish tcp://*:5555 --control tcp://*:5556   # + modes
```

### Start on boot

`client/sauron-capture@.service` starts the stream in calibrate mode when the Pi boots and restarts
it if it stops, so nobody has to ssh in after a reboot. Once per Pi (use that Pi's camera id):

```bash
mkdir -p ~/.config/systemd/user && cp client/sauron-capture@.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now sauron-capture@side_left
sudo loginctl enable-linger $USER          # start at boot, not at login
journalctl --user -u sauron-capture@side_left -f    # its output
```

On the server or Mac:

```bash
python main.py ingest tcp://<left-pi>:5555 tcp://<right-pi>:5555      # record a live session
python main.py ingest --replay data/sessions/<date_time>              # run a session offline
python -m server.ingest.receiver tcp://<pi>:5555                      # quick look at a stream
python main.py calibrate-lens --print-board tools/calib/charuco_board.png  # see tools/calib/README.md
python main.py calibrate-lens data/raw/<recording>_*.jsonl --camera-id side_left
python main.py calibrate-pose data/raw/<recording>_0001.jsonl --camera-id side_left
python main.py sync-check <left>_0001.jsonl <right>_0001.jsonl       # LED flash clock check
python main.py height-check <left>_0001.jsonl <right>_0001.jsonl --heights 0.3 0.6 0.9
python main.py segment data/sessions/<date_time> --out data/serves    # cut a clip per serve
python main.py umpire --serves data/serves --port 8000               # umpire screen on :8000
```

## 9. Status and what's next

| Issue | Status |
|---|---|
| #4 Pi capture | Done |
| #5 Frame transport | Done |
| #9 Server ingest | Code merged. Open until the M0 test: **two cameras, 5 minutes, zero dropped frames**, which needs the wired network |
| #11 Lens calibration | Done. Both cameras calibrated live on the umpire screen; recalibration with more views is #66 ([tools/calib/README.md](../tools/calib/README.md)) |
| #6 Rolling recording | Done. Passed the network-drop test on the Pi |
| #7 Wired network + chrony | Needs the switch and PoE HATs |
| #8 Stagger spike | Needs two cameras and #7 |
| #12 Camera pose | Done. Real run on the demo court is #69 |
| #13 Sync | Done. Real two-camera check is #71; per-row timing is #72 |
| #14 Height check | Done. The real run, the M1 exit, is #74 |
| #18 Serve segmentation | Done. Tuning on the dev clips is #76 (needs #10) |
| #35 Umpire screen | Code in review |

**Hardware still needed for M0:** a gigabit PoE switch and two PoE HATs. Both Pis and cameras
are running; until the wired network, they stream over wifi.
