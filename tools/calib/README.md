# Camera calibration

How to calibrate each camera's lens (issue #11) and pose (issue #12), then check both with the
height check (issue #14), architecture §8.

## Lens calibration

**What it does:** measures the lens's focal length, optical centre and distortion from a
recording of a printed ChArUco board. The result goes into `config/cameras/<camera_id>.yaml`,
which every 3D stage reads.

**When:** once per camera, **before mounting** it (it is easier to move the board around a
camera on a desk). Redo it only if someone turns the focus ring. Moving the camera or changing
the lighting does not matter: the lens stays the same.

**Takes:** about 10 minutes per camera.

### What a ChArUco board is

A chessboard with a small ArUco marker (like a tiny QR code with an ID) in every white square.
The chessboard corners can be located to a fraction of a pixel. The markers say which corner is
which, so even a board that is partly out of the picture still counts. That matters because
lens distortion is strongest at the edges of the image.

### You need

- The board below, printed (or shown on a tablet, see [Using a screen](#using-a-screen))
- Something flat and stiff to tape it to: cardboard, a clipboard, a hardback book
- A ruler
- The Pi with the camera, and the Mac with this repo

### The board

![ChArUco board: 7 x 5 squares, 33 mm, DICT_4X4_50](charuco_board.png)

File: [`tools/calib/charuco_board.png`](charuco_board.png). 7 × 5 squares, 33 mm each,
markers from `DICT_4X4_50`. The file is set to 300 dpi, so it prints at 251 × 185 mm.

## Steps

### 1. Print the board

1. Print `tools/calib/charuco_board.png` on **A4, landscape**, at **100 % / "Actual size"**. Not
   "Fit to page", which shrinks it.
2. Tape it **flat** to something stiff. A board that bends gives a bad calibration.
3. Measure the edge of one black square with a ruler, in metres. It should be about **0.033**.
   If it is not exactly 0.033, put your measurement in `config/calibration.yaml`:
   ```yaml
   board:
     square_m: 0.0331   # what you measured
   ```
   Every distance in the calibration is scaled from this number, so measure carefully (across
   several squares and divide, for example 7 squares = 231 mm → 0.033).

### 2a. Guided, on the umpire screen (recommended)

The Pi streams; the server shows the live picture with a box where the board should go, and
captures each pose by itself once the board is in the box and held still (`live` in
`config/calibration.yaml`). No copying recordings around.

On the Pi: `.venv/bin/python -m client.capture --camera-id side_left --publish tcp://*:5555 --control tcp://*:5556`

`--control` lets the server switch the camera to auto exposure when you press **Start** (the
game exposure is too dark to find the board in most rooms) and back when a game starts.

On the Mac:

```bash
.venv/bin/python main.py umpire --cameras tcp://<left-pi-ip>:5555 tcp://<right-pi-ip>:5555
```

Open `http://localhost:8000/#lens/left`, press **Start** and follow the box through 20 poses
(Capture now / Skip pose if one won't take). Press **Calibrate** once it says so. On PASS it
writes `config/cameras/side_left.yaml`; a FAIL leaves the file alone. Then do step 4 and 5.
To try the page without a Pi, pass a recording instead: `--cameras data/sessions/<s>/side_left.jsonl`.

### 2. Record the board on the Pi (by hand, instead of 2a)

On the Pi:

```bash
cd ~/Sauron && git pull
.venv/bin/python -m client.capture --camera-id side_left       # Ctrl-C after 60-90 s
```

**The camera ID sticks to the physical camera.** Whatever ID you calibrate a camera under is
the ID it must always stream under, or the server applies the wrong lens. Label each camera and
its Pi (`side_right`, `side_left`) with tape. The first camera, calibrated on 2026-12-07, is
**side_right**.

While it records, hold the board at about **20 different poses** and **keep it completely still
for 2 full seconds at each one**. Only still frames are used. Cover:

- **all four corners and every edge of the picture**, pushed right to the edge, even partly out
  of the picture. This is where the distortion is, so it matters most
- **tilted 40° or more** left, right, up and down. Tilt is what pins down the focal length, and
  gentle tilts leave it uncertain
- **near and far**: about 30 cm to 1 m from the camera
- **in view the whole time**: frames without the board are wasted

Lessons from the first run: of about 2000 frames, 874 were rejected because the board was moving,
878 had no board in view, and only 11 views were used. Holding still and tilting harder are what
make the difference.

It prints the recording's name, for example `data/raw/side_left_20261208_101500_NNNN.h264`. The
recording is cut into 60 s segments (`_0001`, `_0002`, ...); give calibration all of them.

### 3. Calibrate

**On the Pi** (no copying needed). Use a separate environment, so OpenCV can't disturb the
capture environment's NumPy:

```bash
python3 -m venv .venv-calib && .venv-calib/bin/pip install -e .     # first time only
.venv-calib/bin/python main.py calibrate-lens data/raw/side_right_<time>_*.jsonl --camera-id side_right
cat config/cameras/side_right.yaml
```

**Or on the Mac**, if it can reach the Pi:

Copy the recording (every segment's `.jsonl` and `.h264`) to the Mac, then run calibration:

```bash
scp edmund-phelan@<pi-ip>:Sauron/data/raw/side_left_<time>_* data/raw/
.venv/bin/python main.py calibrate-lens data/raw/side_left_<time>_*.jsonl --camera-id side_left
```

Find the Pi's address with `hostname -I` on the Pi. A good run looks like this:

```
22 views selected
RMS 0.31 px over 21 views (1 dropped)
fx 1301.2  fy 1300.8  cx 650.3  cy 478.9
distortion [ 0.1532 -0.2741  0.0004 -0.0011  0.    ]
coverage 94% of the image
wrote config/cameras/side_left.yaml (pose: PLANNED placeholder ...)
PASS
```

**PASS** needs RMS of at most 0.5 px and the board seen over at least 75 % of the image.

### 4. Tape the focus ring

Put a piece of tape across the lens's focus ring and the camera body. Turning it changes the
lens and invalidates the calibration.

### 5. Commit the result

```bash
git add config/cameras/side_left.yaml
git commit -m "Lens calibration for side_left"   # paste the PASS output into the PR
```

## If it fails

| Message | Fix |
|---|---|
| `fewer than 10 still views` | Hold the board completely still for 2 full seconds at each pose |
| `coverage ...%: show the board in the corners and edges too` | Re-record, spending more poses near the corners and edges of the picture |
| `RMS ... > 0.5 px` | Check the board is flat and `square_m` was measured correctly; re-record with more varied tilts |

## Using a screen

A tablet or laptop screen also works, and is perfectly flat. Open `tools/calib/charuco_board.png`
full screen and measure one square **on the screen** for `square_m`. If the recording shows dark
bands (screen flicker caught by the 2 ms exposure), set `exposure_us: 10000` in
`config/node.yaml` for the calibration recording only, then set it back. Exposure does not
affect the lens measurement.

## Notes

- **The pose in the file is a placeholder** until [pose calibration](#camera-pose) is run: the
  yaml gets the *planned* camera position from `lib/camera.py` (`planned_camera`), labelled `PLANNED` in
  its header. Recalibrating the lens later keeps whatever pose is already in the file.
- **Changing the board:** the board's size and dictionary are in `config/calibration.yaml`. If
  you change them, regenerate the image with
  `python main.py calibrate-lens --print-board tools/calib/charuco_board.png` and print it again.
- **This camera's lens is wider than the standard OV5647 lens:** it measured fx ≈ 1117 px
  (about 60° across) with strong barrel distortion (k1 ≈ −0.42), against about 54° for the
  standard lens. That's fine, because calibration measures whatever lens is fitted.
- **Settings** for which frames are used and what counts as PASS are in
  `config/calibration.yaml` (`selection`, `model`, `accept`).

## Camera pose

The pose says where the camera is and which way it faces. It is solved from floor points whose
positions you measured (`cv2.solvePnP`), using the lens values above, so calibrate the lens first.
Do it with the camera in its **final position**: moving the camera at all means redoing the pose.
The real run on the demo court is issue #69.

### You need

- Tape and a tape measure. 6-10 crosses on the floor, spread across the camera's view: near and
  far, left and right. One raised point at a known height (a box corner) makes the solve steadier.
- Each cross measured to about 5 mm in the world frame: origin at the **centre of the back wall**,
  X across the court, Y toward the net, Z up, in metres. The ±1 cm height check (#14) depends on
  this accuracy.

### Steps

1. Enter the measured crosses in `config/pose_points.yaml`, replacing the example values. Names
   are up to you (`A`, `B`, ...); write them next to the tape too.
2. Record a few seconds on the Pi (`python -m client.capture --camera-id side_right`, Ctrl-C).
3. Solve, on the Pi or the Mac (it opens a window, so use a screen or the Mac):
   ```bash
   python main.py calibrate-pose data/raw/side_right_<time>_0001.jsonl --camera-id side_right
   ```
   Click each named cross when asked. Press `s` for one the camera can't see, `q` to stop. The
   clicks are saved in `config/cameras/side_right.points.yaml`, so after fixing a measurement just
   run the command again; `--reclick` clicks afresh.
4. Check the output:
   - **error per point**: all under 2 px is a PASS. One big error means that cross was mis-clicked
     or mis-measured; fix it and re-run
   - **camera position** in metres: check it against a tape measure, within a few cm
   - **`config/cameras/side_right.overlay.png`**: court lines and crosses drawn with the new
     pose. They should sit on the tape and the real lines
5. Commit `side_right.yaml` (the pose is written in, the lens is unchanged) and the
   `.points.yaml` clicks.

## Height check

The **M1 exit test**: a ball held still is triangulated from both cameras, and its height must
match a tape to **±1 cm** at every height. It checks the lens, the pose, undistortion and the 3D
maths all at once. The real run is issue #74.

### You need

- Both cameras with their lens and pose calibrated (above), recording at the same time.
- A pole marked every 10 cm, standing upright on the court where both cameras see it.
- A ball. Heights are measured to the ball's **centre**.

### Steps

1. Record both cameras. Hold the ball against the pole at 4-6 heights, low to high, from about
   0.2 m to 1.6 m. Keep it **completely still for 2+ seconds** at each height, and move quickly
   between heights. Write the heights down in order.
2. Run:
   ```bash
   python main.py height-check data/raw/side_left_<t>_0001.jsonl data/raw/side_right_<t>_0001.jsonl \
       --heights 0.20 0.50 0.80 1.10 1.40
   ```
3. Each height prints the tape value, the measured value and the error. All within ±1 cm is a
   PASS.

### If it fails

- **"cameras saw different numbers of holds"**: one camera missed a hold (ball hidden or not
  still long enough), or saw an extra one. Holds are paired in order, so every hold must be seen
  by both cameras.
- **Errors that grow with height**: usually the pose. Check the camera positions
  `calibrate-pose` printed against a tape measure.
- **A constant offset**: check the floor points' Z and how the heights were measured (to the
  ball's centre).
- **The ball isn't found**: the yellow range and ball size are in `config/judge.yaml`
  (`ball_detection`), shared with the ball detector.
- Settings for what counts as a hold and the ±1 cm limit are in `config/calibration.yaml`
  (`height`).
