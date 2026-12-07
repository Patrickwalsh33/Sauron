# Roadmap

Generated from `tools/roadmap/roadmap_issues.py`. Build reference: [ARCHITECTURE.md](ARCHITECTURE.md). Live progress: the repo's Issues, Milestones and Project board.

## Tracks

| Track | Owns |
|---|---|
| **Capture & calibration** (`track:capture`) | Pi nodes, network, ingest, sync, calibration, segmentation; later the umpire screen and test-set recording |
| **Ball & verdict** (`track:ball`) | Synthetic data, ball detection, ballistic fit, hit rules, contact, judge, storage, evaluation |
| **Body & ML** (`track:body`) | Repo scaffold, pose, skeleton, waist, foot check, labelling, WASB, 3D replay |

## Critical path

`scaffold → contracts → synthetic → ball-fit → ball-split → contact → judge → store-runner → eval-runner`. Hardware (M0–M1) runs alongside it: the ball track starts on synthetic data and the body track on phone video, so nobody waits for the rig.

## M0: Foundation + two-camera recording rig

*Done when:* Repo and contracts in place. Both Pis stream with sensor timestamps; server records both streams; no dropped frames over 5 minutes.

| Issue | Track | Depends on |
|---|---|---|
| #1 Repo scaffold, tooling and CI | body | - |
| #2 common/: data contracts, world frame and config loading | ball | #1 |
| #3 Synthetic two-camera serve generator | ball | #2 |
| #4 Pi node: Picamera2 capture with fixed controls and H.264 | capture | #1 |
| #5 Pi node: per-frame header + ZeroMQ transport | capture | #4, #2 |
| #6 Pi node: 10 s ring buffer + rolling local recording | capture | #4 |
| #7 Network: PoE switch, wired Pis, chrony with server as source | capture | - |
| #8 Spike: libcamera software camera sync on OV5647 (half-frame stagger) (spike) | capture | #4, #7 |
| #9 Stage 1: server ingest, decode and recording | capture | #5 |
| #10 Record first development clips in the demo room | capture | #9 |

## M1: Calibration

*Done when:* Stationary ball height within ±1 cm.

| Issue | Track | Depends on |
|---|---|---|
| #11 Lens calibration with ChArUco | capture | #1, #2 |
| #12 Camera pose calibration from court / floor-grid points | capture | #11 |
| #13 Stage 2: clock conversion, exposure midpoint and projection matrices | capture | #9, #12 |
| #14 Height check: stationary ball within ±1 cm | capture | #13 |

## M2: Ball tracking with OpenCV

*Done when:* Ballistic segments fitted on recorded serves; Rerun shows fitted curves over both views.

| Issue | Track | Depends on |
|---|---|---|
| #15 Ballistic segment fit from both cameras' 2D detections | ball | #3 |
| #16 Split the ball track into drop / post_bounce / outgoing | ball | #15 |
| #17 BallDetector protocol + OpenCvBallDetector | ball | #2, #10 |
| #18 Stage 3: serve segmentation | capture | #13, #10 |
| #19 Rerun viewer: detections and fitted curves over both views | ball | #15, #17, #13 |
| #20 Single-camera fallback fit for one-view segments | ball | #15 |
| #21 Spike: far-camera occlusion and the net-centre fallback camera (spike) | body | #10, #17 |

## M3: Hit, contact and verdict (ball only)

*Done when:* Contact found by path intersection with a fixed waist height; throws and missed swings rejected.

| Issue | Track | Depends on |
|---|---|---|
| #22 Stage 6: hit rules → NOT_A_SERVE with reasons | ball | #16 |
| #23 Contact by path intersection, with frame-window fallback | ball | #16 |
| #24 Stage 7: judge with fixed waist height | ball | #23, #22 |
| #25 Stage 8 storage + end-to-end offline runner | ball | #24, #18 |

## M4: Pose and waist

*Done when:* Waist height from the skeleton; foot check working.

| Issue | Track | Depends on |
|---|---|---|
| #26 Spike: which pose model for side views (RTMPose vs MediaPipe) (spike) | body | - |
| #27 2D pose wrapper producing Keypoints2D | body | #26, #2 |
| #28 Skeleton triangulation + temporal smoothing | body | #27, #13 |
| #29 Waist height and per-player offset calibration | body | #28 |
| #30 Foot check, hitting wrist and skeleton waist into the pipeline | body | #29, #24 |

## M5: WASB detector

*Done when:* Fine-tuned, swapped in, compared with OpenCV on the labelled set.

| Issue | Track | Depends on |
|---|---|---|
| #31 Ball labelling tool (centre of the blur streak) | body | #2 |
| #32 WASB-SBDT running on our frames (pretrained baseline) (spike) | body | #31, #10 |
| #33 Fine-tune WASB on PadelTracker100, then our labels | body | #32 |
| #34 WasbBallDetector behind the BallDetector interface | body | #33, #17 |

## M6: Umpire screen and replay

*Done when:* three.js replay driven by the per-serve JSON.

| Issue | Track | Depends on |
|---|---|---|
| #35 Publish verdicts over WebSocket + umpire screen | capture | #25 |
| #36 three.js 3D replay from the per-serve JSON | body | #25 |

## M7: Evaluation

*Done when:* Metrics in §11 on the full test set, results written up.

| Issue | Track | Depends on |
|---|---|---|
| #37 Record and label the full demo-room test set | capture | #14, #31 |
| #38 Eval runners and metrics | ball | #25, #37 |
| #39 Tune k and thresholds; write up results | ball | #38, #34, #30 |
