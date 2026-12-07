# Pose model comparison

Which 2D pose model stage 4 should use (issue #26). We ran three models on the same clip and
compared speed, how often each joint is found confidently, and where the joints land.

## Models tried

| Model | Version | How we ran it | Licence |
|---|---|---|---|
| RTMPose | RTMPose-m (body7, 256 × 192) with a YOLOX-tiny person detector | rtmlib, onnxruntime; detector on the CPU every 5th frame, pose model on the Mac GPU (CoreML) | Apache-2.0 |
| MediaPipe | Pose Landmarker full (33 landmarks) | mediapipe 1.3.0 Tasks API, video mode, CPU | Apache-2.0 |
| YOLO-pose | YOLO11m-pose (COCO-17) | ultralytics 8.4, Mac GPU (MPS) | AGPL-3.0 |

RTMPose and YOLO-pose output the COCO-17 order, which `COCO_17_JOINT_INDEX` in
`server/detect/pose.py` already maps. MediaPipe needs its own 33-landmark map.

## Test clip

- 15 s from a MacBook webcam, 1920 × 1080 at about 30 fps, 447 frames.
- One player, full body in view, about 3–4 m away, doing serve motions side-on to the camera
  with a racket and ball: drop, swing, follow-through.
- Each model ran on every frame. A joint counts as confident at a score of 0.5 or more, the
  `min_joint_confidence` in `config/judge.yaml`.

## Results

| | RTMPose | MediaPipe | YOLO-pose |
|---|---|---|---|
| Speed (frames per second, MacBook) | **70** | 63 | 17 |
| Person found | 447 / 447 | 447 / 447 | 447 / 447 |
| Elbows confident | **96–100%** | 71–72% | 93% |
| Wrists confident | 91–94% | 78–82% | **93–96%** |
| Nose, shoulders, hips, knees, ankles confident | 100% | 94–100% | 100% |

- Where both RTMPose and MediaPipe found a joint, their positions agreed within a median of
  5–10 px for every joint, so their accuracy on placed joints is similar.
- MediaPipe loses confidence on elbows and wrists in about one frame in four. Wrists matter
  because the hit rules use the hitting wrist.
- YOLO-pose matches RTMPose on reliability but ran about 4× slower here; the first frames
  include model start-up, so the true gap may be smaller.

## Recommendation

**RTMPose.** It is the fastest, as reliable as YOLO-pose on arms, Apache-2.0 licensed, and
already matches our code's joint order. YOLO-pose is the fallback if RTMPose struggles on court
footage; check the AGPL licence before using it.

## Limits of this test

- Accuracy was judged from overlays and confidence scores. No frames were hand-labelled with
  the true joint positions.
- One player, one indoor room, one camera. Court footage at 7–9 m, with glass reflections and a
  partner in view, still needs checking once the rig records (#10).
- The speed numbers are from a MacBook. The server runs on an NVIDIA GPU, where all three
  will be faster.

## Video

[`media/pose-model-comparison.mp4`](media/pose-model-comparison.mp4): the clip with each model's
skeleton side by side (RTMPose blue, MediaPipe red, YOLO-pose green). On this clip the three look
nearly identical, which is why the choice comes down to speed, licence and fit with our code.

Full-resolution versions of each model alone are kept locally in `data/pose-comparison/`, which
git ignores because the files are large.
