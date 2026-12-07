"""Single source of truth for the roadmap: writes docs/ROADMAP.md and, with --create, the GitHub
milestones, labels and issues.

    python tools/roadmap/roadmap_issues.py                      # dry run: write docs/ROADMAP.md only
    python tools/roadmap/roadmap_issues.py --create capture=<login> ball=<login> body=<login>

ponytail: one-shot bootstrap. Not idempotent: running --create twice makes duplicates. After the
first run, GitHub is the source of truth; edit issues there, not here.
"""
import json
import pathlib
import subprocess
import sys

REPO = "Patrickwalsh33/Sauron"
ROOT = pathlib.Path(__file__).resolve().parents[2]

MILESTONES = {
    "M0": ("Foundation + two-camera recording rig", "Repo and contracts in place. Both Pis stream with sensor timestamps; server records both streams; no dropped frames over 5 minutes."),
    "M1": ("Calibration", "Stationary ball height within ±1 cm."),
    "M2": ("Ball tracking with OpenCV", "Ballistic segments fitted on recorded serves; Rerun shows fitted curves over both views."),
    "M3": ("Hit, contact and verdict (ball only)", "Contact found by path intersection with a fixed waist height; throws and missed swings rejected."),
    "M4": ("Pose and waist", "Waist height from the skeleton; foot check working."),
    "M5": ("WASB detector", "Fine-tuned, swapped in, compared with OpenCV on the labelled set."),
    "M6": ("Umpire screen and replay", "three.js replay driven by the per-serve JSON."),
    "M7": ("Evaluation", "Metrics in §11 on the full test set, results written up."),
}

TRACKS = {
    "capture": ("Capture & calibration", "0e8a16", "Pi nodes, network, ingest, sync, calibration, segmentation; later the umpire screen and test-set recording"),
    "ball": ("Ball & verdict", "1d76db", "Synthetic data, ball detection, ballistic fit, hit rules, contact, judge, storage, evaluation"),
    "body": ("Body & ML", "b60205", "Repo scaffold, pose, skeleton, waist, foot check, labelling, WASB, 3D replay"),
}
EXTRA_LABELS = {"spike": ("fbca04", "Time-boxed investigation of an open question; ends with a written answer")}

# (key, milestone, track, extra labels, title, architecture ref, what, done-when, depends-on keys)
ISSUES = [
    # ---- M0: foundation (all three, week 1) ----
    ("scaffold", "M0", "body", [], "Repo scaffold, tooling and CI", "§10",
     ["Create the §10 layout with empty packages.", "`pyproject.toml` (Python 3.11), ruff, pytest, `.gitignore` for `data/`.",
      "GitHub Actions: ruff + pytest on every PR.", "PR template that links the issue (`Closes #n`)."],
     ["`pytest` and `ruff` pass in CI on an empty test", "Branch protection on `main`: PR + 1 review + green CI"], []),
    ("contracts", "M0", "ball", [], "common/: data contracts, world frame and config loading", "§6, §10",
     ["Frame message and all pipeline dataclasses from §6, with JSON (de)serialisation for storage.",
      "World-frame constants and geometry helpers (project, triangulate).",
      "Loaders for `config/cameras/*.yaml`, `court.yaml`, `judge.yaml`; every threshold lives in `judge.yaml`."],
     ["Round-trip JSON test for every dataclass", "Reviewed by all three people (this is the contract everyone codes against)"], ["scaffold"]),
    ("synthetic", "M0", "ball", [], "Synthetic two-camera serve generator", "§11",
     ["Generate a known 3D serve (drop, bounce, post_bounce, hit, outgoing) and project it into two virtual cameras at the planned poses.",
      "Add 2 px noise, a half-frame offset between cameras, and optional dropped detections.",
      "Output `BallDetection2D` lists plus ground truth. This lets ball work start before the rig exists."],
     ["`tools/` script + a pytest fixture other tests can use"], ["contracts"]),
    ("node-capture", "M0", "capture", [], "Pi node: Picamera2 capture with fixed controls and H.264", "§4",
     ["1296 × 972 at 46 fps; fixed exposure (≤ 2 ms), analogue gain, white balance and frame duration at start-up.",
      "Hardware H.264 encode. Read `SensorTimestamp` from the request metadata per frame."],
     ["Measured frame rate is 46 fps over 60 s with no frame-duration drift", "Settings live in config, not code"], ["scaffold"]),
    ("node-transport", "M0", "capture", [], "Pi node: per-frame header + ZeroMQ transport", "§5, §6",
     ["Frame message (camera_id, frame_number, sensor_timestamp_ns, exposure_us, frame_duration_us, payload) over ZeroMQ.",
      "Pick PUB/SUB or PUSH/PULL and note why in the PR."],
     ["Server-side test receiver prints headers and detects a gap in `frame_number`"], ["node-capture", "contracts"]),
    ("node-ringbuffer", "M0", "capture", [], "Pi node: 10 s ring buffer + rolling local recording", "§4",
     ["In-memory ring buffer of the last 10 s; rolling on-disk recording so a network drop does not lose a serve."],
     ["Pulling the network cable for 5 s loses no frames from the local recording"], ["node-capture"]),
    ("network", "M0", "capture", [], "Network: PoE switch, wired Pis, chrony with server as source", "§4, §5",
     ["Gigabit switch, PoE HAT on each Pi, no Wi-Fi.", "chrony on each Pi using the server as its source; log the measured offset."],
     ["Offset log shows sub-millisecond sync over 10 minutes", "Setup steps written in `node/README.md`"], []),
    ("spike-stagger", "M0", "capture", ["spike"], "Spike: libcamera software camera sync on OV5647 (half-frame stagger)", "§4, §13",
     ["Does libcamera's software camera sync work with the OV5647 on a Pi 4, and can it hold a half-frame offset?",
      "Time-box: 2 days. If no, run free and record each camera's phase."],
     ["Written answer in the issue, with measured phase over 5 minutes"], ["node-capture", "network"]),
    ("ingest", "M0", "capture", [], "Stage 1: server ingest, decode and recording", "§7 stage 1",
     ["One receiver per camera; decode H.264 (PyAV or OpenCV/FFmpeg).",
      "Per-camera buffer keyed by `sensor_timestamp_ns`; flag `frame_number` gaps; record every stream to disk."],
     ["**M0 exit:** both streams recorded for 5 minutes with zero dropped frames", "Recorded files replay through the same code path offline"],
     ["node-transport"]),
    ("dev-clips", "M0", "capture", [], "Record first development clips in the demo room", "§11",
     ["Even before calibration is perfect: ~20 serves (both hands), a few throws, catches and missed swings, a stationary ball.",
      "Put them on the shared drive under `data/raw/`; note the session layout in the issue."],
     ["Clips available to all three people for M2 and M4 work"], ["ingest"]),

    # ---- M1: calibration ----
    ("calib-lens", "M1", "capture", [], "Lens calibration with ChArUco", "§8",
     ["`calib/` script: ChArUco capture and intrinsics/distortion per camera, saved to `config/cameras/<camera_id>.yaml`. Tape the focus ring afterwards."],
     ["Reprojection error reported, under 0.5 px"], ["scaffold", "contracts"]),
    ("calib-pose", "M1", "capture", [], "Camera pose calibration from court / floor-grid points", "§8",
     ["solvePnP from known floor points (service line ends, centre line, corners, side glass end; taped grid in the demo room)."],
     ["Pose saved to camera yaml; reprojected court lines overlay correctly in both views"], ["calib-lens"]),
    ("sync", "M1", "capture", [], "Stage 2: clock conversion, exposure midpoint and projection matrices", "§7 stage 2",
     ["Sensor timestamps → server clock via the chrony offset; frame time = exposure midpoint.",
      "Per-session offset check with an LED flash or dropped ball.", "Expose a projection matrix `P` per camera."],
     ["Shared visual event lands within 1 ms across cameras after correction"], ["ingest", "calib-pose"]),
    ("height-check", "M1", "capture", [], "Height check: stationary ball within ±1 cm", "§8",
     ["Pole marked every 10 cm; ball held still at measured heights; triangulate from both cameras."],
     ["**M1 exit:** stationary ball height within ±1 cm at every measured height"], ["sync"]),

    # ---- M2: ball tracking ----
    ("ball-fit", "M2", "ball", [], "Ballistic segment fit from both cameras' 2D detections", "§7 stage 5",
     ["Minimise reprojection error of `p(t) = p0 + v0·t + ½·g·t²` over each camera's own timestamps; drag term only if residuals need it.",
      "Return `BallSegment3D` with covariance and residual; reject detections far from the curve in either camera."],
     ["On synthetic data (2 px noise, half-frame offset), p0 within 1 cm and v0 within 0.1 m/s"], ["synthetic"]),
    ("ball-split", "M2", "ball", [], "Split the ball track into drop / post_bounce / outgoing", "§7 stage 5",
     ["Detect breaks at bounces and the hit; produce the segment sequence."],
     ["Synthetic serves split correctly; missed swing yields no hit break"], ["ball-fit"]),
    ("ball-opencv", "M2", "ball", [], "BallDetector protocol + OpenCvBallDetector", "§7 stage 4",
     ["`BallDetector` protocol; background subtraction (median or MOG2), HSV yellow threshold, 7–17 px size/roundness filter, at most one candidate per frame.",
      "All thresholds in `judge.yaml`."],
     ["Runs on the dev clips; detection rate per camera reported in the PR"], ["contracts", "dev-clips"]),
    ("segment", "M2", "capture", [], "Stage 3: serve segmentation", "§7 stage 3",
     ["Motion in an ROI behind the service line + a ball-coloured blob that falls and bounces.",
      "Output a serve clip from both cameras: 0.5 s before the drop to 0.5 s after the ball crosses the service line."],
     ["Finds every serve in the dev clips with no more than 1 false trigger per 5 minutes"], ["sync", "dev-clips"]),
    ("rerun", "M2", "ball", [], "Rerun viewer: detections and fitted curves over both views", "§9",
     ["`tools/` viewer logging frames, 2D detections, reprojected fitted curves and the 3D track."],
     ["**M2 exit:** fitted curves shown over both views on recorded serves"], ["ball-fit", "ball-opencv", "sync"]),
    ("ball-single-cam", "M2", "ball", [], "Single-camera fallback fit for one-view segments", "§7 stage 5",
     ["Fit from one camera using the court floor and the server's feet for distance; mark lower confidence."],
     ["Synthetic test with one camera dropped returns a lower-confidence fit within 5 cm"], ["ball-fit"]),
    ("spike-occlusion", "M2", "body", ["spike"], "Spike: far-camera occlusion and the net-centre fallback camera", "§2, §13",
     ["On real footage, how often does the server's body block the far camera on face-on serves? Decide whether the net-centre fallback camera is needed."],
     ["Written answer with the share of serves affected and a go/no-go on the third camera"], ["dev-clips", "ball-opencv"]),

    # ---- M3: hit, contact, verdict ----
    ("hit-rules", "M3", "ball", [], "Stage 6: hit rules → NOT_A_SERVE with reasons", "§7 stage 6",
     ["Implement every rule in the stage 6 table; failed rule goes into `reasons`.",
      "Wrist-distance rule takes wrists as input; until M4 use a stub so the rest works ball-only."],
     ["Synthetic throw, catch and missed swing give NOT_A_SERVE", "Throws and missed swings in the dev clips rejected"], ["ball-split"]),
    ("contact", "M3", "ball", [], "Contact by path intersection, with frame-window fallback", "§7 stage 6",
     ["Least-squares meeting time of post_bounce and outgoing within the frame gap; height from post_bounce; propagate covariance to `height_sigma_m`.",
      "Fallback: frame window when fewer than 2–3 outgoing frames are usable."],
     ["Synthetic contact height within 1 cm and a sensible sigma for both methods"], ["ball-split"]),
    ("judge", "M3", "ball", [], "Stage 7: judge with fixed waist height", "§7 stage 7",
     ["LEGAL / FAULT / UNCERTAIN with `k` from `judge.yaml` (start k = 2); fixed waist height until M4.", "Write `Verdict` with reasons."],
     ["Unit tests for all four outcomes"], ["contact", "hit-rules"]),
    ("store-runner", "M3", "ball", [], "Stage 8 storage + end-to-end offline runner", "§7 stage 8",
     ["Per-serve folder: raw clips, detections, segments, skeleton, contact, verdict as JSON.",
      "CLI: run the full pipeline on a recorded session folder."],
     ["**M3 exit:** one command turns a dev-clip session into per-serve verdict folders"], ["judge", "segment"]),

    # ---- M4: pose and waist ----
    ("spike-pose", "M4", "body", ["spike"], "Spike: which pose model for side views (RTMPose vs MediaPipe)", "§7 stage 4, §13",
     ["Compare wrist and hip accuracy and speed on our side-view frames (can start on phone video before the rig exists)."],
     ["Written recommendation with a few hand-labelled frames as evidence"], []),
    ("pose-2d", "M4", "body", [], "2D pose wrapper producing Keypoints2D", "§7 stage 4",
     ["Run the chosen model per camera; keep hips, knees, ankles, wrists, elbows, shoulders with confidences."],
     ["Runs on the dev clips for both cameras"], ["spike-pose", "contracts"]),
    ("skeleton", "M4", "body", [], "Skeleton triangulation + temporal smoothing", "§7 stage 5",
     ["Triangulate each joint from both views per time step, then smooth over time → `Skeleton3D`."],
     ["Bone lengths stable within 3 cm across a serve"], ["pose-2d", "sync"]),
    ("waist", "M4", "body", [], "Waist height and per-player offset calibration", "§7 stage 5, §8, §13",
     ["Waist = hip midpoint Z + per-player offset from the 2 s standing calibration with the pole.",
      "Write down how we define the waist against the FIP wording (open question)."],
     ["Waist matches the pole mark within 2 cm for each of us"], ["skeleton"]),
    ("body-into-judge", "M4", "body", [], "Foot check, hitting wrist and skeleton waist into the pipeline", "§7 stages 6–7",
     ["Foot check: at least one ankle within threshold of the floor at contact.",
      "Replace the wrist stub in hit rules and the fixed waist in the judge."],
     ["**M4 exit:** verdicts use skeleton waist; foot check working on the dev clips"], ["waist", "judge"]),

    # ---- M5: WASB ----
    ("label-tool", "M5", "body", [], "Ball labelling tool (centre of the blur streak)", "§7 stage 4, §11",
     ["Quick `tools/` labeller for ball position per frame per camera, plus serve-level labels (verdict, contact height reference)."],
     ["Exports labels the eval runner and WASB fine-tuning can both read"], ["contracts"]),
    ("wasb-baseline", "M5", "body", ["spike"], "WASB-SBDT running on our frames (pretrained baseline)", "§7 stage 4, §13",
     ["Get WASB running; test pretrained weights on our 46 fps frames and the 7 px far-camera ball."],
     ["Detection rate on our labelled frames reported vs OpenCV"], ["label-tool", "dev-clips"]),
    ("wasb-finetune", "M5", "body", [], "Fine-tune WASB on PadelTracker100, then our labels", "§7 stage 4",
     ["Two-stage fine-tune; keep training config and weights path in the repo, weights out of git."],
     ["Fine-tuned model beats the pretrained baseline on our held-out frames"], ["wasb-baseline"]),
    ("wasb-detector", "M5", "body", [], "WasbBallDetector behind the BallDetector interface", "§7 stage 4",
     ["Drop-in implementation selectable from config."],
     ["**M5 exit:** pipeline runs with either detector; comparison table in the PR"], ["wasb-finetune", "ball-opencv"]),

    # ---- M6: umpire screen and replay ----
    ("publish-ws", "M6", "capture", [], "Publish verdicts over WebSocket + umpire screen", "§7 stage 8, §9",
     ["WebSocket server pushes each new verdict; minimal umpire page shows verdict, margin and uncertainty."],
     ["A verdict appears on the umpire screen within 2 s of the serve clip ending"], ["store-runner"]),
    ("replay", "M6", "body", [], "three.js 3D replay from the per-serve JSON", "§9",
     ["Court model, 3D skeleton, ball trail, see-through waist plane, freeze at contact with verdict and margin. No vision code in the front end."],
     ["**M6 exit:** any stored serve folder replays in the browser"], ["store-runner"]),

    # ---- M7: evaluation ----
    ("test-set", "M7", "capture", [], "Record and label the full demo-room test set", "§11",
     ["Every clip type in the §11 table, plus a contact-height reference (high-speed phone from the side or a marked backdrop)."],
     ["Test set labelled and frozen; README lists counts per clip type"], ["height-check", "label-tool"]),
    ("eval-runner", "M7", "ball", [], "Eval runners and metrics", "§11",
     ["`eval/`: detection rate and pixel error per camera (OpenCV vs WASB), contact-height error, verdict accuracy, UNCERTAIN share, false hits."],
     ["One command produces the metrics table for the test set"], ["store-runner", "test-set"]),
    ("tune-writeup", "M7", "ball", [], "Tune k and thresholds; write up results", "§11",
     ["Tune `judge.yaml` on a split of the test set, report on the held-out part. Write up for the report."],
     ["**M7 exit:** results section drafted and reviewed by all three"], ["eval-runner", "wasb-detector", "body-into-judge"]),
]


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout.strip()


def render(numbers):
    ref = lambda k: f"#{numbers[k]}" if k in numbers else f"`{k}`"
    out = ["# Roadmap", "",
           "Generated from `tools/roadmap/roadmap_issues.py`. Build reference: [ARCHITECTURE.md](ARCHITECTURE.md). "
           "Live progress: the repo's Issues, Milestones and Project board.", "", "## Tracks", "",
           "| Track | Owns |", "|---|---|"]
    out += [f"| **{name}** (`track:{k}`) | {owns} |" for k, (name, _, owns) in TRACKS.items()]
    out += ["", "## Critical path", "",
            "`scaffold → contracts → synthetic → ball-fit → ball-split → contact → judge → store-runner → eval-runner`. "
            "Hardware (M0–M1) runs alongside it: the ball track starts on synthetic data and the body track on phone "
            "video, so nobody waits for the rig.", ""]
    for m, (name, done) in MILESTONES.items():
        out += [f"## {m}: {name}", "", f"*Done when:* {done}", "", "| Issue | Track | Depends on |", "|---|---|---|"]
        for key, ms, track, extra, title, *_ , deps in ISSUES:
            if ms == m:
                tag = " (spike)" if "spike" in extra else ""
                out.append(f"| {ref(key)} {title}{tag} | {track} | {', '.join(map(ref, deps)) or '-'} |")
        out.append("")
    (ROOT / "docs" / "ROADMAP.md").write_text("\n".join(out))


def create(owners):
    for m, (name, done) in MILESTONES.items():
        gh("api", f"repos/{REPO}/milestones", "-f", f"title={m}: {name}", "-f", f"description={done}")
    for k, (name, color, owns) in TRACKS.items():
        gh("label", "create", f"track:{k}", "--repo", REPO, "--color", color, "--description", owns[:100], "--force")
    for k, (color, desc) in EXTRA_LABELS.items():
        gh("label", "create", k, "--repo", REPO, "--color", color, "--description", desc, "--force")

    numbers = {}
    for key, ms, track, extra, title, arch, what, done, deps in ISSUES:
        assert all(d in numbers for d in deps), f"{key}: dependency must be created first"
        body = [f"**Milestone:** {ms} · **Track:** {TRACKS[track][0]} · **Architecture:** {arch}", "",
                *[f"- {w}" for w in what], "", "### Done when", *[f"- [ ] {d}" for d in done]]
        if deps:
            body += ["", "### Depends on", *[f"- #{numbers[d]}" for d in deps]]
        args = ["issue", "create", "--repo", REPO, "--title", title, "--body", "\n".join(body),
                "--milestone", f"{ms}: {MILESTONES[ms][0]}", "--label", f"track:{track}"]
        for label in extra:
            args += ["--label", label]
        if owners.get(track):
            args += ["--assignee", owners[track]]
        url = gh(*args)
        numbers[key] = int(url.rsplit("/", 1)[1])
        print(f"#{numbers[key]:<3} {title}")
    (pathlib.Path(__file__).with_name("issue_numbers.json")).write_text(json.dumps(numbers, indent=1))
    return numbers


if __name__ == "__main__":
    keys = [i[0] for i in ISSUES]
    assert len(keys) == len(set(keys)), "duplicate issue key"
    numbers = {}
    if "--create" in sys.argv:
        owners = dict(a.split("=", 1) for a in sys.argv[2:])
        assert set(owners) <= set(TRACKS), f"tracks are {list(TRACKS)}"
        numbers = create(owners)
    render(numbers)
    print(f"{len(ISSUES)} issues, wrote docs/ROADMAP.md")
