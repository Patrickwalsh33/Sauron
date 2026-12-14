# Serve state machine: plan

Drafted and built 2026-12-13 (steps 1-4; step 5, tuning, needs labelled serves).

## Why

All 12 serves recorded on 2026-12-12 come out NOT A SERVE on `main`, and 9 of 12 with #127.
Two separate pieces decide what the ball did, and they disagree:

| Piece | Works on | Said "bounce then hit" |
|---|---|---|
| Live trigger (`server/segment/live_serve.py`) | 2D, each camera | 12 of 12 |
| Offline judge (`track_split` / #127 `velocity_jump`) | 3D path | 0 of 12 / 3 of 12 |

3D carries every error at once: triangulation, camera timing and the 5–6 px disagreement between
the cameras. A bounce that is a clean turn upward in one camera's picture becomes a wobble in 3D.

## The idea

One state machine decides **what happened**, in 2D, on each camera. 3D only **measures** the
contact height at the moment the state machine picked.

```
IDLE -> HELD -> DROPPED -> BOUNCED -> STRUCK -> (judge) -> IDLE
              \_ (drop seen without HELD) _/      |
                         BOUNCED -> caught -> HELD (a dribble)
```

Ported from `cv-hackathon/pi/fsm.py`, which solved this on one camera.

### States and their tests (image v grows downwards)

| State | Enters when | Leaves |
|---|---|---|
| IDLE | start, after a cancel | HELD: ball slow (< held_max_px_s) for held_frames, near a wrist or above the hips |
| HELD | above | DROPPED: falling and speeding up for drop_frames. Cancel: lost or held_timeout_s |
| DROPPED | above, or straight from IDLE when a drop is seen | BOUNCED: turns from falling to rising. The **first** sharp change after a drop is always the bounce, never a hit |
| BOUNCED | above; also inferred when a falling ball is lost and comes back rising | STRUCK: a change in the path above the floor zone. A change in the floor zone is another bounce. Slow for caught_frames: back to HELD |
| STRUCK | above | Confirmed after post_hit_s by a two-curve fit near the trigger (hackathon `find_kick`); no real change: back to BOUNCED |

Floor zone: within floor_frac of body height above the ankles (pose), or within a few ball radii
of the first bounce's height.

### Two cameras

Each camera runs its own machine. The serve counts when **either** reaches STRUCK after BOUNCED.
Contact time: the agreeing estimate. If both reached STRUCK and their contact times differ by more
than contact_agree_s (about 3 frames), the call goes to the umpire as UNCERTAIN.

### Live and offline: the same code

- **Live:** fed the live WASB sightings (~17 a second per camera) plus the 5-a-second skeleton.
  Replaces `LiveServe`'s bounce/hit tests. STRUCK = judge the clip around it.
- **Offline:** the same machine re-runs on every frame of the clip (46 a second), which pins the
  contact frame. The judge no longer asks "was there a serve?" from 3D.

### Where 3D comes in

1. Contact height: #127's two-curve fit, **limited to a window around the state machine's
   contact time** and starting after its bounce. This removes #127's risk of taking the
   bounce itself for the hit.
2. Waist height from the skeleton, as now.
3. A contact below the floor zone or with too few 3D points: UNCERTAIN, to the umpire.

## Build steps

| # | Step | Time |
|---|---|---|
| 1 | `rejudge` command: re-run the judge on every `data/serves/*` folder and print a table against labels in `data/serves/labels.yaml` | 30 min |
| 2 | `server/segment/serve_fsm.py`: port the hackathon machine to `BallDetection2D` and our skeleton; tests ported from `pi/tests/test_fsm.py` | 1.5 h |
| 3 | Offline: run it per camera in `pipeline.run_serve`; replace the "was it a serve" decision; keep #127's fit for the height, windowed | 1 h |
| 4 | Live: `LiveServe` uses the machine; the umpire strip shows its state (Held / Dropped / Bounced / Hit) | 45 min |
| 5 | Tune the thresholds on the labelled serves with `rejudge` | 1 h+ |

About 5 hours in all. Steps 1–3 already show whether it works on saved serves.

## Needed from you

- Labels for the 12 saved serves: real serve or not, legal or fault, if known.
- About 20 more labelled serves next session: 10 legal, 8 fault, 2 not a serve (catch, drop).
- #127 merged first; this builds on its two-curve fit.

## Risks

- Live sightings come ~17 a second, not every frame: the live machine is coarser and the
  offline re-run is what pins the contact.
- HELD needs the skeleton; without one, a drop straight from IDLE is still accepted.
- Thresholds are in pixels, so they depend on camera distance. Set them against the ball's
  size in the picture (as the hackathon did with its radius) where possible.
