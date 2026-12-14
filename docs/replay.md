# Replay video (#36)

`python main.py replay-video <serve folder>` turns a saved serve into `replay.mp4` in that folder: the serve at real speed, slowing into a freeze on contact while the camera orbits down to waist height side-on, then the waist line with the measured gap, then the verdict card.

## 1. Where it runs

On the server machine, **off the judging path**. Judging a serve never waits for a video. One video takes about 65 s of CPU on a laptop, and serves come every 20 to 30 s, so rendering every serve would only build a queue. The umpire screen had a "Build 3D replay" button for this; it was taken out (2026-12-14) because rendering slowed the server mid-session, so run the command by hand.

Once per machine, `python main.py render-ball` renders the 3D ball model (`tools/replay/ball_model/ball.glb`) in the browser into `data/ball_frames/`, one PNG per degree of turn.

## 2. What accurate means here

| Kind | Requirement | How we meet it |
|---|---|---|
| Geometry | Everything drawn in the judge's own world frame, in metres | The replay reads stage outputs only; nothing is re-estimated |
| Time | Ball and body move at their real, measured times | The timeline is built from the stored timestamps, sampled every 2 ms, with the contact exactly on a sample |
| Height | Contact against waist must look the way the numbers say | An **orthographic** camera that ends side-on, so a centimetre is the same size everywhere; the gap is drawn and labelled |
| Honesty | Never draws what wasn't measured | The trail breaks between fitted flights; the body is hidden across skeleton gaps and missing joints are skipped |

Every call renders: with no contact (not a serve) the video freezes on the last ball sample and skips the waist; with no waist measured it skips the line and gap; a serve from the far half is filmed from the other side so the net stays on the right.

## 3. The court: doubles, FIP dimensions

World frame (ARCHITECTURE.md): origin at the centre of the server's back wall, X across the court, **Y toward the net**, **Z up**, metres. The full court runs from y = 0 to y = 20 m, with the net at y = 10 m.

| Part | Size | Source |
|---|---|---|
| Playing area | 20 m × 10 m, inside measurements, ±0.5% | FIP Rules of Padel 2026 p.4 |
| Net | 10 m long; 0.88 m at the centre rising to 0.92 m at the ends (±5 mm); white top band 5.0–6.3 cm; posts at most 1.05 m high, their outer side on the court's side limits | FIP Rules of Padel 2026 p.5 |
| Service lines | 6.95 m from the net on each side, so 3.05 m from the back wall (y = 3.05 and y = 16.95) | Design doc; `config/court.yaml` |
| Centre line | From the net to the service line and **at least 0.20 m past** it; both halves symmetric | FIP Rules of Padel 2026 p.4; design doc |
| Line width | 5 cm, white or black | FIP Rules of Padel 2026 p.4 |
| Back walls | 4 m in all: 3 m of wall (glass) then 1 m of metal mesh | FIP Rules of Padel 2026 p.6; design doc |
| Side walls (variant 1, stepped; we model this) | From each back wall: a step 3 m high × 2 m long, then a step 2 m high × 2 m long. Variant 2 ("crystal") is a single 3 m × 4 m panel with no step | FIP Rules of Padel 2026 p.6; design doc |
| Side mesh height | Mesh tops each side at **4 m over the first 2 m** from each back wall (1 m of mesh on the 3 m glass step) and at **3 m along the remaining 16 m** (1 m of mesh on the 2 m step, then 3 m of mesh along the centre 12 m ± 0.1 m, symmetric about the net). The 2026 text says "centre 6 meters"; the 2017 text says "centre 16 metres" and its diagram confirms 16, so 6 is a typo | FIP 2026 p.6; FIP 2017 p.8 diagram "Sides, Variant 1" |
| Glass | 12 mm thick, 2 m × 3 m panels, 18 per court | Supplier drawing (image 6): 5 + 5 back + 2 × 4 side = 18, which matches the stepped layout |
| Mesh | Flat, vertical, in line with the inside of the glass; hole diagonal 5–7.08 cm. Panels 1 m × 2 m (supplier) | FIP Rules of Padel 2026 p.6; image 6 |
| Doors | Gaps in the side mesh **right beside the net post**, measured from the net (FIP 2017 p.11 diagrams). Placement is symmetric about the court's centre, so the two sides' doors sit in opposite halves. One per side: 1.05–2.20 m wide × 2.0–2.2 m high (2017 allowed up to 2.00 m wide); two per side: 0.72–1.10 m each. **We draw one 1.5 m × 2.1 m door per side**, mid-range, until the real court is measured | FIP 2026 p.7; FIP 2017 p.11 diagrams; image 5 |
| Cameras | Two, one on each side wall at the end of the side glass (y ≈ 4.3 m, x = ±5 m), 1 m high, level, turned 40° toward the back wall | Design doc, architecture tab |
