# Umpire screen plan: one screen, cameras in the middle

Agreed and built 2026-12-12 (scripts/pages/umpire.js, styles/umpire.css).

## Layout

```
┌──────────────────────────────────────────────────────────────┐
│ ● Connected     Serve 3 · first serve             ⚙ Setup  ≡ │  thin status bar
├──────────────────────────────┬───────────────────────────────┤
│                              │                               │
│     LEFT CAMERA (live)       │     RIGHT CAMERA (live)       │  both cameras, large,
│     ball trail / skeleton    │                               │  always visible
│                              │                               │
├──────────────────────────────┴───────────────────────────────┤
│   [  READY  ]        ← one strip that changes with the state │
└──────────────────────────────────────────────────────────────┘
```

The umpire always sees both cameras, so they know the court is in view.

## States

| State | Strip / card | Cameras |
|---|---|---|
| Not armed | big **Ready** button | live |
| Watching | "Watching for the serve", pulsing dot, **Cancel** | live |
| Ball moving | **Ball moving · 12 sightings** | live, ball trail on |
| Hit seen, judging | **Judging · 60 / 120 frames** with a progress bar | live (overlays paused: the judge gets the GPU) |
| Verdict | **card covering the cameras**: FAULT / LEGAL / NO SERVE, height above the waist and the reason, gauge needle. Buttons: **Replay ▶**, **Overrule** (e.g. "continue play"), **Next serve** | hidden behind the card |
| Replay | the tiles play that serve's clips (half speed, trail, contact hold), with a **3D** tab for the rendered replay; **Back** | replay |

- The verdict **stays up until the umpire presses Next serve or Dismiss**: no timeout. The umpire can disagree and overrule before moving on.
- Next serve re-arms (Ready) for the next serve.

## What happens to today's pages

- **Live view** (`#live`): folded into this screen; the Skeleton and Ball switches become a small menu on the cameras.
- **Call** (`#call`): becomes this screen; the full-screen sky and sightlines go, the gauge needle stays on the verdict card.
- **Replay** (`#replay/...`): no separate page; it plays in the same tiles. Compare view is dropped.
- **Setup** and **Serves list**: unchanged, reached from the top bar.

## Server support needed

- `/watching` reports `stage`, `sightings` (done) and judging progress: frames judged / total.
- `/serves/<id>/clip/<side>.mp4` (done, PR #120) and the 3D render (`tools/replay`, PR #67) for Replay.
