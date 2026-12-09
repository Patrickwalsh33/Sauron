# Sauron umpire screens

The tablet app the umpire uses beside the court, and a call-only screen for spectators.
Plain HTML, CSS and ES modules; no build step. three.js r187 is loaded from jsDelivr through the import map in `index.html` and `screen.html`.

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory ui   # from the repository root
```

- `http://127.0.0.1:8080/` is the umpire app.
- `http://127.0.0.1:8080/?sample` is the same app with four example serves (`fixtures/verdicts.json`), nothing saved to the real log.
- `http://127.0.0.1:8080/screen.html` is the spectator screen.

Tests: `node --test ui/tests/*.mjs`.

## Pages

The layout is designed at 1180 × 820 and scaled with the window; extra width or height goes to the layout. A small menu sits top centre on every page, and every page has a "‹ Back" in the bottom-left.

| Route | Page |
|---|---|
| `#welcome` | Title poster and how many setup checks pass |
| `#setup` | Checklist: cameras, lens, court, height |
| `#cameras`, `#lens/<side>`, `#court/<side>`, `#height`, `#start` | One page per check, then "Ready to judge" |
| `#call` | The live call: Fault, Legal/Let, Your call, Not judging; back to Ready (racket rally, last call) 15 s after each call |
| `#replay/<left\|right\|3d\|compare>/<serve id>` | Each camera's clip, the 3D rebuild (on request), or all three with their readings |
| `#live` | Both cameras live |
| `#serves` | Every serve this session, with replay links and CSV export |

## Code

| Path | What it does |
|---|---|
| `scripts/call.js`, `checks.js`, `store.js` | Pure logic: the words for a call, pass/fail of each check, the serve log and serve number. Tested. |
| `scripts/sources.js`, `feed.js` | Every server address in one place; the `/events` feed and sending the umpire's call |
| `scripts/pages/*.js` | One module per page; each `render(state)` returns HTML |
| `scripts/main.js`, `viewer.js` | The shells: routing, polling, taps (`index.html` / `screen.html`) |
| `scripts/models.js`, `stage.js` | The 3D ball; scaling the stage to the window |
| `styles/tokens.css`, `app.css` | Colours and fonts; every page's layout |

## Data the screens expect

Only `/events` exists today. Every other source below is a contract: until the server answers it, the screen shows
"Waiting for <address>" or a dash, and it fills in by itself once the endpoint is built.

| Address | Used on | Shape |
|---|---|---|
| `GET /events` (SSE, exists) | Call, Serves, Live | `{ serve_id, saved_s, verdict: { result, margin_m, reasons[] }, best_camera?, cameras? }` |
| `POST /serves/<id>/call` | Call | body `{ call: "LEGAL" \| "FAULT" \| "LET" \| null }` |
| `GET /status` | Setup, Live | `{ cameras: { left: { connected, fps }, right: {…} }, cameras_apart_ms, exposure_ms, serve_area_in_view }` |
| `GET /calibration` | Lens, Court, Height | `{ lens: { left: {…}, right: {…} }, court: { left: { points[] }, right }, height: { heights[] } }` |
| `GET /cameras/<side>/live.mjpg` | Setup, Live | MJPEG stream |
| `GET /serves/<id>/clip/<side>.mp4` | Replay | that camera's recording of the serve |
| `POST /serves/<id>/replay` | Replay | builds the 3D video (~15 s); 200 when ready |
| `GET /serves/<id>/replay.mp4` | Replay | the 3D rebuild |

Fields in more detail:

- `margin_m` is waist height minus contact height: positive is below the waist (legal). `null` when Sauron could not measure.
- `cameras.<side>` on a serve: `{ contact: { x, y }, waist_y, height_above_waist_m }`, positions as fractions of the picture.
  Draws the waist line, contact ring and gap on each camera clip, and the per-camera reading in Compare.
- `calibration.lens.<side>`: `{ rms_px, coverage, views, views_needed, tilts_done, tilts_needed, distances_done,
  distances_needed, still_need, instruction, cells_seen[16] }`.
- `calibration.court.<side>.points[]`: `{ name, x, y, error_px }`, `x`/`y` as fractions of the picture.
- `calibration.height.heights[]`: `{ target_m, error_m }`, `error_m` null while measuring.

Pass limits (`scripts/checks.js`, mirroring `config/calibration.yaml`): lens ≤ 0.5 px over ≥ 75 % of the picture;
court points ≤ 2 px; height ±1 cm; cameras within 1 ms; the three replay readings within 1 cm of each other.

## Credits

- Sky photo (`assets/photos/open-sky.jpg`): Unsplash, photo 1544264747, Unsplash License.
- Player cut-outs (`assets/cutouts/`): source to be confirmed before this merges.
- Fonts: see `assets/fonts/README.md`. three.js r187 (MIT) loads from jsDelivr.
