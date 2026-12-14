# Sauron codebase map

Sauron uses two camera views to judge a padel serve. Start with `server/pipeline.py` to see how the program reaches one verdict. Read `server/run_session.py` next to see where the inputs come from.

## Follow one serve

| Step | Where to read | What happens |
|---|---|---|
| Capture | `client/capture.py` | Each camera node configures the camera, tracks timestamps and records or transmits encoded frames. |
| Record and decode | `server/ingest/` | The receiver accepts camera messages. Recordings can be replayed and decoded into frames. |
| Find serves | `server/run_session.py`, `server/sync/`, `server/segment/` | The session runner estimates camera time offsets, finds serve windows and gathers a clip for each serve. |
| Measure | `server/detect/`, `server/fuse/` | The runner detects the ball and optionally estimates body keypoints. The two camera views supply ball trajectories and a 3D skeleton. |
| Judge | `server/pipeline.py`, `server/contact/`, `server/judge/` | Find a possible strike, check the hit evidence, estimate contact and compare the ball with the player's waist. Foot contact and missing evidence also affect the verdict. |
| Save and display | `server/publish/`, `ui/` | The runner saves a serve record and replay clip. The umpire server exposes saved verdicts to the browser. The operator and spectator have separate pages. |

## Other parts

- `main.py` dispatches commands. Recording, judging a session and starting the umpire server are separate commands.
- `config/` holds camera, court, capture and judging settings. `server/calib/` and `tools/calib/` handle lens calibration, camera pose and height checks.
- `lib/` holds shared types, units, configuration loading, geometry, ballistics, serialisation and transport.
- `ui/scripts/` and `ui/styles/` power the browser app. `ui/mockups/` holds design experiments.
- `tools/` contains calibration, labelling, replay and diagnostic utilities. Some tools in the current checkout are local experiments.
- `tests/` includes unit tests, pipeline tests and synthetic serve generators. The CLI's synthetic-serve command also uses a generator here.
- `data/` is for recordings and outputs. `docs/` contains architecture, roadmap and replay design notes.

## Readability priorities

1. **Session runner.** Keep the main sequence visible in one place. Move per-camera coordinate and timestamp conversion beside the code that prepares detections. Preserve the difference between camera time and shared time.
2. **Hit finding.** `server/segment/serve_machine.py` finds and times the hit in each camera's picture (2D); `server/contact/seen_hit.py` triangulates the ball at that moment for its height (3D). No 3D fit times the hit: it slid 100-250 ms off on saved serves. Check changes on saved serves.
3. **Capture and ingest.** Separate camera controls, recording and capture diagnostics in the client. On the server, separate stored-session I/O from video decoding. Verify timestamp pairing, dropped frames and keyframe recovery.
4. **Calibration and publishing.** Follow one calibration request from HTTP to camera before splitting the live calibration code. Keep the routes, response data and failure cases visible together.
5. **UI and tools.** Trace the operator and spectator pages independently. Check which browser requests have server handlers. Review local replay experiments separately from the application.

Keep changed modules under 200 lines by grouping related work. Use short names for familiar units and explicit names where camera, time or coordinate systems differ. Preserve the existing verdict and its reasons on the same recorded or synthetic input.
