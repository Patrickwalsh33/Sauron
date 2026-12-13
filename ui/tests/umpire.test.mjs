import assert from "node:assert/strict";
import test from "node:test";
import { umpireMoment, verdictOnScreen } from "../scripts/call.js";
import { render } from "../scripts/pages/umpire.js";

const NOW = 1_800_000_000;
const fault = { serve_id: "live_1", number: 3, serveNumber: 1, umpireCall: null, saved_s: NOW - 5, verdict: { result: "FAULT", margin_m: -0.092, reasons: [] } };
const base = { route: "call", isLinked: true, isWatching: true, serves: [], serveNumber: 1, overlays: [], status: null, nowS: NOW, dismissed: null, renders: {} };

test("the strip follows the serve: Ready, watching, ball in play, judging with its progress", () => {
  assert.equal(umpireMoment({ ...base, isLinked: false }).kind, "off");
  assert.equal(umpireMoment({ ...base, isWatching: false }).word, "Press Ready");
  assert.equal(umpireMoment({ ...base, watchStage: "watching" }).kind, "watching");
  assert.equal(umpireMoment({ ...base, watchStage: "ball moving", sightings: 7 }).detail, "7 sightings · the call comes at the hit");
  const judging = umpireMoment({ ...base, watchStage: "judging", judged: 60, toJudge: 120 });
  assert.deepEqual([judging.word, judging.detail, judging.fraction], ["Judging", "60 of 120 frames", 0.5]);
  assert.equal(umpireMoment({ ...base, watchStage: "judging" }).fraction, null); // the frames are still being read
});

test("the verdict stays up until it is put away, and an old one is not brought back", () => {
  assert.equal(verdictOnScreen(fault, null, NOW + 3600 / 4), fault); // no timeout
  assert.equal(verdictOnScreen(fault, "live_1", NOW), null); // dismissed
  assert.equal(verdictOnScreen(fault, null, NOW + 3 * 3600), null); // from hours ago, on a newly opened screen
});

test("both cameras are always live on the umpire screen, with the overlays switched on", () => {
  const page = render({ ...base, overlays: ["ball"] });
  for (const side of ["left", "right"]) assert.ok(page.includes(`data-stream="/cameras/${side}/live.mjpg?ball"`));
  assert.ok(page.includes('data-moment="watching"'));
});

test("a verdict covers the cameras with Replay, Overrule, Dismiss and Next serve", () => {
  const page = render({ ...base, isWatching: false, serves: [fault] });
  assert.ok(page.includes('data-moment="verdict"'));
  assert.ok(page.includes(">Fault</h1>"));
  for (const control of ['href="#replay/both/live_1"', 'data-action="overrule"', 'data-action="dismiss"', 'data-action="next-serve"']) assert.ok(page.includes(control), control);
});

test("a serve Sauron would not call asks the umpire for Legal or Fault", () => {
  const unsure = { ...fault, verdict: { result: "NOT_A_SERVE", margin_m: null, reasons: ["FAIL no strike after a bounce: ..."] } };
  const page = render({ ...base, isWatching: false, serves: [unsure] });
  assert.ok(page.includes('data-call="LEGAL"') && page.includes('data-call="FAULT"'));
});

test("a replay plays both cameras' clips in the tiles, and the 3D one on request", () => {
  const both = render({ ...base, route: "replay", side: "both", serveId: "live_1", serves: [fault] });
  for (const side of ["left", "right"]) assert.ok(both.includes(`src="/serves/live_1/clip/${side}.mp4"`));
  assert.ok(both.includes('href="#call"'));
  const rebuild = render({ ...base, route: "replay", side: "3d", serveId: "live_1", serves: [fault] });
  assert.ok(rebuild.includes('data-action="request-render"'));
  const ready = render({ ...base, route: "replay", side: "3d", serveId: "live_1", serves: [fault], renders: { live_1: "ready" } });
  assert.ok(ready.includes('src="/serves/live_1/replay.mp4"'));
});

test("the ball's steps light up as the serve goes on", async () => {
  const { ballSteps } = await import("../scripts/call.js");
  assert.deepEqual(ballSteps("bounced").map((each) => each.step), ["done", "done", "now", "todo"]);
  assert.deepEqual(ballSteps("idle").map((each) => each.step), ["todo", "todo", "todo", "todo"]);
  assert.equal(ballSteps("struck").at(-1).label, "Hit");
});
