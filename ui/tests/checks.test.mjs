import assert from "node:assert/strict";
import test from "node:test";
import { agreement, checksPassed, setupProgress } from "../scripts/checks.js";

const goodLens = { rms_px: 0.31, coverage: 0.81 };
const status = { cameras: { left: { connected: true }, right: { connected: true } }, cameras_apart_ms: 0.4 };

test("with no endpoints yet, every step is still to do", () => {
  assert.deepEqual(setupProgress(null, null), { cameras: "todo", lens: "todo", ball: "todo", position: "todo" });
});

test("a ball clip labelled part way needs finishing, and judging does not wait for it", () => {
  const ball = { left: { frames: 150, labelled: 150 }, right: { frames: 150, labelled: 40 } };
  assert.equal(setupProgress(status, { ball }).ball, "fix");
  const done = { left: { frames: 150, labelled: 150 }, right: { frames: 138, labelled: 138 } };
  assert.equal(setupProgress(status, { ball: done }).ball, "good");
  assert.equal(checksPassed(setupProgress(status, { ball: done })), 1); // only Cameras: ball labels are not a judging check
});

test("a step passes only when both cameras pass", () => {
  const calibration = { lens: { left: goodLens, right: { rms_px: 0.62, coverage: 0.81 } } };
  assert.equal(setupProgress(status, calibration).lens, "fix");
  assert.equal(setupProgress(status, { lens: { left: goodLens, right: goodLens } }).lens, "good");
  assert.equal(setupProgress(status, { lens: { left: goodLens } }).lens, "todo");
});

test("a lens calibrated before passes without calibrating again", () => {
  const saved = (rms_px) => ({ state: "idle", rms_px: null, saved: { date: "2026-12-10", rms_px, views: 16 } });
  assert.equal(setupProgress(status, { lens: { left: saved(0.301), right: saved(0.445) } }).lens, "good");
  assert.equal(setupProgress(status, { lens: { left: saved(0.301), right: saved(0.62) } }).lens, "fix");
});

test("camera position passes once a walked position is saved for both cameras", () => {
  assert.equal(setupProgress(status, { position: { state: "idle", calibrated: null } }).position, "todo");
  const saved = { position: { state: "saved", calibrated: "2026-12-12, fit 1.4 px" } };
  assert.equal(setupProgress(status, saved).position, "good");
  assert.equal(checksPassed(setupProgress(status, saved)), 2);
});

test("cameras out of step fail", () => {
  assert.equal(setupProgress({ ...status, cameras_apart_ms: 1.4 }, null).cameras, "fix");
});

test("readings agree within 1 cm on the same side of the waist", () => {
  const three = agreement([0.092, 0.090, 0.092]);
  assert.equal(three.agree, true);
  assert.ok(Math.abs(three.spreadM - 0.002) < 1e-9);
  assert.equal(agreement([0.004, -0.004, null]).agree, false);
  assert.deepEqual(agreement([0.092, null, null]), { count: 1, spreadM: null, agree: null });
});
