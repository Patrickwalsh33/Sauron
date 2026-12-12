import assert from "node:assert/strict";
import test from "node:test";
import { describeCall, isCloseCall, needleDegrees, serveOnScreen, shortReason, waistText, watchingText } from "../scripts/call.js";

const fault = { serveNumber: 1, umpireCall: null, verdict: { result: "FAULT", margin_m: -0.092, reasons: ["contact 9.2 cm above the waist"] } };
const legal = { serveNumber: 2, umpireCall: null, verdict: { result: "LEGAL", margin_m: 0.108, reasons: [] } };
const uncertain = { serveNumber: 1, umpireCall: null, verdict: { result: "UNCERTAIN", margin_m: 0.005, reasons: ["contact within 1.4 cm of the waist either way"] } };

test("a fault on a 1st serve says second serve, with the height above the waist", () => {
  assert.deepEqual(describeCall({ serve: fault, isLinked: true, serveNumber: 2 }),
    { kind: "fault", word: "Fault", detail: "Second serve", reason: "9.2 cm above the waist" });
});

test("a fault on a 2nd serve is a double fault", () => {
  assert.equal(describeCall({ serve: { ...fault, serveNumber: 2 }, isLinked: true, serveNumber: 1 }).detail, "Double fault");
});

test("a legal serve says play on with the height below the waist", () => {
  const words = describeCall({ serve: legal, isLinked: true, serveNumber: 1 });
  assert.equal(words.kind, "legal");
  assert.equal(words.reason, "10.8 cm below the waist");
});

test("an uncertain serve hands the call to the umpire with the server's reason", () => {
  const words = describeCall({ serve: uncertain, isLinked: true, serveNumber: 1 });
  assert.equal(words.kind, "decide");
  assert.equal(words.reason, "Contact within 1.4 cm of the waist either way");
});

test("the umpire's call replaces the server's and says so", () => {
  const words = describeCall({ serve: { ...fault, umpireCall: "LEGAL" }, isLinked: true, serveNumber: 1 });
  assert.equal(words.word, "Legal");
  assert.match(words.reason, /your call$/);
});

test("no serve yet is ready; no server link is not judging", () => {
  assert.equal(describeCall({ serve: null, isLinked: true, serveNumber: 2 }).detail, "Next: 2nd serve");
  assert.equal(describeCall({ serve: fault, isLinked: false, serveNumber: 1 }).kind, "off");
});

test("the needle leans right above the waist, left below, and stops at the gauge's end", () => {
  assert.ok(needleDegrees(fault.verdict) > 0);
  assert.ok(needleDegrees(legal.verdict) < 0);
  assert.equal(needleDegrees({ margin_m: -1 }), 110);
});

test("waist text and close calls", () => {
  assert.equal(waistText({ margin_m: 0.004 }), "0.4 cm below the waist");
  assert.equal(isCloseCall({ margin_m: 0.019 }), true);
  assert.equal(isCloseCall({ margin_m: 0.02 }), false);
});

test("a call stays up for 15 s, then the screen goes back to Ready with the last call", () => {
  const shownFault = { saved_s: 100, umpireCall: null, serveNumber: 1, verdict: { result: "FAULT", margin_m: -0.092 } };
  assert.equal(serveOnScreen(shownFault, 110), shownFault);
  assert.equal(serveOnScreen(shownFault, 116), null);
  const ready = describeCall({ serve: null, isLinked: true, serveNumber: 2, lastServe: shownFault });
  assert.equal(ready.kind, "waiting");
  assert.equal(ready.reason, "Last call: Fault · 9.2 cm above the waist");
});

test("a serve Sauron could not call stays up until the umpire decides", () => {
  const unsure = { saved_s: 100, umpireCall: null, verdict: { result: "UNCERTAIN", margin_m: null } };
  assert.equal(serveOnScreen(unsure, 10_000), unsure);
  assert.equal(serveOnScreen({ ...unsure, umpireCall: "LEGAL", umpireCalledS: 9_990 }, 10_000)?.umpireCall, "LEGAL");
  assert.equal(serveOnScreen({ ...unsure, umpireCall: "LEGAL", umpireCalledS: 9_980 }, 10_000), null);
});

test("with no serve on screen and Ready not pressed, the call screen says Press Ready", () => {
  const words = describeCall({ serve: null, isLinked: true, serveNumber: 1, isWatching: false });
  assert.equal(words.kind, "paused");
  assert.equal(words.word, "Press Ready");
  assert.equal(describeCall({ serve: null, isLinked: false, serveNumber: 1, isWatching: false }).kind, "off"); // no link outranks a pause
});

test("Your call gives the first rule that did not pass, in a few words", () => {
  assert.equal(shortReason(["FAIL no strike after a bounce: no post-bounce flight ends sharply (missed swing)"]), "No strike after a bounce");
  assert.equal(shortReason(["PASS the ball bounced before the hit", "SKIP wrist distance not checked: no wrist", "UNCERTAIN waist height not measured"]), "Waist height not measured");
  assert.equal(shortReason([]), "Too close to call");
});

test("a serve Sauron saw no hit in says No serve and keeps the serve number", () => {
  const noServe = { serve_id: "x", serveNumber: 2, verdict: { result: "NOT_A_SERVE", reasons: ["FAIL no strike after a bounce: none"] } };
  const words = describeCall({ serve: noServe, isLinked: true, serveNumber: 2 });
  assert.equal(words.kind, "noserve");
  assert.equal(words.word, "No serve");
  assert.equal(words.reason, "No strike after a bounce");
});

test("after Ready the status says what Sauron is doing", () => {
  assert.equal(watchingText({ watchStage: "watching", sightings: 0 }), "Watching for the serve");
  assert.equal(watchingText({ watchStage: "ball moving", sightings: 1 }), "Ball moving · 1 sighting");
  assert.equal(watchingText({ watchStage: "ball moving", sightings: 12 }), "Ball moving · 12 sightings");
  assert.equal(watchingText({ watchStage: "judging", sightings: 12 }), "Judging the serve…");
  assert.equal(watchingText({ watchStage: null, sightings: 0 }), "Watching for the serve"); // an older server
});

test("the big word follows the serve: Ball moving, then Judging", () => {
  const base = { serve: null, isLinked: true, serveNumber: 1, isWatching: true };
  assert.equal(describeCall({ ...base, watchStage: "watching" }).word, "Ready");
  assert.deepEqual([describeCall({ ...base, watchStage: "ball moving", sightings: 5 }).word, describeCall({ ...base, watchStage: "ball moving", sightings: 5 }).detail], ["Ball moving", "5 sightings"]);
  assert.equal(describeCall({ ...base, watchStage: "judging" }).word, "Judging…");
});
