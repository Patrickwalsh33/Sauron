import assert from "node:assert/strict";
import test from "node:test";
import { describeCall, isCloseCall, needleDegrees, waistText } from "../scripts/call.js";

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
  assert.equal(words.reason, "contact within 1.4 cm of the waist either way");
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
