import assert from "node:assert/strict";
import test from "node:test";

const memory = new Map();
globalThis.localStorage = { getItem: (key) => memory.get(key) ?? null, setItem: (key, value) => memory.set(key, value), removeItem: (key) => memory.delete(key) };
const { clearServes, loadServeNumber, loadServes, nextServeNumber, recordServe, setUmpireCall } = await import("../scripts/store.js");

const message = (id, result) => ({ serve_id: id, verdict: { serve_id: id, result, margin_m: 0.05 }, saved_s: 0 });

test("a fault on a 1st serve makes the next a 2nd; anything after a 2nd starts again", () => {
  assert.equal(nextServeNumber(1, "FAULT"), 2);
  assert.equal(nextServeNumber(2, "FAULT"), 1);
  assert.equal(nextServeNumber(2, "LET"), 2);
});

test("serves are numbered, stored once, and move the serve count on", () => {
  clearServes("live");
  recordServe("live", message("a", "FAULT"));
  recordServe("live", message("a", "FAULT"));
  assert.equal(loadServes("live").length, 1);
  assert.equal(loadServeNumber("live"), 2);
  assert.equal(recordServe("live", message("b", "LEGAL")).serveNumber, 2);
});

test("overruling the latest serve redoes the serve count", () => {
  clearServes("live");
  recordServe("live", message("a", "FAULT"));
  setUmpireCall("live", "a", "LEGAL");
  assert.equal(loadServes("live")[0].umpireCall, "LEGAL");
  assert.equal(loadServeNumber("live"), 1);
});
