import assert from "node:assert/strict";
import test from "node:test";
import { noteFor, toCsv } from "../scripts/pages/serves.js";

const serve = { number: 1, serveNumber: 1, umpireCall: null, verdict: { result: "LEGAL", margin_m: 0.019 } };

test("a close call is noted; a changed call names both calls", () => {
  assert.equal(noteFor(serve), "Close call");
  assert.equal(noteFor({ ...serve, verdict: { ...serve.verdict, margin_m: 0.05 } }), "");
  assert.equal(noteFor({ ...serve, umpireCall: "FAULT" }), "Legal → Fault by the umpire");
});

test("the CSV quotes every field and keeps the final call", () => {
  const lines = toCsv([{ ...serve, umpireCall: "LET" }]).split("\n");
  assert.equal(lines[0], '"Serve","Attempt","Sauron","Final call","Height","Note"');
  assert.equal(lines[1], '"1","1","Legal","Let","1.9 cm below the waist","Legal → Let by the umpire"');
});

test("a serve Sauron could not measure is not a close call", () => {
  assert.equal(noteFor({ ...serve, verdict: { result: "UNCERTAIN", margin_m: null } }), "");
});
