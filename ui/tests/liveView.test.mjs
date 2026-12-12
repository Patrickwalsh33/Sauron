import assert from "node:assert/strict";
import test from "node:test";
import { render } from "../scripts/pages/liveView.js";

test("Live view asks each camera for the overlays switched on, and none by default", () => {
  for (const [overlays, query] of [[[], ""], [["pose"], "?pose"], [["ball"], "?ball"], [["ball", "pose"], "?pose&ball"]]) {
    const page = render({ overlays, serves: [] });
    for (const camera of ["left", "right"]) assert.ok(page.includes(`data-stream="/cameras/${camera}/live.mjpg${query}"`), query);
  }
});

test("Each switch shows its own overlay's state and offers Off and On", () => {
  const switches = (overlays) => [...render({ overlays, serves: [] }).matchAll(/<a class="(on)?" data-action="overlay" data-overlay="(\w+)" data-on="(\w+)">/g)]
    .map((match) => `${match[2]} ${match[3]}${match[1] ? "*" : ""}`);
  assert.deepEqual(switches([]), ["pose false*", "pose true", "ball false*", "ball true"]);
  assert.deepEqual(switches(["ball"]), ["pose false*", "pose true", "ball false", "ball true*"]);
});

test("The strip shows the server's ping and each camera's, in place of the last call", () => {
  const page = render({ overlays: [], serves: [], serverPingMs: 3, status: { cameras: { left: { ping_ms: 44 }, right: { ping_ms: null } } } });
  assert.match(page, /<b>Server ping<\/b>3 ms<\/span><span><b>Left cam ping<\/b>44 ms<\/span><span><b>Right cam ping<\/b>—/);
  assert.doesNotMatch(page, /Last call/);
});

test("A tile says what is loading while its stream starts", () => {
  assert.match(render({ overlays: ["ball", "pose"], serves: [] }), /Loading skeleton and ball/);
  assert.match(render({ overlays: [], serves: [] }), /Starting the camera/);
});
