import assert from "node:assert/strict";
import test from "node:test";
import { render } from "../scripts/pages/liveView.js";

test("Live view requests a skeleton stream for each camera only in pose mode", () => {
  for (const [side, stream] of [["left", "live"], ["pose", "pose"]]) {
    const page = render({ side, serves: [] });
    for (const camera of ["left", "right"]) {
      assert.ok(page.includes(`data-stream="/cameras/${camera}/${stream}.mjpg"`));
    }
  }
});
