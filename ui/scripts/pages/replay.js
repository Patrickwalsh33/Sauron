// Replay: one serve seen three ways (each side camera's recording and the 3D rebuild), or all three side by side in Compare.
// The rebuild is made on request (about 15 s). Readings per camera come with the serve once the server sends them.
import { agreement, SIDES } from "../checks.js";
import { centimetres, describeCall, heightAboveWaist } from "../call.js";
import { SOURCES } from "../sources.js";
import { backButton, cameraFeed, escapeHtml, sideName, triangulating } from "./parts.js";

const FRAME_S = 1 / 120; // the cameras record 120 frames a second

/** Height above the waist each view measured, in metres: per camera when the server sends it, the fused verdict for 3D. */
function readingsOf(serve) {
  return {
    left: serve.cameras?.left?.height_above_waist_m ?? null,
    right: serve.cameras?.right?.height_above_waist_m ?? null,
    rebuilt: serve.verdict.margin_m == null ? null : heightAboveWaist(serve.verdict),
  };
}

const signedCm = (metres) => (metres == null ? "—" : `${metres > 0 ? "+" : "−"}${centimetres(metres)} cm`);
/** A reading pill on a Compare tile: red when there is a number, quiet while it is missing. */
const readingPill = (metres) => `<b class="reading ${metres == null ? "missing" : ""}">${signedCm(metres)}</b>`;
const serveLink = (view, serve) => `#replay/${view}/${encodeURIComponent(serve.serve_id)}`;

/** The waist line, the contact point and the gap, drawn on a camera picture when the server sends where they are. */
function contactMarks(serve, side) {
  const marks = serve.cameras?.[side];
  if (!marks?.contact) return "";
  const { x, y } = marks.contact;
  return `<div class="waist-line" style="top:${marks.waist_y * 100}%"><span>Waist</span></div>
    <span class="contact" style="left:${x * 100}%;top:${y * 100}%"></span>
    <span class="gap" style="left:${x * 100 + 3}%;top:${Math.min(y, marks.waist_y) * 100}%;height:${Math.abs(marks.waist_y - y) * 100}%"><b>${signedCm(marks.height_above_waist_m)}</b></span>`;
}

function cameraClip(serve, side) {
  return cameraFeed({ kind: "video", source: SOURCES.cameraClip(serve.serve_id, side), label: `${sideName(side)} camera · recorded`,
    waitingFor: `${sideName(side)} camera clip appears here · waiting for ${SOURCES.cameraClip(serve.serve_id, side)}`, overlay: contactMarks(serve, side) });
}

/** The 3D rebuild: a request button until it is built, then the rendered video. */
function rebuilt(serve, renderState) {
  if (renderState === "ready") {
    return cameraFeed({ kind: "video", source: SOURCES.rendered(serve.serve_id), label: "3D rebuild · both cameras", waitingFor: `Waiting for ${SOURCES.rendered(serve.serve_id)}` });
  }
  const message = { building: "Building the 3D replay · about 15 s", unavailable: `The 3D renderer did not answer at ${SOURCES.requestRender(serve.serve_id)}` }[renderState]
    ?? "Rebuild this serve in 3D from both cameras";
  return `<figure class="feed rebuild ${renderState ?? "idle"}">${renderState === "building" ? `${triangulating()}<div class="build-progress"><i></i></div>` : ""}<p class="waiting">${message}</p>
    ${renderState === "building" ? "" : `<a class="button primary" data-action="request-render" data-id="${escapeHtml(serve.serve_id)}">Request 3D · ~15 s</a>`}</figure>`;
}

function viewTabs(view, serve, renderState) {
  const tabs = [["left", `Left camera${serve.best_camera === "left" ? " <small>best view</small>" : ""}`], ["right", `Right camera${serve.best_camera === "right" ? " <small>best view</small>" : ""}`],
    ["3d", { ready: "3D", building: "3D · Building" }[renderState] ?? "3D · <b>Request</b> · ~15 s"], ["compare", "Compare"]];
  return `<nav class="views">${tabs.map(([id, label]) => `<a class="${id === view ? "on" : ""} ${id === "3d" && !["ready", "building"].includes(renderState) ? "request" : ""}" href="${serveLink(id, serve)}">${label}</a>`).join("")}</nav>`;
}

/** The three readings and whether they agree. */
function agreementLine(serve) {
  const readings = readingsOf(serve);
  const result = agreement(Object.values(readings));
  const call = describeCall({ serve, isLinked: true, serveNumber: 1 }).word;
  if (result.agree === null) return `<div class="agree waiting-agree"><span class="agree-mark">·</span><p><b>${call} · waiting for the camera readings</b>Each camera's own measurement appears here when the server sends it.</p></div>`;
  return `<div class="agree ${result.agree ? "" : "differ"}"><span class="agree-mark">${result.agree ? "✓" : "!"}</span><p><b>${result.agree ? `All ${result.count} agree · ${call}` : "The views disagree · check the replay"}</b>
    Spread ${centimetres(result.spreadM)} cm between the views · they must be within 1 cm.</p></div>`;
}

function compare(serve, renderState) {
  const readings = readingsOf(serve);
  const tiles = SIDES.map((side) => `<div class="tile cam-${side}">${cameraClip(serve, side)}${readingPill(readings[side])}</div>`).join("");
  return `${tiles}<div class="tile rebuilt">${rebuilt(serve, renderState)}${readingPill(readings.rebuilt)}</div>${agreementLine(serve)}`;
}

/** Earlier and later serves, without going back to the list. */
function serveSteps(view, serve, serves) {
  const index = serves.indexOf(serve), earlier = serves[index - 1], later = serves[index + 1];
  const step = (other, label) => (other ? `<a href="${serveLink(view, other)}">${label}</a>` : `<a class="off" aria-disabled="true">${label}</a>`);
  return `<nav class="serve-steps">${step(earlier, `‹ Serve ${serve.number - 1}`)}<b>Serve ${serve.number}</b>${step(later, `Serve ${serve.number + 1} ›`)}</nav>`;
}

export function render(state) {
  const serve = state.serves.find((item) => item.serve_id === state.serveId) ?? state.serves.at(-1);
  if (!serve) {
    return `<main class="replay-page empty"><h1 class="heading">No serves yet<span class="full-stop">.</span></h1><p class="lead">Replays appear here after Sauron calls the first serve.</p>
      <footer class="actions">${backButton("#call", "Back to call")}</footer></main>`;
  }
  const view = state.side ?? "left", renderState = state.renders[serve.serve_id];
  const words = describeCall({ serve, isLinked: true, serveNumber: 1 });
  const stage = view === "compare" ? compare(serve, renderState)
    : `<div class="frame">${view === "3d" ? rebuilt(serve, renderState) : cameraClip(serve, view)}</div><p class="call-chip ${words.kind}">${words.word} · ${escapeHtml(words.reason)}</p>`;
  const playLabel = view === "compare" ? "▶ Play all three" : "▶ Play";
  return `<main class="replay-page ${view}">${viewTabs(view, serve, renderState)}${stage}<div class="scrub"><span class="head"></span></div>
    <footer class="actions">${backButton("#call", "Back to call")}<a class="button" data-action="frame-back">◀ Frame</a>
      <a class="button primary" data-action="play">${playLabel}</a><a class="button" data-action="frame-forward">Frame ▶</a>${serveSteps(view, serve, state.serves)}</footer></main>`;
}

/** Wire the play and frame buttons to every video on the page, and the scrub bar to the first one. */
export function setup(root) {
  const videos = () => [...root.querySelectorAll("video")];
  const scrubHead = root.querySelector(".scrub .head");
  root.querySelector('[data-action="play"]')?.addEventListener("click", () => {
    const shouldPlay = videos().some((video) => video.paused);
    for (const video of videos()) {
      if (shouldPlay) video.play().catch(() => {}); // a clip that has not loaded yet just stays on its "waiting" note
      else video.pause();
    }
  });
  const stepFrames = (frames) => {
    for (const video of videos()) {
      video.pause();
      video.currentTime = Math.max(0, video.currentTime + frames * FRAME_S);
    }
  };
  root.querySelector('[data-action="frame-back"]')?.addEventListener("click", () => stepFrames(-1));
  root.querySelector('[data-action="frame-forward"]')?.addEventListener("click", () => stepFrames(1));
  videos()[0]?.addEventListener("timeupdate", (event) => {
    const video = event.target;
    if (video.duration) scrubHead.style.left = `${(video.currentTime / video.duration) * 100}%`;
  });
}
