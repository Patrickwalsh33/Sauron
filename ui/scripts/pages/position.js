// Setup step 3, Camera position: walk in front of both cameras, check the proposed layout, save it.
// No board and no tape: the server matches the walker's joints between the two cameras (server/calib/position_session.py).
// GET /calibration gives "position"; POST /calibration/position {action, height_cm} drives it. Polled, so the pictures never reload.
import { SIDES } from "../checks.js";
import { SOURCES, fetchJson, positionAction } from "../sources.js";
import { backButton, cameraFeed, escapeHtml, metric, sideName, stepRail } from "./parts.js";

const HEIGHT_KEY = "sauron.walkerHeightCm";
const savedHeight = () => Number(localStorage.getItem(HEIGHT_KEY)) || "";
const metres = (value) => `${value.toFixed(2)} m`;

/** The page: both cameras with the skeleton drawn, so the walker sees which camera has them. */
export function position(state) {
  const overlays = ["pose", ...state.overlays.filter((view) => view !== "pose")];
  const feeds = SIDES.map((side) => cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, overlays), label: `${sideName(side)} · skeleton`,
    waitingFor: "Loading skeleton" })).join("");
  return `<main class="setup-page position">${stepRail("position", state.progress)}<h1 class="heading">Camera position<span class="full-stop">.</span></h1>
    <div class="feeds">${feeds}</div>
    <div class="position-live" data-position-live>${positionLive(state.calibration?.position)}</div></main>`;
}

/** Everything below and over the pictures for the current state; redrawn by itself every 300 ms. */
export function positionLive(data, pending = false) {
  const state = data?.state ?? "offline";
  const parts = { offline: offlineStrip, idle: idleStrip, walking: walkingStrip, proposed: proposalPanel, saved: savedPanel }[state] ?? offlineStrip;
  return parts(data, pending);
}

function offlineStrip() {
  return `<div class="feedback position"><p class="instruction">Waiting for the server</p></div>
    <footer class="actions">${backButton("#lens/right")}</footer>`;
}

function idleStrip(data, pending) {
  const problem = data.message ? `<p class="position-problem">${escapeHtml(data.message)}</p>` : "";
  const done = data.calibrated ? `<p class="position-done">✓ Saved ${escapeHtml(data.calibrated)}</p>` : "";
  return `<div class="feedback position"><div class="instruction">${problem || done}
      <ol><li>Type the height of the person who will walk</li><li>Press <b>Start</b> and walk slowly for about 20 s round the spot you serve from: nearer, further, left, right</li><li>Both pictures must show you from head to hips</li></ol></div>
      <label class="height-field"><span>Walker's height</span><span><input type="number" inputmode="numeric" min="100" max="230" placeholder="185" value="${savedHeight()}" data-height> cm</span><small>Only used to set the scale</small></label></div>
    <footer class="actions">${backButton("#lens/right")}${data.calibrated ? '<a class="button" href="#start">Keep saved position</a>' : ""}
      <a class="button primary ${pending ? "pending disabled" : ""}" data-position="start">${pending ? "Starting…" : data.calibrated ? "Start again" : "Start"}</a></footer>`;
}

function walkingStrip(data) {
  const share = Math.min(1, data.pairs / data.pairs_needed);
  const chips = SIDES.map((side) => `<span class="seen ${data.seen?.[side] ? "yes" : "no"}">${data.seen?.[side] ? "✓" : "✕"} ${sideName(side)} sees you</span>`).join("");
  return `<div class="feedback position"><div class="instruction"><p class="walk-title">Walk slowly round your serving spot</p>
      <div class="walk-bar"><em style="width:${share * 100}%"></em></div><p class="chips">${chips}</p></div>
      ${metric("Moments matched", `${data.pairs} of ${data.pairs_needed}`, "", "both cameras at once")}</div>
    <footer class="actions">${backButton("#lens/right")}<a class="button" data-position="reset">Cancel</a></footer>`;
}

/** The solved layout drawn from above, with numbers to check against the room, and Yes / No. */
function proposalPanel(data, pending) {
  const plan = data.proposal;
  return `<div class="proposal"><div class="plan">${topView(plan.top_view)}</div>
      <div class="proposal-words"><h2>Is this your room?</h2>
        ${metric("Left camera", `${metres(plan.heights_m.left)} high`, "", "lens above the floor")}
        ${metric("Right camera", `${metres(plan.heights_m.right)} high`, "", "lens above the floor")}
        ${metric("Apart", metres(plan.apart_m), "", "lens to lens")}
        <p class="lead">Check with a tape if you have one: within about 5 cm is right. Fit ${plan.error_px} px.</p></div></div>
    <footer class="actions">${backButton("#lens/right")}<a class="button" data-position="reset">No, walk again</a>
      <a class="button primary ${pending ? "pending disabled" : ""}" data-position="accept">${pending ? "Saving…" : "Yes, save"}</a></footer>`;
}

function savedPanel(data) {
  return `<div class="proposal saved"><div class="proposal-words"><h2>✓ Camera position saved</h2>
      <p class="lead">Serves are now judged with it. Walk again only if a camera moves.</p></div></div>
    <footer class="actions">${backButton("#lens/right")}<a class="button" data-position="reset">Walk again</a><a class="button primary" href="#start">Next: start</a></footer>`;
}

/** Floor plan in metres: the walker at the centre, each camera a wedge pointing where it looks. */
export function topView(cameras) {
  const points = [[0, 0], ...SIDES.map((side) => [cameras[side].x, cameras[side].y])];
  const reach = Math.max(1, ...points.flat().map(Math.abs)) * 1.3;
  const scale = 180 / reach, at = ([x, y]) => [200 + x * scale, 200 - y * scale];
  const wedge = (side) => {
    const camera = cameras[side], [x, y] = at([camera.x, camera.y]);
    const angle = Math.atan2(-camera.facing_y, camera.facing_x) * 180 / Math.PI;
    return `<g transform="translate(${x} ${y}) rotate(${angle})"><path class="view" d="M0 0 L90 -40 L90 40 Z"/><rect class="body" x="-12" y="-9" width="20" height="18" rx="3"/></g>
      <text x="${x}" y="${y + 30}">${sideName(side)}</text>`;
  };
  const [walkerX, walkerY] = at([0, 0]);
  return `<svg viewBox="0 0 400 400" aria-label="The cameras seen from above">${SIDES.map(wedge).join("")}
    <circle class="walker" cx="${walkerX}" cy="${walkerY}" r="10"/><text x="${walkerX}" y="${walkerY + 30}">You</text></svg>`;
}

let positionTimer;
/** On the camera position page: poll, redraw the strip, send button presses with the typed height. */
export function setupPosition(root) {
  clearInterval(positionTimer);
  const live = root.querySelector("[data-position-live]");
  if (!live) return;
  let latest = null, pending = false;
  const show = (data) => {
    if (data) latest = data;
    const input = live.querySelector("[data-height]"), typing = input && document.activeElement === input;
    if (live.isConnected && !typing) live.innerHTML = positionLive(latest, pending);
  };
  live.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-position]");
    if (!button || button.classList.contains("disabled")) return;
    const action = button.dataset.position;
    const heightCm = Number(live.querySelector("[data-height]")?.value);
    if (action === "start" && heightCm) localStorage.setItem(HEIGHT_KEY, String(heightCm));
    pending = true;
    show(null);
    const answer = await positionAction(action, heightCm || null);
    pending = false;
    show(answer ?? { ...latest, message: "The server did not answer. Is it still running?" });
  });
  positionTimer = setInterval(async () => {
    if (!live.isConnected) return clearInterval(positionTimer);
    const data = (await fetchJson(SOURCES.calibration))?.position;
    if (!pending) show(data);
  }, 300);
}
