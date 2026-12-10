// Setup: the checklist, then one page per check (cameras, lens, court, height) and Ready to judge.
// Readings come from GET /status and GET /calibration; until those exist every reading shows a dash and "waiting".
// The lens page is live: POST /calibration/lens/<side> drives the guided calibration (server/calib/live.py).
import { LIMITS, SIDES, checksPassed, courtCheck, lensCheck, worstPointPx } from "../checks.js";
import { SOURCES, fetchJson, lensAction, setCameraMode } from "../sources.js";
import { backButton, cameraFeed, escapeHtml, gauge, metric, reading, sideName, sideSwitch, stepRail } from "./parts.js";

const NO_DATA = "waiting for data";
const percent = (share) => `${Math.round(share * 100)} %`;
const pixels = (value) => `${value.toFixed(1)} px`;
const signedCm = (metres) => `${metres > 0 ? "+" : "−"}${(Math.abs(metres) * 100).toFixed(1)} cm`;

const CHECKS = [
  ["cameras", "Cameras", "Both streaming, in step, the serve area in view"],
  ["lens", "Lens", `Each camera sharp to ${LIMITS.lensRmsPx} px over ${percent(LIMITS.lensCoverage)} of the picture`],
  ["court", "Court position", `Tap the six court points; each within ${LIMITS.courtPointPx} px`],
  ["height", "Height check", "Hold the ball still at 4 heights · about 2 minutes"],
];
const STATE_WORDS = { good: "Good", fix: "Fix", todo: "Not done" };

function checklist(state) {
  const rows = CHECKS.map(([id, title, help], index) => {
    const result = state.progress[id];
    return `<a class="check ${result}" href="#${id}"><i>${result === "good" ? "✓" : result === "fix" ? "!" : index + 1}</i>
      <span>${title}<small>${help}</small></span><b>${STATE_WORDS[result]}</b></a>`;
  }).join("");
  const allGood = checksPassed(state.progress) === CHECKS.length;
  return `<main class="setup-page hub"><p class="link-note"><i class="dot ${state.isLinked ? "" : "off"}"></i>${state.isLinked ? "Server connected" : "Server not connected"}</p>
    <h1 class="heading">Get the court ready<span class="full-stop">.</span></h1><p class="lead">Each check shows whether it is good enough to judge serves.</p>
    <div class="checklist">${rows}</div>
    <footer class="actions">${backButton("#welcome", "Home")}<a class="button" href="#call" data-action="start-game">Start anyway · calls marked unchecked</a>
      <a class="button primary ${allGood ? "" : "disabled"}" href="#start">Start game</a></footer></main>`;
}

function cameras(state) {
  const status = state.status;
  const feeds = SIDES.map((side) => cameraFeed({ kind: "image", source: SOURCES.liveCamera(side), label: `${sideName(side)} · live`,
    waitingFor: `Waiting for ${SOURCES.liveCamera(side)}`, overlay: `<div class="zone"><span>Service area</span></div>` })).join("");
  const fps = status?.cameras?.left?.fps;
  return `<main class="setup-page cameras">${stepRail("cameras", state.progress)}<h1 class="heading">Cameras<span class="full-stop">.</span></h1>
    <div class="feeds">${feeds}</div>
    <div class="feedback">${verdictCell(state.progress.cameras, { good: "Both cameras are ready", fix: "A camera needs attention", todo: "Waiting for the cameras" })}
      ${metric("Frame rate", reading(fps, (value) => `${value} fps`), status ? "good" : "", "both cameras")}
      ${metric("Cameras apart", reading(status?.cameras_apart_ms, (value) => `${value} ms`), status ? (status.cameras_apart_ms <= LIMITS.camerasApartMs ? "good" : "fix") : "", `needs under ${LIMITS.camerasApartMs} ms`)}
      ${metric("Exposure", reading(status?.exposure_ms, (value) => `${value} ms`), "", "short enough to freeze the ball")}
      ${metric("Serve area", status ? (status.serve_area_in_view ? "In view" : "Out of view") : "—", status?.serve_area_in_view ? "good" : "", "both cameras")}</div>
    <footer class="actions">${backButton("#setup", "Checklist")}<a class="button primary" href="#lens/left">Next: lens</a></footer></main>`;
}

/** The first cell of a feedback strip: the verdict for this check in words. */
function verdictCell(result, words) {
  return `<p class="verdict ${result}"><i>${{ good: "✓", fix: "!", todo: "·" }[result]}</i>${words[result]}</p>`;
}

function lens(state) {
  const side = state.side;
  return `<main class="setup-page lens">${stepRail("lens", state.progress)}<h1 class="heading">Lens · ${side} camera<span class="full-stop">.</span></h1>${sideSwitch("lens", side)}
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side), label: `${sideName(side)} · live`, waitingFor: `Waiting for ${SOURCES.liveCamera(side)}` })}</div>
    <div class="lens-live" data-lens-live="${side}">${lensLive(state.calibration?.lens?.[side], side)}</div></main>`;
}

const LENS_BOARD = { none: "Board not found", outside: "Move it into the box", moving: "Hold it still…", holding: "Holding…" };
const lensButton = (action, label, primary = false, enabled = true) =>
  `<a class="button ${primary ? "primary" : ""} ${enabled ? "" : "disabled"}" data-lens="${action}">${label}</a>`;

/** The lens readings and buttons. Redrawn by itself every 300 ms (setup below), so the live picture is never reloaded. */
function lensLive(lensData, side) {
  const state = lensData?.state, result = lensData?.result, check = lensCheck(lensData);
  const canCalibrate = (lensData?.views ?? 0) >= (lensData?.views_to_calibrate ?? Infinity);
  let instruction;
  if (!lensData) instruction = "Waiting for the server";
  else if (!lensData.connected) instruction = "No picture from this camera. Start the server with <b>--cameras</b>";
  else if (state === "capturing") instruction = `Pose ${lensData.step + 1} of ${lensData.steps}: <b>${escapeHtml(lensData.instruction)}</b><small>${LENS_BOARD[lensData.board] ?? ""}${lensData.board === "holding" ? ` ${Math.round(lensData.hold * 100)} %` : ""}</small>`;
  else if (state === "ready") instruction = "Every pose captured. Press <b>Calibrate</b>";
  else if (state === "done") instruction = `Saved ${escapeHtml(result.wrote)}. Tape the focus ring`;
  else instruction = "Hold the printed board in front of the camera, then press <b>Start</b>";
  if (lensData?.message && lensData.message !== "PASS") instruction += `<small class="note">${escapeHtml(lensData.message)}</small>`;
  if (modeNote) instruction += `<small class="note">${escapeHtml(modeNote)}</small>`;
  const buttons = !state || state === "idle" ? lensButton("start", "Start", true, Boolean(lensData?.connected))
    : state === "done" ? lensButton("start", "Calibrate again")
    : `${state === "capturing" ? lensButton("capture", "Capture now") + lensButton("skip", "Skip pose") : ""}
       ${lensButton("reset", "Start over")}${lensButton("calibrate", "Calibrate", state === "ready", canCalibrate)}`;
  return `<div class="feedback six"><p class="instruction">${instruction}</p>
      ${metric("Poses", reading(lensData?.views, (value) => `${value} of ${lensData.views_needed}`), lensData ? (canCalibrate ? "good" : "fix") : "", lensData ? `${lensData.views_to_calibrate} to calibrate` : NO_DATA)}
      ${metric("Covered", reading(lensData?.coverage, percent), lensData ? (lensData.coverage >= LIMITS.lensCoverage ? "good" : "fix") : "", `needs ${percent(LIMITS.lensCoverage)}`)}
      ${metric("Tilts", reading(lensData?.tilts_done, (value) => `${value} of ${lensData.tilts_needed}`), "", lensData?.still_need ? `still need ${lensData.still_need}` : "")}
      ${metric("Distance", reading(lensData?.distances_done, (value) => `${value} of ${lensData.distances_needed}`), "", "near and far")}
      ${metric("Accuracy", reading(lensData?.rms_px, pixels), check === "todo" ? "" : check, result ? `fx ${result.fx} · ${result.views_used} views` : `good ≤ ${LIMITS.lensRmsPx} px`)}</div>
    <footer class="actions">${backButton("#cameras")}${buttons}<a class="button primary ${check === "good" ? "" : "disabled"}" href="${side === "left" ? "#lens/right" : "#court/left"}">${side === "left" ? "Next: right camera" : "Next: court"}</a></footer>`;
}

let lensTimer;
let modeNote = ""; // set when Start could not switch a camera to auto exposure
/** On the lens page: poll the readings, redraw only the strip and buttons, and send the button presses. */
export function setup(root) {
  clearInterval(lensTimer);
  const live = root.querySelector("[data-lens-live]");
  if (!live) return;
  const side = live.dataset.lensLive;
  const show = (lensData) => { if (live.isConnected && lensData) live.innerHTML = lensLive(lensData, side); };
  live.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-lens]");
    if (!button || button.classList.contains("disabled")) return;
    button.classList.add("disabled");
    if (button.dataset.lens === "calibrate") button.textContent = "Calibrating…";
    if (button.dataset.lens === "start") { // auto exposure: a bright picture of the board; Start game pins it again
      const notSwitched = await setCameraMode("calibrate");
      modeNote = notSwitched ? `Auto exposure not set: ${notSwitched}. Calibrating with the game exposure` : "";
    }
    show(await lensAction(side, button.dataset.lens));
  });
  lensTimer = setInterval(async () => {
    if (!live.isConnected) return clearInterval(lensTimer);
    show((await fetchJson(SOURCES.calibration))?.lens?.[side]);
  }, 300);
}

function court(state) {
  const side = state.side, courtData = state.calibration?.court?.[side];
  const points = courtData?.points ?? [];
  const marks = points.map((point) => `<span class="point ${point.error_px > LIMITS.courtPointPx ? "bad" : ""}" style="left:${point.x * 100}%;top:${point.y * 100}%">${point.name}</span>`).join("");
  const rows = points.map((point) => `<tr class="${point.error_px > LIMITS.courtPointPx ? "bad" : ""}"><td>${point.name}</td><td>${pixels(point.error_px)}</td><td>${point.error_px > LIMITS.courtPointPx ? "Redo" : "✓"}</td></tr>`).join("");
  const worst = worstPointPx(courtData), bad = points.find((point) => point.error_px > LIMITS.courtPointPx);
  const result = courtCheck(courtData);
  const lead = bad ? `<p class="verdict fix"><i>!</i>Point ${bad.name} is ${pixels(bad.error_px)} off</p><p class="instruction">Tap <b>${bad.name}</b>, then the centre of its tape cross</p>`
    : verdictCell(result, { good: "Every point is within 2 px", fix: "", todo: "Tap each tape cross on the court" });
  return `<main class="setup-page court">${stepRail("court", state.progress)}<h1 class="heading">Court position · ${side} camera<span class="full-stop">.</span></h1>${sideSwitch("court", side)}
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side), label: `${sideName(side)} · still frame · tap a cross`, waitingFor: `Waiting for ${SOURCES.liveCamera(side)}`, overlay: marks })}</div>
    <div class="feedback three"><div class="lead-cell">${lead}</div><table class="points">${rows || `<tr><td>${NO_DATA}</td></tr>`}</table>
      ${metric("Worst point", reading(worst, pixels), result === "todo" ? "" : result, `good is ${LIMITS.courtPointPx} px or less`)}</div>
    <footer class="actions">${backButton("#lens/left")}<a class="button primary ${result === "good" ? "" : "disabled"}" href="#height">Next: height check</a></footer></main>`;
}

function height(state) {
  const heights = state.calibration?.height?.heights ?? [];
  const next = heights.find((step) => step.error_m == null);
  const rows = heights.map((step) => `<tr class="${step.error_m != null && Math.abs(step.error_m) > LIMITS.heightErrorM ? "bad" : ""}"><td>${step.target_m.toFixed(2)} m</td>
    <td>${step.error_m == null ? "measuring…" : signedCm(step.error_m)}</td><td>${step.error_m != null && Math.abs(step.error_m) <= LIMITS.heightErrorM ? "✓" : ""}</td></tr>`).join("");
  const measured = heights.filter((step) => step.error_m != null).map((step) => Math.abs(step.error_m));
  const instruction = next ? `Hold the ball still at <b>${next.target_m.toFixed(2)} m</b> on the tape mark` : heights.length ? "Every height measured" : "Hold the ball still at each tape mark on the pole";
  return `<main class="setup-page height">${stepRail("height", state.progress)}<h1 class="heading">Height check<span class="full-stop">.</span></h1>
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera("left"), label: "Both cameras · ball", waitingFor: `Waiting for ${SOURCES.liveCamera("left")}` })}</div>
    <div class="feedback three"><p class="instruction">${instruction}</p><table class="points">${rows || `<tr><td>${NO_DATA}</td></tr>`}</table>
      ${metric("Worst so far", measured.length ? signedCm(Math.max(...measured)) : "—", state.progress.height === "todo" ? "" : state.progress.height, `good is ${LIMITS.heightErrorM * 100} cm or less`)}</div>
    <footer class="actions">${backButton("#court/left")}<a class="button primary ${state.progress.height === "good" ? "" : "disabled"}" href="#start">Next: start</a></footer></main>`;
}

function start(state) {
  const ticks = CHECKS.map(([id, title]) => `<span class="${state.progress[id]}">${state.progress[id] === "good" ? "✓" : "·"} ${title}</span>`).join("");
  const allGood = checksPassed(state.progress) === CHECKS.length;
  return `<main class="setup-page start">${stepRail("start", state.progress)}
    <div class="start-centre"><div class="start-ring">${gauge({ kind: "waiting" })}<div class="ring-ball" data-ball data-spin="0.8"></div></div>
      <h1 class="heading big">${allGood ? "Ready to judge" : "Not ready yet"}<span class="full-stop">.</span></h1>
      <p class="lead">${allGood ? "Cameras, lens, court and height are all good." : "Finish the checks marked below, or start with calls marked unchecked."}</p>
      <p class="ticks">${ticks}</p></div>
    <footer class="actions">${backButton("#height")}<a class="button primary start-game" href="#call" data-action="start-game">Start game</a></footer></main>`;
}

const PAGES = { setup: checklist, cameras, lens, court, height, start };

export function render(state) {
  return PAGES[state.route](state);
}
