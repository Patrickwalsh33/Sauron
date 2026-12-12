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
  const feeds = SIDES.map((side) => cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, state.overlays), label: `${sideName(side)} · live`,
    waitingFor: `Waiting for ${SOURCES.liveCamera(side)}`})).join("");
  const both = (field, unit) => (status?.cameras ? SIDES.map((side) => `${status.cameras[side]?.[field] ?? "—"}`).join(" · ") + ` ${unit}` : "—");
  const allConnected = SIDES.every((side) => status?.cameras?.[side]?.connected);
  return `<main class="setup-page cameras">${stepRail("cameras", state.progress)}<h1 class="heading">Cameras<span class="full-stop">.</span></h1>
    <div class="feeds">${feeds}</div>
    <div class="feedback">${verdictCell(state.progress.cameras, { good: "Both cameras are ready", fix: "A camera needs attention", todo: allConnected ? "Both cameras streaming · not yet checked in step" : "No camera readings from the server yet" })}
      ${metric("Frame rate", both("fps", "fps"), status?.cameras ? (allConnected ? "good" : "fix") : "", "left · right")}
      ${metric("Cameras apart", reading(status?.cameras_apart_ms, (value) => `${value} ms`), status?.cameras_apart_ms == null ? "" : status.cameras_apart_ms <= LIMITS.camerasApartMs ? "good" : "fix", status?.cameras_apart_ms == null ? "needs the sync check" : `needs under ${LIMITS.camerasApartMs} ms`)}
      ${metric("Exposure", both("exposure_ms", "ms"), "", "left · right · short to freeze the ball")}
      ${metric("Serve area", status?.serve_area_in_view == null ? "—" : status.serve_area_in_view ? "In view" : "Out of view", status?.serve_area_in_view ? "good" : "", status?.serve_area_in_view == null ? "needs court position" : "both cameras")}</div>
    <footer class="actions">${backButton("#setup", "Checklist")}<a class="button primary" href="#lens/left">Next: lens</a></footer></main>`;
}

/** The first cell of a feedback strip: the verdict for this check in words. */
function verdictCell(result, words) {
  return `<p class="verdict ${result}"><i>${{ good: "✓", fix: "!", todo: "·" }[result]}</i>${words[result]}</p>`;
}

function lens(state) {
  const side = state.side;
  return `<main class="setup-page lens">${stepRail("lens", state.progress)}<h1 class="heading">Lens · ${side} camera<span class="full-stop">.</span></h1>${sideSwitch("lens", side)}
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, ["lens", ...state.overlays]), label: `${sideName(side)} · live`, waitingFor: `Waiting for ${SOURCES.liveCamera(side)}` })}</div>
    <div class="lens-live" data-lens-live="${side}">${lensLive(state.calibration?.lens?.[side], side)}</div></main>`;
}

const LENS_BOARD = {
  none: ["searching", "Looking for the board", "Hold the printed board up to the camera"],
  covered: ["covered", "Already covered here", "Move it over a clear square"],
  moving: ["moving", "Board seen", "Hold it still"],
  holding: ["holding", "Hold still", "Capturing"],
};
const PENDING_WORDS = { start: "Starting…", reset: "Clearing…", calibrate: "Calibrating… about 10 s" };
const lensButton = (action, label, primary = false, enabled = true, pending = null) =>
  `<a class="button ${primary ? "primary" : ""} ${enabled && !pending ? "" : "disabled"} ${pending === action ? "pending" : ""}" data-lens="${action}">${pending === action ? PENDING_WORDS[action] : label}</a>`;

/** What the camera sees right now, in one coloured line, with a bar that fills while the board is held. */
function boardBanner(lensData) {
  const [kind, title, hint] = LENS_BOARD[lensData.board] ?? LENS_BOARD.none;
  const hold = kind === "holding" ? lensData.hold : 0;
  return `<div class="board-banner ${kind}"><i></i><span><b>${title}</b>${hint}${kind === "holding" ? ` ${Math.round(hold * 100)} %` : ""}</span><em style="width:${hold * 100}%"></em></div>`;
}

/** The lens readings and buttons. Redrawn by itself every 300 ms (setup below), so the live picture is never reloaded. */
function lensLive(lensData, side, pending = null, toast = null) {
  const state = lensData?.state, result = lensData?.result, check = lensCheck(lensData);
  const canCalibrate = state === "ready"; // every square green and enough views
  let instruction;
  if (!lensData) instruction = "Waiting for the server";
  else if (!lensData.connected) instruction = "No picture from this camera. Start the server with <b>--cameras</b>";
  else if (state === "capturing") instruction = `Move the board slowly over <b>every clear square</b> of the picture, a few seconds each. It captures by itself.${boardBanner(lensData)}`;
  else if (state === "ready") instruction = "Every square is green. Press <b>Calibrate</b>";
  else if (state === "done") instruction = `Saved ${escapeHtml(result.wrote)}. Tape the focus ring`;
  else instruction = "Hold the printed board in front of the camera, then press <b>Start</b>";
  if (toast) instruction += `<span class="lens-toast ${toast.kind}">${escapeHtml(toast.text)}</span>`;
  if (modeNote) instruction += `<small class="note">${escapeHtml(modeNote)}</small>`;
  const buttons = !state || state === "idle" ? lensButton("start", "Start", true, Boolean(lensData?.connected), pending)
    : state === "done" ? lensButton("start", "Calibrate again", false, true, pending)
    : `${lensButton("reset", "Start over", false, true, pending)}${lensButton("calibrate", "Calibrate", state === "ready", canCalibrate, pending)}`;
  return `<div class="feedback six"><div class="instruction">${instruction}</div>
      ${metric("Poses", reading(lensData?.views, (value) => `${value} of ${lensData.views_to_calibrate}`), lensData ? (lensData.views >= lensData.views_to_calibrate ? "good" : "fix") : "", lensData ? "taken by itself" : NO_DATA)}
      ${metric("Squares", reading(lensData?.squares_seen, (value) => `${value} of ${lensData.squares}`), lensData ? (lensData.coverage >= LIMITS.lensCoverage ? "good" : "fix") : "", `needs ${percent(LIMITS.lensCoverage)}`)}
      ${metric("Accuracy", reading(lensData?.rms_px, pixels), check === "todo" ? "" : check, result ? `fx ${result.fx} · ${result.views_used} views` : `good ≤ ${LIMITS.lensRmsPx} px`)}</div>
    <footer class="actions">${backButton("#cameras")}${buttons}<a class="button primary ${check === "good" ? "" : "disabled"}" href="${side === "left" ? "#lens/right" : "#court/left"}">${side === "left" ? "Next: right camera" : "Next: court"}</a></footer>`;
}

let lensTimer;
const TOAST_MS = 3000; // how long a button's result stays on screen
let modeNote = ""; // set when Start could not switch a camera to auto exposure
/** On the lens page: poll the readings, redraw only the strip and buttons, and send the button presses. */
export function setup(root) {
  clearInterval(lensTimer);
  const live = root.querySelector("[data-lens-live]");
  if (!live) return;
  const side = live.dataset.lensLive;
  let latest = null, pending = null, toast = null, views = null;
  const say = (kind, text) => { toast = { kind, text, until: Date.now() + TOAST_MS }; };
  const show = (lensData) => {
    if (lensData) {
      if (views != null && lensData.views > views) say("good", `Pose ${lensData.views} captured ✓`);
      views = lensData.views;
      latest = lensData;
    }
    if (toast && Date.now() > toast.until) toast = null;
    if (live.isConnected && latest) live.innerHTML = lensLive(latest, side, pending, toast);
  };
  live.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-lens]");
    if (!button || button.classList.contains("disabled")) return;
    pending = button.dataset.lens;
    show(null); // the pressed button says what it is doing at once
    if (pending === "start") { // auto exposure: a bright picture of the board; Start game pins it again
      const notSwitched = await setCameraMode("calibrate");
      modeNote = notSwitched ? `Auto exposure not set: ${notSwitched}. Calibrating with the game exposure` : "";
    }
    const answer = await lensAction(side, pending);
    pending = null;
    if (!answer) say("fix", "The server did not answer. Is it still running?");
    else if (answer.message && answer.message !== "PASS") say("fix", answer.message);
    show(answer);
  });
  lensTimer = setInterval(async () => {
    if (!live.isConnected) return clearInterval(lensTimer);
    const lensData = (await fetchJson(SOURCES.calibration))?.lens?.[side];
    if (!pending) show(lensData);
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
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, state.overlays), label: `${sideName(side)} · still frame · tap a cross`, waitingFor: `Waiting for ${SOURCES.liveCamera(side)}`, overlay: marks })}</div>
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
    <div class="feed-big">${cameraFeed({ kind: "image", source: SOURCES.liveCamera("left", state.overlays), label: "Both cameras · ball", waitingFor: `Waiting for ${SOURCES.liveCamera("left")}` })}</div>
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
