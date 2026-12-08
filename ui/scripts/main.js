// The umpire app's shell: reads the route, gathers what the pages show, draws the page and carries out taps.
// Routes are hash links: #welcome, #setup, #cameras, #lens/left, #court/right, #height, #start, #call,
// #replay/<left|right|3d|compare>/<serve id>, #live and #serves. Add ?sample to try it with example serves.
import * as welcome from "./pages/welcome.js";
import * as setup from "./pages/setup.js";
import * as call from "./pages/call.js";
import * as replay from "./pages/replay.js";
import * as liveView from "./pages/liveView.js";
import * as servesPage from "./pages/serves.js";
import { appMenu, watchFeeds } from "./pages/parts.js";
import { setupProgress } from "./checks.js";
import { finalCall, secondsLeftOnScreen } from "./call.js";
import { sendUmpireCall, watchServer } from "./feed.js";
import { SOURCES, fetchJson, requestRender } from "./sources.js";
import { clearServes, loadServeNumber, loadServes, recordServe, setUmpireCall } from "./store.js";
import { drawModels } from "./models.js";
import { fitStage } from "./stage.js";

const PAGES = { welcome, setup, cameras: setup, lens: setup, court: setup, height: setup, start: setup, call, replay, live: liveView, serves: servesPage };
const STATUS_REFRESH_MS = 2000;
const page = document.querySelector("#page");
const menu = document.querySelector("#menu");
const MENU_ROUTE = { cameras: "setup", lens: "setup", court: "setup", height: "setup", start: "setup" }; // setup steps light up Setup
const isSample = new URLSearchParams(location.search).has("sample");
const mode = isSample ? "sample" : "live";

const app = { link: "connecting", status: null, calibration: null, renders: {} }; // renders: serve id → "building" | "ready" | "unavailable"

/** Everything a page needs to draw itself, read fresh each time. */
function currentState() {
  const [route, side, serveId] = location.hash.slice(1).split("/").map(decodeURIComponent);
  return {
    route: Object.hasOwn(PAGES, route) ? route : "welcome", side: side || "left", serveId,
    mode, isSample, isLinked: app.link === "connected", serves: loadServes(mode), serveNumber: loadServeNumber(mode),
    status: app.status, calibration: app.calibration, progress: setupProgress(app.status, app.calibration), renders: app.renders,
    nowS: Date.now() / 1000,
  };
}

function draw() {
  const state = currentState();
  document.body.dataset.page = state.route;
  page.innerHTML = PAGES[state.route].render(state);
  document.body.dataset.scene = page.querySelector("[data-scene]")?.dataset.scene ?? ""; // tints the sky for each call moment
  PAGES[state.route].setup?.(page, state);
  menu.innerHTML = appMenu(MENU_ROUTE[state.route] ?? state.route);
  watchFeeds(page);
  drawModels(page);
  returnToReadyOnTime(state);
}

let readyTimer;
/** On the call screen, redraw when the call's time is up so it goes back to Ready by itself. */
function returnToReadyOnTime(state) {
  clearTimeout(readyTimer);
  const latest = state.serves.at(-1);
  const secondsLeft = state.route === "call" && latest ? secondsLeftOnScreen(latest, state.nowS) : null;
  if (secondsLeft) readyTimer = setTimeout(draw, secondsLeft * 1000 + 50);
}

/** Show a short note on the call screen when a call could only be kept on this screen. */
function showSavedNote(text) {
  const note = page.querySelector(".saved-note");
  if (!note) return;
  note.textContent = text;
  note.hidden = false;
}

async function applyUmpireCall(serve, call) {
  setUmpireCall(mode, serve.serve_id, call);
  draw();
  if (isSample || !(await sendUmpireCall(serve.serve_id, call))) showSavedNote("Saved on this screen only · the server does not take calls yet");
}

const OPPOSITE = { LEGAL: "FAULT", FAULT: "LEGAL" };

async function buildRender(serveId) {
  app.renders[serveId] = "building";
  draw();
  app.renders[serveId] = (await requestRender(serveId)) ? "ready" : "unavailable";
  draw();
}

function downloadCsv(serves) {
  const url = URL.createObjectURL(new Blob([servesPage.toCsv(serves)], { type: "text/csv;charset=utf-8" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: `${mode}-serves.csv` });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

page.addEventListener("click", (event) => {
  const target = event.target.closest("[data-action],[data-call]");
  if (!target || target.classList.contains("disabled")) return;
  const state = currentState();
  const serve = state.serves.at(-1);
  const action = target.dataset.action;
  if (target.dataset.call && serve) applyUmpireCall(serve, target.dataset.call === "undo" ? null : target.dataset.call);
  if (action === "overrule" && serve) applyUmpireCall(serve, OPPOSITE[finalCall(serve)] ?? null);
  if (action === "request-render") buildRender(target.dataset.id);
  if (action === "export-csv") downloadCsv(state.serves);
  if (action === "reconnect") location.reload();
});

/** A new verdict from the server: store it and, on screens that show calls, redraw. */
function receiveVerdict(message) {
  recordServe(mode, message);
  if (["call", "serves", "live"].includes(currentState().route)) draw();
}

/** Poll the endpoints that are not built yet; each page fills in as soon as one answers. */
async function refreshReadings() {
  const [status, calibration] = await Promise.all([fetchJson(SOURCES.status), fetchJson(SOURCES.calibration)]);
  const changed = JSON.stringify([status, calibration]) !== JSON.stringify([app.status, app.calibration]);
  Object.assign(app, { status, calibration });
  if (changed && ["welcome", "setup", "cameras", "lens", "court", "height", "start", "live"].includes(currentState().route)) draw();
}

async function loadSampleServes() {
  clearServes("sample");
  const examples = await (await fetch("fixtures/verdicts.json")).json();
  examples.forEach((example, index) => recordServe("sample", { ...example, serve_id: `sample-${index + 1}`, saved_s: Date.now() / 1000 - (examples.length - index) * 40 }));
}

addEventListener("hashchange", draw);
fitStage(document.querySelector(".stage"));
if (isSample) await loadSampleServes();
draw();
if (!isSample) {
  watchServer({ onVerdict: receiveVerdict, onLinkChange(link) { app.link = link; draw(); } });
  refreshReadings();
  setInterval(refreshReadings, STATUS_REFRESH_MS);
}
