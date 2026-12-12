// The umpire app's shell: reads the route, gathers what the pages show, draws the page and carries out taps.
// Routes are hash links: #welcome, #setup, #cameras, #lens/left, #position, #start, #call,
// #replay/<left|right|3d|compare>/<serve id>, #live and #serves.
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
import { SOURCES, fetchJson, requestRender, setCameraMode, setWatching } from "./sources.js";
import { loadOverlays, loadServeNumber, loadServes, recordServe, saveOverlays, setUmpireCall } from "./store.js";
import { drawModels } from "./models.js";
import { fitStage } from "./stage.js";

const PAGES = { welcome, setup, cameras: setup, lens: setup, position: setup, start: setup, call, replay, live: liveView, serves: servesPage };
const STATUS_REFRESH_MS = 2000;
const WATCH_REFRESH_MS = 500;
const page = document.querySelector("#page");
const menu = document.querySelector("#menu");
const MENU_ROUTE = { cameras: "setup", lens: "setup", position: "setup", start: "setup" }; // setup steps light up Setup

const app = { link: "connecting", status: null, calibration: null, watching: null, renders: {} }; // renders: serve id → "building" | "ready" | "unavailable"

/** Everything a page needs to draw itself, read fresh each time. */
function currentState() {
  const [route, side, serveId] = location.hash.slice(1).split("/").map(decodeURIComponent);
  return {
    route: Object.hasOwn(PAGES, route) ? route : "welcome", side: side || "left", serveId,
    isLinked: app.link === "connected", isWatching: app.watching !== false, watchStage: app.watchStage, sightings: app.sightings, serves: loadServes(), serveNumber: loadServeNumber(), overlays: loadOverlays(),
    status: app.status, serverPingMs: app.serverPingMs, calibration: app.calibration, progress: setupProgress(app.status, app.calibration), renders: app.renders,
    nowS: Date.now() / 1000,
  };
}

function draw() {
  const state = currentState();
  const playing = playingFeeds();
  document.body.dataset.page = state.route;
  page.innerHTML = PAGES[state.route].render(state);
  document.body.dataset.scene = page.querySelector("[data-scene]")?.dataset.scene ?? ""; // tints the sky for each call moment
  PAGES[state.route].setup?.(page, state);
  menu.innerHTML = appMenu(MENU_ROUTE[state.route] ?? state.route);
  watchFeeds(page);
  keepPlaying(playing);
  drawModels(page).finally(() => startStreams(page));
  returnToReadyOnTime(state);
}

/** Start the live camera streams. They wait for the 3D models: each stream holds one of the six connections
 * a browser keeps to a server, and the models must not queue behind them. */
function startStreams(root) {
  for (const stream of root.querySelectorAll("img[data-stream]")) {
    if (stream.getAttribute("src") !== stream.dataset.stream) stream.src = stream.dataset.stream;
  }
}

/** The live pictures now playing, by stream. A redraw keeps them: reconnecting would restart the
 * server's overlay, and the skeleton overlay loads its pose model again on every connection. */
const playingFeeds = () => new Map([...page.querySelectorAll("img[data-stream]")]
  .filter((stream) => stream.getAttribute("src") === stream.dataset.stream).map((stream) => [stream.dataset.stream, stream.closest(".feed")]));

/** Put each still-playing picture back in place of the new copy of its feed, and close the rest:
 * Chrome keeps a removed picture's stream open until memory clean-up, and each holds one of six. */
function keepPlaying(playing) {
  for (const stream of page.querySelectorAll("img[data-stream]")) {
    const feed = playing.get(stream.dataset.stream);
    if (feed) stream.closest(".feed").replaceWith(feed);
    playing.delete(stream.dataset.stream);
  }
  for (const feed of playing.values()) feed.querySelector("img[data-stream]").src = "";
}

let readyTimer;
/** On the call screen, redraw when the call's time is up so it goes back to Ready by itself. */
function returnToReadyOnTime(state) {
  clearTimeout(readyTimer);
  const latest = state.serves.at(-1);
  const secondsLeft = state.route === "call" && latest ? secondsLeftOnScreen(latest, state.nowS) : null;
  if (secondsLeft) readyTimer = setTimeout(draw, secondsLeft * 1000 + 50);
}

/** Turn one overlay on or off on every live camera picture, leaving the other as it is. */
function switchOverlay(overlays, overlay, isOn) {
  saveOverlays(isOn ? [...new Set([...overlays, overlay])] : overlays.filter((other) => other !== overlay));
  draw();
}

/** Show a short note on the call screen when a call could only be kept on this screen. */
function showSavedNote(text) {
  const note = page.querySelector(".saved-note");
  if (!note) return;
  note.textContent = text;
  note.hidden = false;
}

async function applyUmpireCall(serve, call) {
  setUmpireCall(serve.serve_id, call);
  draw();
  if (!(await sendUmpireCall(serve.serve_id, call))) showSavedNote("Saved on this screen only · the server does not take calls yet");
}

const OPPOSITE = { LEGAL: "FAULT", FAULT: "LEGAL" };

async function buildRender(serveId) {
  app.renders[serveId] = "building";
  draw();
  app.renders[serveId] = (await requestRender(serveId)) ? "ready" : "unavailable";
  draw();
}

/** Arm (Ready) or cancel watching for the serve at once on screen; put it back and say so if the server does not take it. */
async function changeWatching(isWatching) {
  app.watching = isWatching;
  draw();
  if (await setWatching(isWatching)) return;
  app.watching = !isWatching;
  draw();
  showSavedNote(`The server did not answer · Sauron is still ${isWatching ? "not watching" : "watching for the serve"}`);
}

/** Pin every camera's exposure for judging; say so on the call screen if one did not switch. */
async function startGame() {
  const notSwitched = await setCameraMode("game");
  if (notSwitched) showSavedNote(`Game exposure not set: ${notSwitched} · the ball may blur`);
}

function downloadCsv(serves) {
  const url = URL.createObjectURL(new Blob([servesPage.toCsv(serves)], { type: "text/csv;charset=utf-8" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: "serves.csv" });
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
  if (action === "reconnect") connect();
  if (action === "pause" || action === "resume") changeWatching(action === "resume");
  if (action === "overlay") switchOverlay(state.overlays, target.dataset.overlay, target.dataset.on === "true");
  if (action === "start-game") startGame(); // the link itself goes on to the call screen
});

/** A new verdict from the server: store it and, on screens that show calls, redraw. */
function receiveVerdict(message) {
  recordServe(message);
  if (["call", "serves", "live"].includes(currentState().route)) draw();
}

/** Poll the endpoints that are not built yet; each page fills in as soon as one answers.
 * The lens page is left out: it updates its own strip, and a redraw would restart its live picture. */
async function refreshReadings() {
  const askedAt = performance.now();
  const timedStatus = fetchJson(SOURCES.status).then((answer) => [answer, Math.round(performance.now() - askedAt)]);
  const [[status, serverPingMs], calibration, recording] = await Promise.all([timedStatus, fetchJson(SOURCES.calibration), fetchJson(SOURCES.watching)]);
  const watching = recording?.watching ?? null; // null until the server says: today it always records
  const changed = JSON.stringify([status, calibration]) !== JSON.stringify([app.status, app.calibration]);
  const [watchStage, sightings] = [recording?.stage ?? null, recording?.sightings ?? 0]; // watching, ball moving, judging
  const watchingChanged = watching !== app.watching || watchStage !== app.watchStage || sightings !== app.sightings;
  Object.assign(app, { status, calibration, watching, watchStage, sightings, serverPingMs: status ? serverPingMs : null }); // this screen to the server
  const route = currentState().route;
  if ((changed && ["welcome", "setup", "cameras", "start", "live"].includes(route)) || (watchingChanged && route === "call")) draw();
}

/** The opening serve on the sky; fades out as the ball reaches the lens, or at once without motion or 3D. */
async function playIntro(intro) {
  const end = () => { intro.classList.add("out"); setTimeout(() => intro.remove(), 600); };
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return intro.remove();
  intro.addEventListener("served", end, { once: true });
  setTimeout(end, 6000); // the models never arrived: never hold the screen
  await drawModels(intro);
  if (intro.querySelector(".flat-ball")) end();
}

/** Open (or reopen) the link to the server; the page stays as it is. */
function connect() {
  serverLink?.close();
  serverLink = watchServer({ onVerdict: receiveVerdict, onLinkChange(link) { app.link = link; draw(); } });
  refreshReadings();
}

let serverLink;

addEventListener("hashchange", draw);
// A hidden tab lets go of its camera streams: a browser keeps at most six connections to one server and each stream holds one,
// so a second open tab would otherwise starve this one's pictures and models.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) page.querySelectorAll("img[data-media]").forEach((stream) => (stream.src = ""));
  else draw();
});
fitStage(document.querySelector(".stage"));
draw();
playIntro(document.querySelector(".intro"));
connect();
setInterval(refreshReadings, STATUS_REFRESH_MS);
// While Ready is on, ask more often, so "Ball moving" and "Judging" show as they happen.
setInterval(() => app.watching && currentState().route === "call" && refreshReadings(), WATCH_REFRESH_MS);
