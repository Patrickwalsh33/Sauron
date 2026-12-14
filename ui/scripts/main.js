// The umpire app's shell: reads the route, gathers what the pages show, draws the page and carries out taps.
// Routes are hash links: #welcome, #setup, #cameras, #lens/left, #position, #record (record and label serves), #start, #call (the umpire screen;
// #live is the same), #replay/both/<serve id> (a replay on the umpire screen) and #serves.
import * as welcome from "./pages/welcome.js";
import * as setup from "./pages/setup.js";
import * as ballPage from "./pages/ball.js";
import * as recordServes from "./pages/recordServes.js";
import * as umpire from "./pages/umpire.js";
import * as servesPage from "./pages/serves.js";
import { appMenu, watchFeeds } from "./pages/parts.js";
import { setupProgress } from "./checks.js";
import { finalCall } from "./call.js";
import { sendUmpireCall, watchServer } from "./feed.js";
import { SOURCES, fetchJson, setCameraMode, setWatching } from "./sources.js";
import { dismissServe, loadDismissed, loadOverlays, loadReplaySpeed, loadServeNumber, loadServes, recordServe, saveOverlays, saveReplaySpeed, setUmpireCall } from "./store.js";
import { drawModels } from "./models.js";
import { fitStage } from "./stage.js";

const PAGES = { welcome, setup, cameras: setup, lens: setup, ball: ballPage, record: recordServes, position: setup, start: setup, call: umpire, live: umpire, replay: umpire, serves: servesPage };
const UMPIRE_ROUTES = ["call", "live"]; // the live umpire screen; a replay is left alone so its clips keep playing
const STATUS_REFRESH_MS = 2000;
const WATCH_REFRESH_MS = 500;
const page = document.querySelector("#page");
const menu = document.querySelector("#menu");
const MENU_ROUTE = { cameras: "setup", lens: "setup", ball: "setup", record: "setup", position: "setup", start: "setup", live: "call", replay: "call" }; // setup steps light up Setup

const app = { link: "connecting", status: null, calibration: null, watching: null };

/** Everything a page needs to draw itself, read fresh each time. */
function currentState() {
  const [route, side, serveId] = location.hash.slice(1).split("/").map(decodeURIComponent);
  return {
    route: Object.hasOwn(PAGES, route) ? route : "welcome", side: side || "left", serveId,
    isLinked: app.link === "connected", isWatching: app.watching !== false, watchStage: app.watchStage, sightings: app.sightings, ball: app.ball, judged: app.judged, toJudge: app.toJudge, judgingId: app.judgingId, dismissed: loadDismissed(), serves: loadServes(), serveNumber: loadServeNumber(), overlays: loadOverlays(), replaySpeed: loadReplaySpeed(),
    status: app.status, serverPingMs: app.serverPingMs, calibration: app.calibration, progress: setupProgress(app.status, app.calibration),
    nowS: Date.now() / 1000,
  };
}

function draw() {
  const state = currentState();
  const playing = playingFeeds();
  const clips = playingClips();
  document.body.dataset.page = state.route;
  page.innerHTML = PAGES[state.route].render(state);
  document.body.dataset.scene = page.querySelector("[data-scene]")?.dataset.scene ?? ""; // tints the sky for each call moment
  PAGES[state.route].setup?.(page, state);
  menu.innerHTML = appMenu(MENU_ROUTE[state.route] ?? state.route);
  watchFeeds(page);
  umpire.setReplaySpeed(page, state.replaySpeed);
  keepPlaying(playing);
  keepClips(clips);
  drawModels(page).finally(() => startStreams(page));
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

/** The judging replay clips now playing, by source: a redraw (each progress tick) must not restart them. */
const playingClips = () => new Map([...page.querySelectorAll("video[data-judging]")].map((video) => [video.getAttribute("src"), video.closest(".feed")]));

function keepClips(playing) {
  for (const video of page.querySelectorAll("video[data-judging]")) {
    const feed = playing.get(video.getAttribute("src"));
    if (feed) video.closest(".feed").replaceWith(feed);
  }
}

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

/** Arm (Ready) or cancel watching for the serve at once on screen; put it back and say so if the server does not take it. */
async function changeWatching(isWatching) {
  app.watching = isWatching;
  draw();
  if (await setWatching(isWatching)) return;
  app.watching = !isWatching;
  draw();
  showSavedNote(`The server did not answer · Sauron is still ${isWatching ? "not watching" : "watching for the serve"}`);
}

/** Auto exposure for judging too: the pinned game exposure left a dim room too dark to find the
 * ball (2026-12-13). Auto stays within one frame (~21 ms), so a fast ball may blur. */
async function startGame() {
  const notSwitched = await setCameraMode("calibrate");
  if (notSwitched) showSavedNote(`Auto exposure not set: ${notSwitched} · the picture may be dark`);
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
  if (action === "export-csv") downloadCsv(state.serves);
  if (action === "reconnect") connect();
  if (action === "pause" || action === "resume") changeWatching(action === "resume");
  if (action === "overlay") switchOverlay(state.overlays, target.dataset.overlay, target.dataset.on === "true");
  if (action === "replay-speed") { saveReplaySpeed(Number(target.dataset.speed)); draw(); } // a replay starts again at that speed
  if (action === "replay-again") draw();
  if (action === "start-game") startGame(); // the link itself goes on to the call screen
  if ((action === "dismiss" || action === "next-serve") && serve) putAwayVerdict(serve, action === "next-serve");
});

/** Put the verdict card away; Next serve also arms Sauron for the next one. */
function putAwayVerdict(serve, isNextServe) {
  dismissServe(serve.serve_id);
  if (isNextServe) changeWatching(true);
  else draw();
}

// Keys for a laptop by the court: Space is the big button (Ready, or Next serve on a verdict), R replays the
// serve on the card, Escape puts the card away or leaves a replay.
addEventListener("keydown", (event) => {
  if (event.target.closest?.("input, textarea") || event.metaKey || event.ctrlKey) return;
  const press = (selector) => page.querySelector(selector)?.click();
  if (event.key === " ") { event.preventDefault(); press("[data-action='next-serve'], [data-action='resume']"); }
  if (event.key === "r" || event.key === "R") press(".ump-choice.replay");
  if (event.key === "Escape") press("[data-action='dismiss'], .ump-strip.replay .ump-go");
});

/** A new verdict from the server: store it and, on screens that show calls, redraw. */
function receiveVerdict(message) {
  const state = currentState();
  const isAwaitedReplay = state.route === "replay" && state.serveId === message.serve_id && !state.serves.some((serve) => serve.serve_id === message.serve_id);
  recordServe(message);
  if ([...UMPIRE_ROUTES, "serves"].includes(state.route) || isAwaitedReplay) draw(); // a replay link opened before its serve arrived
}

/** Poll the endpoints that are not built yet; each page fills in as soon as one answers.
 * The lens and ball pages are left out: they update their own strips, and a redraw would restart the live picture. */
async function refreshReadings() {
  const askedAt = performance.now();
  const timedStatus = fetchJson(SOURCES.status).then((answer) => [answer, Math.round(performance.now() - askedAt)]);
  const [[status, serverPingMs], calibration, recording] = await Promise.all([timedStatus, fetchJson(SOURCES.calibration), fetchJson(SOURCES.watching)]);
  const watching = recording?.watching ?? null; // null until the server says: today it always records
  const changed = JSON.stringify([status, calibration]) !== JSON.stringify([app.status, app.calibration]);
  const progress = { watchStage: recording?.stage ?? null, sightings: recording?.sightings ?? 0, ball: recording?.ball ?? null, judged: recording?.judged ?? 0, toJudge: recording?.to_judge ?? 0, judgingId: recording?.serve_id ?? null };
  const watchingChanged = watching !== app.watching || Object.entries(progress).some(([key, value]) => app[key] !== value);
  const camerasChanged = JSON.stringify(status?.cameras && Object.keys(status.cameras).map((side) => status.cameras[side]?.fps > 0))
    !== JSON.stringify(app.status?.cameras && Object.keys(app.status.cameras).map((side) => app.status.cameras[side]?.fps > 0));
  Object.assign(app, { status, calibration, watching, ...progress, serverPingMs: status ? serverPingMs : null }); // this screen to the server
  const route = currentState().route;
  if ((changed && ["welcome", "setup", "cameras", "start"].includes(route)) || ((watchingChanged || camerasChanged) && UMPIRE_ROUTES.includes(route))) draw();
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
setInterval(() => app.watching && UMPIRE_ROUTES.includes(currentState().route) && refreshReadings(), WATCH_REFRESH_MS);
