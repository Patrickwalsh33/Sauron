// The live call: one big gauge ring in the centre with the call inside, the word under it, a tap on each side.
// Each moment has its own sky and a blurred player behind everything (Ready, Fault, Legal, Your call, Not judging).
import { describeCall, needleDegrees, serveLabel, serveOnScreen, watchingText } from "../call.js";
import { SIDES } from "../checks.js";
import { SOURCES } from "../sources.js";
import { cameraFeed, escapeHtml, gauge, sideName } from "./parts.js";

const PLAYER = { waiting: "overhead", paused: "overhead", fault: "smash", legal: "ready", decide: "ready", off: "overhead" };
const SYMBOL = { fault: "✕", legal: "✓", decide: "?", off: "!" };

/** The two big taps for each moment: [icon, label, attributes]. */
function taps(kind, serve) {
  const replay = serve ? `href="#replay/left/${encodeURIComponent(serve.serve_id)}"` : `aria-disabled="true"`;
  const overrule = serve?.umpireCall ? ["↺", "Undo my call", 'data-call="undo"'] : ["⇄", "Overrule", 'data-action="overrule"'];
  return {
    waiting: [["▶", "Replay last", replay], ["≡", "Serves", 'href="#serves"']],
    paused: [["●", "Ready", 'data-action="resume"'], ["≡", "Serves", 'href="#serves"']],
    noserve: [["●", "Ready", 'data-action="resume"'], ["▶", "Replay", replay]],
    fault: [["▶", "Replay", replay], overrule],
    legal: [["▶", "Replay", replay], overrule],
    decide: [["✓", "Legal", 'data-call="LEGAL"'], ["✕", "Fault", 'data-call="FAULT"']],
    off: [["↻", "Reconnect", 'data-action="reconnect"'], ["◎", "Cameras", 'href="#cameras"']],
  }[kind];
}

function tapButtons(kind, serve) {
  const [left, right] = taps(kind, serve);
  const leftClass = kind === "decide" ? "legal-choice" : "primary";
  const rightClass = kind === "decide" ? "fault-choice" : "";
  const subline = left[1].startsWith("Replay") ? "<small>Left · Right · 3D</small>" : "";
  return `<a class="tap left ${leftClass}" ${left[2]}><b>${left[0]}</b>${left[1]}${subline}</a>
    <a class="tap right ${rightClass}" ${right[2]}><b>${right[0]}</b>${right[1]}</a>`;
}

/** The status line: which serve, and whether Sauron is recording. On the umpire's screen it also pauses and resumes. */
function statusLine(state, serve, kind, viewer) {
  const label = serve ? `Serve ${serve.number} · ${serveLabel(serve.serveNumber)}` : `Serve ${state.serves.length + 1} · ${serveLabel(state.serveNumber)}`;
  const [health, look, toggle] = kind === "off" ? ["Not connected", "lost", ""]
    : state.isWatching ? [watchingText(state), "watching", '<b data-action="pause">Cancel</b>']
    : ["Not watching", "paused", ""]; // the big Ready tap arms it
  return `<span class="health ${look}"><i class="dot"></i>${health}${viewer ? "" : toggle}</span><span class="serve-label">${label}</span>`;
}

/** While waiting for a serve: both cameras small in the bottom corners, so the umpire sees Sauron is watching. */
const watchingCameras = (overlays) => SIDES.map((side) => `<div class="watch-camera ${side}">${cameraFeed({ kind: "image",
  source: SOURCES.liveCamera(side, overlays), label: sideName(side), waitingFor: "No picture yet" })}</div>`).join("");

/** viewer is the spectator screen (screen.html): the same call, no taps. state.nowS is the time now, in seconds. */
export function render(state, { viewer = false } = {}) {
  const latest = state.serves.at(-1) ?? null;
  const serve = serveOnScreen(latest, state.nowS);
  const words = describeCall({ serve, isLinked: state.isLinked, serveNumber: state.serveNumber, lastServe: latest, isWatching: state.isWatching, watchStage: state.watchStage, sightings: state.sightings });
  const kind = words.kind;
  const needle = serve && ["fault", "legal"].includes(kind) ? needleDegrees(serve.verdict) : null;
  const cameras = viewer || kind !== "waiting" ? "" : watchingCameras(state.overlays);
  const controls = viewer ? "" : `${tapButtons(kind, serve ?? latest)}${["fault", "legal"].includes(kind) && !serve?.umpireCall ? `<a class="let" data-call="LET">Let</a>` : ""}`;
  return `<main class="call-page" data-scene="${kind}">
    <img class="player" src="assets/cutouts/${PLAYER[kind]}.png" alt="">
    <header class="status">${statusLine(state, serve, kind, viewer)}</header>
    <div class="call-centre">${["waiting", "paused", "noserve"].includes(kind) ? `<div class="watched-ball" data-ball data-follow></div>` : `<div class="call-ring">${gauge({ kind, needle })}<span class="symbol">${SYMBOL[kind]}</span></div>`}
      <h1 class="word">${words.word}</h1><p class="detail">${words.detail}</p><p class="reason">${escapeHtml(words.reason)}</p></div>
    ${controls}${cameras}${kind === "waiting" && !viewer ? WATCH_LINES : ""}<p class="saved-note" hidden></p></main>`;
}

// Ready: sight lines from each camera tile, and from the top of the screen above them, meeting at the ball, a pulse running along each.
const WATCH_LINES = `<svg class="sightlines watching" viewBox="0 0 1600 900" aria-hidden="true">
  ${["left", "right"].flatMap((side) => ["low", "high"].map((end) => `<line class="sight ${side} ${end}" pathLength="1000"/>`)).join("")}
  <line class="pulse left low" pathLength="1000"/><line class="pulse right low late" pathLength="1000"/>
  <line class="pulse left high late" pathLength="1000"/><line class="pulse right high" pathLength="1000"/></svg>`;

/** Aim the Ready sight lines at the ball's centre, in stage units: from the top middle of each camera tile, and from the top edge above it. */
export function setup(root) {
  const lines = root.querySelector(".sightlines.watching"), ball = root.querySelector(".watched-ball");
  if (!lines || !ball) return;
  const page = root.querySelector(".call-page").getBoundingClientRect(), scale = page.width / 1600;
  const toStage = (x, y) => [(x - page.left) / scale, (y - page.top) / scale];
  const ballBox = ball.getBoundingClientRect();
  const [ballX, ballY] = toStage(ballBox.left + ballBox.width / 2, ballBox.top + ballBox.height / 2);
  for (const side of ["left", "right"]) {
    const tile = root.querySelector(`.watch-camera.${side}`).getBoundingClientRect();
    const [x, y] = toStage(tile.left + tile.width / 2, tile.top);
    for (const [end, startY] of [["low", y], ["high", 0]]) {
      for (const line of lines.querySelectorAll(`.${side}.${end}`)) Object.entries({ x1: x, y1: startY, x2: ballX, y2: ballY }).forEach(([name, value]) => line.setAttribute(name, value));
    }
  }
}
