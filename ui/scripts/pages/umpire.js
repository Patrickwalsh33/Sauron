// The umpire screen: both cameras live in the middle, so the umpire always sees the court is in view,
// one strip below that follows the serve (Ready → Watching → Ball in play → Judging), and the verdict on a
// card over the cameras until the umpire puts it away. Replay plays in the same tiles (#replay/both/<id>), with
// the judging drawn over the pictures (judgingReplay.js): the ball slowed down, the hit zoomed in, the waist on the body.
import { describeCall, needleDegrees, serveLabel, umpireMoment, verdictOnScreen, waistText } from "../call.js";
import { SIDES } from "../checks.js";
import { SOURCES } from "../sources.js";
import { playJudging } from "../judgingReplay.js";
import { cameraFeed, escapeHtml, gauge, sideName } from "./parts.js";

const OVERLAYS = [["pose", "Skeleton"], ["ball", "Ball"]];
const SYMBOL = { fault: "✕", legal: "✓", decide: "?", noserve: "–" };

/** "Skeleton Off | On" and "Ball Off | On": each pair turns its own overlay off or on, on every camera picture. */
export function overlaySwitches(shown) {
  return `<div class="overlay-switches">${OVERLAYS.map(([id, label]) => {
    const isOn = shown.includes(id);
    const choice = (on, text) => `<a class="${on === isOn ? "on" : ""}" data-action="overlay" data-overlay="${id}" data-on="${on}">${text}</a>`;
    return `<span class="overlay-switch"><b>${label}</b><nav role="group" aria-label="${label}">${choice(false, "Off")}${choice(true, "On")}</nav></span>`;
  }).join("")}</div>`;
}

/** The bar along the top: link and camera health on the left, the serve and overlay switches on the right. */
function topBar(state, serveText) {
  const cameras = SIDES.filter((side) => state.status?.cameras?.[side]?.fps > 0);
  const health = !state.isLinked ? ["lost", "Not connected"]
    : cameras.length === 2 ? ["good", "Both cameras live"]
    : ["warn", cameras.length ? `Only the ${cameras[0]} camera` : "No camera pictures"];
  return `<header class="ump-bar"><span class="ump-health ${health[0]}"><i class="dot"></i>${health[1]}</span>
    <span class="ump-serve">${serveText}</span>${overlaySwitches(state.overlays)}</header>`;
}

/** The two live cameras; data-moment on the page lights their frames as the serve goes on. */
function liveTiles(state) {
  return SIDES.map((side) => `<div class="ump-tile ${side}">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, state.overlays),
    label: `${sideName(side)} · live`, waitingFor: `<i class="loading-ring"></i>Waiting for the ${side} camera` })}<i class="scan" aria-hidden="true"></i></div>`).join("");
}

/** The strip under the cameras: what is happening now, and the one thing to press. */
function strip(moment) {
  const button = {
    off: `<a class="ump-go" data-action="reconnect">↻ Reconnect</a>`,
    paused: `<a class="ump-go ready" data-action="resume"><b>●</b> Ready</a>`,
    watching: `<a class="ump-quiet" data-action="pause">Cancel</a>`,
    moving: `<a class="ump-quiet" data-action="pause">Cancel</a>`,
    judging: `<a class="ump-quiet" data-action="pause">Discard</a>`,
  }[moment.kind];
  const meter = moment.kind === "judging"
    ? `<div class="ump-progress ${moment.fraction === null ? "unknown" : ""}"><i style="width:${Math.round((moment.fraction ?? 0) * 100)}%"></i></div>`
    : "";
  return `<section class="ump-strip"><div class="ump-now"><h1>${moment.word}</h1><p>${escapeHtml(moment.detail)}</p></div>${meter}${button}</section>`;
}

/** The verdict over the cameras: the call, how far from the waist, why, and what the umpire can do about it. */
function verdictCard(serve) {
  const words = describeCall({ serve, isLinked: true, serveNumber: serve.serveNumber });
  const kind = words.kind;
  const hasHeight = serve.verdict.margin_m != null;
  const needle = hasHeight ? needleDegrees(serve.verdict) : null;
  const decided = ["fault", "legal"].includes(kind);
  const replay = `href="#replay/both/${encodeURIComponent(serve.serve_id)}"`;
  const choices = serve.umpireCall
    ? `<a class="ump-choice" data-call="undo">↺ Undo my call</a>`
    : decided ? `<a class="ump-choice" data-action="overrule">⇄ Overrule</a><a class="ump-choice" data-call="LET">Let</a>`
    : `<span class="ump-ask">Your call:</span><a class="ump-choice legal" data-call="LEGAL">✓ Legal</a><a class="ump-choice fault" data-call="FAULT">✕ Fault</a><a class="ump-choice" data-call="LET">Let</a>`;
  return `<section class="ump-card ${kind}" data-scene="${kind}">
    <div class="ump-ring">${gauge({ kind, needle })}<span class="symbol">${SYMBOL[kind] ?? "?"}</span></div>
    <div class="ump-call"><p class="ump-kicker">Serve ${serve.number} · ${serveLabel(serve.serveNumber)}</p>
      <h1>${words.word}</h1><p class="ump-detail">${words.detail}</p>
      <p class="ump-reason">${escapeHtml(hasHeight && !decided ? waistText(serve.verdict) : words.reason)}</p></div>
    <nav class="ump-actions"><a class="ump-choice replay" ${replay}>▶ Replay</a>${choices}
      <span class="ump-spacer"></span><a class="ump-choice" data-action="dismiss">Dismiss</a><a class="ump-go ready" data-action="next-serve">Next serve ›</a></nav>
    <p class="saved-note" hidden></p></section>`;
}

/** One serve played back in the tiles: each camera's pictures under a canvas the judging is drawn on. */
function replayView(state, serve) {
  const words = describeCall({ serve, isLinked: true, serveNumber: serve.serveNumber });
  const tiles = SIDES.map((side) => `<div class="ump-tile ${side}"><figure class="feed judging-replay"><div class="judging-stage">
    <video src="${SOURCES.judgingClip(serve.serve_id, side)}" muted playsinline preload="auto" data-media></video><canvas aria-hidden="true"></canvas></div>
    <p class="waiting"><i class="loading-ring"></i>Making the ${side} replay</p><span class="tag"><i class="dot"></i>${sideName(side)} · replay</span></figure></div>`).join("");
  return `${tiles}<section class="ump-strip replay" data-replay-of="${escapeHtml(serve.serve_id)}"><div class="ump-now"><h1 data-step-title>Replay</h1>
    <p data-step-detail>Serve ${serve.number} · ${words.word} · ${escapeHtml(words.reason)}</p></div>
    <nav class="ump-tabs speed">${speedButtons(state.replaySpeed)}</nav><a class="ump-choice" data-action="replay-again">↺ Again</a><a class="ump-go" href="#call">‹ Back to live</a></section>`;
}

/** On a replay page, play the judging replay; each step's words go in the strip. */
export function setup(root, state) {
  const strip = root.querySelector("[data-replay-of]");
  if (!strip) return;
  const show = (step) => {
    strip.dataset.step = step.kind;
    strip.querySelector("[data-step-title]").textContent = step.title;
    strip.querySelector("[data-step-detail]").textContent = step.detail;
  };
  playJudging(root, strip.dataset.replayOf, state.replaySpeed ?? 1, show, () => strip.isConnected)
    .catch(() => show({ kind: "play", title: "Replay", detail: "This serve's replay could not be made" }));
}

export const REPLAY_SPEEDS = [0.5, 1, 2];

/** The replay speed choices; the umpire's last choice is lit. */
const speedButtons = (current) => REPLAY_SPEEDS.map((speed) => `<a class="${speed === current ? "on" : ""}" data-action="replay-speed" data-speed="${speed}">${speed}×</a>`).join("");

/** Play every replay clip on the page at `speed` (1 is real speed), and light that speed's button. */
export function setReplaySpeed(root, speed) {
  for (const video of root.querySelectorAll("video[data-replay]")) video.defaultPlaybackRate = video.playbackRate = speed;
  for (const button of root.querySelectorAll("[data-action='replay-speed']")) button.classList.toggle("on", Number(button.dataset.speed) === speed);
}

/** The serve being judged, played back in the tiles while the judge works. */
const judgingTiles = (serveId) => SIDES.map((side) => `<div class="ump-tile ${side}">${replayClip(SOURCES.judgingClip(serveId, side), `${sideName(side)} · replay`, `<i class="loading-ring"></i>Making the ${side} replay`, "data-judging")}</div>`).join("");

/** A recorded clip that plays by itself, round and round. */
const replayClip = (source, label, waitingFor, extra = "") => `<figure class="feed"><video src="${source}" autoplay muted loop playsinline data-media data-replay ${extra}></video>
  <p class="waiting">${waitingFor}</p><span class="tag"><i class="dot"></i>${label}</span></figure>`;

/** routes: #call (and #live) the live screen, #replay/both/<serve id> a replay in the same place. */
export function render(state) {
  const latest = state.serves.at(-1) ?? null;
  const replaying = state.route === "replay" ? state.serves.find((serve) => serve.serve_id === state.serveId) ?? null : null;
  const card = replaying ? null : verdictOnScreen(latest, state.dismissed, state.nowS);
  const moment = umpireMoment(state);
  const shown = replaying ?? card;
  const serveText = shown ? `Serve ${shown.number} · ${serveLabel(shown.serveNumber)}` : `Serve ${state.serves.length + 1} · ${serveLabel(state.serveNumber)}`;
  const body = replaying ? replayView(state, replaying)
    : state.route === "replay" ? `<p class="ump-missing">That serve is not on this screen · <a href="#call">back to live</a></p>`
    : `${moment.kind === "judging" && state.judgingId ? judgingTiles(state.judgingId) : liveTiles(state)}${strip(moment)}${card ? verdictCard(card) : ""}`;
  return `<main class="umpire-page" data-moment="${replaying ? "replay" : card ? "verdict" : moment.kind}">${topBar(state, serveText)}${body}</main>`;
}
