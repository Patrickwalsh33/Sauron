// Live view: both cameras as they are right now, so the umpire sees what Sauron sees between serves.
import { SIDES } from "../checks.js";
import { describeCall } from "../call.js";
import { SOURCES } from "../sources.js";
import { backButton, cameraFeed, reading, sideName } from "./parts.js";

const ago = (savedS) => {
  const seconds = Math.max(0, Math.round(Date.now() / 1000 - savedS));
  if (seconds < 90) return `${seconds} s ago`;
  if (seconds < 90 * 60) return `${Math.round(seconds / 60)} min ago`;
  return seconds < 36 * 3600 ? `${Math.round(seconds / 3600)} h ago` : `${Math.round(seconds / 86400)} days ago`;
};

const OVERLAYS = [["pose", "Skeleton"], ["ball", "Ball"]];

/** "Skeleton Off | On" and "Ball Off | On": each pair turns its own overlay off or on, on every page's cameras. */
function overlaySwitches(shown) {
  return `<div class="overlay-switches">${OVERLAYS.map(([id, label]) => {
    const isOn = shown.includes(id);
    const choice = (on, text) => `<a class="${on === isOn ? "on" : ""}" data-action="overlay" data-overlay="${id}" data-on="${on}">${text}</a>`;
    return `<span class="overlay-switch"><b>${label}</b><nav role="group" aria-label="${label}">${choice(false, "Off")}${choice(true, "On")}</nav></span>`;
  }).join("")}</div>`;
}

export function render(state) {
  const shown = OVERLAYS.map(([id]) => id).filter((id) => state.overlays.includes(id));
  const feeds = SIDES.map((side) => `<div class="tile cam-${side}">${cameraFeed({ kind: "image", source: SOURCES.liveCamera(side, shown),
    label: `${sideName(side)} camera`, waitingFor: `Waiting for ${SOURCES.liveCamera(side, shown)}`})}</div>`).join("");
  const latest = state.serves.at(-1);
  const lastCall = latest ? `${describeCall({ serve: latest, isLinked: true, serveNumber: 1 }).word} · ${ago(latest.saved_s)}` : "None yet";
  const status = state.status;
  return `<main class="live-page"><header class="live-head">${state.isLinked ? '<span class="live-badge"><i></i>Live</span><span>Judging</span>' : '<span class="live-badge off"><i></i>Offline</span><span>Not connected</span>'}${overlaySwitches(shown)}${backButton("#call", "Back to call")}</header>
    ${feeds}
    <div class="live-strip"><span><b>Cameras</b>${reading(status?.cameras?.left?.fps, (fps) => `L ${fps}`)} · ${reading(status?.cameras?.right?.fps, (fps) => `R ${fps} fps`)}</span>
      <span><b>Last call</b>${lastCall}</span>
      <a class="button primary ${latest ? "" : "disabled"}" ${latest ? `href="#replay/left/${encodeURIComponent(latest.serve_id)}"` : ""}>▶ Replay last</a></div></main>`;
}
