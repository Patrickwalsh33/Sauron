// Live view: both cameras as they are right now, so the umpire sees what Sauron sees between serves.
import { SIDES } from "../checks.js";
import { SOURCES } from "../sources.js";
import { backButton, cameraFeed, reading, sideName } from "./parts.js";

const OVERLAYS = [["pose", "Skeleton"], ["ball", "Ball"]];

/** What a tile says while its stream starts: the skeleton model takes a few seconds the first time. */
function loadingMessage(shown) {
  const names = OVERLAYS.filter(([id]) => shown.includes(id)).map(([, label]) => label.toLowerCase());
  return `<i class="loading-ring"></i>${names.length ? `Loading ${names.join(" and ")}` : "Starting the camera"}`;
}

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
    label: `${sideName(side)} camera`, waitingFor: loadingMessage(shown)})}</div>`).join("");
  const latest = state.serves.at(-1);
  const status = state.status;
  return `<main class="live-page"><header class="live-head">${state.isLinked ? '<span class="live-badge"><i></i>Live</span><span>Judging</span>' : '<span class="live-badge off"><i></i>Offline</span><span>Not connected</span>'}${overlaySwitches(shown)}${backButton("#call", "Back to call")}</header>
    ${feeds}
    <div class="live-strip"><span><b>Cameras</b>${reading(status?.cameras?.left?.fps, (fps) => `L ${fps}`)} · ${reading(status?.cameras?.right?.fps, (fps) => `R ${fps} fps`)}</span>
      ${[["Server ping", state.serverPingMs], ["Left cam ping", status?.cameras?.left?.ping_ms], ["Right cam ping", status?.cameras?.right?.ping_ms]]
        .map(([label, ms]) => `<span><b>${label}</b>${reading(ms, (value) => `${value} ms`)}</span>`).join("")}
      <a class="button primary ${latest ? "" : "disabled"}" ${latest ? `href="#replay/left/${encodeURIComponent(latest.serve_id)}"` : ""}>▶ Replay last</a></div></main>`;
}
