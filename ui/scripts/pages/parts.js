// Pieces several pages share: the gauge, camera feeds that say what they wait for, tags, the back button and the step rail.
import { SIDES } from "../checks.js";

/** Escape text from the server before it goes into HTML. */
export const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (character) => `&#${character.charCodeAt(0)};`);

/** The way back: always first in the footer, always the same look. */
export const backButton = (href, label = "Back") => `<a class="button back" href="${href}">‹ ${label}</a>`;

const MENU = [["welcome", "⌂ Home"], ["setup", "Setup"], ["call", "Live call"], ["live", "Live view"], ["serves", "Serves"]];

/** The app menu, drawn once by the shell at the top centre of every page; current is the menu route to mark. */
export function appMenu(current) {
  const links = MENU.map(([route, label]) => `<a class="${route === current ? "on" : ""}" href="#${route}">${label}</a>`).join("");
  return `<nav class="app-menu" aria-label="Pages">${links}</nav>`;
}

/** A small label on a camera picture, with the live dot. */
/** Two sight lines from the bottom corners meeting at a ball, a pulse running up each, and the path drawn through it:
 * the two cameras finding the ball, then the rebuilt flight. Fills its box; the 3D ball sits where the lines meet. */
export const triangulating = () => `<svg class="sightlines building" viewBox="0 0 1000 500" preserveAspectRatio="none" aria-hidden="true">
  <line class="sight" x1="40" y1="500" x2="500" y2="210" pathLength="1000"/><line class="sight" x1="960" y1="500" x2="500" y2="210" pathLength="1000"/>
  <line class="pulse" x1="40" y1="500" x2="500" y2="210" pathLength="1000"/><line class="pulse late" x1="960" y1="500" x2="500" y2="210" pathLength="1000"/>
  <path class="flight" d="M 170 480 Q 300 70 500 210 T 900 330" pathLength="1000"/></svg>
  <div class="found-ball" data-ball data-spin="0.8"></div>`;

const tag = (text) => `<span class="tag"><i class="dot"></i>${text}</span>`;

/**
 * A camera picture or video that shows what it is waiting for until its endpoint answers.
 * kind is "image" (a live MJPEG stream) or "video" (a recorded clip).
 */
export function cameraFeed({ kind, source, label, waitingFor, overlay = "" }) {
  const media = kind === "video"
    ? `<video src="${source}" muted loop playsinline preload="metadata" data-media></video>`
    : `<img data-stream="${source}" alt="" data-media>`; // main.js starts the stream once the 3D models have loaded
  return `<figure class="feed">${media}<p class="waiting">${waitingFor}</p>${overlay}${tag(label)}</figure>`;
}

/** Mark feeds whose source failed, so their "waiting for" note shows instead of a broken picture. */
export function watchFeeds(root) {
  for (const media of root.querySelectorAll("[data-media]")) {
    const figure = media.closest(".feed");
    media.addEventListener("error", () => figure.classList.add("missing"));
    media.addEventListener(media.tagName === "VIDEO" ? "loadeddata" : "load", () => figure.classList.add("ready"));
  }
}

/** The camera name a person reads: "left" → "Left". */
export const sideName = (side) => side[0].toUpperCase() + side.slice(1);

/** Left/right switch for pages that look at one camera at a time. */
export const sideSwitch = (route, current) => `<nav class="side-switch">${SIDES.map((side) =>
  `<a class="${side === current ? "on" : ""}" href="#${route}/${side}">${sideName(side)} camera</a>`).join("")}</nav>`;

/**
 * The height gauge: the waist notch at the top, legal round to the left, fault to the right.
 * needle is degrees from the notch (null hides it); kind colours the inner disc.
 */
export function gauge({ kind, needle = null }) {
  const size = 400, centre = size / 2, radius = size * 0.47;
  const point = (degrees, distance) => {
    const radians = (degrees * Math.PI) / 180;
    return [centre + distance * Math.cos(radians), centre + distance * Math.sin(radians)];
  };
  const arc = (from, to) => {
    const [startX, startY] = point(from, radius), [endX, endY] = point(to, radius);
    return `M${startX} ${startY} A${radius} ${radius} 0 0 1 ${endX} ${endY}`;
  };
  const line = (degrees, inner, outer, className) => {
    const [innerX, innerY] = point(degrees - 90, radius + inner), [outerX, outerY] = point(degrees - 90, radius + outer);
    return `<line class="${className}" x1="${innerX}" y1="${innerY}" x2="${outerX}" y2="${outerY}"/>`;
  };
  return `<svg class="gauge" viewBox="0 0 ${size} ${size}" aria-hidden="true">
    <defs><pattern id="hatch" width="7" height="7" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><rect class="hatch" width="2.5" height="7"/></pattern></defs>
    <path class="track" d="${arc(-210, -90)}"/><path class="fault-zone" d="${arc(-90, 30)}" stroke="url(#hatch)"/>
    ${line(0, -24, 24, "waist")}${needle === null ? "" : line(needle, -30, 28, "needle")}
    <circle class="disc ${kind}" cx="${centre}" cy="${centre}" r="${radius - 46}"/></svg>`;
}

const STEPS = [["cameras", "Cameras"], ["lens", "Lens"], ["court", "Court"], ["height", "Height check"], ["start", "Start"]];

/** The setup rail: every step with its state, the current one marked. progress comes from checks.setupProgress. */
export function stepRail(current, progress) {
  const steps = STEPS.map(([id, label], index) => {
    const state = id === "start" ? (Object.values(progress).every((value) => value === "good") ? "good" : "todo") : progress[id];
    const mark = state === "good" ? "✓" : state === "fix" ? "!" : index + 1;
    return `<a class="step ${state} ${id === current ? "current" : ""}" href="#${id}"><i>${mark}</i>${label}</a>`;
  }).join("");
  return `<nav class="steps" aria-label="Setup steps"><p class="rail-title">Setup steps</p>${steps}</nav>`;
}

/** One reading in a feedback strip; state "good" adds a tick, "fix" a red dot. */
export const metric = (label, value, state = "", note = "") =>
  `<div class="metric ${state}"><span>${label}</span><b>${value}</b>${note ? `<small>${note}</small>` : ""}</div>`;

/** A number with a unit, or a dash while there is no reading yet. */
export const reading = (value, format) => (value == null ? "—" : format(value));
