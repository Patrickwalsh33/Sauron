// Setup · Record serves: record both cameras while someone serves, play the clip back and label it
// legal or fault, with a note. Builds a set of known serves to test the judge on (server/calib/serve_clips.py).
import { SIDES } from "../checks.js";
import { SOURCES, fetchJson } from "../sources.js";
import { backButton, escapeHtml, sideName } from "./parts.js";

const POLL_MS = 500;
const LABEL_WORDS = { LEGAL: "Legal", FAULT: "Fault", NOT_A_SERVE: "Not a serve" };
const KEYS = { r: "record", l: "LEGAL", f: "FAULT" };

export function render() {
  return `<main class="setup-page lens record-serves"><h1 class="heading">Record serves<span class="full-stop">.</span></h1>
    <div class="feeds" data-serve-feeds></div><div class="lens-live" data-serve-panel></div></main>`;
}

const liveFeeds = () => SIDES.map((side) => `<figure class="feed ready"><img src="${SOURCES.liveCamera(side)}" alt="">
  <span class="tag"><i class="dot"></i>${sideName(side)} · live</span></figure>`).join("");

const clipFeeds = (clip) => clip.sides.map((side) => `<figure class="feed ready">
  <video src="${SOURCES.serveClipVideo(clip.name, side)}" controls autoplay muted loop playsinline></video>
  <span class="tag">${sideName(side)} · ${escapeHtml(clip.name)}</span></figure>`).join("");

const button = (action, label, { primary = false, enabled = true, key = "" } = {}) =>
  `<a class="button ${primary ? "primary" : ""} ${enabled ? "" : "disabled"}" data-serve="${action}">${label}${key ? `<kbd>${key}</kbd>` : ""}</a>`;

function clipList(page) {
  const clips = page.server?.clips ?? [];
  if (!clips.length) return "";
  const legal = clips.filter((clip) => clip.label === "LEGAL").length, fault = clips.filter((clip) => clip.label === "FAULT").length;
  const rows = clips.map((clip) => `<a class="clip-row ${clip.label ? "done" : ""} ${clip.name === page.chosen ? "here" : ""}" data-clip="${clip.name}">
    <span>${clip.name}${clip.note ? ` · ${escapeHtml(clip.note)}` : ""}</span><b>${LABEL_WORDS[clip.label] ?? "Not labelled"}</b></a>`).join("");
  return `<div class="clip-list"><span>Clips · ${clips.length} · ${legal} legal · ${fault} fault</span>${rows}</div>`;
}

function panel(page) {
  const recording = page.server?.recording, clip = chosenClip(page);
  const words = recording ? `<b>Recording</b> ${Math.round(page.server.seconds)} s · serve now, then press Stop`
    : clip ? `Was this serve legal? Add a note if it helps (e.g. <i>too high</i>, <i>foot fault</i>)`
    : "Press <b>Record</b>, serve, then <b>Stop</b>. Both cameras are kept.";
  const labelling = clip && !recording ? `<label class="frames-choice">Note<input data-note value="${escapeHtml(page.note)}" maxlength="200"></label>` : "";
  const labels = clip && !recording ? Object.entries(LABEL_WORDS).map(([label, word]) =>
    button(label, word, { primary: clip.label === label, key: { LEGAL: "L", FAULT: "F" }[label] ?? "" })).join("") : "";
  return `<div class="feedback six"><div class="instruction">${words}${page.toast ? `<span class="lens-toast ${page.toast.kind}">${escapeHtml(page.toast.text)}</span>` : ""}</div>
      ${labelling}${clipList(page)}</div>
    <footer class="actions">${backButton("#setup", "Checklist")}${clip && !recording ? button("live", "Live cameras") : ""}${labels}
      ${button("record", recording ? "Stop" : "Record", { primary: !clip || recording, enabled: page.server != null, key: "R" })}</footer>`;
}

const chosenClip = (page) => page.server?.clips.find((clip) => clip.name === page.chosen);

function draw(page) {
  const clip = page.server?.recording ? null : chosenClip(page);
  const feedKey = clip ? `${clip.name}:${clip.sides}` : "live";
  if (feedKey !== page.feedKey) {
    page.feeds.innerHTML = clip ? clipFeeds(clip) : liveFeeds();
    page.feedKey = feedKey;
  }
  const html = panel(page);
  if (html !== page.panelHtml && !page.panel.contains(document.activeElement?.closest("[data-note]"))) page.panel.innerHTML = page.panelHtml = html;
}

async function post(url, body) {
  try {
    const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return response.ok ? await response.json() : { error: (await response.text()).match(/Message: ([^<]*)/)?.[1] ?? "the server refused it" };
  } catch {
    return { error: "the server did not answer" };
  }
}

/** A new reading: when a recording has just ended, open its clip for labelling. */
function receive(page, server) {
  if (!server || server.error) return;
  if (page.server?.recording && !server.recording) choose(page, server.clips[0]?.name);
  page.server = server;
}

function choose(page, name) {
  page.chosen = name ?? null;
  page.note = page.server?.clips.find((clip) => clip.name === name)?.note ?? "";
}

async function act(page, action) {
  if (action === "live") choose(page, null);
  if (action === "record") receive(page, await post(SOURCES.serveClipsRecord, { action: page.server?.recording ? "stop" : "start" }));
  if (action in LABEL_WORDS && chosenClip(page)) {
    const answer = await post(SOURCES.serveClipLabel(page.chosen), { label: action, note: page.note });
    page.toast = answer.error ? { kind: "fix", text: `Not saved: ${answer.error}` } : { kind: "good", text: `${LABEL_WORDS[action]} ✓` };
    receive(page, answer);
  }
  draw(page);
}

let pollTimer;
export function setup(root) {
  clearInterval(pollTimer);
  const container = root.querySelector(".record-serves");
  if (!container) return;
  const page = { chosen: null, note: "", feeds: container.querySelector("[data-serve-feeds]"), panel: container.querySelector("[data-serve-panel]") };
  container.addEventListener("click", (event) => {
    const picked = event.target.closest("[data-clip]");
    if (picked) { choose(page, picked.dataset.clip); page.toast = null; return draw(page); }
    const pressed = event.target.closest("[data-serve]");
    if (pressed && !pressed.classList.contains("disabled")) act(page, pressed.dataset.serve);
  });
  container.addEventListener("input", (event) => { if (event.target.matches("[data-note]")) page.note = event.target.value; });
  const onKey = (event) => {
    if (!container.isConnected) return document.removeEventListener("keydown", onKey);
    if (event.target.closest?.("input") || event.metaKey || event.ctrlKey) return;
    const action = KEYS[event.key.toLowerCase()];
    if (action) { event.preventDefault(); act(page, action); }
  };
  document.addEventListener("keydown", onKey);
  const refresh = async () => {
    if (!container.isConnected) return clearInterval(pollTimer);
    receive(page, await fetchJson(SOURCES.serveClips));
    draw(page);
  };
  refresh();
  pollTimer = setInterval(refresh, POLL_MS);
}
