// Setup · Ball: record 30 s from one camera (or upload a video), then click the ball in the number of its frames
// the umpire picks. #ball/train is the Train view (pages/ballTraining.js).
// The server keeps the clip, its whole video and the saved labels (server/calib/ball_labels.py); they train the ball detector.
import { SOURCES, fetchJson } from "../sources.js";
import { backButton, metric, sideName, sideSwitch, stepRail } from "./parts.js";
import * as training from "./ballTraining.js";

const POLL_MS = 400;
const TOAST_MS = 3000;
const MIN_RADIUS_PX = 3; // a drag shorter than twice this is a click: the centre only
const FRAME_CHOICES = [50, 100, 150, 200, 300];
const DEFAULT_FRAMES = 150;
const SECONDS_PER_LABEL = 3;
const KEYS = { n: "none", arrowleft: "prev", a: "prev", arrowright: "next", d: "next", x: "clear", s: "save" };

export function render(state) {
  if (state.side === "train") return training.render(state);
  return `<main class="setup-page lens ball">${stepRail("ball", state.progress)}<h1 class="heading">Ball · ${state.side} camera<span class="full-stop">.</span></h1>
    ${sideSwitch("ball", state.side)}<div class="feed-big" data-ball-feed></div><div class="lens-live" data-ball-panel="${state.side}"></div></main>`;
}

const button = (action, label, { primary = false, enabled = true, key = "" } = {}) =>
  `<a class="button ${primary ? "primary" : ""} ${enabled ? "" : "disabled"}" data-ball="${action}">${label}${key ? `<kbd>${key}</kbd>` : ""}</a>`;

/** Which screen to show: the live picture to record from (the page opens here), the countdown, or the frames to label. */
function viewOf(page) {
  if (["countdown", "recording"].includes(page.server?.phase)) return "recording";
  return page.server?.clip && page.isLabelling ? "labelling" : "record";
}

function liveFeed(side) {
  return `<figure class="feed ready"><img src="${SOURCES.liveCamera(side)}" alt=""><p class="timer" data-timer></p>
    <span class="tag"><i class="dot"></i>${sideName(side)} · live</span></figure>`;
}

function frameFeed(page) {
  const { width, height, frames } = page.server, label = page.labels[page.index];
  const mark = label ? ring(label, width, height)
    : label === null ? `<span class="no-ball">No ball in this frame</span>` : "";
  return `<figure class="feed ready"><div class="label-frame" style="aspect-ratio:${width} / ${height}">
    <img src="${SOURCES.ballFrame(page.side, page.index, page.server.clip)}" alt="" data-frame draggable="false">${mark}</div>
    <span class="tag">Frame ${page.index + 1} of ${frames}</span></figure>`;
}

/** The circle drawn round the ball, or an X on its centre when only the centre was marked. */
function ring([u, v, radius], width, height) {
  const place = `left:${(u / width) * 100}%;top:${(v / height) * 100}%`;
  if (!radius) return `<span class="ball-mark centre-only" style="${place}">×</span>`;
  return `<span class="ball-mark" style="${place};width:${((radius * 2) / width) * 100}%"></span>`;
}

/** One cell per frame: green with the ball, grey without, empty when not done yet. Click one to go to it. */
function frameStrip(page) {
  const cells = Array.from({ length: page.server.frames }, (_, index) => {
    const label = page.labels[index];
    const kind = label ? "ball" : label === null ? "none" : "";
    return `<i class="${kind} ${index === page.index ? "here" : ""}" data-go="${index}"></i>`;
  }).join("");
  return `<div class="frame-strip">${cells}</div>`;
}

function counts(page) {
  const values = Object.values(page.labels);
  return { done: values.length, ball: values.filter(Boolean).length, none: values.filter((value) => value === null).length };
}

function recordPanel(page) {
  const recording = viewOf(page) === "recording";
  const words = page.server?.phase === "countdown" ? "Get ready…" : recording ? "<b>Recording</b> Keep the ball moving all round the picture"
    : "Pick how many frames to label, then move the ball <b>all round the picture</b> for 30 s: near, far, fast and slow. Or upload a video from this camera.";
  const actions = `${backButton(BACK[page.side])}
    <label class="button ${recording ? "disabled" : ""}">Upload video<input type="file" accept="video/*" hidden data-upload></label>
    ${button("record", "Record 30 s", { primary: true, enabled: !recording && !page.busy })}<a class="button" href="#ball/train">Train</a>${nextLink(page.side, false)}`;
  const options = FRAME_CHOICES.map((count) => `<option ${count === page.framesToLabel ? "selected" : ""}>${count}</option>`).join("");
  return `<div class="feedback six"><div class="instruction">${page.busy ? "Reading the video…" : words}${toastHtml(page)}</div>
    ${clipList(page, recording)}<label class="frames-choice">Frames to label<select data-frames ${recording ? "disabled" : ""}>${options}</select><small>spread evenly over the video</small></label>
    ${metric("Time", `≈ ${Math.round((page.framesToLabel * SECONDS_PER_LABEL) / 60)} min`, "", `${SECONDS_PER_LABEL} s a frame`)}</div>
    <footer class="actions">${actions}</footer>`;
}

function labelPanel(page) {
  const { done, ball, none } = counts(page), frames = page.server.frames, finished = done >= frames;
  const instruction = finished && !page.unsaved ? `Every frame labelled and saved. <a class="button primary" href="#ball/train">Train ›</a>`
    : finished ? "Every frame labelled. Press <b>Save</b>"
    : "<b>Circle</b>: press on the ball's left edge, drag to its right edge.<br><b>X</b>: ball partly hidden? Click its centre.<br>Not in the picture? Press <b>No ball</b>";
  return `<div class="feedback six"><div class="instruction">${instruction}${toastHtml(page)}</div>
      ${metric("Labelled", `${done} of ${frames}`, finished ? "good" : "", `${ball} ball · ${none} no ball`)}
      ${metric("Saved", page.unsaved ? `${page.unsaved} unsaved` : "All saved", page.unsaved ? "fix" : "good", page.server.clip)}
      ${frameStrip(page)}</div>
    <footer class="actions">${backButton(BACK[page.side])}${button("new-clip", "Redo")}
      ${button("prev", "‹ Previous frame", { key: "A" })}${button("none", "No ball", { key: "N" })}${button("next", "Next frame ›", { key: "D" })}
      ${button("clear", "Clear", { key: "X" })}${button("save", "Save", { primary: !finished || page.unsaved > 0, key: "S", enabled: page.unsaved > 0 })}
      ${nextLink(page.side, finished && !page.unsaved)}</footer>`;
}

/** Every clip of this camera, the team's included once pulled: pick one to label or check it. */
function clipList(page, recording) {
  const clips = page.server?.clips ?? [];
  if (!clips.length) return "";
  const rows = clips.map((clip) => `<a class="clip-row ${clip.labelled >= clip.frames ? "done" : ""} ${recording ? "disabled" : ""}" data-clip="${clip.name}">
    <span>${clip.name}</span><b>${clip.labelled} of ${clip.frames}</b></a>`).join("");
  return `<div class="clip-list"><span>Clips · pick one to label</span>${rows}</div>`;
}

const BACK = { left: "#lens/right", right: "#ball/left" };
const NEXT = { left: ["#ball/right", "Next: right camera"], right: ["#position", "Next: camera position"] };

/** Judging does not wait for ball labels, so the next step is always open; it is the main button once this clip is done. */
const nextLink = (side, isDone) => `<a class="button ${isDone ? "primary" : ""}" href="${NEXT[side][0]}">${NEXT[side][1]}</a>`;

const toastHtml = (page) => (page.toast && Date.now() < page.toast.until ? `<span class="lens-toast ${page.toast.kind}">${page.toast.text}</span>` : "");

/** Draw the page: the picture only when it changes (so the live stream is not restarted), the panel every time. */
function draw(page) {
  const view = viewOf(page);
  const feedKey = view === "labelling" ? `${page.index}:${JSON.stringify(page.labels[page.index])}` : view;
  if (feedKey !== page.feedKey) {
    page.feed.innerHTML = view === "labelling" ? frameFeed(page) : liveFeed(page.side);
    page.feedKey = feedKey;
  }
  const panel = view === "labelling" ? labelPanel(page) : recordPanel(page);
  if (panel !== page.panelHtml) page.panel.innerHTML = page.panelHtml = panel; // a redraw would drop a file being picked
  const timer = page.feed.querySelector("[data-timer]");
  if (timer) {
    timer.className = `timer ${page.server?.phase ?? ""}`;
    timer.textContent = view === "recording" ? Math.ceil(page.server.seconds_left) : "";
  }
}

async function post(url, body, type = "application/json") {
  try {
    const response = await fetch(url, { method: "POST", headers: { "Content-Type": type }, body });
    return response.ok ? await response.json() : { error: (await response.text()).match(/Message: ([^<]*)/)?.[1] ?? "the server refused it" };
  } catch {
    return { error: "the server did not answer" };
  }
}

/** Take a new reading from the server; a new clip starts labelling from its first frame. */
function receive(page, server) {
  if (!server) return;
  const newClip = server.clip !== page.server?.clip;
  page.server = server;
  if (newClip && server.clip) {
    page.labels = { ...server.labels };
    page.unsaved = 0;
    page.isLabelling = page.hasLoaded; // a clip just recorded or uploaded opens for labelling; a saved one waits to be picked from the list
    page.index = Math.min(Object.keys(page.labels).length, server.frames - 1);
  }
  page.hasLoaded = true;
}

function setLabel(page, value) {
  page.labels[page.index] = value;
  page.unsaved += 1;
  page.index = Math.min(page.index + 1, page.server.frames - 1);
}

async function act(page, action) {
  const say = (kind, text) => { page.toast = { kind, text, until: Date.now() + TOAST_MS }; };
  if (action === "none") setLabel(page, null);
  if (action === "prev") page.index = Math.max(page.index - 1, 0);
  if (action === "next") page.index = Math.min(page.index + 1, page.server.frames - 1);
  if (action === "clear" && page.index in page.labels) { delete page.labels[page.index]; page.unsaved += 1; }
  if (action === "new-clip") page.isLabelling = false;
  if (action === "record") page.clipName = null; // the newest clip: the one being recorded
  if (action === "record") receive(page, await post(SOURCES.ballRecord(page.side, page.framesToLabel), "{}"));
  if (action === "save" && page.unsaved) {
    const answer = await post(SOURCES.ballLabels(page.side, page.server.clip), JSON.stringify({ labels: page.labels }));
    if (answer.error) say("fix", `Not saved: ${answer.error}`);
    else { say("good", `Saved ${Object.keys(page.labels).length} labels ✓`); page.unsaved = 0; }
  }
  draw(page);
}

async function upload(page, file) {
  page.busy = true;
  draw(page);
  const answer = await post(SOURCES.ballUpload(page.side, page.framesToLabel), file, file.type || "application/octet-stream");
  page.busy = false;
  if (answer.error) page.toast = { kind: "fix", text: `Upload failed: ${answer.error}`, until: Date.now() + TOAST_MS };
  else { receive(page, answer); page.clipName = answer.clip; }
  draw(page);
}

/** Where the pointer is on the frame, in the frame's own pixels. */
function framePoint(page, image, event) {
  const box = image.getBoundingClientRect();
  return [((event.clientX - box.left) / box.width) * page.server.width, ((event.clientY - box.top) / box.height) * page.server.height];
}

const round = (value) => Math.round(value * 10) / 10;

/** Press on one edge of the ball and drag across it: the circle grows from that edge towards the pointer
 * (its centre halfway between the two), follows the pointer, and is saved on release. A click marks the centre only. */
function drawCircle(page, image, event) {
  event.preventDefault();
  const start = framePoint(page, image, event), { width, height } = page.server;
  image.parentElement.querySelector(".ball-mark, .no-ball")?.remove();
  image.insertAdjacentHTML("afterend", ring([...start, MIN_RADIUS_PX], width, height));
  const mark = image.nextElementSibling;
  const circleTo = (pointerEvent) => {
    const end = framePoint(page, image, pointerEvent);
    return [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2, Math.hypot(end[0] - start[0], end[1] - start[1]) / 2];
  };
  const follow = (moveEvent) => {
    const [u, v, radius] = circleTo(moveEvent);
    Object.assign(mark.style, { left: `${(u / width) * 100}%`, top: `${(v / height) * 100}%`, width: `${((Math.max(radius, MIN_RADIUS_PX) * 2) / width) * 100}%` });
  };
  const finish = (upEvent) => {
    removeEventListener("pointermove", follow);
    const [u, v, radius] = circleTo(upEvent);
    setLabel(page, radius >= MIN_RADIUS_PX ? [round(u), round(v), round(radius)] : [round(start[0]), round(start[1]), null]);
    draw(page);
  };
  addEventListener("pointermove", follow);
  addEventListener("pointerup", finish, { once: true });
}

let pollTimer;
export function setup(root) {
  clearInterval(pollTimer);
  if (root.querySelector(".ball-training")) return training.setup(root);
  const container = root.querySelector(".ball");
  if (!container) return;
  const panel = container.querySelector("[data-ball-panel]");
  const page = { side: panel.dataset.ballPanel, labels: {}, index: 0, unsaved: 0, framesToLabel: DEFAULT_FRAMES, feed: container.querySelector("[data-ball-feed]"), panel };
  container.addEventListener("pointerdown", (event) => event.target.matches("[data-frame]") && drawCircle(page, event.target, event));
  container.addEventListener("click", async (event) => {
    const picked = event.target.closest("[data-clip]");
    if (picked && !picked.classList.contains("disabled")) {
      page.clipName = picked.dataset.clip;
      receive(page, await fetchJson(SOURCES.ballLabelling(page.side, page.clipName)));
      page.isLabelling = true;
      return draw(page);
    }
    const go = event.target.closest("[data-go]");
    if (go) { page.index = Number(go.dataset.go); return draw(page); }
    const pressed = event.target.closest("[data-ball]");
    if (pressed && !pressed.classList.contains("disabled")) act(page, pressed.dataset.ball);
  });
  container.addEventListener("change", (event) => {
    if (event.target.matches("[data-frames]")) { page.framesToLabel = Number(event.target.value); return draw(page); }
    if (event.target.matches("[data-upload]") && event.target.files[0]) upload(page, event.target.files[0]);
  });
  const onKey = (event) => {
    if (!container.isConnected) return document.removeEventListener("keydown", onKey);
    const action = KEYS[event.key.toLowerCase()];
    if (action && viewOf(page) === "labelling") { event.preventDefault(); act(page, action); }
  };
  document.addEventListener("keydown", onKey);
  const refresh = async () => {
    if (!container.isConnected) return clearInterval(pollTimer);
    receive(page, await fetchJson(SOURCES.ballLabelling(page.side, page.clipName)));
    if (page.server) draw(page);
  };
  refresh();
  pollTimer = setInterval(() => viewOf(page) !== "labelling" && refresh(), POLL_MS);
}
