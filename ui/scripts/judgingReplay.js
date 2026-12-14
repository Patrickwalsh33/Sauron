// The judging replay on the umpire screen: both cameras' pictures play, slow down while the ball the judge
// found is drawn over them, freeze and zoom in where it measured the hit, then zoom out with the server's waist
// drawn on their body and the ball's height beside it. The drawing comes from /serves/<id>/judging.json,
// made once on the server: nothing is worked out here.

const CAMERA_FPS = 46; // the replay videos hold one frame per camera picture
const RAW_WIDTH_PX = 1296; // the cameras' pictures, in whose pixels judging.json is given
const ZOOM = 2.2;
const SLOW_RATE = 0.3;
const SLOW_FOR_NS = 700e6; // the last stretch before the hit is played slowly
const HOLD_MS = { hit: 900, zoomed: 1600, zoomOut: 700 };
const CHALK = "#f5f2ea", FAULT = "#ff1a00", SHADOW = "rgb(5 12 36 / 0.85)";

/** The picture of a camera nearest t_ns. */
export function frameIndex(times, t_ns) {
  let best = 0;
  for (let i = 1; i < times.length; i++) if (Math.abs(times[i] - t_ns) < Math.abs(times[best] - t_ns)) best = i;
  return best;
}

/** The time on the shared clock of the picture a video shows at `seconds`. */
export const timeAtVideo = (times, seconds) => times[Math.min(Math.max(Math.floor(seconds * CAMERA_FPS), 0), times.length - 1)];

/** The call in words: how far the ball was from the waist. */
export function callWords(view) {
  const words = view.result.replace("_", " ");
  if (view.contact_height_m == null || view.waist_height_m == null) return words;
  const gap_cm = Math.round(Math.abs(view.waist_height_m - view.contact_height_m) * 100);
  const side = view.contact_height_m <= view.waist_height_m ? "below" : "above";
  return `${words} · ${gap_cm} cm ${side} the ${view.waist_height_m.toFixed(2)} m waist`;
}

/** The steps of the replay, each played from from_ns to to_ns at `rate` (0 holds the picture), with its words. */
export function replaySteps(view) {
  if (view.hit_ns == null) return [{ kind: "play", rate: 1, title: "Replay", detail: callWords(view) }];
  const slowFrom_ns = view.hit_ns - SLOW_FOR_NS;
  const height = view.contact_height_m == null ? "Height not measured" : `Ball ${view.contact_height_m.toFixed(2)} m`;
  return [
    { kind: "watch", rate: 1, from_ns: null, to_ns: slowFrom_ns, title: "Serve", detail: "Watching the ball" },
    { kind: "follow", rate: SLOW_RATE, from_ns: slowFrom_ns, to_ns: view.hit_ns, title: "Following the ball", detail: "Each dot is where Sauron found the ball" },
    { kind: "hit", rate: 0, from_ns: view.hit_ns, to_ns: view.hit_ns, title: "Hit", detail: "Where the cameras saw the racket meet the ball" },
    { kind: "height", rate: 0, from_ns: view.hit_ns, to_ns: view.hit_ns, title: height, detail: callWords(view) },
  ];
}

/** Play the replay in `root`'s two tiles, telling `onStep` each step; stops when `isShown()` turns false. */
export async function playJudging(root, serveId, speed, onStep, isShown) {
  const view = await (await fetch(`/serves/${encodeURIComponent(serveId)}/judging.json`)).json();
  const tiles = ["left", "right"].map((side) => tileFor(root, side, view.cameras[side]));
  await Promise.all(tiles.map((tile) => loaded(tile.video)));
  for (const step of replaySteps(view)) {
    if (!isShown()) return;
    onStep(step);
    if (step.kind === "play") tiles.forEach((tile) => { tile.video.loop = true; tile.video.play(); });
    if (step.kind === "watch" || step.kind === "follow") await playBetween(tiles, step, speed, isShown);
    if (step.kind === "hit") await freezeAndZoom(tiles, step.from_ns, speed);
    if (step.kind === "height") await zoomOutToWaist(tiles, step.from_ns, view, speed);
  }
}

const pause = (ms) => new Promise((done) => setTimeout(done, ms));
const loaded = (video) => video.readyState >= 2 ? Promise.resolve() : new Promise((done) => video.addEventListener("loadeddata", done, { once: true }));

function tileFor(root, side, camera) {
  const figure = root.querySelector(`.ump-tile.${side} .feed`);
  return { camera, video: figure.querySelector("video"), canvas: figure.querySelector("canvas"), stage: figure.querySelector(".judging-stage"), zoom: 1 };
}

function seek(tile, t_ns) {
  tile.video.currentTime = (frameIndex(tile.camera.frame_times_ns, t_ns) + 0.5) / CAMERA_FPS;
  return new Promise((done) => tile.video.addEventListener("seeked", done, { once: true }));
}

/** Both cameras from the step's start (or where they are) to its end at its rate, the ball drawn as they go. */
async function playBetween(tiles, step, speed, isShown) {
  if (step.from_ns != null) await Promise.all(tiles.map((tile) => seek(tile, step.from_ns)));
  for (const tile of tiles) { tile.video.playbackRate = step.rate * speed; tile.video.play(); }
  while (isShown()) {
    const times = tiles.map((tile) => timeAtVideo(tile.camera.frame_times_ns, tile.video.currentTime));
    tiles.forEach((tile, i) => draw(tile, { now_ns: times[i], trailFrom_ns: step.kind === "follow" ? step.from_ns : null }));
    if (Math.min(...times) >= step.to_ns || tiles.every((tile) => tile.video.ended)) break;
    await new Promise(requestAnimationFrame);
  }
  tiles.forEach((tile) => tile.video.pause());
}

async function freezeAndZoom(tiles, hit_ns, speed) {
  await Promise.all(tiles.map((tile) => seek(tile, hit_ns)));
  tiles.forEach((tile) => draw(tile, { now_ns: hit_ns, trailFrom_ns: hit_ns - SLOW_FOR_NS, isHit: true }));
  await pause(HOLD_MS.hit / speed);
  tiles.forEach((tile) => { zoom(tile, true); draw(tile, { now_ns: hit_ns, trailFrom_ns: hit_ns - SLOW_FOR_NS, isHit: true }); });
  await pause(HOLD_MS.zoomed / speed);
}

async function zoomOutToWaist(tiles, hit_ns, view, speed) {
  tiles.forEach((tile) => { zoom(tile, false); draw(tile, { now_ns: hit_ns, isHit: true }); });
  await pause(HOLD_MS.zoomOut / speed);
  tiles.forEach((tile) => draw(tile, { now_ns: hit_ns, isHit: true, waistOf: view }));
}

/** The picture's place inside its tile: the video is shown whole (object-fit: contain). */
function pictureBox(video) {
  const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
  return {
    left: (video.clientWidth - video.videoWidth * scale) / 2,
    top: (video.clientHeight - video.videoHeight * scale) / 2,
    perPixel: (video.videoWidth * scale) / RAW_WIDTH_PX,
  };
}

/** Zoom the tile in on the hit, or back out; lines keep their width while zoomed. */
function zoom(tile, isIn) {
  const hit = tile.camera.hit_uv;
  if (!isIn || !hit) { tile.stage.style.transform = ""; tile.zoom = 1; return; }
  const box = pictureBox(tile.video);
  tile.stage.style.transformOrigin = `${box.left + hit[0] * box.perPixel}px ${box.top + hit[1] * box.perPixel}px`;
  tile.stage.style.transform = `scale(${ZOOM})`;
  tile.zoom = ZOOM;
}

/** The overlay at now_ns: the ball since trailFrom_ns, the hit, and the waist on the body. */
function draw(tile, { now_ns, trailFrom_ns = null, isHit = false, waistOf = null }) {
  const { canvas, video, camera } = tile;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const pen = canvas.getContext("2d");
  pen.scale(ratio, ratio);
  const box = pictureBox(video);
  const at = ([u, v]) => [box.left + u * box.perPixel, box.top + v * box.perPixel];
  const thin = 1 / tile.zoom;
  if (trailFrom_ns != null) drawTrail(pen, camera.sightings.filter(([t_ns]) => t_ns >= trailFrom_ns && t_ns <= now_ns).map(([, u, v]) => at([u, v])), thin);
  if (isHit && camera.hit_uv) {
    const [x, y] = at(camera.hit_uv);
    pen.strokeStyle = CHALK; pen.lineWidth = 2.5 * thin;
    pen.beginPath(); pen.arc(x, y, 18 * thin, 0, 2 * Math.PI); pen.stroke();
    if (!waistOf) tag(pen, "Hit", x + 26 * thin, y + 6 * thin, thin, CHALK);
  }
  if (waistOf && camera.waist_line) drawWaist(pen, camera, waistOf, at);
}

function drawTrail(pen, points, thin) {
  pen.fillStyle = CHALK; pen.shadowColor = SHADOW; pen.shadowBlur = 6 * thin;
  points.forEach(([x, y], i) => {
    pen.globalAlpha = 0.35 + 0.65 * ((i + 1) / points.length); // older sightings fade
    pen.beginPath(); pen.arc(x, y, 4.5 * thin, 0, 2 * Math.PI); pen.fill();
  });
  pen.globalAlpha = 1; pen.shadowBlur = 0;
}

function drawWaist(pen, camera, view, at) {
  const [[x0, y0], [x1, y1]] = camera.waist_line.map(at);
  pen.setLineDash([12, 8]); pen.strokeStyle = CHALK; pen.lineWidth = 3;
  pen.beginPath(); pen.moveTo(x0, y0); pen.lineTo(x1, y1); pen.stroke();
  pen.setLineDash([]);
  tag(pen, `Waist ${view.waist_height_m.toFixed(2)} m`, Math.max(x0, x1) + 10, (y0 + y1) / 2 + 6, 1, CHALK);
  if (camera.hit_uv && view.contact_height_m != null) {
    const [x, y] = at(camera.hit_uv);
    const colour = view.contact_height_m > view.waist_height_m ? FAULT : CHALK;
    tag(pen, `Ball ${view.contact_height_m.toFixed(2)} m`, x + 26, y + 6, 1, colour);
  }
}

function tag(pen, text, x, y, thin, colour) {
  pen.font = `600 ${Math.round(20 * thin)}px Inter, system-ui, sans-serif`;
  pen.lineWidth = 5 * thin; pen.strokeStyle = SHADOW; pen.strokeText(text, x, y);
  pen.fillStyle = colour; pen.fillText(text, x, y);
}
