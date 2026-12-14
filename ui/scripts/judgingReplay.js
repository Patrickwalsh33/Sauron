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
const GROW_MS = { pulse: 700, waist: 450, gap: 400 }; // how long each mark takes to draw itself in
const CHALK = "#f5f2ea", FAULT = "#ff1a00", INK = "rgb(5 12 36 / 0.8)", GLOW = "rgb(30 75 210 / 0.95)";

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

/** Call frame(share) on each screen refresh for ms, share going 0 to 1. */
function grow(ms, frame) {
  return new Promise((done) => {
    const start = performance.now();
    const tick = (now) => {
      const share = Math.min((now - start) / ms, 1);
      frame(share);
      if (share < 1) requestAnimationFrame(tick); else done();
    };
    requestAnimationFrame(tick);
  });
}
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
  const atHit = { now_ns: hit_ns, trailFrom_ns: hit_ns - SLOW_FOR_NS, isHit: true };
  await Promise.all(tiles.map((tile) => seek(tile, hit_ns)));
  await grow(GROW_MS.pulse / speed, (pulse) => tiles.forEach((tile) => draw(tile, { ...atHit, pulse })));
  await pause(HOLD_MS.hit / speed);
  tiles.forEach((tile) => { zoom(tile, true); draw(tile, atHit); });
  await pause(HOLD_MS.zoomed / speed);
}

/** Zoom out, draw the waist across their body, then the ball's distance above or below it. */
async function zoomOutToWaist(tiles, hit_ns, view, speed) {
  const atHit = { now_ns: hit_ns, isHit: true, waistOf: view };
  tiles.forEach((tile) => { zoom(tile, false); draw(tile, { ...atHit, waistOf: null }); });
  await pause(HOLD_MS.zoomOut / speed);
  await grow(GROW_MS.waist / speed, (waistShown) => tiles.forEach((tile) => draw(tile, { ...atHit, waistShown, gapShown: 0 })));
  await grow(GROW_MS.gap / speed, (gapShown) => tiles.forEach((tile) => draw(tile, { ...atHit, gapShown })));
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

/** The overlay at now_ns: the ball since trailFrom_ns, the hit, and the waist on the body, each grown in by its share. */
function draw(tile, { now_ns, trailFrom_ns = null, isHit = false, pulse = 1, waistOf = null, waistShown = 1, gapShown = 1 }) {
  const { canvas, video, camera } = tile;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const pen = canvas.getContext("2d");
  pen.scale(ratio, ratio);
  const box = pictureBox(video);
  const at = ([u, v]) => [box.left + u * box.perPixel, box.top + v * box.perPixel];
  const thin = 1 / tile.zoom; // marks keep their size on screen while the tile is zoomed
  if (trailFrom_ns != null) drawTrail(pen, camera.sightings.filter(([t_ns]) => t_ns >= trailFrom_ns && t_ns <= now_ns).map(([, u, v]) => at([u, v])), thin);
  if (isHit && camera.hit_uv && !waistOf) drawHit(pen, at(camera.hit_uv), thin, pulse);
  if (waistOf && camera.waist_line) drawWaist(pen, camera, waistOf, at, waistShown, gapShown);
}

/** The ball's path as one glowing line, thin where it was and thick where it is, with the ball at its head. */
function drawTrail(pen, points, thin) {
  if (!points.length) return;
  glow(pen, thin);
  pen.strokeStyle = pen.fillStyle = CHALK;
  pen.lineCap = "round";
  for (let i = 1; i < points.length; i++) {
    const newness = i / (points.length - 1);
    pen.globalAlpha = 0.3 + 0.7 * newness;
    pen.lineWidth = (1.5 + 4.5 * newness) * thin;
    pen.beginPath(); pen.moveTo(...points[i - 1]); pen.lineTo(...points[i]); pen.stroke();
  }
  pen.globalAlpha = 1;
  dot(pen, points.at(-1), 7 * thin);
  pen.shadowBlur = 0;
}

/** A target on the hit: a ring with four ticks, and a ring that spreads and fades as it lands. */
function drawHit(pen, [x, y], thin, pulse) {
  glow(pen, thin);
  pen.strokeStyle = CHALK; pen.lineWidth = 3 * thin;
  pen.beginPath(); pen.arc(x, y, 16 * thin, 0, 2 * Math.PI); pen.stroke();
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    pen.beginPath(); pen.moveTo(x + dx * 22 * thin, y + dy * 22 * thin); pen.lineTo(x + dx * 32 * thin, y + dy * 32 * thin); pen.stroke();
  }
  if (pulse < 1) {
    pen.globalAlpha = 1 - pulse;
    pen.beginPath(); pen.arc(x, y, (16 + 48 * pulse) * thin, 0, 2 * Math.PI); pen.stroke();
    pen.globalAlpha = 1;
  }
  pen.shadowBlur = 0;
  chip(pen, "Hit", x + 40 * thin, y, thin, CHALK);
}

/** The waist as a solid line across their body, then a line from it to the ball, in fire red when the ball was above. */
function drawWaist(pen, camera, view, at, waistShown, gapShown) {
  const [[x0, y0], [x1, y1]] = camera.waist_line.map(at);
  glow(pen, 1);
  pen.strokeStyle = CHALK; pen.lineWidth = 4; pen.lineCap = "round";
  pen.beginPath(); pen.moveTo(x0, y0); pen.lineTo(x0 + (x1 - x0) * waistShown, y0 + (y1 - y0) * waistShown); pen.stroke();
  pen.shadowBlur = 0;
  if (waistShown < 1) return;
  chip(pen, `Waist ${view.waist_height_m.toFixed(2)} m`, Math.max(x0, x1) + 14, (y0 + y1) / 2, 1, CHALK);
  if (!camera.hit_uv || view.contact_height_m == null) return;
  const [x, y] = at(camera.hit_uv);
  const waistY = x1 === x0 ? y0 : y0 + ((y1 - y0) * (x - x0)) / (x1 - x0); // the waist line straight above or below the ball
  const colour = view.contact_height_m > view.waist_height_m ? FAULT : CHALK;
  glow(pen, 1);
  pen.strokeStyle = pen.fillStyle = colour; pen.lineWidth = 3;
  pen.beginPath(); pen.moveTo(x, y); pen.lineTo(x, y + (waistY - y) * gapShown); pen.stroke();
  dot(pen, [x, y], 8);
  pen.shadowBlur = 0;
  if (gapShown < 1) return;
  const gap_cm = Math.round(Math.abs(view.waist_height_m - view.contact_height_m) * 100);
  chip(pen, `Ball ${view.contact_height_m.toFixed(2)} m · ${gap_cm} cm ${colour === FAULT ? "above" : "below"}`, x + 18, y, 1, colour);
}

const glow = (pen, thin) => { pen.shadowColor = GLOW; pen.shadowBlur = 14 * thin; };
const dot = (pen, [x, y], radius) => { pen.beginPath(); pen.arc(x, y, radius, 0, 2 * Math.PI); pen.fill(); };

/** A label on a dark rounded chip, its left edge at x and centred on y. */
function chip(pen, text, x, y, thin, colour) {
  pen.font = `600 ${Math.round(18 * thin)}px Inter, system-ui, sans-serif`;
  const pad = 11 * thin, height = 32 * thin;
  pen.fillStyle = INK;
  pen.beginPath(); pen.roundRect(x, y - height / 2, pen.measureText(text).width + pad * 2, height, height / 2); pen.fill();
  pen.fillStyle = colour; pen.textBaseline = "middle";
  pen.fillText(text, x + pad, y + thin);
}
