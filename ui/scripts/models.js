// The 3D Sauron ball and racket. [data-ball] spots get the ball alone: volt felt, navy seam, the wordmark printed on it;
// data-spin is radians a second (0 holds still), data-trail adds fading copies behind it, the 3D version of a motion blur,
// data-follow turns it in place to face the pointer.
// [data-serve] spots play one serve (the opening intro): the ball drops and bounces, the racket swings in and hits it at the lens,
// and the spot fires a "served" event as the ball reaches the lens.
import {
  AmbientLight, DirectionalLight, Group, NeutralToneMapping,
  PMREMGenerator, PerspectiveCamera, SRGBColorSpace, Scene, Vector3, WebGLRenderer,
} from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

import { buildBall, fitted, loadModel, smoothstep, trailBehind } from "./modelAssets.js";

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function lightedScene(renderer) {
  const scene = new Scene();
  scene.environment = new PMREMGenerator(renderer).fromScene(new RoomEnvironment()).texture;
  scene.add(new AmbientLight(0xffffff, 0.45));
  const keyLight = new DirectionalLight(0xffffff, 2.6); // one light from the top left, like the page's shadows
  keyLight.position.set(-3, 4, 5);
  scene.add(keyLight);
  return scene;
}

/** A transparent WebGL canvas filling the spot, with the shared lights; null when the spot has no size. */
function canvasIn(spot, fieldOfView) {
  const { width, height } = spot.getBoundingClientRect();
  if (!width || !height) return null;
  const canvas = document.createElement("canvas");
  spot.replaceChildren(canvas);
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setSize(width, height, false);
  renderer.toneMapping = NeutralToneMapping;
  return { renderer, scene: lightedScene(renderer), camera: new PerspectiveCamera(fieldOfView, width / height, 0.1, 50) };
}

/** Run drawFrame every frame until the spot leaves the page, then free the GPU memory. */
function animate(spot, renderer, drawFrame) {
  renderer.setAnimationLoop((time) => {
    if (!spot.isConnected) {
      renderer.setAnimationLoop(null);
      renderer.dispose();
      renderer.forceContextLoss(); // free the browser's WebGL slot now; it allows only about 16 at once
      return;
    }
    drawFrame(time / 1000);
  });
}

async function drawBall(spot) {
  const view = canvasIn(spot, 20);
  if (!view) return;
  view.camera.position.set(0, 0, 3.4);
  const ball = await buildBall(Number(spot.dataset.turn ?? -0.25));
  view.scene.add(ball, ...trailBehind(ball, Number(spot.dataset.trail ?? 0)));
  const spin = reducedMotion ? 0 : Number(spot.dataset.spin ?? 0.25);
  const startTurn = ball.rotation.y;
  const roll = "follow" in spot.dataset && !reducedMotion ? turnWithPointer(spot, ball) : null;
  animate(spot, view.renderer, (seconds) => {
    if (roll) roll();
    else ball.rotation.y = startTurn + Math.sin(seconds * spin) * 0.35;
    view.renderer.render(view.scene, view.camera);
  });
}

const FACE_TURN_RAD = 0.3, FACE_EASE = 0.02; // a calm turn: at most 0.3 rad toward the pointer, closing 2% of the gap a frame

/** Return a per-frame step that turns the ball in place to face the pointer. */
function turnWithPointer(spot, ball) {
  let target = [0, 0];
  const onMove = (event) => (target = [(event.clientX / innerWidth - 0.5) * 2 * FACE_TURN_RAD, (event.clientY / innerHeight - 0.5) * 2 * FACE_TURN_RAD]);
  addEventListener("pointermove", onMove);
  const start = [ball.rotation.y, ball.rotation.x];
  return () => {
    if (!spot.isConnected) return removeEventListener("pointermove", onMove);
    ball.rotation.y += (start[0] + target[0] - ball.rotation.y) * FACE_EASE;
    ball.rotation.x += (start[1] + target[1] - ball.rotation.x) * FACE_EASE;
  };
}

const BALL_SIZE = 0.62, RACKET_LENGTH = 3.2; // stylised: a real racket is about 7 balls long, which makes the ball a speck
const STRINGS_FROM_HANDLE = RACKET_LENGTH * 0.72;

/** The black racket, its pivot at the butt of the handle, lit from behind so its frame reads on the sky. */
async function buildRacket(scene) {
  const model = fitted((await loadModel("racket")).scene.clone(true), RACKET_LENGTH, "y");
  model.position.y += RACKET_LENGTH / 2;
  for (const [x, y, z, strength] of [[-4, 3, -4, 3.5], [4, 1, -3, 2.5]]) {
    const rimLight = new DirectionalLight(0xffffff, strength);
    rimLight.position.set(x, y, z);
    scene.add(rimLight);
  }
  return new Group().add(model);
}

const SERVE = { floorY: -2.4, dropY: 3.2, bounceS: 0.55, restitution: 0.6, hitS: 1.05, flyS: 0.7, racketScale: 1.3 };
const SERVE_CAMERA = new Vector3(-1.2, 0.2, 7.5), SERVE_LOOK = new Vector3(-1.2, -1, 0);
const easeIn = (x) => x * x, easeOut = (x) => 1 - (1 - x) * (1 - x);
const clamp01 = (x) => Math.min(1, Math.max(0, x));

/** Ball height during the serve: dropped from dropY, one bounce off the floor. */
function serveBallY(seconds) {
  const gravity = (2 * (SERVE.dropY - SERVE.floorY)) / SERVE.bounceS ** 2;
  if (seconds < SERVE.bounceS) return SERVE.dropY - 0.5 * gravity * seconds ** 2;
  const sinceBounce = seconds - SERVE.bounceS;
  return SERVE.floorY + SERVE.restitution * gravity * SERVE.bounceS * sinceBounce - 0.5 * gravity * sinceBounce ** 2;
}

/** The serve loop: the racket waits pulled back, swings a quarter turn into the falling ball, which comes off the strings at the lens. */
async function drawServe(spot) {
  const view = canvasIn(spot, 32);
  if (!view) return;
  view.camera.position.copy(SERVE_CAMERA);
  view.camera.lookAt(SERVE_LOOK);
  const [ball, racket] = await Promise.all([buildBall(0), buildRacket(view.scene)]);
  ball.scale.setScalar(BALL_SIZE);
  racket.scale.setScalar(SERVE.racketScale);
  racket.rotation.order = "YZX"; // laid on its side, then turned about the hand's vertical
  view.scene.add(ball, racket);
  const ballZ = BALL_SIZE / 2 + 0.05;
  const contact = new Vector3(0, serveBallY(SERVE.hitS), ballZ);
  const handX = -STRINGS_FROM_HANDLE * SERVE.racketScale;
  const toLens = SERVE_LOOK.clone().sub(SERVE_CAMERA).normalize();
  let startS = null, hasServed = false;
  animate(spot, view.renderer, (seconds) => {
    startS ??= seconds;
    const elapsed = reducedMotion ? SERVE.hitS : seconds - startS;
    if (!hasServed && elapsed > SERVE.hitS + 0.45) {
      hasServed = true;
      spot.dispatchEvent(new Event("served", { bubbles: true }));
    }
    racket.position.set(handX - 1.5 * (1 - easeOut(clamp01(elapsed / 0.6))), contact.y, 0);
    const swing = elapsed < 0.6 ? 1 : elapsed < SERVE.hitS ? 1 - easeIn((elapsed - 0.6) / (SERVE.hitS - 0.6)) : 0;
    const followThrough = 0.3 * easeOut(clamp01((elapsed - SERVE.hitS) / 0.5));
    racket.rotation.set(0, (Math.PI / 2) * swing - followThrough, -Math.PI / 2);
    ball.scale.setScalar(BALL_SIZE);
    if (elapsed < SERVE.hitS) {
      ball.position.set(0, Math.max(serveBallY(elapsed), SERVE.floorY), ballZ);
      const squash = Math.max(0, 1 - Math.abs(elapsed - SERVE.bounceS) / 0.06) * 0.18;
      ball.scale.set(BALL_SIZE * (1 + squash), BALL_SIZE * (1 - squash), BALL_SIZE * (1 + squash));
    } else {
      const flight = smoothstep(0, 1, (elapsed - SERVE.hitS) / SERVE.flyS);
      const fromLens = contact.clone().sub(SERVE_CAMERA), startDistance = fromLens.length();
      const direction = fromLens.normalize().lerp(toLens, flight).normalize();
      ball.position.copy(SERVE_CAMERA).addScaledVector(direction, startDistance + (0.9 - startDistance) * flight);
    }
    ball.visible = elapsed < SERVE.hitS + SERVE.flyS; // gone past the lens
    // spins on the way down, then turns as it leaves the strings so SAURON faces the lens on the way in
    const spinAtHit = Math.min(elapsed, SERVE.hitS), turn = smoothstep(0, 1, (elapsed - SERVE.hitS) / 0.45);
    ball.rotation.set(spinAtHit * 4 + (2 * Math.PI - SERVE.hitS * 4) * turn, spinAtHit * 1.5 * (1 - turn), 0);
    view.renderer.render(view.scene, view.camera);
  });
}

/** Draw the intro ([data-serve]) and each [data-ball][data-3d] spot in 3D; every other [data-ball] spot gets the flat
 * CSS ball, so no WebGL runs on the screens used while judging (it slowed the server laptop, 2026-12-14). */
export async function drawModels(root) {
  const draw = (selector, drawSpot) => [...root.querySelectorAll(selector)].map((spot) => drawSpot(spot).catch(() => spot.classList.add("flat-ball")));
  for (const spot of root.querySelectorAll("[data-ball='']:not([data-3d])")) spot.classList.add("flat-ball");
  await Promise.all([...draw("[data-ball=''][data-3d]", drawBall), ...draw("[data-serve]", drawServe)]);
}
