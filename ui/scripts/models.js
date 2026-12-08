// The 3D Sauron ball and racket. [data-ball] spots get the ball alone: volt felt, navy seam, the wordmark printed on it;
// data-spin is radians a second (0 holds still), data-trail adds fading copies behind it, the 3D version of a motion blur.
// [data-rally] spots get the waiting rally: the racket face up, the ball bouncing on its strings, leaning toward the pointer.
import {
  AmbientLight, Box3, CanvasTexture, DirectionalLight, Group, Mesh, MeshStandardMaterial, NeutralToneMapping,
  PMREMGenerator, PerspectiveCamera, SRGBColorSpace, Scene, SphereGeometry, Vector3, WebGLRenderer,
} from "three";
import { GLTFLoader } from "../vendor/three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "../vendor/three/addons/meshopt_decoder.module.js";
import { RoomEnvironment } from "../vendor/three/addons/environments/RoomEnvironment.js";

const VOLT_FELT = [222, 246, 70];
const NAVY_SEAM = [11, 31, 92];
const NAVY_INK = "#0b1f5c";
const FELT_LIGHTNESS = 0.56; // the yellow felt's mean lightness in the model's texture
const GHOST_SPACING = 0.42; // ball diameters between trail copies
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const smoothstep = (low, high, value) => {
  const progress = Math.min(1, Math.max(0, (value - low) / (high - low)));
  return progress * progress * (3 - 2 * progress);
};

const models = {};
const loadModel = (name) => (models[name] ??= new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`assets/models/${name}.glb`));

/** Scale a model to `size` along one axis (its width by default) and centre it; returns the group to turn. */
function fitted(model, size, axis = "x") {
  const bounds = new Box3().setFromObject(model);
  const scale = size / bounds.getSize(new Vector3())[axis];
  model.scale.setScalar(scale);
  model.position.copy(bounds.getCenter(new Vector3())).multiplyScalar(-scale);
  return new Group().add(model);
}

/** The model's yellow felt and grey seam, repainted volt and navy. */
function repaintFelt(texture) {
  const { width, height } = texture.image;
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  const context = canvas.getContext("2d");
  context.drawImage(texture.image, 0, 0);
  const pixels = context.getImageData(0, 0, width, height);
  for (let index = 0; index < pixels.data.length; index += 4) {
    const [red, green, blue] = pixels.data.subarray(index, index + 3);
    const brightest = Math.max(red, green, blue);
    if (brightest < 20) continue; // unused texture space
    const feltShare = smoothstep(0.15, 0.45, (brightest - Math.min(red, green, blue)) / brightest);
    const shade = Math.min(1.1, (red + green + blue) / (3 * 255) / FELT_LIGHTNESS);
    for (let channel = 0; channel < 3; channel++) {
      pixels.data[index + channel] = NAVY_SEAM[channel] * (1 - feltShare) + VOLT_FELT[channel] * shade * feltShare;
    }
  }
  context.putImageData(pixels, 0, 0);
  const felt = new CanvasTexture(canvas);
  Object.assign(felt, { flipY: texture.flipY, channel: texture.channel, anisotropy: 8, colorSpace: SRGBColorSpace });
  return felt;
}

/** The wordmark as printed on a real ball: a raised capital S, small caps AURON, on the equator. */
async function printedWordmark() {
  await document.fonts.load('600 128px "Cormorant Garamond"');
  const canvas = Object.assign(document.createElement("canvas"), { width: 2048, height: 1024 });
  const context = canvas.getContext("2d");
  const capitalFont = '600 128px "Cormorant Garamond"', smallFont = '600 90px "Cormorant Garamond"', tracking = 12;
  context.fillStyle = NAVY_INK;
  context.font = capitalFont;
  const capitalWidth = context.measureText("S").width + tracking;
  context.font = smallFont;
  const restWidth = [..."AURON"].reduce((sum, letter) => sum + context.measureText(letter).width + tracking, -tracking);
  let x = 1024 - (capitalWidth + restWidth) / 2;
  const baseline = 544;
  context.font = capitalFont;
  context.fillText("S", x, baseline);
  x += capitalWidth;
  context.font = smallFont;
  for (const letter of "AURON") {
    context.fillText(letter, x, baseline);
    x += context.measureText(letter).width + tracking;
  }
  const map = Object.assign(new CanvasTexture(canvas), { colorSpace: SRGBColorSpace, anisotropy: 8 });
  const label = new Mesh(new SphereGeometry(0.5 * 0.985, 96, 48), new MeshStandardMaterial({ map, transparent: true, roughness: 0.9, depthWrite: false }));
  label.rotation.y = -Math.PI / 2;
  return label;
}

async function buildBall(turn) {
  const model = (await loadModel("ball")).scene.clone(true);
  model.traverse((part) => {
    if (!part.isMesh) return;
    part.material = part.material.clone();
    if (part.material.map) part.material.map = repaintFelt(part.material.map);
  });
  const ball = fitted(model, 1);
  ball.add(await printedWordmark());
  ball.rotation.set(-0.12, turn, 0.08);
  return ball;
}

/** Fading copies of the ball strung out to its left. */
function trailBehind(ball, count) {
  return Array.from({ length: count }, (_, index) => {
    const step = index + 1;
    const ghost = ball.clone(true);
    ghost.traverse((part) => {
      if (!part.isMesh) return;
      part.material = part.material.clone();
      Object.assign(part.material, { transparent: true, opacity: 0.5 * (1 - step / (count + 1)), depthWrite: false });
    });
    ghost.position.x -= step * GHOST_SPACING;
    ghost.scale.multiplyScalar(1 - step * 0.04);
    return ghost;
  });
}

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
  animate(spot, view.renderer, (seconds) => {
    ball.rotation.y = startTurn + Math.sin(seconds * spin) * 0.35;
    view.renderer.render(view.scene, view.camera);
  });
}

const BALL_SIZE = 0.62, RACKET_LENGTH = 3.2; // stylised: a real racket is about 7 balls long, which makes the ball a speck
const STRINGS_FROM_HANDLE = RACKET_LENGTH * 0.72;
const BOUNCES_A_SECOND = 1.15, BOUNCE_HEIGHT = 1.1, DROP_IN_S = 0.6;
const LEAN_HALF_LIFE_S = 0.18; // the racket closes half the gap to the pointer in this time, at any frame rate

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

/** The waiting rally: the ball drops in, then bounces on the strings while the racket leans toward the pointer. */
async function drawRally(spot) {
  const view = canvasIn(spot, 32);
  if (!view) return;
  view.camera.position.set(0, 2.1, 4.3);
  view.camera.lookAt(0, 1.0, 0);
  const [ball, racket] = await Promise.all([buildBall(0), buildRacket(view.scene)]);
  ball.scale.setScalar(BALL_SIZE);
  view.scene.add(ball, racket);
  const pointer = { x: 0, y: 0 }, lean = { x: 0, y: 0 };
  addEventListener("pointermove", (event) => Object.assign(pointer, { x: (event.clientX / innerWidth) * 2 - 1, y: (event.clientY / innerHeight) * 2 - 1 }));
  let startS = null, lastS = null;
  animate(spot, view.renderer, (seconds) => {
    startS ??= seconds;
    const elapsed = seconds - startS;
    const follow = 1 - 0.5 ** ((seconds - (lastS ?? seconds)) / LEAN_HALF_LIFE_S);
    lastS = seconds;
    lean.x += (pointer.x - lean.x) * follow;
    lean.y += (pointer.y - lean.y) * follow;
    racket.position.set(0, -0.4, 1.3);
    racket.rotation.set(-Math.PI / 2 + 0.25 + lean.y * 0.18, lean.x * 0.35, 0, "XYZ");
    const strings = new Vector3(0, STRINGS_FROM_HANDLE, 0).applyEuler(racket.rotation).add(racket.position);
    const dropIn = Math.max(0, 1 - elapsed / DROP_IN_S) * 3;
    const bounce = reducedMotion ? 0 : Math.abs(Math.sin(elapsed * Math.PI * BOUNCES_A_SECOND)) * BOUNCE_HEIGHT;
    ball.position.set(strings.x, strings.y + BALL_SIZE / 2 + 0.02 + bounce + dropIn, strings.z);
    if (!reducedMotion) ball.rotation.set(elapsed * 3, 0, elapsed * 1.3);
    view.renderer.render(view.scene, view.camera);
  });
}

/** Draw every [data-ball] and [data-rally] spot inside root. A spot without WebGL keeps its flat fallback. */
export async function drawModels(root) {
  const draw = (selector, drawSpot) => [...root.querySelectorAll(selector)].map((spot) => drawSpot(spot).catch(() => spot.classList.add("flat-ball")));
  await Promise.all([...draw("[data-ball]", drawBall), ...draw("[data-rally]", drawRally)]);
}
