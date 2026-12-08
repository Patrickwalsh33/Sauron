// The 3D Sauron ball, drawn into any [data-ball] spot on a page: volt felt, navy seam, the wordmark printed on it.
// data-spin is radians a second (0 holds still); data-trail adds fading copies behind it, the 3D version of a motion blur.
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

let ballModel;
const loadBall = () => (ballModel ??= new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync("assets/models/ball.glb"));

/** Scale a model to `size` across its width and centre it; returns the group to turn. */
function fitted(model, size) {
  const bounds = new Box3().setFromObject(model);
  const scale = size / bounds.getSize(new Vector3()).x;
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
  const model = (await loadBall()).scene.clone(true);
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

async function drawBall(spot) {
  const { width, height } = spot.getBoundingClientRect();
  if (!width || !height) return;
  const canvas = document.createElement("canvas");
  spot.replaceChildren(canvas);
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setSize(width, height, false);
  renderer.toneMapping = NeutralToneMapping;
  const scene = lightedScene(renderer);
  const camera = new PerspectiveCamera(20, width / height, 0.1, 50);
  camera.position.set(0, 0, 3.4);
  const ball = await buildBall(Number(spot.dataset.turn ?? -0.25));
  scene.add(ball, ...trailBehind(ball, Number(spot.dataset.trail ?? 0)));
  const spin = reducedMotion ? 0 : Number(spot.dataset.spin ?? 0.25);
  const startTurn = ball.rotation.y;
  renderer.setAnimationLoop((time) => {
    if (!spot.isConnected) { // the page changed: stop drawing and free the GPU memory
      renderer.setAnimationLoop(null);
      renderer.dispose();
      return;
    }
    ball.rotation.y = startTurn + Math.sin((time / 1000) * spin) * 0.35;
    renderer.render(scene, camera);
  });
}

/** Draw every [data-ball] spot inside root. A spot without WebGL keeps its flat fallback. */
export async function drawBalls(root) {
  await Promise.all([...root.querySelectorAll("[data-ball]")].map((spot) => drawBall(spot).catch(() => spot.classList.add("flat-ball"))));
}
