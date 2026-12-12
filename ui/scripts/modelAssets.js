import { Box3, CanvasTexture, Group, Mesh, MeshStandardMaterial, SRGBColorSpace, SphereGeometry, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

const VOLT_FELT = [200, 240, 40];
const NAVY_SEAM = [11, 31, 92];
const NAVY_INK = "#0b1f5c";
const FELT_LIGHTNESS = 0.56; // the yellow felt's mean lightness in the model's texture
const GHOST_SPACING = 0.42; // ball diameters between trail copies

export const smoothstep = (low, high, value) => {
  const progress = Math.min(1, Math.max(0, (value - low) / (high - low)));
  return progress * progress * (3 - 2 * progress);
};

const models = {};
export const loadModel = (name) => (models[name] ??= new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`assets/models/${name}.glb`));

/** Scale a model to `size` along one axis (its width by default) and centre it; returns the group to turn. */
export function fitted(model, size, axis = "x") {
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

export async function buildBall(turn) {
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
export function trailBehind(ball, count) {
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
