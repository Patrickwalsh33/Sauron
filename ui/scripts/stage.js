// The screens are designed at 1180 × 820. The stage fills the whole window: it is scaled to the window, so every screen
// size shows the same proportions, and the window's extra width or height goes to the layout, never to empty bars.

export const DESIGN_WIDTH = 1180;
export const DESIGN_HEIGHT = 820;
const ROOM = 1.08; // show about 8 % more than the design size, so pages do not feel zoomed in

/** Size and scale the stage to fill the window, now and whenever the window changes. */
export function fitStage(stage) {
  const fit = () => {
    const scale = Math.min(innerWidth / DESIGN_WIDTH, innerHeight / DESIGN_HEIGHT) / ROOM;
    stage.style.width = `${innerWidth / scale}px`;
    stage.style.height = `${innerHeight / scale}px`;
    stage.style.transform = `translate(-50%, -50%) scale(${scale})`;
  };
  addEventListener("resize", fit);
  fit();
}
