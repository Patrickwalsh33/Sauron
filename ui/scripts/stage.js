// The screens are designed at 1180 × 820 or larger. The stage fills the whole window: it is scaled so the window
// holds at least DESIGN_WIDTH × DESIGN_HEIGHT, and any extra width or height goes to the layout, never to empty bars.

export const DESIGN_WIDTH = 1180;
export const DESIGN_HEIGHT = 820;
const LARGEST_SCALE = 0.9; // on big windows draw a little smaller than 1:1, so pages do not feel zoomed in

/** Size and scale the stage to fill the window, now and whenever the window changes. */
export function fitStage(stage) {
  const fit = () => {
    const scale = Math.min(innerWidth / DESIGN_WIDTH, innerHeight / DESIGN_HEIGHT, LARGEST_SCALE);
    stage.style.width = `${innerWidth / scale}px`;
    stage.style.height = `${innerHeight / scale}px`;
    stage.style.transform = `translate(-50%, -50%) scale(${scale})`;
  };
  addEventListener("resize", fit);
  fit();
}
