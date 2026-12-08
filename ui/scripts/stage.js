// The screens are designed for a 16:9 computer screen at 1600 × 900. The stage fills the whole window: it is scaled to the
// window, so every screen size shows the same proportions, and any extra width or height goes to the layout, never to bars.

export const DESIGN_WIDTH = 1600;
export const DESIGN_HEIGHT = 900;

/** Size and scale the stage to fill the window, now and whenever the window changes. */
export function fitStage(stage) {
  const fit = () => {
    const scale = Math.min(innerWidth / DESIGN_WIDTH, innerHeight / DESIGN_HEIGHT);
    stage.style.width = `${innerWidth / scale}px`;
    stage.style.height = `${innerHeight / scale}px`;
    stage.style.transform = `translate(-50%, -50%) scale(${scale})`;
  };
  addEventListener("resize", fit);
  fit();
}
