// The screens are drawn for a 1180 × 820 tablet and scaled to fit whatever window shows them, so the layout never reflows.

export const STAGE_WIDTH = 1180;
export const STAGE_HEIGHT = 820;

/** Scale the stage to the largest size that fits the window, now and whenever the window changes. */
export function fitStage(stage) {
  const fit = () => {
    const scale = Math.min(innerWidth / STAGE_WIDTH, innerHeight / STAGE_HEIGHT);
    stage.style.transform = `translate(-50%, -50%) scale(${scale})`;
  };
  addEventListener("resize", fit);
  fit();
}
