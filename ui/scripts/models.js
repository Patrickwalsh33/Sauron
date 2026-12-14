// The Sauron ball on the page: a flat CSS ball in each decorative [data-ball] spot. The 3D (three.js) ball
// and racket were taken out: their WebGL on every page slowed the laptop running the server (2026-12-14).
// [data-serve] (the opening intro) gets the flat ball too, which ends the intro at once.
export async function drawModels(root) {
  for (const spot of root.querySelectorAll("[data-ball=''], [data-serve]")) spot.classList.add("flat-ball");
}
