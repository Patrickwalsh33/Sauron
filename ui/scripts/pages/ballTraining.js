// Setup · Ball · Train on Colab (#ball/train): download the zip of every labelled clip, then the cells to paste into Colab.
// The server builds both (server/calib/ball_training.py); training continues from the live ball model.
import { SOURCES, fetchJson } from "../sources.js";
import { backButton, escapeHtml, metric, stepRail } from "./parts.js";

export function render(state) {
  return `<main class="setup-page ball-training">${stepRail("ball", state.progress)}<h1 class="heading">Train on Colab<span class="full-stop">.</span></h1>
    <div class="training-panel" data-training><p class="instruction">Waiting for the server</p></div>
    <footer class="actions">${backButton("#ball/right", "Ball")}<a class="button primary" href="#position">Next: camera position</a></footer></main>`;
}

const cell = (code, index) => `<div class="colab-cell"><span>Cell ${index + 1}</span><pre>${escapeHtml(code)}</pre>
  <a class="button" data-copy="${index}">Copy</a></div>`;

/** The steps, the zip and the cells; until a clip is labelled, what to do first. */
function panel(training) {
  if (!training) return `<p class="instruction">The server did not answer. Is it still running?</p>`;
  if (!training.clips.length) return `<p class="instruction">No labelled clip yet. <b>Record 30 s</b> on the Ball page, label every frame and press <b>Save</b>; each saved clip comes here.</p>`;
  return `<div class="feedback three">${metric("Clips", `${training.clips.length}`, "good", training.clips.join(" · "))}
      ${metric("Starts from", "Live model", "", training.start)}${metric("Epochs", `${training.epochs}`, "", "about 90 s each on a T4")}</div>
    <ol class="training-steps">
      <li>In Colab: <b>Runtime → Change runtime type → T4 GPU</b>.</li>
      <li><a class="button primary" href="${SOURCES.ballTrainingZip}" download>Download ${escapeHtml(training.zip)}</a> and drag it into Colab's <b>Files</b> panel. Wait for the upload to finish.</li>
      <li>Run each cell below, in order.${training.cells.map(cell).join("")}</li>
      <li>Pick the epoch with the most <b>found</b> at <b>score ≥ 0.9</b>, with 0 wrong and 0 false alarms. Download <b>repo/${escapeHtml(training.output)}.epoch&lt;N&gt;</b> from the Files panel.</li>
    </ol>`;
}

export async function setup(root) {
  const holder = root.querySelector("[data-training]");
  if (!holder) return;
  const training = await fetchJson(SOURCES.ballTraining);
  if (!holder.isConnected) return;
  holder.innerHTML = panel(training);
  holder.addEventListener("click", async (event) => {
    const copy = event.target.closest("[data-copy]");
    if (!copy) return;
    await navigator.clipboard.writeText(training.cells[Number(copy.dataset.copy)]);
    copy.textContent = "Copied ✓";
  });
}
