// Setup · Ball · Train (#ball/train): train the ball detector on every labelled clip, from the live model.
// Two ways: download the zip and run the cells on Colab's free GPU, or train on this laptop (slower, asks first).
// The server builds the zip and runs the laptop training (server/calib/ball_training.py).
import { SOURCES, fetchJson } from "../sources.js";
import { backButton, escapeHtml, metric, stepRail } from "./parts.js";

const POLL_MS = 1500;
const LOCAL_WARNING = "Train on this laptop?\n\nIt runs the same training as Colab on this laptop's own processor: "
  + "several minutes an epoch, the fan on and the battery draining fast. Plug the charger in first.\n\n"
  + "Colab's free GPU does it in about 90 s an epoch.";
const LOCAL_WORDS = { idle: "", running: "Training…", done: "Done ✓", stopped: "Stopped", failed: "Failed" };

export function render(state) {
  return `<main class="setup-page ball-training">${stepRail("ball", state.progress)}<h1 class="heading">Train the ball detector<span class="full-stop">.</span></h1>
    <div class="training-panel" data-training><p class="instruction">Waiting for the server</p></div>
    <footer class="actions">${backButton("#ball/right", "Ball")}<a class="button primary" href="#position">Next: camera position</a></footer></main>`;
}

const cell = (code, index) => `<div class="colab-cell"><span>Cell ${index + 1}</span><pre>${escapeHtml(code)}</pre>
  <a class="button" data-copy="${index}">Copy</a></div>`;

function colab(training) {
  return `<section class="training-way"><h2>On Colab <small>free GPU · about ${training.epochs * 1.5} min</small></h2>
    <ol class="training-steps">
      <li>In Colab: <b>Runtime → Change runtime type → T4 GPU</b>.</li>
      <li><a class="button primary" href="${SOURCES.ballTrainingZip}" download>Save ${escapeHtml(training.zip)}</a> and drag it into Colab's <b>Files</b> panel. Wait for the upload to finish.</li>
      <li>Run each cell, in order.${training.cells.map(cell).join("")}</li>
      <li>Pick the epoch with the most <b>found</b> at <b>score ≥ 0.9</b>, with 0 wrong and 0 false alarms. Download <b>repo/${escapeHtml(training.output)}.epoch&lt;N&gt;</b>.</li>
    </ol></section>`;
}

function laptop(training) {
  const local = training.local, running = local.state === "running";
  const button = running ? `<a class="button" data-local="stop">Stop</a>` : `<a class="button" data-local="start">Train on this laptop</a>`;
  return `<section class="training-way"><h2>On this laptop <small>slow · heavy on the battery</small></h2>
    <p class="instruction">No Colab? The same training runs here. Each epoch is saved to <b>data/models/${escapeHtml(training.output)}.epoch&lt;N&gt;</b>; the live model is left alone.</p>
    <p class="local-actions">${button}<span class="local-state ${local.state}">${LOCAL_WORDS[local.state]}</span></p>
    ${local.output ? `<pre class="local-output">${escapeHtml(local.output)}</pre>` : ""}</section>`;
}

/** Teammates label on their own laptops (Ball → Upload video), save their zip here, and send it over. */
function teammates(note) {
  return `<section class="training-way teammates"><h2>From teammates <small>label on any laptop</small></h2>
    <p class="instruction">A teammate runs <b>python main.py umpire</b>, opens <b>Ball → Upload video</b>, labels, presses <b>Save</b>, then <b>Train → Save zip</b> and sends it to you.</p>
    <p class="local-actions"><label class="button">Add a teammate's zip<input type="file" accept=".zip" hidden data-import></label><span class="local-state">${escapeHtml(note)}</span></p></section>`;
}

/** Both ways to train and the teammates' clips; until a clip is labelled, what to do first. */
function panel(training, note) {
  if (!training) return `<p class="instruction">The server did not answer. Is it still running?</p>`;
  if (!training.clips.length) return `<p class="instruction">No labelled clip yet. <b>Record 30 s</b> on the Ball page, label every frame and press <b>Save</b>; each saved clip comes here.</p>${teammates(note)}`;
  return `<div class="feedback three">${metric("Clips", `${training.clips.length}`, "good", training.clips.join(" · "))}
      ${metric("Starts from", "Live model", "", training.start)}${metric("Epochs", `${training.epochs}`, "", "each one saved")}</div>
    <div class="training-ways">${colab(training)}${laptop(training)}</div>${teammates(note)}`;
}

async function post(url, body = "{}", type = "application/json") {
  try {
    const response = await fetch(url, { method: "POST", headers: { "Content-Type": type }, body });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

let pollTimer;
export async function setup(root) {
  clearInterval(pollTimer);
  const holder = root.querySelector("[data-training]");
  if (!holder) return;
  let training = null, note = "";
  const refresh = async () => {
    if (!holder.isConnected) return clearInterval(pollTimer);
    training = await fetchJson(SOURCES.ballTraining);
    holder.innerHTML = panel(training, note);
  };
  holder.addEventListener("change", async (event) => {
    const file = event.target.matches("[data-import]") && event.target.files[0];
    if (!file) return;
    note = "Adding…";
    holder.querySelector(".teammates .local-state").textContent = note;
    const answer = await post(SOURCES.ballImport, file, "application/zip");
    note = !answer ? "Not added: is it a zip saved from the Train page?"
      : answer.added.length ? `Added ${answer.added.length} clip${answer.added.length > 1 ? "s" : ""} ✓` : "Those clips are already here";
    refresh();
  });
  holder.addEventListener("click", async (event) => {
    const copy = event.target.closest("[data-copy]");
    if (copy) {
      await navigator.clipboard.writeText(training.cells[Number(copy.dataset.copy)]);
      copy.textContent = "Copied ✓";
      return;
    }
    const local = event.target.closest("[data-local]")?.dataset.local;
    if (local === "start" && confirm(LOCAL_WARNING)) await post(SOURCES.ballTrainLocal);
    if (local === "stop") await post(SOURCES.ballTrainStop);
    if (local) refresh();
  });
  await refresh();
  pollTimer = setInterval(() => training?.local?.state === "running" && refresh(), POLL_MS);
}
