// Where every piece of data on the screens comes from. /events, /calibration, the lens actions and the live cameras exist (server/publish/umpire.py);
// the rest are the endpoints the server will add. Until then they answer nothing and the
// screens show what they are waiting for, so each one fills in by itself once its endpoint lands.

export const SOURCES = Object.freeze({
  status: "/status", // cameras, sync and exposure
  watching: "/watching", // GET {watching}: is Sauron armed for the next serve; POST {watching} arms (Ready) or cancels
  calibration: "/calibration", // lens, ball-label and camera-position readings per camera
  lensAction: (side) => `/calibration/lens/${side}`, // POST {action: start | calibrate | reset}
  ballLabelling: (side, clip) => `/calibration/ball/${side}${clip ? `?clip=${encodeURIComponent(clip)}` : ""}`, // GET every clip; the chosen one (newest without clip) and its labels
  ballFrame: (side, index, clip) => `/calibration/ball/${side}/frames/${index}.jpg${clip ? `?clip=${encodeURIComponent(clip)}` : ""}`,
  ballRecord: (side, frames) => `/calibration/ball/${side}/record?frames=${frames}`, // POST: count down, record 30 s, keep `frames` to label
  ballUpload: (side, frames) => `/calibration/ball/${side}/upload?frames=${frames}`, // POST a video file; keep `frames` to label
  ballTraining: "/calibration/ball/training", // GET the clips to train on, the Colab cells and the laptop run
  ballTrainingZip: "/calibration/ball/training.zip", // GET the zip to upload to Colab
  ballTrainLocal: "/calibration/ball/training/local", // POST: train on this computer instead of Colab
  ballTrainStop: "/calibration/ball/training/stop", // POST: stop that training; saved epochs stay
  ballLabels: (side, clip) => `/calibration/ball/${side}/labels${clip ? `?clip=${encodeURIComponent(clip)}` : ""}`, // POST {labels: {frame index: [u, v, radius] or null}}
  positionAction: "/calibration/position", // POST {action: start | accept | reset, height_cm}
  liveCamera: (side, overlays = []) => `/cameras/${side}/live.mjpg${overlays.length ? `?${overlays.join("&")}` : ""}`, // overlays: "pose", "ball"
  cameraMode: "/cameras/mode", // POST {mode: calibrate | game}: auto exposure for calibrating, pinned for judging
  serveClips: "/serve-clips", // GET {recording, seconds, clips: [{name, sides, label, note}]}, newest first
  serveClipsRecord: "/serve-clips/record", // POST {action: start | stop}: record both cameras
  serveClipVideo: (name, side) => `/serve-clips/${encodeURIComponent(name)}/${side}.mp4`,
  serveClipLabel: (name) => `/serve-clips/${encodeURIComponent(name)}/label`, // POST {label: LEGAL | FAULT | NOT_A_SERVE, note}
  cameraClip: (serveId, side) => `/serves/${encodeURIComponent(serveId)}/clip/${side}.mp4`,
  judgingClip: (serveId, side) => `/serves/${encodeURIComponent(serveId)}/preview/${side}.mp4`,
});

/** GET a JSON endpoint; null when it does not exist yet, fails or is unreachable. */
export async function fetchJson(url) {
  try {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

/** Tell the server to start or stop recording serves. True once it has taken the change. */
export async function setWatching(isWatching) {
  try {
    const response = await fetch(SOURCES.watching, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ watching: isWatching }) });
    return response.ok;
  } catch {
    return false;
  }
}


/**
 * Switch every camera's exposure: "calibrate" (auto, bright) or "game" (pinned, short, for judging).
 * Resolves to the cameras that did not switch, as text, or "" when every one did.
 */
export async function setCameraMode(mode) {
  try {
    const response = await fetch(SOURCES.cameraMode, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode }) });
    if (!response.ok) return "the server did not answer";
    const { cameras } = await response.json();
    if (!cameras.length) return "the server has no cameras (start it with --cameras)";
    return cameras.filter((camera) => camera.error || camera.mode !== mode).map((camera) => camera.camera_id ?? camera.endpoint).join(", ");
  } catch {
    return "the server did not answer";
  }
}

/** Press a lens calibration button on the server; the camera's new readings, or null if it did not answer. */
/** Press a camera position button; the new readings, or null if the server did not answer. */
export async function positionAction(action, heightCm) {
  try {
    const response = await fetch(SOURCES.positionAction, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action, height_cm: heightCm }) });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

export async function lensAction(side, action) {
  try {
    const response = await fetch(SOURCES.lensAction(side), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action }) });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}
