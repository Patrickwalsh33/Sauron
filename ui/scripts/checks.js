// Pass or fail for each setup check and for the three replay readings. Limits mirror config/calibration.yaml.

export const LIMITS = Object.freeze({
  lensRmsPx: 0.5, // accept.max_rms_px
  lensCoverage: 0.75, // accept.min_coverage
  camerasApartMs: 1.0, // the two cameras must expose within 1 ms of each other
  readingsAgreeM: 0.01, // the replay readings agree when they are within 1 cm of each other
});

export const SIDES = ["left", "right"];
const GOOD = "good", FIX = "fix", TODO = "todo";

/** "good" when every camera passes, "fix" when one has data but fails, "todo" when there is no data yet. */
function combine(results) {
  if (results.some((result) => result === TODO)) return results.some((result) => result === FIX) ? FIX : TODO;
  return results.every((result) => result === GOOD) ? GOOD : FIX;
}

/** Both cameras streaming and in step. status is GET /status, or null before that endpoint exists. */
function camerasCheck(status) {
  if (!status?.cameras) return TODO;
  if (!SIDES.every((side) => status.cameras[side]?.connected)) return FIX;
  if (status.cameras_apart_ms == null) return TODO; // streaming, but not yet measured in step
  return status.cameras_apart_ms <= LIMITS.camerasApartMs ? GOOD : FIX;
}

/** One camera's lens: sharp enough (RMS) over enough of the picture (coverage), or already saved. */
export function lensCheck(lens) {
  if (lens?.rms_px == null) {
    if (lens?.saved) return lens.saved.rms_px <= LIMITS.lensRmsPx ? GOOD : FIX; // calibrated before
    return TODO;
  }
  return lens.rms_px <= LIMITS.lensRmsPx && lens.coverage >= LIMITS.lensCoverage ? GOOD : FIX;
}

/** One camera's ball labels: every frame of its clip labelled and saved. */
export function ballCheck(ball) {
  if (!ball?.labelled) return TODO;
  return ball.labelled >= ball.frames ? GOOD : FIX;
}

/** Camera position: saved from a body walk, for both cameras. */
const positionCheck = (position) => (position?.calibrated ? GOOD : TODO);

/** Each setup step's state, from GET /status and GET /calibration (either may be null). */
export function setupProgress(status, calibration) {
  return {
    cameras: camerasCheck(status),
    lens: combine(SIDES.map((side) => lensCheck(calibration?.lens?.[side]))),
    ball: combine(SIDES.map((side) => ballCheck(calibration?.ball?.[side]))),
    position: positionCheck(calibration?.position),
  };
}

/** The checks judging needs. Ball labels only gather training data for the ball detector. */
export const REQUIRED_CHECKS = ["cameras", "lens", "position"];

/** How many of the required checks pass, out of three. */
export const checksPassed = (progress) => REQUIRED_CHECKS.filter((id) => progress[id] === GOOD).length;

/**
 * Do the replay readings agree? readings are heights above the waist in metres; null means that view has no reading yet.
 * Returns the count of readings, the spread between them and whether they all fall within 1 cm.
 */
export function agreement(readings) {
  const known = readings.filter((reading) => reading != null);
  if (known.length < 2) return { count: known.length, spreadM: null, agree: null };
  const spreadM = Math.max(...known) - Math.min(...known);
  const sameSide = known.every((reading) => reading > 0) || known.every((reading) => reading <= 0);
  return { count: known.length, spreadM, agree: sameSide && spreadM <= LIMITS.readingsAgreeM };
}
