// Pass or fail for each setup check and for the three replay readings. Limits mirror config/calibration.yaml.

export const LIMITS = Object.freeze({
  lensRmsPx: 0.5, // accept.max_rms_px
  lensCoverage: 0.75, // accept.min_coverage
  courtPointPx: 2.0, // pose.max_error_px
  heightErrorM: 0.01, // height.max_error_m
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

/** One camera's lens: sharp enough (RMS) over enough of the picture (coverage). */
export function lensCheck(lens) {
  if (lens?.rms_px == null) return TODO;
  return lens.rms_px <= LIMITS.lensRmsPx && lens.coverage >= LIMITS.lensCoverage ? GOOD : FIX;
}

/** The worst court point of one camera, in pixels, or null without data. */
export const worstPointPx = (court) => (court?.points?.length ? Math.max(...court.points.map((point) => point.error_px)) : null);

/** One camera's court position: every clicked point within 2 px. */
export function courtCheck(court) {
  const worst = worstPointPx(court);
  if (worst === null) return TODO;
  return worst <= LIMITS.courtPointPx ? GOOD : FIX;
}

/** The height check: the ball measured within 1 cm at every height that has been measured. */
function heightCheck(height) {
  const measured = (height?.heights ?? []).filter((step) => step.error_m != null);
  if (!measured.length) return TODO;
  if (measured.some((step) => Math.abs(step.error_m) > LIMITS.heightErrorM)) return FIX;
  return measured.length === height.heights.length ? GOOD : TODO;
}

/** Each setup step's state, from GET /status and GET /calibration (either may be null). */
export function setupProgress(status, calibration) {
  return {
    cameras: camerasCheck(status),
    lens: combine(SIDES.map((side) => lensCheck(calibration?.lens?.[side]))),
    court: combine(SIDES.map((side) => courtCheck(calibration?.court?.[side]))),
    height: heightCheck(calibration?.height),
  };
}

/** How many setup checks pass, out of four. */
export const checksPassed = (progress) => Object.values(progress).filter((state) => state === GOOD).length;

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
