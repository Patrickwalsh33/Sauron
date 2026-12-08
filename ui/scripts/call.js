// What the call screen says: turns the server's verdict (or the umpire's own call) into the word, two lines and the gauge needle.

const CENTIMETRES_PER_METRE = 100;
const GAUGE_DEGREES_PER_CM = 4.2;
const GAUGE_LIMIT_DEGREES = 110;
export const CLOSE_CALL_M = 0.02;

/** The call that counts: the umpire's own call if they made one, otherwise the server's. */
export const finalCall = (serve) => serve.umpireCall ?? serve.verdict.result;

/** A distance in metres as centimetres with one decimal, without a sign: 0.092 → "9.2". */
export const centimetres = (metres) => (Math.abs(metres) * CENTIMETRES_PER_METRE).toFixed(1);

/** How far above the waist the ball was hit, in metres (negative means below). The verdict's margin is waist minus contact. */
export const heightAboveWaist = (verdict) => -verdict.margin_m;

/** "9.2 cm above the waist" or "10.8 cm below the waist". */
export function waistText(verdict) {
  const above = heightAboveWaist(verdict);
  return `${centimetres(above)} cm ${above > 0 ? "above" : "below"} the waist`;
}

/** Where the gauge needle points, in degrees from the waist notch: right is above (fault), left is below (legal). */
export function needleDegrees(verdict) {
  const aboveCm = heightAboveWaist(verdict) * CENTIMETRES_PER_METRE;
  return Math.max(-GAUGE_LIMIT_DEGREES, Math.min(GAUGE_LIMIT_DEGREES, aboveCm * GAUGE_DEGREES_PER_CM));
}

/** "1st serve" or "2nd serve". */
export const serveLabel = (serveNumber) => (serveNumber === 2 ? "2nd serve" : "1st serve");

/**
 * The words for one moment of the call screen.
 * kind is the scene: "waiting" (no serve yet), "legal", "fault", "decide" (Sauron can't tell) or "off" (no link to the server).
 */
export function describeCall({ serve, isLinked, serveNumber }) {
  if (!isLinked) {
    return { kind: "off", word: "Not judging", detail: "Call serves yourself", reason: "No link to the Sauron server · last call kept below" };
  }
  if (!serve) {
    return { kind: "waiting", word: "Ready", detail: `Next: ${serveLabel(serveNumber)}`, reason: "Nothing to do · Sauron calls the next serve" };
  }
  const call = finalCall(serve);
  const byUmpire = serve.umpireCall ? " · your call" : "";
  if (call === "FAULT") {
    return { kind: "fault", word: "Fault", detail: serve.serveNumber === 1 ? "Second serve" : "Double fault", reason: waistText(serve.verdict) + byUmpire };
  }
  if (call === "LEGAL") {
    return { kind: "legal", word: "Legal", detail: "Play on", reason: waistText(serve.verdict) + byUmpire };
  }
  if (call === "LET") {
    return { kind: "legal", word: "Let", detail: `Replay the ${serveLabel(serve.serveNumber)}`, reason: "Called by the umpire" };
  }
  return { kind: "decide", word: "Your call", detail: "Sauron can't tell", reason: serve.verdict.reasons?.[0] ?? "Too close to call" };
}

/** True when the contact was within 2 cm of the waist: worth a second look. */
export const isCloseCall = (verdict) => verdict.margin_m != null && Math.abs(verdict.margin_m) < CLOSE_CALL_M;
