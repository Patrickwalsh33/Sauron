// What the call screen says: turns the server's verdict (or the umpire's own call) into the word, two lines and the gauge needle.

const CENTIMETRES_PER_METRE = 100;
const GAUGE_DEGREES_PER_CM = 4.2;
const GAUGE_LIMIT_DEGREES = 110;
const CLOSE_CALL_M = 0.02;
const CALL_SHOWN_S = 15; // how long a call stays up before the screen goes back to Ready
const DECIDED = ["LEGAL", "FAULT", "LET"];

/** The call that counts: the umpire's own call if they made one, otherwise the server's. */
export const finalCall = (serve) => serve.umpireCall ?? serve.verdict.result;

/** A distance in metres as centimetres with one decimal, without a sign: 0.092 → "9.2". */
export const centimetres = (metres) => (Math.abs(metres) * CENTIMETRES_PER_METRE).toFixed(1);

/** How far above the waist the ball was hit, in metres (negative means below). The verdict's margin is waist minus contact. */
export const heightAboveWaist = (verdict) => -verdict.margin_m;

/** "9.2 cm above the waist" or "10.8 cm below the waist". */
export function waistText(verdict) {
  if (verdict.margin_m == null) return "No height measured";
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

/** Seconds until the call screen should go back to Ready; null while the umpire still has to decide. */
export function secondsLeftOnScreen(serve, nowS) {
  if (!DECIDED.includes(finalCall(serve))) return null;
  const shownFromS = Math.max(serve.saved_s ?? 0, serve.umpireCalledS ?? 0);
  return Math.max(0, shownFromS + CALL_SHOWN_S - nowS);
}

/** The serve the call screen shows right now: the latest, until its time is up; null means Ready. */
export function serveOnScreen(latest, nowS) {
  if (!latest) return null;
  const secondsLeft = secondsLeftOnScreen(latest, nowS);
  return secondsLeft === null || secondsLeft > 0 ? latest : null;
}

/** "Last call: Fault · 9.2 cm above the waist", for the Ready screen. */
function lastCallText(serve) {
  const call = finalCall(serve);
  const word = { LEGAL: "Legal", FAULT: "Fault", LET: "Let" }[call] ?? "Your call";
  return call === "LET" ? `Last call: ${word}` : `Last call: ${word} · ${waistText(serve.verdict)}`;
}

/**
 * The words for one moment of the call screen. serve is the one on screen (null for Ready); lastServe the latest one.
 * kind is the scene: "waiting" (Ready), "legal", "fault", "decide" (Sauron can't tell) or "off" (no link to the server).
 */
export function describeCall({ serve, isLinked, serveNumber, lastServe = null, isWatching = true, watchStage = null, sightings = 0 }) {
  if (!isLinked) {
    return { kind: "off", word: "Not judging", detail: "Call serves yourself", reason: "No link to the Sauron server · serves are not being judged" };
  }
  if (!serve && !isWatching) {
    return { kind: "paused", word: "Press Ready", detail: "Then serve", reason: "Sauron judges the next serve after Ready, then waits for Ready again" };
  }
  if (!serve && watchStage === "judging") {
    return { kind: "waiting", word: "Judging…", detail: "Looking at every frame", reason: "The serve is over · the call comes in a few seconds" };
  }
  if (!serve && watchStage === "ball moving") {
    return { kind: "waiting", word: "Ball moving", detail: watchingText({ watchStage, sightings }).split(" · ")[1], reason: "Sauron sees the ball · judging once it stops" };
  }
  if (!serve) {
    const reason = lastServe ? lastCallText(lastServe) : "Nothing to do · Sauron calls the next serve";
    return { kind: "waiting", word: "Ready", detail: `Next: ${serveLabel(serveNumber)}`, reason };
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
  if (call === "NOT_A_SERVE") {
    return { kind: "noserve", word: "No serve", detail: `Serve the ${serveLabel(serve.serveNumber)} again`, reason: shortReason(serve.verdict.reasons) };
  }
  return { kind: "decide", word: "Your call", detail: "Sauron can't tell", reason: shortReason(serve.verdict.reasons) };
}

/** The first rule that did not pass, in a few words: "FAIL no strike after a bounce: ..." -> "No strike after a bounce". */
export function shortReason(reasons = []) {
  const failed = reasons.find((reason) => !/^(PASS|SKIP) /.test(reason));
  if (!failed) return "Too close to call";
  const words = failed.replace(/^(FAIL|UNCERTAIN) /, "").split(/[:(]/)[0].trim();
  return words[0].toUpperCase() + words.slice(1);
}

/** True when the contact was within 2 cm of the waist: worth a second look. */
export const isCloseCall = (verdict) => verdict.margin_m != null && Math.abs(verdict.margin_m) < CLOSE_CALL_M;

/** What Sauron is doing after Ready, as the server reports it. */
export function watchingText({ watchStage, sightings }) {
  if (watchStage === "judging") return "Judging the serve…";
  if (watchStage === "ball moving") return `Ball moving · ${sightings} sighting${sightings === 1 ? "" : "s"}`;
  return "Watching for the serve";
}

const VERDICT_FRESH_S = 30 * 60; // a verdict older than this is not put back up on a newly opened screen

/** The verdict card's serve: the latest, until the umpire presses Dismiss or Next serve. */
export function verdictOnScreen(latest, dismissedId, nowS) {
  if (!latest || latest.serve_id === dismissedId) return null;
  return nowS - (latest.saved_s ?? nowS) < VERDICT_FRESH_S ? latest : null;
}

const BALL_STEPS = [["held", "Held"], ["dropped", "Dropped"], ["bounced", "Bounced"], ["struck", "Hit"]];

/**
 * The serve so far, from the server's state machine (ball: idle, held, dropped, bounced or struck):
 * each step with "done", "now" or "todo". A drop seen without the hold still marks the hold done.
 */
export function ballSteps(ball) {
  const at = BALL_STEPS.findIndex(([state]) => state === ball);
  return BALL_STEPS.map(([state, label], index) => ({ state, label, step: index < at ? "done" : index === at ? "now" : "todo" }));
}

/**
 * The umpire screen's moment while no verdict card is up, from what the server reports.
 * kind: "off" (no link), "paused" (press Ready), "watching", "moving" (ball in play) or "judging".
 * fraction is how far judging has got (0-1), null when unknown.
 */
export function umpireMoment({ isLinked, isWatching, watchStage = null, sightings = 0, judged = 0, toJudge = 0 }) {
  if (!isLinked) return { kind: "off", word: "Not connected", detail: "Serves are not being judged · call them yourself" };
  if (!isWatching) return { kind: "paused", word: "Press Ready", detail: "Sauron judges the next serve, then waits for Ready again" };
  if (watchStage === "judging") {
    return { kind: "judging", word: "Judging", detail: toJudge ? `${judged} of ${toJudge} frames` : "Getting the serve's frames", fraction: toJudge ? judged / toJudge : null };
  }
  if (watchStage === "ball moving") return { kind: "moving", word: "Ball in play", detail: `${sightings} sighting${sightings === 1 ? "" : "s"} · the call comes at the hit` };
  return { kind: "watching", word: "Watching", detail: "Serve when ready · both cameras are on the ball" };
}
