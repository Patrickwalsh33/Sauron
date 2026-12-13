// What this screen remembers between reloads: the session's serves, whether the next one is a 1st or 2nd serve,
// the overlays drawn on every live camera picture, and how fast replays play.

const SERVES_KEY = "sauron.serves";
const SERVE_NUMBER_KEY = "sauron.serveNumber";
const OVERLAYS_KEY = "sauron.overlays";
const DISMISSED_KEY = "sauron.dismissed";
const REPLAY_SPEED_KEY = "sauron.replaySpeed";

const read = (key, fallback) => JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback;
const write = (key, value) => localStorage.setItem(key, JSON.stringify(value));

export const loadServes = () => read(SERVES_KEY, []);
export const loadServeNumber = () => read(SERVE_NUMBER_KEY, 1);
/** The overlays switched on for every live camera picture: "pose" (the skeleton) and "ball". */
export const loadOverlays = () => read(OVERLAYS_KEY, []);
export const saveOverlays = (overlays) => write(OVERLAYS_KEY, overlays);
/** The serve whose verdict card the umpire put away (Dismiss or Next serve). */
export const loadDismissed = () => read(DISMISSED_KEY, null);
export const dismissServe = (serveId) => write(DISMISSED_KEY, serveId);
/** How fast replay clips play: 0.5, 1 (real speed) or 2. */
export const loadReplaySpeed = () => read(REPLAY_SPEED_KEY, 1);
export const saveReplaySpeed = (speed) => write(REPLAY_SPEED_KEY, speed);

/** The serve number after a call: a fault on a 1st serve gives a 2nd; anything else that counts starts the next point. */
export function nextServeNumber(serveNumber, call) {
  if (["LET", "UNCERTAIN", "NOT_A_SERVE"].includes(call)) return serveNumber; // serve again, or the umpire still has to decide
  return call === "FAULT" && serveNumber === 1 ? 2 : 1;
}

/** Store one verdict from the feed; returns the stored serve. A serve already stored is returned, not added twice. */
export function recordServe(message) {
  const serves = loadServes();
  const existing = serves.find((serve) => serve.serve_id === message.serve_id);
  if (existing) return existing;
  const serveNumber = loadServeNumber();
  const serve = { ...message, number: serves.length + 1, serveNumber, umpireCall: null };
  write(SERVES_KEY, [...serves, serve]);
  write(SERVE_NUMBER_KEY, nextServeNumber(serveNumber, message.verdict.result));
  return serve;
}

/** Save the umpire's own call on a serve ("LEGAL", "FAULT", "LET", or null to undo) and redo the serve count. */
export function setUmpireCall(serveId, call) {
  const calledS = Date.now() / 1000; // the call screen shows the umpire's call for its own full time
  const serves = loadServes().map((serve) => (serve.serve_id === serveId ? { ...serve, umpireCall: call, umpireCalledS: calledS } : serve));
  write(SERVES_KEY, serves);
  const changed = serves.find((serve) => serve.serve_id === serveId);
  if (changed && changed === serves.at(-1)) {
    write(SERVE_NUMBER_KEY, nextServeNumber(changed.serveNumber, call ?? changed.verdict.result));
  }
}

