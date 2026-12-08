// What this screen remembers between reloads: the session's serves and whether the next one is a 1st or 2nd serve.
// Real serves and sample serves are kept apart, so examples never mix with real calls.

const SERVES_KEY = { live: "sauron.serves", sample: "sauron.sampleServes" };
const SERVE_NUMBER_KEY = { live: "sauron.serveNumber", sample: "sauron.sampleServeNumber" };

const read = (key, fallback) => JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback;
const write = (key, value) => localStorage.setItem(key, JSON.stringify(value));

export const loadServes = (mode) => read(SERVES_KEY[mode], []);
export const loadServeNumber = (mode) => read(SERVE_NUMBER_KEY[mode], 1);

/** The serve number after a call: a fault on a 1st serve gives a 2nd; anything else that counts starts the next point. */
export function nextServeNumber(serveNumber, call) {
  if (call === "LET" || call === "UNCERTAIN") return serveNumber; // serve again, or the umpire still has to decide
  return call === "FAULT" && serveNumber === 1 ? 2 : 1;
}

/** Store one verdict from the feed; returns the stored serve. A serve already stored is returned, not added twice. */
export function recordServe(mode, message) {
  const serves = loadServes(mode);
  const existing = serves.find((serve) => serve.serve_id === message.serve_id);
  if (existing) return existing;
  const serveNumber = loadServeNumber(mode);
  const serve = { ...message, number: serves.length + 1, serveNumber, umpireCall: null };
  write(SERVES_KEY[mode], [...serves, serve]);
  write(SERVE_NUMBER_KEY[mode], nextServeNumber(serveNumber, message.verdict.result));
  return serve;
}

/** Save the umpire's own call on a serve ("LEGAL", "FAULT", "LET", or null to undo) and redo the serve count. */
export function setUmpireCall(mode, serveId, call) {
  const calledS = Date.now() / 1000; // the call screen shows the umpire's call for its own full time
  const serves = loadServes(mode).map((serve) => (serve.serve_id === serveId ? { ...serve, umpireCall: call, umpireCalledS: calledS } : serve));
  write(SERVES_KEY[mode], serves);
  const changed = serves.find((serve) => serve.serve_id === serveId);
  if (changed && changed === serves.at(-1)) {
    write(SERVE_NUMBER_KEY[mode], nextServeNumber(changed.serveNumber, call ?? changed.verdict.result));
  }
}

/** Forget a mode's serves (used to leave sample mode clean). */
export function clearServes(mode) {
  localStorage.removeItem(SERVES_KEY[mode]);
  localStorage.removeItem(SERVE_NUMBER_KEY[mode]);
}
