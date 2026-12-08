// The link to the Sauron server: verdicts pushed over Server-Sent Events on /events (server/publish/umpire.py).
// Link states: "connecting" → "connected"; "offline" if it never answered; "reconnecting" if it answered and dropped.

export function watchServer({ onVerdict, onLinkChange }) {
  let hasConnected = false;
  let newestSavedS = -Infinity;
  onLinkChange("connecting");
  const events = new EventSource("/events"); // the browser retries by itself after a drop
  events.onopen = () => {
    hasConnected = true;
    onLinkChange("connected");
  };
  events.onerror = () => {
    if (!hasConnected) {
      events.close(); // nothing at /events (e.g. a static preview): stop retrying, say so
      onLinkChange("offline");
    } else {
      onLinkChange("reconnecting");
    }
  };
  events.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.saved_s < newestSavedS) return; // a stale verdict never replaces a newer one
    newestSavedS = message.saved_s;
    onVerdict(message);
  };
  return events;
}

// Send the umpire's call to the server. The endpoint is not built yet (README "Data the screens expect"): false means "kept on this screen only".
export async function sendUmpireCall(serveId, call) {
  try {
    const response = await fetch(`/serves/${encodeURIComponent(serveId)}/call`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ call }),
    });
    return response.ok;
  } catch {
    return false;
  }
}
