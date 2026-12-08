// Serves: every serve this session, newest first, each opening its replay; exports the list as CSV.
import { describeCall, finalCall, isCloseCall, waistText } from "../call.js";
import { appMenu, backButton, escapeHtml } from "./parts.js";

const CALL_WORDS = { LEGAL: "Legal", FAULT: "Fault", LET: "Let", UNCERTAIN: "Your call" };

/** A note for the log: the umpire changed the call, or it was close. */
export function noteFor(serve) {
  if (serve.umpireCall) return `${CALL_WORDS[serve.verdict.result]} → ${CALL_WORDS[serve.umpireCall]} by the umpire`;
  return isCloseCall(serve.verdict) ? "Close call" : "";
}

/** The session as CSV, one serve a line, text quoted. */
export function toCsv(serves) {
  const quote = (value) => `"${String(value).replaceAll('"', '""')}"`;
  const header = ["Serve", "Attempt", "Sauron", "Final call", "Height", "Note"];
  const lines = serves.map((serve) => [serve.number, serve.serveNumber, CALL_WORDS[serve.verdict.result], CALL_WORDS[finalCall(serve)], waistText(serve.verdict), noteFor(serve)].map(quote).join(","));
  return [header.map(quote).join(","), ...lines].join("\n");
}

function summary(serves) {
  const faults = serves.filter((serve) => finalCall(serve) === "FAULT").length;
  const overruled = serves.filter((serve) => serve.umpireCall).length;
  return `${serves.length} judged · ${faults} faults · ${overruled} changed by the umpire`;
}

export function render(state) {
  const serves = [...state.serves].reverse();
  const rows = serves.map((serve) => {
    const words = describeCall({ serve, isLinked: true, serveNumber: 1 });
    return `<tr class="${words.kind}"><td>${serve.number}</td><td><b>${words.word}</b></td><td>${escapeHtml(words.reason)}</td><td>${noteFor(serve)}</td>
      <td><a href="#replay/left/${encodeURIComponent(serve.serve_id)}">Replay ▶</a></td></tr>`;
  }).join("");
  const table = rows ? `<div class="log-scroll"><table class="log">${rows}</table></div>` : `<p class="empty-note">No serves yet. They appear here as Sauron calls them.</p>`;
  return `<main class="serves-page">${appMenu("serves")}<h1 class="heading">Serves<span class="full-stop">.</span></h1><p class="lead">${summary(state.serves)}</p>${table}
    <footer class="actions">${backButton("#call", "Back to call")}<a class="button ${rows ? "" : "disabled"}" data-action="export-csv">Export CSV</a></footer></main>`;
}
