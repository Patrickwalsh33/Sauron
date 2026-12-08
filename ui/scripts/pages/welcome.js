// Welcome: the brand poster before the umpire's tools. "Legal or fault", the server mid-serve leaving volt echoes, the ball at contact.
import { checksPassed } from "../checks.js";

const SERVER_CUTOUT = "assets/cutouts/smash.png";
const ECHO_STEPS = [4, 3, 2, 1];

/** How the court stands right now, under the headline. */
function readyNote(state) {
  if (!state.isLinked) return "Not connected to the Sauron server yet";
  return `Server connected · ${checksPassed(state.progress)} of 4 checks good`;
}

export function render(state) {
  const echoes = ECHO_STEPS.map((step) => `<div class="echo" style="--step:${step}"></div>`).join("");
  return `<main class="welcome-page">
    <p class="wordmark"><b>S</b>AURON</p><p class="court-id">Padel serve judge</p>
    <h1 class="welcome-title">Legal<br><span class="outline">or</span> fault<span class="full-stop">.</span></h1>
    <div class="echoes">${echoes}</div>
    <img class="welcome-server" src="${SERVER_CUTOUT}" alt="">
    <div class="contact-line"><span>Contact</span></div>
    <div class="welcome-ball" data-ball data-trail="5" data-turn="-0.3"></div>
    <p class="welcome-lead">Two cameras watch every serve. Sauron measures where the racket met the ball and calls it before the players turn round.</p>
    <p class="ready-note"><i class="dot ${state.isLinked ? "" : "off"}"></i>${readyNote(state)}</p>
    <a class="enter" href="#setup">Set up the court <span>↗</span></a>
    <a class="skip-setup" href="#call">Go to the live call ›</a>
    <nav class="welcome-menu"><a href="#live">Live view</a><a href="#serves">Serves</a></nav></main>`;
}
