// The spectator screen (screen.html): the latest call, big, with no taps or navigation. It follows the same feed as the umpire.
import { render } from "./pages/call.js";
import { watchServer } from "./feed.js";
import { drawModels } from "./models.js";
import { secondsLeftOnScreen } from "./call.js";
import { nextServeNumber } from "./store.js";
import { fitStage } from "./stage.js";

const page = document.querySelector("#page");
const state = { serves: [], serveNumber: 1, isLinked: false, isSample: false };

let readyTimer;

function draw() {
  const nowS = Date.now() / 1000;
  page.innerHTML = render({ ...state, nowS }, { viewer: true });
  document.body.dataset.scene = page.querySelector("[data-scene]").dataset.scene;
  drawModels(page);
  clearTimeout(readyTimer);
  const secondsLeft = state.serves.length ? secondsLeftOnScreen(state.serves.at(-1), nowS) : null;
  if (secondsLeft) readyTimer = setTimeout(draw, secondsLeft * 1000 + 50); // back to Ready when the call's time is up
}

fitStage(document.querySelector(".stage"));
draw();
watchServer({
  onVerdict(message) {
    state.serves = [...state.serves, { ...message, number: state.serves.length + 1, serveNumber: state.serveNumber, umpireCall: null }];
    state.serveNumber = nextServeNumber(state.serveNumber, message.verdict.result);
    draw();
  },
  onLinkChange(link) {
    state.isLinked = link === "connected";
    draw();
  },
});
