// The spectator screen (screen.html): the latest call, big, with no taps or navigation. It follows the same feed as the umpire.
import { render } from "./pages/call.js";
import { watchServer } from "./feed.js";
import { drawBalls } from "./models.js";
import { nextServeNumber } from "./store.js";
import { fitStage } from "./stage.js";

const page = document.querySelector("#page");
const state = { serves: [], serveNumber: 1, isLinked: false, isSample: false };

function draw() {
  page.innerHTML = render(state, { viewer: true });
  document.body.dataset.scene = page.querySelector("[data-scene]").dataset.scene;
  drawBalls(page);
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
